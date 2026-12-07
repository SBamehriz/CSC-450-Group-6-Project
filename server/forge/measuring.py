import secrets
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from forge import placement
from forge.chatformat import CHAT_TEMPLATE, END, SPECIAL_TOKENS, laid_out
from forge.config import get_settings
from forge.db import get_engine
from forge.jobs import JobFailed
from forge.models import Checkpoint, DatasetBuild, Model, Run, Tokenizer
from forge.placement import Place
from forge.train.presets import tuned_with


@dataclass
class Loaded:
    model: Any
    tokenizer: Any
    model_id: uuid.UUID
    name: str
    parameters: int
    checkpoint_id: uuid.UUID | None
    device: str
    # it has learned to answer in turns
    chat: bool = False
    # word pieces it reads at once
    window: int = 2048
    # ids that end an answer
    ends: tuple[int, ...] = ()
    # its weights take fewer than four bytes each
    half: bool = False
    # how it is held on the cards, in plain words
    placed: str = ""


class TooLong(JobFailed):
    """The last message alone does not fit in the model's window."""


def pick_checkpoint(session: Session, model_id: uuid.UUID) -> Checkpoint | None:
    # the best save point across this model's runs, else the newest one
    runs = select(Run.id).where(Run.model_id == model_id)
    rows = list(session.scalars(select(Checkpoint).where(Checkpoint.run_id.in_(runs))))
    if not rows:
        return None
    scored = [row for row in rows if row.val_loss is not None]
    if scored:
        return min(scored, key=lambda row: (row.val_loss, -row.step))
    return max(rows, key=lambda row: row.created_at)


def _device(asked: str) -> str:
    import torch

    if asked == "cuda" and not torch.cuda.is_available():
        raise JobFailed("The graphics card is not available to PyTorch on this computer.")
    if asked == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def card_room() -> list[int]:
    """Free bytes on each graphics card, none without one."""
    return placement.card_room()


def chat_marks(path: Path) -> bool:
    """The vocabulary keeps the chat marks at ids 0 to 4. New ones do, older ones do not."""
    from tokenizers import Tokenizer as Vocabulary

    words = Vocabulary.from_file(str(path))
    return all(words.token_to_id(mark) == index for index, mark in enumerate(SPECIAL_TOKENS))


def forge_tokenizer(path: Path, ctx_len: int):
    from transformers import PreTrainedTokenizerFast

    chat = (
        {"extra_special_tokens": list(SPECIAL_TOKENS[1:]), "chat_template": CHAT_TEMPLATE}
        if chat_marks(path)
        else {}
    )
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path),
        eos_token="<|eos|>",
        bos_token="<|eos|>",
        model_max_length=ctx_len,
        **chat,
    )


def _ends(model, tokenizer) -> tuple[int, ...]:
    found = getattr(model.generation_config, "eos_token_id", None)
    ids = set(found if isinstance(found, list) else [found])
    ids.add(tokenizer.eos_token_id)
    if END in tokenizer.all_special_tokens:
        ids.add(tokenizer.convert_tokens_to_ids(END))
    return tuple(sorted(one for one in ids if isinstance(one, int)))


def half_type():
    import torch

    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _how(place: Place | None, compute=None) -> dict:
    """What transformers is told, to read a model the way it was placed."""
    import torch

    if place is None:
        return {"dtype": torch.float32}
    how: dict = {}
    if place.bits >= 16:
        how["dtype"] = torch.float32 if place.bits == 32 else half_type()
    else:
        from transformers import BitsAndBytesConfig

        try:
            if place.bits == 4:
                how["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute or torch.float32,
                )
            else:
                how["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        except ImportError as problem:
            raise JobFailed(
                "QLoRA needs the bitsandbytes package. Start Forge again and it installs it."
            ) from problem
        how["device_map"] = {"": place.cards[0]}
    if place.spread:
        how["device_map"] = "auto"
        how["max_memory"] = _limits(place)
    return how


def _limits(place: Place) -> dict:
    limits: dict = dict(zip(place.cards, place.limits, strict=True))
    if place.memory:
        limits["cpu"] = place.memory
    return limits


def settled(model, place: Place | None, compute=None):
    """A model held whole in main memory, moved to where it was placed."""
    if place is None:
        return model
    if place.bits < 16:
        from transformers import AutoModelForCausalLM

        # packed weights are made while a folder is read
        with tempfile.TemporaryDirectory(
            dir=get_settings().data_dir, ignore_cleanup_errors=True
        ) as spot:
            model.save_pretrained(spot, safe_serialization=True)
            del model
            return _linked(
                AutoModelForCausalLM.from_pretrained(spot, **_how(place, compute)), place
            )
    if place.bits == 16:
        model.to(dtype=half_type())
    if not place.spread:
        return model.to(place.device)
    from accelerate import dispatch_model, infer_auto_device_map

    spots = infer_auto_device_map(
        model, max_memory=_limits(place), no_split_module_classes=model._no_split_modules
    )
    return _linked(dispatch_model(model, device_map=spots), place)


def _linked(model, place: Place):
    # cards that can't copy to each other pass their numbers through main memory
    if len(place.cards) > 1 and not placement.links_ok(place.cards):
        placement.through_memory(model)
    return model


def weights(row: Model, checkpoint: Checkpoint | None, place: Place | None = None, compute=None):
    """A model's own weights as a transformers model, held the way it was placed.

    With no place it stays whole in main memory, four bytes a weight.
    """
    from transformers import AutoModelForCausalLM

    from forge.train.export import gpt2_model
    from forge.train.trainer import load_checkpoint

    if row.source != "hub":
        assert checkpoint is not None
        state = load_checkpoint(checkpoint)
        return settled(gpt2_model(state["model"], state["config"]), place, compute)
    if not row.artifact_uri:
        raise JobFailed(f"{row.name} has no files on this computer. Import it again.")
    # read straight into its place, so it never needs room for four bytes a weight
    model: Any = AutoModelForCausalLM.from_pretrained(
        get_settings().data_dir / row.artifact_uri, **_how(place, compute)
    )
    if place is None:
        return model
    return _linked(model, place) if place.spread or place.bits < 16 else model.to(place.device)


def stored_bits(row: Model) -> int:
    # an imported model says in its own settings how its weights are kept
    told = row.config.get("hf_config") or {}
    kind = str(told.get("dtype") or told.get("torch_dtype") or "")
    return 16 if row.source == "hub" and kind in ("bfloat16", "float16") else 32


def placed(row: Model, device: str, half: bool = False) -> Place | None:
    """Where a model goes for chat and measuring. None keeps it in main memory."""
    room = card_room() if device != "cpu" else None
    if not room:
        return None
    most = 16 if half else stored_bits(row)
    packs = placement.can_pack()
    ladder = tuple(bits for bits in placement.BITS if bits <= most and (bits >= 16 or packs))
    return placement.place(
        row.param_count,
        room,
        ladder,
        embeddings=row.vocab_size * row.d_model,
        memory=placement.memory_room(),
    )


def load(
    model_id: uuid.UUID, checkpoint_id: uuid.UUID | None, asked: str = "auto", half: bool = False
) -> Loaded:
    try:
        import torch  # noqa: F401
        from transformers import AutoTokenizer

        from forge.train import lora
        from forge.train.trainer import load_checkpoint
    except ImportError as problem:
        raise JobFailed(
            "Measuring needs PyTorch and transformers. Start Forge again and it installs them."
        ) from problem

    device = _device(asked)
    with Session(get_engine()) as session:
        row = session.get(Model, model_id)
        if row is None:
            raise JobFailed("This model was deleted.")
        name, parameters, chat = row.name, row.param_count, row.chat
        adapter = row.config if tuned_with(row.config) else None
        mine = None
        if adapter or row.source != "hub":
            mine = (
                session.get(Checkpoint, checkpoint_id) if checkpoint_id else None
            ) or pick_checkpoint(session, model_id)
            if mine is None:
                raise JobFailed(f"{name} has not been trained yet, so there is nothing to measure.")
        # a LoRA model reads with the model it was made from
        source, start = lora.base(session, adapter, name) if adapter else (row, mine)
        spot = placed(source, device, half)
        model: Any
        if adapter and mine:
            added = load_checkpoint(mine)["model"]
            free = placement.memory_room()
            if spot is None or spot.bits == 32 or not free or free > source.param_count * 5:
                # folded in at full size in main memory, which is exact, then placed
                model = settled(lora.merged(weights(source, start), adapter, added), spot)
            else:
                # too big to hold at full size: the added weights stay beside the model
                model = lora.attached(weights(source, start, spot), adapter, added)
        else:
            model = weights(source, start, spot)
        if start is None:
            folder = get_settings().data_dir / (source.artifact_uri or "")
            tokenizer = AutoTokenizer.from_pretrained(folder)
            chat = chat or bool(tokenizer.chat_template)
        else:
            run = session.get(Run, start.run_id)
            build = session.get(DatasetBuild, run.build_id) if run and run.build_id else None
            vocabulary = session.get(Tokenizer, build.tokenizer_id) if build else None
            if vocabulary is None or not vocabulary.artifact_uri:
                raise JobFailed(f"The vocabulary {name} was trained with is missing.")
            tokenizer = forge_tokenizer(
                get_settings().data_dir / vocabulary.artifact_uri, model.config.n_positions
            )
        chosen = mine.id if mine else None
    model, tokenizer = cast(Any, model), cast(Any, tokenizer)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    config = model.config
    window = (
        getattr(config, "n_positions", None)
        or getattr(config, "max_position_embeddings", None)
        or 2048
    )
    ends = _ends(model, tokenizer)
    return Loaded(
        model,
        tokenizer,
        model_id,
        name,
        parameters,
        chosen,
        spot.device if spot else "cpu",
        chat,
        window,
        ends,
        bool(spot and spot.bits < 32),
        # worth saying only when it is not simply on one card
        spot.said if spot and (spot.spread or spot.bits < 16) else "",
    )


def _ids(loaded: Loaded, text: str) -> list[int]:
    return loaded.tokenizer(text, add_special_tokens=False)["input_ids"]


def layout(loaded: Loaded, messages: list[dict]) -> str:
    """The conversation as the model reads it, ready for its answer."""
    return laid_out(loaded.tokenizer, messages, add_generation_prompt=True)


def fit(loaded: Loaded, messages: list[dict], most: int) -> tuple[list[int], int]:
    """Word pieces of the conversation and room for the answer, old turns dropped first."""
    system = messages[:1] if messages[0]["role"] == "system" else []
    rest = messages[len(system) :]
    while True:
        ids = _ids(loaded, layout(loaded, system + rest))
        if len(ids) + most <= loaded.window or len(rest) <= 1:
            break
        rest = rest[1:]
    room = min(most, loaded.window - len(ids))
    if room < 1:
        raise TooLong(
            f"Your message is longer than {loaded.name} can read at once "
            f"({loaded.window:,} word pieces). Shorten it, or start a new conversation."
        )
    return ids, room


def generate(
    loaded: Loaded,
    ids: list[int],
    room: int,
    temperature: float,
    top_p: float,
    seed: int | None,
    streamer=None,
    stop: threading.Event | None = None,
) -> list[int]:
    """New word pieces, the end mark included when the model wrote one."""
    import torch
    from transformers import (
        GenerationConfig,
        LogitsProcessor,
        LogitsProcessorList,
        StoppingCriteria,
        StoppingCriteriaList,
    )

    class Sample(LogitsProcessor):
        # its own random numbers, so two answers at once never share them
        def __init__(self) -> None:
            chosen = secrets.randbits(31) if seed is None else seed
            self.random = torch.Generator(device=loaded.device).manual_seed(chosen)

        def __call__(self, input_ids, scores):
            probs = torch.softmax(scores.float() / temperature, dim=-1)
            if top_p < 1.0:
                ordered, order = probs.sort(dim=-1, descending=True)
                drop = ordered.cumsum(dim=-1) - ordered > top_p
                probs = probs.scatter(-1, order, ordered.masked_fill(drop, 0.0))
            picked = torch.multinomial(probs, 1, generator=self.random)
            return torch.full_like(scores, float("-inf")).scatter(-1, picked, 0.0)

    class Stopped(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            asked = stop is not None and stop.is_set()
            return torch.full(
                (input_ids.shape[0],), asked, dtype=torch.bool, device=input_ids.device
            )

    prompt = torch.tensor([ids], device=loaded.device)
    settings = GenerationConfig(
        max_new_tokens=room,
        do_sample=False,
        eos_token_id=list(loaded.ends),
        pad_token_id=loaded.tokenizer.pad_token_id,
    )
    with torch.no_grad():
        output = loaded.model.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            generation_config=settings,
            logits_processor=LogitsProcessorList([Sample()] if temperature > 0 else []),
            stopping_criteria=StoppingCriteriaList([Stopped()]),
            streamer=streamer,
        )
    return output[0, len(ids) :].tolist()
