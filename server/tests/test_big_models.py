import json
import math
import shutil
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from test_datasets import add_source
from test_lora import best_of, tuned
from test_train_api import SETTINGS, SHAPE, _trained, create
from test_train_api import quiet as quiet  # noqa: PLC0414

from forge import jobs, measuring, placement
from forge.models import Checkpoint, DatasetBuild, Model, Run
from forge.placement import Place

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from forge.train import trainer  # noqa: E402
from forge.train.model import GPT  # noqa: E402
from forge.train.presets import ModelConfig, training_split  # noqa: E402

needs_card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
GB = 2**30
# a real small model, when this computer already has it
REAL = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct"


def test_blocks_fill_one_card_after_another():
    assert placement.split([10] * 6, 5, [40, 40]) == [0, 0, 0, 1, 1, 1]
    # every card keeps some for itself, and the first holds the embeddings too
    assert placement.split([10] * 4, 5, [40, 40], each=10) == [0, 0, 1, 1]
    assert placement.split([10] * 6, 5, [40]) is None
    assert placement.split([10], 50, [40, 400]) is None


def test_a_model_of_hundreds_of_billions_splits_over_enough_cards():
    huge = ModelConfig(n_layer=96, d_model=16384, n_head=128, ctx_len=2048, vocab_size=65536)
    assert training_split(huge, 1, [80 * GB] * 8) is None
    homes = training_split(huge, 1, [80 * GB] * 100)
    assert homes is not None and homes == sorted(homes) and len(set(homes)) > 60


@needs_card
def test_a_model_split_over_two_places_answers_the_same_and_learns():
    config = ModelConfig(n_layer=4, d_model=64, n_head=2, ctx_len=64, vocab_size=320)
    torch.manual_seed(0)
    plain = GPT(config)
    split = GPT(config)
    split.load_state_dict(plain.state_dict())
    # main memory stands in for a second card
    split.homes = [torch.device("cpu")] * 2 + [torch.device("cuda")] * 2
    split.through_memory = True
    for block, home in zip(split.blocks, split.homes, strict=True):
        block.to(home)
    tokens = torch.randint(0, 320, (2, 32))
    whole, _ = plain(tokens, tokens)
    parts, loss = split(tokens, tokens)
    assert torch.allclose(whole, parts.cpu(), atol=1e-4)
    assert loss is not None
    loss.backward()
    assert all(weight.grad is not None for weight in split.parameters())
    trainer.clip_spread(split.parameters(), 0.01)
    grads = [weight.grad for weight in split.parameters() if weight.grad is not None]
    size = math.sqrt(sum(float(grad.float().pow(2).sum()) for grad in grads))
    assert size <= 0.0101


@needs_card
def test_a_run_too_big_for_one_card_trains_spread_over_two(client, db, monkeypatch):
    shape = {**SHAPE, "n_layer": 3}
    need = trainer.needed_memory(ModelConfig(**shape), 1, 1, 0, None)
    # two made-up cards, each a little too small for the whole model
    room = [int(need / placement.USABLE) - 1000] * 2
    monkeypatch.setattr(placement, "card_room", lambda: room)
    # this computer has one card: both made-up cards are that one, and they "can't copy"
    monkeypatch.setattr(placement, "links_ok", lambda cards: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: f"Card {index}")
    asked = []
    real = GPT.spread

    def spread(self, cards, through_memory):
        asked.append((cards, through_memory))
        real(self, [0] * len(cards), through_memory)

    monkeypatch.setattr(GPT, "spread", spread)
    settings = {**SETTINGS, "micro_batch_size": 1}
    run = create(
        client, add_source(client), name="wide", shape=shape, settings=settings, device="cuda"
    ).json()
    assert jobs.run_pending() == 4
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done
    cards, through_memory = asked[0]
    assert sorted(set(cards)) == [0, 1] and cards == sorted(cards) and through_memory
    assert done["metrics"]["spread"] and done["metrics"]["cards"] == 2
    assert not done["metrics"]["cards_linked"]
    points = client.get(f"/api/runs/{run['id']}/metrics").json()["items"]
    assert points[-1]["loss"] < points[0]["loss"]


@needs_card
def test_a_run_too_big_for_every_card_together_says_what_it_needs(client, db, monkeypatch):
    monkeypatch.setattr(placement, "card_room", lambda: [100_000_000, 100_000_000])
    monkeypatch.setattr(placement, "links_ok", lambda cards: True)
    run = create(client, add_source(client), name="no room", device="cuda").json()
    jobs.run_pending()
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "failed"
    assert "the 2 graphics cards together have 0.2 GB free" in done["error"]


def held(db, model_id, spot, monkeypatch):
    monkeypatch.setattr(measuring, "placed", lambda row, device, half=False: spot)
    loaded = measuring.load(model_id, None)
    assert loaded.placed == (spot.said if spot.spread or spot.bits < 16 else "")
    ids = measuring._ids(loaded, "Lesson 1.")
    new = measuring.generate(loaded, ids, 6, 0.0, 1.0, 0)
    assert len(new) >= 1
    return loaded


@needs_card
def test_a_model_is_held_the_way_it_was_placed(client, db, monkeypatch):
    shape = {**SHAPE, "n_layer": 4, "d_model": 64}
    run = create(client, add_source(client), name="deeper", shape=shape).json()
    assert jobs.run_pending() == 4
    base = db.get(Model, uuid.UUID(run["model_id"]))
    plain = measuring.load(base.id, None, "cpu")
    text = torch.tensor([measuring._ids(plain, "Lesson 1. Text for")])
    with torch.no_grad():
        exact = plain.model(text).logits

    def close(loaded, by: float) -> None:
        with torch.no_grad():
            got = loaded.model(text.to(loaded.device)).logits.float().cpu()
        assert torch.allclose(got, exact, atol=by), float((got - exact).abs().max())

    whole = held(db, base.id, Place(32, (0,), (GB,)), monkeypatch)
    assert not whole.half and whole.device == "cuda"
    close(whole, 1e-3)
    halves = held(db, base.id, Place(16, (0,), (GB,)), monkeypatch)
    assert halves.half
    close(halves, 0.2)
    # so little room on the card that the rest waits in main memory
    partly = held(db, base.id, Place(32, (0,), (600_000,), memory=GB), monkeypatch)
    spots = {str(where) for where in partly.model.hf_device_map.values()}
    assert "cpu" in spots and "0" in spots
    assert "main memory" in partly.placed
    close(partly, 1e-3)
    if placement.can_pack():
        for bits in (8, 4):
            packed = held(db, base.id, Place(bits, (0,), (GB,)), monkeypatch)
            assert packed.half and f"{bits} bits" in packed.placed


@needs_card
def test_lora_trains_on_the_card_with_the_model_kept_as_halves(client, db, monkeypatch):
    pytest.importorskip("peft")
    base = _trained(client, db)
    seen = []
    real = measuring.weights

    def weights(row, checkpoint, place=None, compute=None):
        seen.append(place)
        return real(row, checkpoint, place, compute)

    monkeypatch.setattr(measuring, "weights", weights)
    run, model = tuned(
        client, db, base, name="halves", base_model_id=str(base.id), method="lora", device="cuda"
    )
    assert jobs.run_pending() == 3
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done
    assert seen[0] is not None and seen[0].bits == 16 and not done["metrics"]["spread"]
    state = trainer.load_checkpoint(best_of(db, model.id))
    assert all(weight.dtype == torch.float32 for weight in state["model"].values())

    # too big to fold in at full size: the added weights stay beside the model
    monkeypatch.setattr(measuring, "weights", real)
    monkeypatch.setattr(placement, "memory_room", lambda: 1)
    beside = held(db, model.id, Place(16, (0,), (GB,)), monkeypatch)
    assert type(beside.model).__name__.startswith("Peft")
    monkeypatch.setattr(placement, "memory_room", lambda: 0)
    folded = held(db, model.id, Place(16, (0,), (GB,)), monkeypatch)
    assert not type(folded.model).__name__.startswith("Peft")
    text = torch.tensor([measuring._ids(folded, "Lesson 1. Text for")], device="cuda")
    with torch.no_grad():
        a = beside.model(text).logits.float()
        b = folded.model(text).logits.float()
    assert torch.allclose(a, b, atol=0.3), float((a - b).abs().max())


@pytest.mark.skipif(not REAL.is_dir(), reason="needs SmolLM2-135M-Instruct already on this disk")
def test_a_real_imported_model_is_tuned_and_chats(client, db, data_dir):
    pytest.importorskip("peft")
    snapshot = next((REAL / "snapshots").iterdir())
    row_id = uuid.uuid4()
    folder = data_dir / "models" / str(row_id)
    shutil.copytree(snapshot, folder)
    told = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    base = Model(
        id=row_id,
        name="SmolLM2 135M",
        source="hub",
        chat=True,
        n_layer=told["num_hidden_layers"],
        d_model=told["hidden_size"],
        n_head=told["num_attention_heads"],
        ctx_len=told["max_position_embeddings"],
        vocab_size=told["vocab_size"],
        param_count=134_515_008,
        artifact_uri=folder.relative_to(data_dir).as_posix(),
        config={"hf_config": told},
    )
    db.add(base)
    db.commit()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert measuring.stored_bits(base) == 16

    before = measuring.load(base.id, None)
    assert before.chat and before.half == (device == "cuda")
    turns = [{"role": "user", "content": "What is lesson 2 about?"}]
    ids, room = measuring.fit(before, turns, 12)
    assert len(measuring.generate(before, ids, room, 0.0, 1.0, 0)) >= 1
    del before

    settings = {**SETTINGS, "max_steps": 12, "eval_every": 6, "save_every": 6, "batch_size": 2}
    run, model = tuned(
        client,
        db,
        base,
        name="real",
        base_model_id=str(base.id),
        method="lora",
        device=device,
        window=128,
        settings=settings,
    )
    assert model.ctx_len == 128 and model.vocab_size == told["vocab_size"]
    assert jobs.run_pending() == 3
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done
    points = client.get(f"/api/runs/{run['id']}/metrics").json()["items"]
    assert points[-1]["loss"] < points[0]["loss"]

    build = db.get(DatasetBuild, db.get(Run, uuid.UUID(run["id"])).build_id)
    manifest_path = data_dir / build.manifest_uri
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    marks = (manifest_path.parent / manifest["splits"]["train"]["learn"]).read_bytes()
    assert 0 < sum(marks) < len(marks), "answers are learned, questions are not"

    after = measuring.load(model.id, None)
    ids, room = measuring.fit(after, turns, 12)
    answer = after.tokenizer.decode(measuring.generate(after, ids, room, 0.0, 1.0, 0))
    assert "esson" in answer, answer
    saved = db.scalar(
        select(Checkpoint.size_bytes).where(Checkpoint.run_id == uuid.UUID(run["id"]))
    )
    assert saved is not None and saved < 60_000_000
