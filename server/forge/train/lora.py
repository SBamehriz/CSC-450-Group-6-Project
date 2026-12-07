import uuid
from typing import Any

import torch
import torch.nn.functional as F
from sqlalchemy.orm import Session

from forge.db import get_engine
from forge.jobs import JobFailed
from forge.models import Checkpoint, Model
from forge.placement import Place, hop
from forge.train.presets import LORA_ALPHA, LORA_RANK


def _peft():
    try:
        import peft
    except ImportError as problem:
        raise JobFailed(
            "LoRA needs the peft package. Start Forge again and it installs it."
        ) from problem
    return peft


def base(session: Session, config: dict, name: str) -> tuple[Model, Checkpoint | None]:
    """The model a LoRA model was made from, and the save point of it that was used."""
    told = config.get("base") or {}
    row = session.get(Model, uuid.UUID(told["model_id"])) if told.get("model_id") else None
    if row is None:
        raise JobFailed(f"The model {name} was made from was deleted, so {name} can't be used.")
    if row.source == "hub":
        return row, None
    start = (
        session.get(Checkpoint, uuid.UUID(told["checkpoint_id"]))
        if told.get("checkpoint_id")
        else None
    )
    if start is None:
        raise JobFailed(
            f"The save point of {row.name} that {name} was made from is gone, so {name} can't "
            "be used."
        )
    return row, start


def _wrapped(model, config: dict, dropout: float, own_kind: bool = True):
    peft = _peft()
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=config.get("rank", LORA_RANK),
            lora_alpha=config.get("alpha", LORA_ALPHA),
            lora_dropout=dropout,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        # while learning the added weights keep four bytes each, whatever the model keeps
        autocast_adapter_dtype=own_kind,
    )


def attached(model, config: dict, added: dict):
    """The model with a LoRA model's added weights kept beside it, in the model's own kind."""
    tuned = _wrapped(model, config, 0.0, own_kind=False)
    result = _peft().set_peft_model_state_dict(tuned, added)
    if result.unexpected_keys:
        raise JobFailed("These LoRA weights do not match the model they were made for.")
    return tuned


def merged(model, config: dict, added: dict):
    return attached(model, config, added).merge_and_unload()


class Tuned(torch.nn.Module):
    """A frozen model with LoRA weights on it, used by the trainer like Forge's own GPT."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        # where the text goes in
        self.entry = next(model.parameters()).device

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.model(input_ids=hop(idx, self.entry, True)).logits
        if targets is None:
            return logits[:, -1:, :], None
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            hop(targets, logits.device, True).reshape(-1),
            ignore_index=-1,
        )
        return logits, loss

    # save points hold the added weights only
    def state_dict(self, *args, **kwargs):
        added = _peft().get_peft_model_state_dict(self.model)
        return {name: weight.detach().cpu() for name, weight in added.items()}

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        return _peft().set_peft_model_state_dict(self.model, state_dict)

    def configure_optimizer(
        self, lr: float, weight_decay: float = 0.1, betas: tuple[float, float] = (0.9, 0.95)
    ) -> torch.optim.Optimizer:
        learning = [weight for weight in self.parameters() if weight.requires_grad]
        return torch.optim.AdamW(learning, lr=lr, betas=betas, weight_decay=weight_decay)


def tuned(config: dict, name: str, dropout: float, spot: Place | None, compute) -> Tuned:
    """The model a LoRA or QLoRA run trains, held the way it was placed on the cards."""
    from forge.measuring import weights

    peft = _peft()
    four_bit = config.get("method") == "qlora"
    if four_bit and spot is None:
        raise JobFailed("QLoRA needs an NVIDIA graphics card. Choose LoRA instead.")
    with Session(get_engine()) as session:
        source, start = base(session, config, name)
        model: Any = weights(source, start, spot, compute)
    if four_bit:
        model = peft.prepare_model_for_kbit_training(model)
    return Tuned(_wrapped(model, config, dropout))
