# where a model sits: which cards, how many bits a weight, and when it is spread over cards

from dataclasses import dataclass
from importlib.util import find_spec

# share of a card's free memory to count on
USABLE = 0.9
# running a model takes its weights plus room for the numbers in between
RUNNING = 0.25
# packed weights keep a little beside them
PACKED = 1.2
# bits a weight, from as stored down to tightly packed
BITS = (32, 16, 8, 4)


@dataclass(frozen=True)
class Place:
    """How a model is held: bits a weight, the cards it uses, and what each may take."""

    bits: int
    # by index, as PyTorch counts the cards
    cards: tuple[int, ...]
    # bytes of weights each of those cards may take
    limits: tuple[int, ...]
    # bytes of weights that wait in main memory beside the cards, which is slow
    memory: int = 0

    @property
    def spread(self) -> bool:
        return len(self.cards) > 1 or self.memory > 0

    @property
    def device(self) -> str:
        # where the text goes in
        return "cuda" if self.cards[0] == 0 else f"cuda:{self.cards[0]}"

    @property
    def said(self) -> str:
        where = "one card" if len(self.cards) == 1 else f"{len(self.cards)} cards"
        packed = f", packed into {self.bits} bits a weight" if self.bits < 16 else ""
        slow = ", part of it in main memory, so it is slow" if self.memory else ""
        return f"On {where}{packed}{slow}."


def weight_bytes(parameters: int, bits: int, embeddings: int = 0) -> int:
    if bits >= 16:
        return parameters * bits // 8
    # packing leaves the embeddings at two bytes each
    embeddings = min(embeddings, parameters)
    return embeddings * 2 + int((parameters - embeddings) * bits / 8 * PACKED)


def place(
    parameters: int,
    room: list[int],
    ladder: tuple[int, ...] = BITS,
    working: int | None = None,
    embeddings: int = 0,
    memory: int = 0,
) -> Place | None:
    """The first way down the ladder that fits: one card, then all the cards, then fewer bits.

    `room` is the free bytes of each card and `working` what running needs beside the weights.
    Last of all, part of the model waits in `memory` bytes of main memory. None if nothing fits.
    """
    free = [int(one * USABLE) for one in room]
    if not free or not ladder:
        return None

    def beside(weights: int) -> int:
        return int(weights * RUNNING) if working is None else working

    for bits in ladder:
        weights = weight_bytes(parameters, bits, embeddings)
        extra = beside(weights)
        best = max(range(len(free)), key=free.__getitem__)
        if weights + extra <= free[best]:
            return Place(bits, (best,), (free[best] - extra,))
        if len(free) > 1 and weights + extra <= sum(free) * USABLE:
            share = weights / (weights + extra)
            return Place(bits, tuple(range(len(free))), tuple(int(one * share) for one in free))
    # too big for the cards however it is packed: the rest waits in main memory
    whole = [bits for bits in ladder if bits >= 16]
    if not whole or not memory:
        return None
    weights = weight_bytes(parameters, whole[-1], embeddings)
    share = weights / (weights + beside(weights))
    limits = tuple(int(one * share) for one in free)
    rest = weights - int(sum(limits) * USABLE)
    # with next to nothing on the cards it is no better than the processor alone
    if rest > memory * USABLE or sum(limits) * 10 < weights:
        return None
    return Place(whole[-1], tuple(range(len(free))), limits, rest)


def split(costs: list[int], first: int, room: list[int], each: int = 0) -> list[int] | None:
    """A card for each block in turn, one card filled after another. None if they are too small.

    `first` bytes sit with the first block, and `each` is what every card keeps for itself.
    """
    free = [int(one * USABLE) - each for one in room]
    if not free or first > free[0]:
        return None
    homes, card, used = [], 0, first
    for cost in costs:
        while card < len(free) and used + cost > free[card]:
            card, used = card + 1, 0
        if card == len(free):
            return None
        homes.append(card)
        used += cost
    return homes


def can_pack() -> bool:
    """Packing into 8 or 4 bits needs bitsandbytes and an NVIDIA card."""
    if find_spec("bitsandbytes") is None:
        return False
    import torch

    return torch.cuda.is_available()


def card_room() -> list[int]:
    """Free bytes on each card PyTorch sees, read now: other programs use the cards too."""
    import torch

    if not torch.cuda.is_available():
        return []
    return [int(torch.cuda.mem_get_info(card)[0]) for card in range(torch.cuda.device_count())]


def memory_room() -> int:
    """Free bytes of main memory, 0 when it can't be told."""
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.virtual_memory().available)


_links: dict[tuple[int, ...], bool] = {}


def links_ok(cards: tuple[int, ...]) -> bool:
    """Do these cards copy to each other correctly? Asked once for each start of the program.

    One server reported every copy as done and wrote nothing on most starts, so it is checked.
    """
    if cards not in _links:
        import torch

        fine = True
        for a in cards:
            for b in cards:
                for size in (1 << 10, 1 << 16, 1 << 20) if a != b else ():
                    sent = torch.arange(size, dtype=torch.float32, device=f"cuda:{a}")
                    fine = fine and bool(torch.equal(sent.to(f"cuda:{b}").cpu(), sent.cpu()))
        _links[cards] = fine
    return _links[cards]


def hop(value, home, through_memory: bool):
    """A tensor moved to the card it is needed on, by way of main memory when the cards can't."""
    if value.device == home:
        return value
    return value.cpu().to(home) if through_memory and value.is_cuda else value.to(home)


def through_memory(model) -> None:
    """Send what passes between the cards of a spread model through main memory."""
    import torch

    def carried(value, home):
        if torch.is_tensor(value):
            return value.cpu() if value.is_cuda and value.device != home else value
        if isinstance(value, tuple | list):
            return type(value)(carried(one, home) for one in value)
        if type(value) is dict:
            return {key: carried(one, home) for key, one in value.items()}
        return value

    def before(module, args, kwargs):
        home = torch.device(module._hf_hook.execution_device)
        return carried(args, home), carried(kwargs, home)

    for module in model.modules():
        home = getattr(getattr(module, "_hf_hook", None), "execution_device", None)
        if home is not None and str(home) not in ("cpu", "disk"):
            module.register_forward_pre_hook(before, with_kwargs=True)
    top = getattr(model, "_hf_hook", None)
    if top is None or not getattr(top, "io_same_device", False):
        return
    # the answer comes back to where the text went in, the same way
    top.io_same_device = False
    entry = next(model.parameters()).device

    def after(module, args, kwargs, output):
        logits = getattr(output, "logits", None)
        if logits is not None and logits.device != entry:
            output.logits = logits.cpu().to(entry)
        return output

    model.register_forward_hook(after, with_kwargs=True)
