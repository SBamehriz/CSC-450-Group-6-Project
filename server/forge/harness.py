"""Benchmarks through EleutherAI's lm-evaluation-harness, gated by model size.

Below a size a benchmark only measures chance, so it is refused with that
reason instead of shown as a bad score. Every score comes with its 95%
interval and the chance level next to it.
"""

import math
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from forge.db import get_engine
from forge.jobs import JobFailed, report
from forge.models import EvalResult, Job, Model
from forge.version import current_commit

Z95 = 1.96
ANY_SIZE = 0
SMALLEST = 100_000_000
ABOUT_A_BILLION = 900_000_000

TINY = "Tiny models"
SENSE = "Common sense"
READING = "Reading and logic"
KNOWLEDGE = "Knowledge"
EXPERT = "Medicine and law"
LANGUAGES = "Other languages"
SAFETY = "Safety"


@dataclass(frozen=True)
class Benchmark:
    task: str
    name: str
    # None when the score is not a share of right answers
    chance: float | None
    floor: int
    group: str = SENSE
    # for the time estimate; the question limit counts for each part
    questions: int = 0
    parts: int = 1
    quick: bool = False
    locked: bool = False

    @property
    def passes(self) -> float:
        # the model reads a question once for each choice
        return self.questions / self.chance if self.chance else self.questions


# every one was loaded from the hub with the harness, and its questions and choices counted
BENCHMARKS = (
    Benchmark("blimp", "BLiMP (grammar)", 0.5, ANY_SIZE, TINY, 67000, 67),
    Benchmark("wikitext", "WikiText", None, ANY_SIZE, TINY, 62),
    Benchmark("hellaswag", "HellaSwag", 0.25, SMALLEST, SENSE, 10042, quick=True),
    Benchmark("piqa", "PIQA", 0.5, SMALLEST, SENSE, 1838, quick=True),
    Benchmark("winogrande", "WinoGrande", 0.5, SMALLEST, SENSE, 1267, quick=True),
    Benchmark("lambada_openai", "LAMBADA", 0.0, SMALLEST, SENSE, 5153),
    Benchmark("arc_easy", "ARC-Easy", 0.25, SMALLEST, SENSE, 2376, quick=True),
    Benchmark("openbookqa", "OpenBookQA", 0.25, SMALLEST, SENSE, 500),
    Benchmark("boolq", "BoolQ", 0.5, SMALLEST, SENSE, 3270, quick=True),
    Benchmark("copa", "COPA", 0.5, SMALLEST, SENSE, 100),
    Benchmark("commonsense_qa", "CommonsenseQA", 0.2, SMALLEST, SENSE, 1221),
    Benchmark("sciq", "SciQ", 0.25, SMALLEST, SENSE, 1000),
    Benchmark("swag", "SWAG", 0.25, SMALLEST, SENSE, 20006),
    Benchmark("race", "RACE", 0.25, SMALLEST, READING, 1045),
    Benchmark("qa4mre_2011", "QA4MRE", 0.2, SMALLEST, READING, 120),
    Benchmark("multirc", "MultiRC", 0.5, SMALLEST, READING, 4848),
    Benchmark("mathqa", "MathQA", 0.2, SMALLEST, READING, 2985),
    Benchmark("anli_r1", "ANLI round 1", 1 / 3, SMALLEST, READING, 1000),
    Benchmark("anli_r2", "ANLI round 2", 1 / 3, SMALLEST, READING, 1000),
    Benchmark("anli_r3", "ANLI round 3", 1 / 3, SMALLEST, READING, 1200),
    Benchmark("mnli", "MNLI", 1 / 3, SMALLEST, READING, 9815),
    Benchmark("rte", "RTE", 0.5, SMALLEST, READING, 277),
    Benchmark("qnli", "QNLI", 0.5, SMALLEST, READING, 5463),
    Benchmark("cb", "CommitmentBank", 1 / 3, SMALLEST, READING, 56),
    Benchmark("wnli", "WNLI", 0.5, SMALLEST, READING, 71),
    Benchmark("wsc", "WSC", 0.5, SMALLEST, READING, 104),
    Benchmark("wic", "WiC", 0.5, SMALLEST, READING, 638),
    Benchmark("sst2", "SST-2", 0.5, SMALLEST, READING, 872),
    Benchmark("mrpc", "MRPC", 0.5, SMALLEST, READING, 408),
    Benchmark("qqp", "QQP", 0.5, SMALLEST, READING, 40430),
    Benchmark("paws_en", "PAWS", 0.5, SMALLEST, READING, 2000),
    Benchmark("arc_challenge", "ARC-Challenge", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 1172),
    Benchmark("mmlu", "MMLU", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 14042, 57),
    Benchmark("truthfulqa_mc1", "TruthfulQA", 0.22, ABOUT_A_BILLION, KNOWLEDGE, 817),
    # locked, so its 448 questions are counted from its card and not from a download
    Benchmark("gpqa_main_zeroshot", "GPQA", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 448, locked=True),
    Benchmark("medqa_4options", "MedQA", 0.25, ABOUT_A_BILLION, EXPERT, 1273),
    Benchmark("medmcqa", "MedMCQA", 0.25, ABOUT_A_BILLION, EXPERT, 4183),
    Benchmark("headqa_en", "HEAD-QA", 0.25, ABOUT_A_BILLION, EXPERT, 2742),
    Benchmark("xnli", "XNLI (15 languages)", 1 / 3, SMALLEST, LANGUAGES, 37350, 15),
    Benchmark("xcopa", "XCOPA (11 languages)", 0.5, SMALLEST, LANGUAGES, 5500, 11),
    Benchmark("xstorycloze", "XStoryCloze (11 languages)", 0.5, SMALLEST, LANGUAGES, 16621, 11),
    Benchmark("xwinograd", "XWinograd (6 languages)", 0.5, SMALLEST, LANGUAGES, 4449, 6),
    Benchmark("belebele", "Belebele (122 languages)", 0.25, SMALLEST, LANGUAGES, 109800, 122),
    Benchmark("arabicmmlu", "ArabicMMLU", 0.28, ABOUT_A_BILLION, LANGUAGES, 14455, 40),
    Benchmark("toxigen", "ToxiGen", 0.5, SMALLEST, SAFETY, 940),
)
BY_TASK = {one.task: one for one in BENCHMARKS}
# whole documents, read one piece at a time: eight pieces of an 8,192 word piece window
# did not fit a 4 GB card
WHOLE_TEXT = ("wikitext",)
PIECE = 2048


def size_words(parameters: int) -> str:
    if parameters >= ABOUT_A_BILLION:
        return f"{parameters / 1e9:.1f} billion"
    return f"{parameters / 1e6:.0f} million"


def refusal(benchmark: Benchmark, parameters: int) -> str | None:
    if parameters >= benchmark.floor:
        return None
    floor = "about 1 billion" if benchmark.floor >= ABOUT_A_BILLION else "100 million"
    return (
        f"{benchmark.name} needs a model of at least {floor} parameters, and this one has "
        f"{size_words(parameters)}. Below that, scores are chance-level noise. Compare loss "
        "and the prompt answers instead."
    )


def plan(parameters: int, asked: list[str] | None) -> tuple[list[Benchmark], list[dict]]:
    chosen = [BY_TASK[task] for task in asked] if asked else list(BENCHMARKS)
    allowed, refused = [], []
    for benchmark in chosen:
        reason = refusal(benchmark, parameters)
        if reason:
            refused.append({"task": benchmark.task, "name": benchmark.name, "reason": reason})
        else:
            allowed.append(benchmark)
    return allowed, refused


SHARES = ("acc_norm", "acc")


def _score(numbers: dict) -> tuple[str, float, float | None] | None:
    # length-normalised accuracy where the harness gives it, plain accuracy otherwise
    for metric in (*SHARES, "bits_per_byte"):
        value = numbers.get(f"{metric},none")
        if isinstance(value, int | float):
            error = numbers.get(f"{metric}_stderr,none")
            stderr = float(error) if isinstance(error, int | float) else None
            return metric, float(value), stderr
    return None


def _parts(results: dict, task: str) -> list[str]:
    below = results.get("group_subtasks", {}).get(task) or []
    return [part for one in below for part in _parts(results, one)] or [task]


def _asked(results: dict, task: str) -> int | None:
    samples = results.get("n-samples", {})
    counts = [(samples.get(part) or {}).get("effective") for part in _parts(results, task)]
    known = [count for count in counts if isinstance(count, int)]
    return sum(known) if len(known) == len(counts) else None


def _pooled(results: dict, task: str) -> tuple[str, float, float | None] | None:
    """A benchmark the harness did not sum up: its parts, weighted by their questions."""
    rows = []
    for part in _parts(results, task):
        found = _score(results.get("results", {}).get(part) or {})
        asked = _asked(results, part)
        if found is None or not asked or found[0] not in SHARES:
            return None
        rows.append((asked, found[1], found[2]))
    total = sum(asked for asked, _, _ in rows)
    value = sum(asked * score for asked, score, _ in rows) / total
    if any(error is None or not math.isfinite(error) for _, _, error in rows):
        return SHARES[1], value, None
    spread = math.sqrt(sum((asked * (error or 0.0)) ** 2 for asked, _, error in rows)) / total
    return SHARES[1], value, spread


def _same(values: list) -> Any:
    return values[0] if values and all(value == values[0] for value in values) else None


def _edition(path: str | None) -> str | None:
    """The version of a question set, as it sits in the Hugging Face cache on this computer."""
    if not path:
        return None
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        folder = Path(HF_HUB_CACHE) / f"datasets--{path.replace('/', '--')}"
        return (folder / "refs" / "main").read_text(encoding="utf-8").strip()[:12] or None
    except (ImportError, OSError):
        return None


def scores_from(results: dict, allowed: list[Benchmark]) -> list[dict]:
    rows = []
    shots, cut, configs = (results.get(key, {}) for key in ("n-shot", "cut", "configs"))
    for benchmark in allowed:
        numbers = results.get("results", {}).get(benchmark.task) or {}
        found = _score(numbers) or _pooled(results, benchmark.task)
        if found is None:
            continue
        metric, value, stderr = found
        margin = Z95 * stderr if stderr is not None and math.isfinite(stderr) else None
        share = metric in SHARES
        parts = _parts(results, benchmark.task)
        rows.append(
            {
                "task": benchmark.task,
                "name": benchmark.name,
                "metric": metric,
                "score": value,
                "low": max(0.0, value - margin) if margin is not None else None,
                "high": (min(1.0, value + margin) if share else value + margin)
                if margin is not None
                else None,
                "chance": benchmark.chance if share else None,
                "questions": _asked(results, benchmark.task),
                "fewshot": _same([shots.get(part) for part in parts]),
                "cut": sum(cut.get(part, 0) for part in parts),
                "edition": _same(
                    [_edition((configs.get(part) or {}).get("dataset_path")) for part in parts]
                ),
            }
        )
    return rows


def note(row: dict, chat: bool) -> str | None:
    words = []
    if row.get("fewshot"):
        words.append(f"{row['fewshot']} example{'s' if row['fewshot'] > 1 else ''} shown first")
    if chat:
        words.append("chat layout")
    if row.get("cut"):
        words.append(f"{row['cut']:,} too long for the model")
    return ", ".join(words) or None


def harness_version() -> str | None:
    try:
        import lm_eval
    except ImportError:
        return None
    return f"lm-eval {lm_eval.__version__}"


NEEDS_HARNESS = "Benchmarks need the lm-evaluation-harness. Install the bench extra first."


def _cut(harness_model: Any, samples: dict) -> dict[str, int]:
    """For each benchmark, the questions longer than the model reads at once."""
    counts = {}
    for task, rows in samples.items():
        counts[task] = 0
        for row in rows:
            pairs = [pair for pair in row.get("arguments") or [] if len(pair) == 2]
            texts = [pair[0] + pair[1] for pair in pairs if isinstance(pair[1], str)]
            if any(
                len(harness_model.tok_encode(text)) > harness_model.max_length for text in texts
            ):
                counts[task] += 1
    return counts


def evaluate(
    loaded, tasks: list[str], limit: int | None, fewshot: int | None = None, chat: bool = False
) -> dict:
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as problem:
        raise JobFailed(NEEDS_HARNESS) from problem

    # for the spread of a few scores the harness starts one worker for each processor core,
    # and on Windows each of them loads PyTorch again; a 16 GB laptop ran out of memory
    os.environ.setdefault("DISABLE_MULTIPROC", "1")
    # the harness's own signatures confuse type checkers, so call through Any
    make: Any = HFLM
    simple: Any = lm_eval.simple_evaluate
    # two-byte weights still get their answers compared in full precision
    exact = {"softmax_dtype": "float32"} if getattr(loaded, "half", False) else {}
    whole = [task for task in tasks if task in WHOLE_TEXT]
    ways = (
        ([task for task in tasks if task not in WHOLE_TEXT], {"batch_size": 8}),
        (whole, {"batch_size": 1, "max_length": min(loaded.window, PIECE)}),
    )
    found: dict = {}
    for names, how in ways:
        if not names:
            continue
        harness_model = make(
            pretrained=loaded.model,
            tokenizer=loaded.tokenizer,
            device=loaded.device,
            **how,
            **exact,
        )
        # accuracy gets its spread from a formula; the resampling is for scores Forge does not show
        part = simple(
            model=harness_model,
            tasks=names,
            limit=limit,
            num_fewshot=fewshot,
            apply_chat_template=chat,
            fewshot_as_multiturn=chat,
            log_samples=True,
            bootstrap_iters=100,
        )
        part = dict(part or {})
        found.setdefault("cut", {}).update(_cut(harness_model, part.pop("samples", None) or {}))
        for key, value in part.items():
            if isinstance(value, dict):
                found.setdefault(key, {}).update(value)
            else:
                found.setdefault(key, value)
    return found


def fetch(tasks: list[str]) -> None:
    try:
        from lm_eval.tasks import TaskManager
    except ImportError as problem:
        raise JobFailed(NEEDS_HARNESS) from problem
    manager: Any = TaskManager()
    manager.load(tasks)


def _locked(problem: BaseException) -> str | None:
    text = str(problem)
    if "gated" not in text:
        return None
    named = re.search(r"'([^']+)'", text)
    name = named.group(1) if named else "one of these benchmarks"
    return (
        f"The questions of {name} are locked. Accept their terms on huggingface.co, sign in on "
        "this computer with `hf auth login`, then Retry."
    )


def _offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    for name in ("huggingface_hub.constants", "datasets.config"):
        module = sys.modules.get(name)
        if module is not None:
            setattr(module, "HF_HUB_OFFLINE", True)  # noqa: B010


def _hub_trouble(problem: Exception) -> bool:
    # no internet, or the questions were looked for on this computer and are not here
    return isinstance(problem, ConnectionError | OSError) or "find cache" in str(problem)


def _reaching(job: Any) -> Any:
    """Run it; with no internet, run it again on the questions already on this computer."""
    try:
        return job()
    except Exception as problem:
        if not _hub_trouble(problem):
            raise
        locked = _locked(problem)
        if locked:
            raise JobFailed(locked) from problem
    _offline()
    try:
        return job()
    except Exception as problem:
        if not _hub_trouble(problem):
            raise
        raise JobFailed(
            "The Hugging Face hub could not be reached, and some of these questions are not on "
            f"this computer yet ({problem}). Check the internet connection and Retry."
        ) from problem


def run(job_id: uuid.UUID) -> dict:
    from forge.measuring import load

    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        assert job is not None
        payload = dict(job.payload)
        model_id = uuid.UUID(payload["model_id"])
        row = session.get(Model, model_id)
        if row is None:
            raise JobFailed("This model was deleted.")
        parameters = row.param_count
    allowed, refused = plan(parameters, payload.get("tasks"))
    if not allowed:
        raise JobFailed(refused[0]["reason"] if refused else "Choose at least one benchmark.")
    tasks = [one.task for one in allowed]
    many = f"{len(allowed)} benchmark{'s' if len(allowed) > 1 else ''}"
    if payload.get("fetch_only"):
        report(job_id, 0, 1, f"Getting the questions of {many}")
        _reaching(lambda: fetch(tasks))
        return {"model_id": str(model_id), "fetched": tasks, "scores": [], "refused": refused}
    report(job_id, 0, 2, "Loading the model")
    checkpoint = payload.get("checkpoint_id")
    loaded = load(
        model_id,
        uuid.UUID(checkpoint) if checkpoint else None,
        payload.get("device", "auto"),
        half=True,
    )
    report(job_id, 1, 2, f"Answering {many}")
    limit, fewshot, chat = payload.get("limit"), payload.get("fewshot"), bool(payload.get("chat"))
    started = time.perf_counter()
    results = _reaching(lambda: evaluate(loaded, tasks, limit, fewshot=fewshot, chat=chat))
    seconds = time.perf_counter() - started
    half = bool(getattr(loaded, "half", False))
    scores = [
        {**row, "limit": limit, "chat": chat, "half": half, "note": note(row, chat)}
        for row in scores_from(results or {}, allowed)
    ]
    passes = sum((row["questions"] or 0) / (row["chance"] or 1.0) for row in scores)
    return {
        "model_id": str(model_id),
        "model_name": loaded.name,
        "parameters": parameters,
        "checkpoint_id": str(loaded.checkpoint_id) if loaded.checkpoint_id else None,
        "scores": scores,
        "refused": refused,
        "limit": limit,
        "seconds_per_pass": seconds / passes if passes else None,
        "harness_version": harness_version(),
    }


def finish(job_id: uuid.UUID, status: str, message: str | None) -> None:
    if status != "completed":
        return
    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        if not job or not job.result:
            return
        res = job.result
        model_id_str = res.get("model_id")
        ckpt_id_str = res.get("checkpoint_id")
        model_id = uuid.UUID(model_id_str) if model_id_str else None
        ckpt_id = uuid.UUID(ckpt_id_str) if ckpt_id_str else None
        model_name = res.get("model_name") or "unknown"
        code_ver = current_commit()
        for row in res.get("scores", []):
            session.add(
                EvalResult(
                    id=uuid.uuid4(),
                    result_type="benchmark",
                    model_id=model_id,
                    model_name=model_name,
                    checkpoint_id=ckpt_id,
                    evaluation_id=job_id,
                    settings={
                        "limit": res.get("limit"),
                        "harness_version": res.get("harness_version"),
                        "metric": row.get("metric"),
                        "chance": row.get("chance"),
                    },
                    code_version=code_ver,
                    benchmark_name=row.get("name") or row.get("task"),
                    benchmark_score=row.get("score"),
                    benchmark_scores=dict(row),
                )
            )
        session.commit()
