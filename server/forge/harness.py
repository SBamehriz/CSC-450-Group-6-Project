import json
import math
import os
import re
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from forge.config import get_settings
from forge.db import get_engine
from forge.jobs import Canceled, JobFailed, report
from forge.models import EvalResult, Job, Model
from forge.version import current_commit

Z95 = 1.96
# writing one answer takes about as long as reading the question this many times
WRITING = 30.0
ANY_SIZE = 0
SMALLEST = 100_000_000
ABOUT_A_BILLION = 900_000_000

TINY = "Tiny models"
SENSE = "Common sense"
READING = "Reading and logic"
KNOWLEDGE = "Knowledge"
MATHS = "Maths"
INSTRUCTIONS = "Following instructions"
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
    # the model writes its answer, which takes far longer than picking one
    written: bool = False

    @property
    def cost(self) -> float:
        """What one question costs, counted in readings of it."""
        if self.written:
            return WRITING
        # the model reads a question once for each choice
        return 1 / self.chance if self.chance else 1.0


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
    Benchmark("drop", "DROP", 0.0, ABOUT_A_BILLION, READING, 9536, written=True),
    Benchmark("coqa", "CoQA", 0.0, ABOUT_A_BILLION, READING, 500, written=True),
    Benchmark("arc_challenge", "ARC-Challenge", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 1172),
    Benchmark("mmlu", "MMLU", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 14042, 57),
    Benchmark("truthfulqa_mc1", "TruthfulQA", 0.22, ABOUT_A_BILLION, KNOWLEDGE, 817),
    # locked, so its 448 questions are counted from its card and not from a download
    Benchmark("gpqa_main_zeroshot", "GPQA", 0.25, ABOUT_A_BILLION, KNOWLEDGE, 448, locked=True),
    Benchmark("triviaqa", "TriviaQA", 0.0, ABOUT_A_BILLION, KNOWLEDGE, 17944, written=True),
    Benchmark("nq_open", "Natural Questions", 0.0, ABOUT_A_BILLION, KNOWLEDGE, 3610, written=True),
    Benchmark("bbh_zeroshot", "BBH", 0.0, ABOUT_A_BILLION, KNOWLEDGE, 6511, 27, written=True),
    Benchmark("mmlu_pro", "MMLU-Pro", 0.0, ABOUT_A_BILLION, KNOWLEDGE, 12032, 14, written=True),
    Benchmark("gsm8k", "GSM8K", 0.0, ABOUT_A_BILLION, MATHS, 1319, written=True),
    Benchmark("hendrycks_math", "MATH", 0.0, ABOUT_A_BILLION, MATHS, 5000, 7, written=True),
    Benchmark("asdiv", "ASDiv", 0.0, ABOUT_A_BILLION, MATHS, 2305),
    Benchmark("medqa_4options", "MedQA", 0.25, ABOUT_A_BILLION, EXPERT, 1273),
    Benchmark("medmcqa", "MedMCQA", 0.25, ABOUT_A_BILLION, EXPERT, 4183),
    Benchmark("headqa_en", "HEAD-QA", 0.25, ABOUT_A_BILLION, EXPERT, 2742),
    Benchmark("legalbench", "LegalBench", 0.0, ABOUT_A_BILLION, EXPERT, 10353, 5, written=True),
    Benchmark("ifeval", "IFEval", 0.0, ABOUT_A_BILLION, INSTRUCTIONS, 541, written=True),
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


UNCHECKED = "Not checked by Forge"
# the ways of marking Forge can read; a benchmark made of parts has none of its own
MARKINGS = (None, "multiple_choice", "loglikelihood", "loglikelihood_rolling", "generate_until")


def find(task: str) -> Benchmark | None:
    """One of the list, an exam of your own, or any other task the harness has."""
    from forge import exams

    if task in BY_TASK:
        return BY_TASK[task]
    exam = exams.read(task)
    if exam:
        return Benchmark(
            task,
            exam["name"],
            exam["chance"],
            ANY_SIZE,
            exams.OWN,
            exam["questions"],
            written=exam["kind"] != "choices",
        )
    known = (known_tasks() or {}).get(task)
    if known and known["kind"] != "tag" and known["marking"] in MARKINGS:
        written = known["marking"] == "generate_until"
        return Benchmark(task, task, None, ANY_SIZE, UNCHECKED, written=written)
    return None


def plan(parameters: int, asked: list[str] | None) -> tuple[list[Benchmark], list[dict]]:
    from forge import exams

    names = asked or [*BY_TASK, *(exam["task"] for exam in exams.everything())]
    chosen = [found for task in names if (found := find(task)) is not None]
    allowed, refused = [], []
    for benchmark in chosen:
        reason = refusal(benchmark, parameters)
        if reason:
            refused.append({"task": benchmark.task, "name": benchmark.name, "reason": reason})
        else:
            allowed.append(benchmark)
    return allowed, refused


SHARES = ("acc_norm", "acc", "exact_match", "em", "prompt_level_strict_acc")
# a written answer is read in more than one way: the plain one first, then the forgiving one
WAYS = ("none", "flexible-extract")


def _score(numbers: dict) -> tuple[str, float, float | None] | None:
    # length-normalised accuracy where the harness gives it, plain accuracy otherwise
    for metric in (*SHARES, "bits_per_byte"):
        ways = [key.partition(",")[2] for key in numbers if key.partition(",")[0] == metric]
        for way in sorted(ways, key=lambda name: WAYS.index(name) if name in WAYS else len(WAYS)):
            value = numbers.get(f"{metric},{way}")
            if isinstance(value, int | float):
                error = numbers.get(f"{metric}_stderr,{way}")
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
        chance = benchmark.chance
        if chance is None:
            # not from the list, so its chance is worked out from the choices it showed
            seen = [results.get("chance", {}).get(part) for part in parts]
            chance = sum(seen) / len(seen) if seen and None not in seen else None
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
                "chance": chance if share else None,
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


NEEDS_HARNESS = "Benchmarks need the lm-evaluation-harness. Start Forge again and it installs it."


def _index_file() -> Path | None:
    try:
        import lm_eval
    except ImportError:
        return None
    return get_settings().data_dir / "benchmarks" / f"tasks-{lm_eval.__version__}.json"


_read_once: dict[Path, dict] = {}


def known_tasks() -> dict[str, dict] | None:
    """The saved list of every task the harness has, or None when it was never made."""
    spot = _index_file()
    if spot is None or not spot.is_file():
        return None
    if spot not in _read_once:
        _read_once[spot] = json.loads(spot.read_text(encoding="utf-8"))
    return _read_once[spot]


def read_answers(job_id: uuid.UUID, task: str) -> list[dict] | None:
    spot = answers_file(job_id, task)
    if not spot.is_file():
        return None
    with spot.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def task_index() -> dict[str, dict]:
    """Every task the harness has, with its folder and how it is marked.

    The harness reads about 14,000 files to list them, which took 160 seconds on a laptop,
    so the list is made once and saved.
    """
    saved = known_tasks()
    if saved is not None:
        return saved
    try:
        import lm_eval.tasks as home
    except ImportError as problem:
        raise JobFailed(NEEDS_HARNESS) from problem
    root = Path(str(home.__file__)).parent
    everything: Any = home.TaskManager()
    found = {}
    for name, entry in everything.task_index.items():
        inside = Path(entry.yaml_path).is_relative_to(root) if entry.yaml_path else False
        config = entry.cfg or {}
        found[name] = {
            "folder": Path(entry.yaml_path).relative_to(root).parts[0] if inside else None,
            "kind": str(entry.kind).rsplit(".", 1)[-1].lower(),
            "marking": config.get("output_type"),
        }
    spot = _index_file()
    assert spot is not None
    spot.parent.mkdir(parents=True, exist_ok=True)
    half_written = spot.with_suffix(".part")
    half_written.write_text(json.dumps(found), encoding="utf-8")
    half_written.replace(spot)
    return found


def _manager(tasks: list) -> Any:
    """The harness's task list, narrowed to the folders these tasks live in."""
    try:
        import lm_eval.tasks as home
    except ImportError as problem:
        raise JobFailed(NEEDS_HARNESS) from problem
    index = task_index()
    names = [task for task in tasks if isinstance(task, str)]
    folders = [(index.get(task) or {}).get("folder") for task in names]
    make: Any = home.TaskManager
    if None in folders:
        return make()
    root = Path(str(home.__file__)).parent
    paths = sorted({str(root / folder) for folder in folders if folder})
    return make(include_path=paths, include_defaults=False)


def _pairs(row: dict) -> list:
    return [pair for pair in row.get("arguments") or [] if len(pair) == 2]


def _cut(harness_model: Any, samples: dict) -> dict[str, int]:
    """For each benchmark, the questions longer than the model reads at once."""
    counts = {}
    for task, rows in samples.items():
        counts[task] = 0
        for row in rows:
            # a written answer has its settings where a choice would be
            texts = [
                pair[0] + (pair[1] if isinstance(pair[1], str) else "") for pair in _pairs(row)
            ]
            if any(
                len(harness_model.tok_encode(text)) > harness_model.max_length for text in texts
            ):
                counts[task] += 1
    return counts


def _guessing(samples: dict) -> dict[str, float | None]:
    """For each benchmark, the score blind guessing gets, from the choices it showed."""
    odds = {}
    for task, rows in samples.items():
        sizes = [len(_pairs(row)) for row in rows]
        picking = bool(sizes) and min(sizes) > 1
        odds[task] = sum(1 / size for size in sizes) / len(sizes) if picking else None
    return odds


# the end of a question is kept: with solved examples first, the question itself comes last
TAIL = 600


def _answer(part: str, row: dict) -> dict:
    pairs = _pairs(row)
    choices = [pair[1] for pair in pairs if isinstance(pair[1], str)]
    given = row.get("filtered_resps") or []
    picked = written = None
    if len(choices) > 1:
        marks = [mark[0] if isinstance(mark, list | tuple) else mark for mark in given]
        if len(marks) == len(choices) and all(isinstance(mark, int | float) for mark in marks):
            if "acc_norm" in row:
                # the score shown is the length-normalised one, so the pick shown must be too
                marks = [
                    mark / max(1, len(choice.lstrip(" ")))
                    for mark, choice in zip(marks, choices, strict=True)
                ]
            picked = max(range(len(marks)), key=marks.__getitem__)
    elif given and isinstance(given[0], str):
        written = given[0][:1000]
    right = next((bool(row[m]) for m in SHARES if isinstance(row.get(m), int | float)), None)
    return {
        "part": part,
        "id": row.get("doc_id"),
        "question": (pairs[0][0] if pairs else "")[-TAIL:],
        "choices": [choice[:200] for choice in choices] if len(choices) > 1 else None,
        "picked": picked,
        "written": written,
        "target": str(row.get("target"))[:300],
        "right": right,
    }


def answers_folder(job_id: uuid.UUID | str) -> Path:
    return get_settings().data_dir / "benchmarks" / "answers" / str(job_id)


def answers_file(job_id: uuid.UUID | str, task: str) -> Path:
    name = re.sub(r"[^\w.-]", "_", task)
    return answers_folder(job_id) / f"{name}.jsonl"


def _keep(spot: Path, samples: dict) -> None:
    spot.parent.mkdir(parents=True, exist_ok=True)
    with spot.open("w", encoding="utf-8") as out:
        for part, rows in samples.items():
            for row in rows:
                out.write(json.dumps(_answer(part, row), ensure_ascii=False) + "\n")


def _whole(task: str) -> bool:
    known = (known_tasks() or {}).get(task) or {}
    return task in WHOLE_TEXT or known.get("marking") == "loglikelihood_rolling"


def evaluate(
    loaded,
    tasks: list[str],
    limit: int | None,
    fewshot: int | None = None,
    chat: bool = False,
    keep: uuid.UUID | None = None,
) -> dict:
    """keep: the job whose folder gets each question with the model's answer to it."""
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as problem:
        raise JobFailed(NEEDS_HARNESS) from problem
    from forge import exams

    # for the spread of a few scores the harness starts one worker for each processor core,
    # and on Windows each of them loads PyTorch again; a 16 GB laptop ran out of memory
    os.environ.setdefault("DISABLE_MULTIPROC", "1")
    # the harness's own signatures confuse type checkers, so call through Any
    make: Any = HFLM
    simple: Any = lm_eval.simple_evaluate
    # two-byte weights still get their answers compared in full precision
    exact = {"softmax_dtype": "float32"} if getattr(loaded, "half", False) else {}
    found: dict = {}
    for name in tasks:
        spec = exams.config(name) or name
        how: dict = {"batch_size": 8}
        if _whole(name):
            how = {"batch_size": 1, "max_length": min(loaded.window, PIECE)}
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
            tasks=[spec],
            task_manager=_manager([spec]),
            limit=limit,
            # an exam of your own has no spare questions to show as examples
            num_fewshot=fewshot if isinstance(spec, str) else None,
            apply_chat_template=chat,
            fewshot_as_multiturn=chat,
            log_samples=True,
            bootstrap_iters=100,
        )
        part = dict(part or {})
        samples = part.pop("samples", None) or {}
        found.setdefault("cut", {}).update(_cut(harness_model, samples))
        found.setdefault("chance", {}).update(_guessing(samples))
        if keep is not None:
            _keep(answers_file(keep, name), samples)
        for key, value in part.items():
            if isinstance(value, dict):
                found.setdefault(key, {}).update(value)
            else:
                found.setdefault(key, value)
    return found


def fetch(tasks: list[str]) -> None:
    from forge import exams

    # an exam of your own is already on this computer
    names = [task for task in tasks if exams.read(task) is None]
    if names:
        _manager(names).load(names)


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


MARKING = (
    "You are marking one answer of an exam.\n\nQuestion: {question}\n\n"
    "Marking guide: {guide}\n\nAnswer to mark: {answer}\n\n"
    "Does the answer earn the mark? Reply with one word, Yes or No."
)


def _earned(marker, question: str, guide: str, answer: str) -> bool:
    import torch

    from forge import measuring

    ask = MARKING.format(question=question, guide=guide, answer=answer.strip() or "(nothing)")
    text = measuring.layout(marker, [{"role": "user", "content": ask}])
    ids = marker.tokenizer(text, add_special_tokens=False)["input_ids"][-(marker.window - 1) :]
    with torch.no_grad():
        ahead = marker.model(torch.tensor([ids], device=marker.device)).logits[0, -1].float()

    def likely(words: tuple[str, ...]) -> float:
        # the reply is read from how likely each word is next, so there is nothing to parse
        firsts = {
            marker.tokenizer(word, add_special_tokens=False)["input_ids"][0] for word in words
        }
        return max(ahead[first].item() for first in firsts)

    return likely(("Yes", " Yes", "yes", " yes")) > likely(("No", " No", "no", " no"))


def mark(marker, job_id: uuid.UUID, task: str) -> tuple[int, int]:
    """Have the marker model mark the kept answers of a judged exam: (earned, marked)."""
    from forge import exams

    asked = exams.questions(task)
    rows = read_answers(job_id, task) or []
    for row in rows:
        question = asked[int(row["id"])]
        row["right"] = _earned(
            marker, question["question"], question["guide"], row["written"] or ""
        )
    with answers_file(job_id, task).open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sum(1 for row in rows if row["right"]), len(rows)


def _judge(job_id: uuid.UUID, payload: dict, loaded, scores: list[dict]) -> None:
    """Mark the judged exams among these scores, with the marker model the run named."""
    from forge import exams
    from forge.measuring import load

    judged = [row for row in scores if (exams.read(row["task"]) or {}).get("kind") == "judged"]
    if not judged:
        return
    if not payload.get("marker_id"):
        raise JobFailed("Choose a marker model for the exams that are marked with a guide.")
    marker = loaded
    if payload["marker_id"] != payload["model_id"]:
        # one model on the card at a time
        loaded.model = None
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass
        marker = load(
            uuid.UUID(payload["marker_id"]), None, payload.get("device", "auto"), half=True
        )
    for row in judged:
        earned, marked = mark(marker, job_id, row["task"])
        share = earned / marked if marked else 0.0
        spread = Z95 * math.sqrt(share * (1 - share) / marked) if marked else 0.0
        words = [row["note"]] if row.get("note") else []
        row.update(
            metric="marked",
            score=share,
            low=max(0.0, share - spread),
            high=min(1.0, share + spread),
            note=", ".join([*words, f"marked by {marker.name}"]),
        )


def _plain(problem: Exception) -> str:
    text = str(problem)
    # the harness's own warning before it runs code a model wrote
    if any(sign in text for sign in ("unsafe", "untrusted", "HF_ALLOW_CODE_EVAL", "WARNING!!!")):
        return "This benchmark runs code the model writes, and Forge does not run that."
    if "out of memory" in text.lower():
        return "The graphics card ran out of memory on this benchmark."
    if isinstance(problem, AssertionError) and not text.strip():
        # the harness checks that a question fits the model with a bare assert
        lines = [frame.line or "" for frame in traceback.extract_tb(problem.__traceback__)]
        if any("max_length" in line for line in lines):
            return "Its questions are longer than this model reads at once."
        return "The harness could not run this one on this model."
    first = next((line.strip(" #") for line in text.splitlines() if line.strip(" #")), "")
    return f"{type(problem).__name__}: {first[:300]}"


def run(job_id: uuid.UUID) -> dict:
    from forge.measuring import load

    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        assert job is not None
        payload = dict(job.payload)
    if payload.get("index_only"):
        report(job_id, 0, 1, "Listing every benchmark the harness has")
        return {"listed": len(task_index()), "scores": []}
    model_id = uuid.UUID(payload["model_id"])
    with Session(get_engine()) as session:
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
    report(job_id, 0, len(allowed) + 1, "Loading the model")
    checkpoint = payload.get("checkpoint_id")
    loaded = load(
        model_id,
        uuid.UUID(checkpoint) if checkpoint else None,
        payload.get("device", "auto"),
        half=True,
    )
    limit, fewshot, chat = payload.get("limit"), payload.get("fewshot"), bool(payload.get("chat"))
    half = bool(getattr(loaded, "half", False))
    scores: list[dict] = []
    failed: list[dict] = []
    stopped = False
    passes = 0.0
    # only the time of the ones that scored, so one that broke does not slow the guess
    seconds = 0.0
    # one at a time: Stop is heard between two, and one that breaks does not lose the rest
    for place, one in enumerate(allowed, 1):
        try:
            report(job_id, place, len(allowed) + 1, f"Answering {one.name}")
        except Canceled:
            if not scores:
                raise
            stopped = True
            break

        def answer(task: str = one.task) -> dict:
            return evaluate(loaded, [task], limit, fewshot=fewshot, chat=chat, keep=job_id)

        began = time.perf_counter()
        try:
            rows = scores_from(_reaching(answer) or {}, [one])
            reason = None if rows else "It ran, but its score is not one Forge can read."
        except JobFailed as problem:
            rows, reason = [], str(problem)
        except Exception as problem:
            rows, reason = [], _plain(problem)
        if reason:
            failed.append({"task": one.task, "name": one.name, "reason": reason})
        # a whole text is far more than one question, so it stays out of the guess
        timed = one.task not in WHOLE_TEXT
        if rows and timed:
            seconds += time.perf_counter() - began
        for row in rows:
            if timed:
                passes += (row["questions"] or 0) * one.cost
            scores.append(
                {**row, "limit": limit, "chat": chat, "half": half, "note": note(row, chat)}
            )
    if not scores and failed:
        raise JobFailed(failed[0]["reason"])
    name, save_point = loaded.name, loaded.checkpoint_id
    if not stopped:
        report(job_id, len(allowed), len(allowed) + 1, "Marking")
        _judge(job_id, payload, loaded, scores)
    return {
        "model_id": str(model_id),
        "model_name": name,
        "parameters": parameters,
        "checkpoint_id": str(save_point) if save_point else None,
        "scores": scores,
        "refused": refused,
        "failed": failed,
        "stopped": stopped,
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
