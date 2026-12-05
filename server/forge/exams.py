# your own exam: a file of questions with their answers, run like any other benchmark

import json
import string
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, Response, UploadFile
from pydantic import BaseModel

from forge.config import get_settings
from forge.errors import ApiError

router = APIRouter(prefix="/exams", tags=["comparing"])

# a task name the harness accepts, which no benchmark of its own starts with
PREFIX = "exam_"
OWN = "Your own"
MOST_QUESTIONS = 20_000
MOST_BYTES = 50_000_000


class ExamOut(BaseModel):
    task: str
    name: str
    # choices: the model picks one; written: its answer must hold the right one;
    # judged: another model marks its answer against a marking guide
    kind: Literal["choices", "written", "judged"]
    questions: int
    chance: float
    created_at: datetime


def _folder() -> Path:
    return get_settings().data_dir / "exams"


def _refuse(message: str) -> ApiError:
    return ApiError(422, "bad_exam", message)


def _rows(raw: bytes) -> list:
    try:
        text = raw.decode("utf-8-sig").strip()
        if text.startswith("["):
            return json.loads(text)
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    except (UnicodeDecodeError, ValueError) as problem:
        raise _refuse(
            "This file could not be read. Use a .jsonl file with one question on each line, "
            'like {"question": "...", "choices": ["...", "..."], "answer": 0}.'
        ) from problem


def _which(answer, choices: list[str], number: int) -> int:
    # the place of the right choice, given as a number, its text, or its letter
    if isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < len(choices):
        return answer
    if isinstance(answer, str):
        if answer in choices:
            return choices.index(answer)
        letter = answer.strip().upper()
        if len(letter) == 1 and letter in string.ascii_uppercase[: len(choices)]:
            return string.ascii_uppercase.index(letter)
    raise _refuse(
        f"Question {number}: the answer must be one of its choices, its letter, or its place "
        "counted from 0."
    )


def _question(row, number: int) -> dict:
    if not isinstance(row, dict) or not str(row.get("question") or "").strip():
        raise _refuse(f'Question {number} has no "question".')
    question = str(row["question"]).strip()
    choices = row.get("choices")
    if choices is None:
        guide = str(row.get("guide") or "").strip()
        if guide:
            return {"question": question, "guide": guide}
        answer = str(row.get("answer") if row.get("answer") is not None else "").strip()
        if not answer:
            raise _refuse(f'Question {number} has no "answer".')
        return {"question": question, "answer": answer}
    if not isinstance(choices, list) or len(choices) < 2:
        raise _refuse(f"Question {number} needs at least two choices.")
    choices = [str(choice) for choice in choices]
    return {
        "question": question,
        "choices": choices,
        "answer": _which(row.get("answer"), choices, number),
    }


def read(task: str) -> dict | None:
    if not task.startswith(PREFIX) or not task[len(PREFIX) :].isalnum():
        return None
    spot = _folder() / f"{task}.json"
    return json.loads(spot.read_text(encoding="utf-8")) if spot.is_file() else None


def everything() -> list[dict]:
    if not _folder().is_dir():
        return []
    found = [json.loads(spot.read_text(encoding="utf-8")) for spot in _folder().glob("*.json")]
    return sorted(found, key=lambda exam: exam["created_at"])


def _plain(text: str) -> str:
    kept = "".join(letter if letter.isalnum() else " " for letter in text.lower())
    return f" {' '.join(kept.split())} "


def _has_the_answer(doc: dict, results: list) -> dict:
    # a model answers in a sentence, so the right answer only has to be in it, as whole words
    return {"exact_match": float(_plain(str(doc["answer"])) in _plain(str(results[0])))}


def _marked_later(doc: dict, results: list) -> dict:
    return {"exact_match": 0.0}


def questions(task: str) -> list[dict]:
    with (_folder() / f"{task}.jsonl").open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def config(task: str) -> dict | None:
    """An exam as a task the harness can run, or None when this is not an exam."""
    exam = read(task)
    if exam is None:
        return None
    shared = {
        "task": task,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": str(_folder() / f"{task}.jsonl")}},
        "test_split": "test",
        "doc_to_text": "Question: {{question}}\nAnswer:",
        "doc_to_target": "answer",
        "metadata": {"version": 1.0},
    }
    if exam["kind"] == "choices":
        return shared | {
            "output_type": "multiple_choice",
            "doc_to_choice": "choices",
            "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
        }
    if exam["kind"] == "judged":
        return shared | {
            "output_type": "generate_until",
            "doc_to_target": "guide",
            "generation_kwargs": {"until": ["\n\n"], "max_gen_toks": 256, "do_sample": False},
            "process_results": _marked_later,
            "metric_list": [
                {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}
            ],
        }
    return shared | {
        "output_type": "generate_until",
        "generation_kwargs": {"until": ["\n"], "max_gen_toks": 64, "do_sample": False},
        "process_results": _has_the_answer,
        "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
    }


@router.get("", response_model=list[ExamOut])
def list_exams() -> list[dict]:
    return everything()


@router.post("", response_model=ExamOut, status_code=201)
async def add_exam(name: str = Form(...), file: UploadFile = File(...)) -> dict:
    name = name.strip()
    if not name or len(name) > 64:
        raise _refuse("Give the exam a name of at most 64 characters.")
    if any(exam["name"] == name for exam in everything()):
        raise ApiError(409, "name_conflict", f"There is already an exam called {name!r}.")
    raw = await file.read(MOST_BYTES + 1)
    if len(raw) > MOST_BYTES:
        raise _refuse("This file is larger than 50 MB.")
    rows = _rows(raw)
    if not rows:
        raise _refuse("This file has no questions.")
    if len(rows) > MOST_QUESTIONS:
        raise _refuse(f"An exam holds at most {MOST_QUESTIONS:,} questions.")
    questions = [_question(row, number) for number, row in enumerate(rows, 1)]
    kinds = {
        "choices" if "choices" in question else "judged" if "guide" in question else "written"
        for question in questions
    }
    if len(kinds) > 1:
        raise _refuse(
            "Every question must be marked the same way: by choices, by an answer to hold, "
            "or by a marking guide."
        )
    kind = kinds.pop()
    chance = 0.0
    if kind == "choices":
        chance = sum(1 / len(question["choices"]) for question in questions) / len(questions)
    task = f"{PREFIX}{uuid.uuid4().hex[:12]}"
    exam = {
        "task": task,
        "name": name,
        "kind": kind,
        "questions": len(questions),
        "chance": chance,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _folder().mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(question, ensure_ascii=False) for question in questions)
    (_folder() / f"{task}.jsonl").write_text(lines + "\n", encoding="utf-8")
    # the card comes last, so an exam is never listed before its questions are written
    (_folder() / f"{task}.json").write_text(json.dumps(exam), encoding="utf-8")
    return exam


@router.delete("/{task}", status_code=204)
def delete_exam(task: str) -> Response:
    if read(task) is None:
        raise ApiError(404, "not_found", "Exam not found.")
    for ending in ("json", "jsonl"):
        (_folder() / f"{task}.{ending}").unlink(missing_ok=True)
    return Response(status_code=204)
