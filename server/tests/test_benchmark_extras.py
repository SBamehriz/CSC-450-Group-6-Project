import json
import shutil
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.orm import Session
from test_cli import forge
from test_measuring import finished, mid
from test_measuring import quiet as quiet  # noqa: PLC0414

from forge import cli, exams, harness
from forge.db import get_engine
from forge.models import Job, Model

pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def no_exams_left_behind():
    yield
    shutil.rmtree(exams._folder(), ignore_errors=True)


CHOICES = [
    {"question": "2 + 2?", "choices": ["3", "4"], "answer": "4"},
    {"question": "Capital of France?", "choices": ["Paris", "Rome", "Oslo", "Bern"], "answer": "A"},
    {"question": "Colour of the sky?", "choices": ["green", "blue"], "answer": 1},
]


def upload(client, name: str, rows) -> Any:
    text = "\n".join(json.dumps(row) for row in rows) if isinstance(rows, list) else rows
    files = {"file": (f"{name}.jsonl", text.encode(), "application/json")}
    return client.post("/api/exams", data={"name": name}, files=files)


def scored(tasks, right=0.6, asked=50) -> dict:
    return {
        "results": {task: {"acc,none": right, "acc_stderr,none": 0.02} for task in tasks},
        "n-samples": {task: {"effective": asked} for task in tasks},
    }


def run(client, model, **body) -> dict:
    return finished(
        client, client.post("/api/benchmarks", json={"model_id": str(model.id), **body}).json()
    )


def test_your_own_exam_is_run_like_a_benchmark(client, db, monkeypatch):
    made = upload(client, "house rules", CHOICES)
    assert made.status_code == 201, made.text
    exam = made.json()
    assert exam["kind"] == "choices" and exam["questions"] == 3
    assert exam["chance"] == pytest.approx((0.5 + 0.25 + 0.5) / 3)
    assert [row["name"] for row in client.get("/api/exams").json()] == ["house rules"]
    # every answer is stored as the place of the right choice
    task = exams.config(exam["task"])
    assert task is not None and task["output_type"] == "multiple_choice"
    lines = open(task["dataset_kwargs"]["data_files"]["test"], encoding="utf-8").read().splitlines()
    assert [json.loads(line)["answer"] for line in lines] == [1, 0, 1]

    model = mid(db, monkeypatch)
    plan = client.get(f"/api/benchmarks/plan?model_id={model.id}").json()
    mine = plan["allowed"][-1]
    assert mine["group"] == "Your own" and mine["name"] == "house rules" and mine["questions"] == 3
    monkeypatch.setattr(harness, "evaluate", lambda loaded, tasks, limit, **how: scored(tasks))
    done = run(client, model, tasks=[exam["task"]])
    assert done["status"] == "completed", done
    row = done["result"]["scores"][0]
    assert row["name"] == "house rules" and row["chance"] == pytest.approx(exam["chance"])

    assert upload(client, "house rules", CHOICES).status_code == 409
    assert client.delete(f"/api/exams/{exam['task']}").status_code == 204
    assert client.get("/api/exams").json() == []
    assert harness.find(exam["task"]) is None


def test_a_written_exam_is_marked_by_matching_the_answer(client):
    exam = upload(client, "capitals", [{"question": "Capital of Peru?", "answer": "Lima"}]).json()
    assert exam["kind"] == "written" and exam["chance"] == 0
    task = exams.config(exam["task"])
    assert task is not None and task["output_type"] == "generate_until"
    found = harness.find(exam["task"])
    assert found is not None and found.written and found.cost == harness.WRITING


@pytest.mark.parametrize(
    ("rows", "said"),
    [
        ("not json at all", "could not be read"),
        ([], "no questions"),
        ([{"question": "Q?", "choices": ["a"], "answer": 0}], "at least two choices"),
        ([{"question": "Q?", "choices": ["a", "b"], "answer": "c"}], "one of its choices"),
        ([{"question": "Q?"}], 'no "answer"'),
        ([CHOICES[0], {"question": "Q?", "answer": "x"}], "marked the same way"),
    ],
)
def test_a_bad_exam_file_says_what_is_wrong(client, rows, said):
    answer = upload(client, "broken", rows)
    assert answer.status_code == 422
    assert said in answer.json()["error"]["message"]


def harness_list(monkeypatch) -> None:
    known = {
        "swde": {"folder": "swde", "kind": "task", "marking": "multiple_choice"},
        "swde_all": {"folder": "swde", "kind": "tag", "marking": None},
        "swde_write": {"folder": "swde", "kind": "task", "marking": "generate_until"},
        "odd_one": {"folder": "odd", "kind": "task", "marking": "something_new"},
        "hellaswag": {"folder": "hellaswag", "kind": "task", "marking": "multiple_choice"},
    }
    monkeypatch.setattr(harness, "known_tasks", lambda: known)


def test_any_task_of_the_harness_can_be_found_and_run(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    monkeypatch.setattr(harness, "known_tasks", lambda: None)
    assert client.get("/api/benchmarks/search?q=swde").json() == {"ready": False, "results": []}
    body = {"model_id": str(model.id), "tasks": ["swde"]}
    assert client.post("/api/benchmarks", json=body).status_code == 422

    harness_list(monkeypatch)
    found = client.get("/api/benchmarks/search?q=swde").json()
    assert found["ready"] is True
    # a tag is many tasks, so it is listed but not run as one
    assert {row["task"]: row["runnable"] for row in found["results"]} == {
        "swde": True,
        "swde_all": False,
        "swde_write": True,
    }
    # the ones already in Forge's list are not offered twice
    assert client.get("/api/benchmarks/search?q=hella").json()["results"] == []
    assert harness.find("odd_one") is None

    def fake_evaluate(loaded, tasks, limit, **how):
        return scored(tasks) | {"chance": {"swde": 0.25}}

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    done = run(client, model, tasks=["swde"])
    assert done["status"] == "completed", done
    row = done["result"]["scores"][0]
    # not from the list: named by its task, and its chance comes from the choices it showed
    assert row["name"] == "swde" and row["chance"] == 0.25


def test_the_harness_list_is_made_by_a_job(client, monkeypatch):
    monkeypatch.setattr(harness, "task_index", lambda: {"a": {}, "b": {}})
    done = finished(client, client.post("/api/benchmarks/index").json())
    assert done["status"] == "completed" and done["result"]["listed"] == 2


def test_one_broken_benchmark_does_not_lose_the_others(client, db, monkeypatch):
    model = mid(db, monkeypatch)

    def fake_evaluate(loaded, tasks, limit, **how):
        if tasks == ["piqa"]:
            raise RuntimeError("CUDA out of memory. Tried to allocate 18.00 GiB.")
        if tasks == ["copa"]:
            return {
                "results": {"copa": {"bleu,none": 3.0}},
                "n-samples": {"copa": {"effective": 9}},
            }
        return scored(tasks)

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    done = run(client, model, tasks=["hellaswag", "piqa", "copa"])
    assert done["status"] == "completed", done
    assert [row["task"] for row in done["result"]["scores"]] == ["hellaswag"]
    reasons = {row["name"]: row["reason"] for row in done["result"]["failed"]}
    assert "ran out of memory" in reasons["PIQA"]
    assert "not one Forge can read" in reasons["COPA"]
    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    assert [row["name"] for row in side["benchmark"]["failed"]] == ["PIQA", "COPA"]

    # with nothing scored at all, the run fails with the first reason
    done = run(client, model, tasks=["piqa"])
    assert done["status"] == "failed" and "ran out of memory" in done["error"]


def test_stop_keeps_what_was_already_scored(client, db, monkeypatch):
    model = mid(db, monkeypatch)

    def fake_evaluate(loaded, tasks, limit, keep=None, **how):
        with Session(get_engine()) as session:
            job = session.get(Job, keep)
            assert job is not None
            job.cancel_requested = True
            session.commit()
        return scored(tasks)

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    done = run(client, model, tasks=["hellaswag", "piqa", "copa"])
    assert done["status"] == "completed", done
    assert done["result"]["stopped"] is True
    assert [row["task"] for row in done["result"]["scores"]] == ["hellaswag"]
    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    assert side["benchmark"]["stopped"] is True


def sample(doc_id: int, marks: list[float], right: bool) -> dict:
    pairs = [[f"Question {doc_id}?\nAnswer:", f" choice {place}"] for place in range(len(marks))]
    return {
        "doc_id": doc_id,
        "arguments": pairs,
        "filtered_resps": [[mark, False] for mark in marks],
        "target": 0,
        "acc": float(right),
    }


def test_answers_are_kept_and_two_models_are_compared_question_by_question(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    # the first model gets 30 of 40 right, the second only the first 10
    kept = {}

    def fake_evaluate(loaded, tasks, limit, keep=None, **how):
        good = 30 if not kept else 10
        rows = [sample(n, [-1.0, -2.0] if n < good else [-2.0, -1.0], n < good) for n in range(40)]
        harness._keep(harness.answers_file(str(keep), "piqa"), {"piqa": rows})
        kept[good] = str(keep)
        assert harness._guessing({"piqa": rows}) == {"piqa": 0.5}
        return scored(tasks, right=good / 40, asked=40)

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    for _ in range(2):
        assert run(client, model, tasks=["piqa"])["status"] == "completed"

    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    row = side["benchmark"]["scores"][0]
    assert row["job_id"] == kept[10]
    wrong = client.get(f"/api/benchmarks/answers?job_id={kept[30]}&task=piqa&limit=5").json()
    assert wrong["total"] == 10 and wrong["right"] == 30 and len(wrong["rows"]) == 5
    first = wrong["rows"][0]
    assert first["question"].startswith("Question 30?") and first["choices"] == [
        " choice 0",
        " choice 1",
    ]
    assert first["picked"] == 1 and first["target"] == "0" and first["right"] is False
    everything = client.get(f"/api/benchmarks/answers?job_id={kept[30]}&task=piqa&show=all").json()
    assert everything["total"] == 40

    pairs = client.get(f"/api/benchmarks/pairs?task=piqa&first={kept[30]}&second={kept[10]}").json()
    assert pairs == {"both": 10, "only_first": 20, "only_second": 0, "neither": 10, "clear": True}
    same = client.get(f"/api/benchmarks/pairs?task=piqa&first={kept[30]}&second={kept[30]}").json()
    assert same["clear"] is False and same["both"] == 30
    missing = client.get(f"/api/benchmarks/answers?job_id={kept[30]}&task=copa")
    assert missing.status_code == 404

    sheet = client.get(f"/api/benchmarks/export?model_id={model.id}")
    assert sheet.headers["content-type"].startswith("text/csv")
    head, line = sheet.text.strip().splitlines()
    assert head.startswith("name,task,metric,score") and line.startswith("PIQA,piqa,acc,0.25")
    assert kept[10] in line


def test_a_written_answer_is_read_the_forgiving_way_first():
    numbers = {
        "exact_match,strict-match": 0.1,
        "exact_match_stderr,strict-match": 0.01,
        "exact_match,flexible-extract": 0.3,
        "exact_match_stderr,flexible-extract": 0.02,
    }
    assert harness._score(numbers) == ("exact_match", 0.3, 0.02)
    assert harness._score({"em,none": 0.5, "f1,none": 0.7}) == ("em", 0.5, None)
    kept = harness._answer(
        "gsm8k",
        {
            "arguments": [["Q: 1+1?\nA:", {"until": ["\n"]}]],
            "filtered_resps": ["2"],
            "target": "2",
            "exact_match": 1.0,
        },
    )
    assert kept["written"] == "2" and kept["choices"] is None and kept["right"] is True


def test_a_written_answer_only_has_to_hold_the_right_one():
    def marked(answer: str, wrote: str) -> float:
        return exams._has_the_answer({"answer": answer}, [wrote])["exact_match"]

    assert marked("Paris", " The capital of France is Paris.") == 1.0
    assert marked("4", "It is 14.") == 0.0
    assert marked("New York", "new  york, of course") == 1.0
    assert marked("Paris", "Rome") == 0.0


def test_forge_bench_runs_benchmarks_from_a_terminal(client, db, capsys, monkeypatch):
    mid(db, monkeypatch)
    monkeypatch.setattr(cli, "POLL_S", 0.01)

    def fake_evaluate(loaded, tasks, limit, **how):
        return scored(tasks, asked=limit or 500)

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    code, said = forge(capsys, "bench", "--list")
    assert code == 0 and "hellaswag" in said and "Common sense" in said
    # with nothing else said, the quick look: five benchmarks, 200 questions each
    code, said = forge(capsys, "bench", "--model", "mid")
    assert code == 0, said
    assert said.count("200 questions") == 5
    assert "HellaSwag" in said and "60.0%" in said and "chance 25%" in said
    code, said = forge(capsys, "bench", "--model", "mid", "--set", "nope")
    assert code == 1 and "The sets are: quick, all" in said
    code, said = forge(capsys, "bench", "--model", "mid", "--tasks", "mmlu")
    assert code == 1 and "about 1 billion" in said
    code, said = forge(capsys, "bench")
    assert code == 1 and "forge bench --model NAME" in said


def test_an_exam_with_a_marking_guide_is_marked_by_another_model(client, db, monkeypatch):
    rows = [{"question": "Why is the sky blue?", "guide": "Mentions scattering of light."}] * 4
    exam = upload(client, "open answers", rows).json()
    assert exam["kind"] == "judged"
    model = mid(db, monkeypatch)
    plan = client.get(f"/api/benchmarks/plan?model_id={model.id}").json()
    assert plan["allowed"][-1]["judged"] is True

    body = {"model_id": str(model.id), "tasks": [exam["task"]]}
    refused = client.post("/api/benchmarks", json=body)
    assert (
        refused.status_code == 422 and "Choose a marker model" in refused.json()["error"]["message"]
    )

    def fake_evaluate(loaded, tasks, limit, **how):
        return {
            "results": {task: {"exact_match,none": 0.0} for task in tasks},
            "n-samples": {task: {"effective": 4} for task in tasks},
        }

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    monkeypatch.setattr(harness, "mark", lambda marker, job_id, task: (3, 4))
    weak = client.post("/api/benchmarks", json=body | {"marker_id": str(model.id)})
    assert weak.status_code == 422 and "too small to mark" in weak.json()["error"]["message"]
    big = Model(
        name="big",
        n_layer=24,
        d_model=2048,
        n_head=16,
        ctx_len=4096,
        vocab_size=50257,
        param_count=1_500_000_000,
        config={},
        source="hub",
        artifact_uri="models/none",
    )
    db.add(big)
    db.commit()
    done = run(client, model, tasks=[exam["task"]], marker_id=str(big.id))
    assert done["status"] == "completed", done
    row = done["result"]["scores"][0]
    assert row["metric"] == "marked" and row["score"] == 0.75
    assert row["note"] == "marked by mid" and 0 < row["low"] < 0.75 < row["high"] <= 1


def test_the_marker_reads_yes_or_no_from_the_next_word(monkeypatch):
    import torch

    class Words:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [{"Yes": 1, " Yes": 1, "yes": 2, " yes": 2}.get(text, 3)]}

    class Model:
        def __init__(self, leaning: int) -> None:
            self.leaning = leaning

        def __call__(self, ids):
            logits = torch.zeros(1, ids.shape[1], 4)
            logits[0, -1, self.leaning] = 5.0
            return type("Out", (), {"logits": logits})()

    monkeypatch.setattr("forge.measuring.layout", lambda marker, messages: messages[0]["content"])
    for leaning, earned in ((1, True), (2, True), (3, False)):
        marker = SimpleNamespace(tokenizer=Words(), model=Model(leaning), window=64, device="cpu")
        assert harness._earned(marker, "Q?", "says yes", "an answer") is earned


def test_a_bare_harness_assert_is_said_in_plain_words():
    # pytest gives its own asserts a message, the harness's have none
    with pytest.raises(AssertionError) as too_long:
        raise AssertionError  # as in: assert len(continuation_enc) <= self.max_length
    assert harness._plain(too_long.value) == (
        "Its questions are longer than this model reads at once."
    )
    with pytest.raises(AssertionError) as other:
        raise AssertionError
    assert harness._plain(other.value) == "The harness could not run this one on this model."
