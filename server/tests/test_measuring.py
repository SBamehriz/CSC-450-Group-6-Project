# ruff: noqa: F811
import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from test_training_api import stand_in
from test_training_loop import make_model, make_run, train, training_set  # noqa: F401

from forge import harness, hub, jobs
from forge.models import Checkpoint, Model

torch = pytest.importorskip("torch")
try:
    import transformers
except ImportError:
    transformers = None
needs_hf = pytest.mark.skipif(transformers is None, reason="Install the hub extra to test this")

from forge.train import speed  # noqa: E402

SHAPE = {"n_layer": 1, "d_model": 32, "n_head": 2, "ctx_len": 256, "vocab_size": 512}


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(jobs, "start_runner", lambda: None)
    monkeypatch.setattr(speed, "MOST_STEPS", 4)
    # no card unless a test says so
    monkeypatch.setattr("forge.gpu.TOOL", ("forge-no-such-tool",))


def finished(client, job):
    assert jobs.run_pending() == 1
    done = client.get(f"/api/jobs/{job['id']}").json()
    return done


def speed_test(client, **body):
    response = client.post("/api/speed-tests", json={"device": "cpu", **body})
    assert response.status_code == 202, response.text
    done = finished(client, response.json())
    assert done["status"] == "completed", done
    return done


def test_speed_test_measures_this_machine(client):
    done = speed_test(client, shape=SHAPE, sequences_per_step=2)
    assert done["result"]["tokens_per_sec"] > 0
    rows = client.get("/api/speed-tests").json()
    assert len(rows) == 1
    assert rows[0]["device"] == "cpu" and rows[0]["device_name"] == "The CPU"
    assert rows[0]["steps"] >= 3 and rows[0]["shape"] == SHAPE


def test_estimate_says_where_its_speed_came_from(client):
    ask = {"shape": SHAPE, "train_tokens": 1_000_000, "sequences_per_step": 2}
    none = client.post("/api/estimate", json=ask).json()
    assert none["speed_source"] == "none"
    assert none["hours"] is None and none["fits"] is None and none["free_bytes"] is None

    speed_test(client, shape=SHAPE, sequences_per_step=2)
    measured = client.post("/api/estimate", json=ask).json()
    assert measured["speed_source"] == "measured"
    assert measured["hours"] == pytest.approx(1_000_000 / measured["tokens_per_sec"] / 3600)

    wider = client.post("/api/estimate", json={**ask, "shape": {**SHAPE, "d_model": 64}}).json()
    assert wider["speed_source"] == "scaled"
    assert wider["tokens_per_sec"] < measured["tokens_per_sec"]


def test_a_deleted_speed_test_is_no_longer_used(client):
    speed_test(client, shape=SHAPE, sequences_per_step=2)
    row = client.get("/api/speed-tests").json()[0]
    assert client.delete(f"/api/speed-tests/{row['id']}").status_code == 204
    assert client.get("/api/speed-tests").json() == []
    ask = {"shape": SHAPE, "train_tokens": 1_000_000, "sequences_per_step": 2}
    assert client.post("/api/estimate", json=ask).json()["speed_source"] == "none"


def test_deleting_a_speed_test_that_is_gone_says_so(client):
    gone = client.delete(f"/api/speed-tests/{uuid.uuid4()}")
    assert gone.status_code == 404
    assert gone.json()["error"]["message"] == "Speed test not found."


def test_estimate_judges_memory_against_what_is_free(client, monkeypatch, tmp_path):
    big = {"n_layer": 17, "d_model": 768, "n_head": 12, "ctx_len": 1024}
    ask = {"shape": big, "train_tokens": 10**9, "sequences_per_step": 16}
    stand_in(monkeypatch, tmp_path, "0, GPU-1111aaaa, Card, 8192, 4000, 595.79, 8.6\n")
    tight = client.post("/api/estimate", json=ask).json()
    assert tight["free_bytes"] == 4000 * 2**20
    assert tight["fits"] is False
    assert "sequences per pass" in tight["suggestion"]
    stand_in(monkeypatch, tmp_path, "0, GPU-1111aaaa, Card, 81920, 80000, 595.79, 8.6\n")
    roomy = client.post("/api/estimate", json=ask).json()
    assert roomy["fits"] is True and roomy["suggestion"] is None


def trained(client, training_set, name="ours", steps=10):  # noqa: F811
    model = make_model(client, training_set, name=name)
    run = make_run(client, model, training_set, name=f"{name} run", max_steps=steps)
    assert train(client, run)["status"] == "completed"
    save = client.get(f"/api/runs/{run['id']}/checkpoints").json()[0]
    return model, run, save


def exported(client, save, data_dir) -> Path:
    response = client.post(f"/api/checkpoints/{save['id']}/export")
    assert response.status_code == 202, response.text
    done = finished(client, response.json())
    assert done["status"] == "completed", done
    folder = data_dir / done["result"]["folder"]
    assert {"config.json", "model.safetensors", "tokenizer.json"} <= set(done["result"]["files"])
    return folder


@needs_hf
def test_export_gives_the_same_logits_in_transformers(client, db, training_set, data_dir):  # noqa: F811
    from forge.train.model import GPT
    from forge.train.presets import ModelConfig
    from forge.train.trainer import load_checkpoint

    _, _, save = trained(client, training_set)
    folder = exported(client, save, data_dir)
    assert transformers is not None
    theirs = transformers.GPT2LMHeadModel.from_pretrained(folder).eval()
    state = load_checkpoint(db.get(Checkpoint, uuid.UUID(save["id"])))
    ours = GPT(ModelConfig(**state["config"])).eval()
    ours.load_state_dict(state["model"])
    tokens = torch.randint(0, state["config"]["vocab_size"], (2, 40))
    with torch.no_grad():
        mine, _ = ours(tokens, tokens)
        other = theirs(tokens).logits
    assert mine.shape == other.shape
    assert torch.allclose(mine, other, atol=1e-5)

    archive = client.get(f"/api/checkpoints/{save['id']}/export")
    assert archive.status_code == 200
    assert archive.headers["content-type"] == "application/zip"


def fake_hub(monkeypatch, folder: Path, files: dict | None = None, gated=False):
    """Serve a folder as if it were a repo on the hub."""
    listed = files or {
        path.name: {
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            if path.suffix == ".safetensors"
            else None,
        }
        for path in folder.iterdir()
    }

    def listing(repo_id, revision):
        if gated:
            raise hub.Refused(f"{repo_id} is gated. Accept its terms on huggingface.co first.")
        return listed, {"commit": "c0ffee" * 6 + "abcd", "license": "mit", "parameters": None}

    def read_small(repo_id, commit, name):
        return (folder / name).read_bytes()

    def fetch(repo_id, commit, name, destination):
        target = destination / name
        shutil.copyfile(folder / name, target)
        return target

    monkeypatch.setattr(hub, "listing", listing)
    monkeypatch.setattr(hub, "read_small", read_small)
    monkeypatch.setattr(hub, "fetch", fetch)


def imported(client, name="theirs", **body):
    response = client.post(
        "/api/models/import", json={"repo_id": "someone/tiny-gpt", "name": name, **body}
    )
    assert response.status_code == 202, response.text
    done = finished(client, response.json())
    assert done["status"] == "completed", done
    return client.get(f"/api/models/{done['result']['model_id']}").json()


@needs_hf
def test_hub_import_pins_the_commit_and_licence(client, training_set, data_dir, monkeypatch):  # noqa: F811
    ours, _, save = trained(client, training_set)
    fake_hub(monkeypatch, exported(client, save, data_dir))
    model = imported(client)
    assert model["source"] == "hub"
    assert model["config"]["hub"]["commit"].startswith("c0ffee")
    assert model["config"]["hub"]["license"] == "mit"
    assert model["n_layer"] == 1 and model["vocab_size"] == ours["vocab_size"]
    assert (data_dir / "models" / model["id"] / "model.safetensors").is_file()


@pytest.mark.parametrize(
    "files, said",
    [
        ({"config.json": {}, "tokenizer.json": {}, "pytorch_model.bin": {}}, "pickle weights"),
        ({"config.json": {}, "model.safetensors": {"sha256": "a"}}, "no tokenizer.json"),
        ({"tokenizer.json": {}, "model.safetensors": {"sha256": "a"}}, "no config.json"),
        ({"config.json": {}, "tokenizer.json": {}, "model.safetensors": {}}, "no checksum"),
    ],
)
def test_hub_import_refuses_before_downloading(client, monkeypatch, tmp_path, files, said):
    for entry in files.values():
        entry.setdefault("size", 10)
        entry.setdefault("sha256", None)
    (tmp_path / "config.json").write_text(json.dumps({"n_layer": 1}))
    fake_hub(monkeypatch, tmp_path, files)
    response = client.post("/api/models/import", json={"repo_id": "someone/tiny-gpt"})
    assert response.status_code == 409
    assert said in response.json()["error"]["message"]
    assert client.get("/api/jobs?job_type=model_import").json()["total"] == 0


def test_hub_import_refuses_a_model_that_takes_pictures(client, monkeypatch, tmp_path):
    names = ("config.json", "tokenizer.json", "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}}))
    fake_hub(monkeypatch, tmp_path, {name: {"size": 10, "sha256": "a"} for name in names})
    response = client.post("/api/models/import", json={"repo_id": "someone/tiny-gpt"})
    assert response.status_code == 409
    assert "text only" in response.json()["error"]["message"]
    assert client.get("/api/jobs?job_type=model_import").json()["total"] == 0


def test_hub_import_refuses_a_gated_model_and_a_bad_name(client, monkeypatch, tmp_path):
    fake_hub(monkeypatch, tmp_path, {}, gated=True)
    response = client.post("/api/models/import", json={"repo_id": "someone/tiny-gpt"})
    assert "gated" in response.json()["error"]["message"]
    response = client.post("/api/models/import", json={"repo_id": "../../etc"})
    assert "owner/name" in response.json()["error"]["message"]


@pytest.mark.parametrize("status, said", [(401, "sign in on this"), (403, "can't open it yet")])
def test_hub_import_says_why_a_gated_model_will_not_download(client, monkeypatch, status, said):
    # a gated model lists its files, and only says no when one is read
    import httpx
    import huggingface_hub
    from huggingface_hub.utils import GatedRepoError

    names = ("config.json", "tokenizer.json", "model.safetensors")
    listed = {name: {"size": 10, "sha256": "a"} for name in names}
    monkeypatch.setattr(hub, "listing", lambda repo_id, revision: (listed, {"commit": "c0ffee"}))

    def closed(*args, **kwargs):
        request = httpx.Request("GET", "https://huggingface.co/someone/gated")
        raise GatedRepoError("no", response=httpx.Response(status, request=request))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", closed)
    response = client.post("/api/models/import", json={"repo_id": "someone/gated"})
    assert response.status_code == 409
    assert said in response.json()["error"]["message"]


@needs_hf
def test_hub_import_checks_the_card_and_the_checksum(
    client,
    db,
    training_set,
    data_dir,
    monkeypatch,
    tmp_path,  # noqa: F811
):
    _, _, save = trained(client, training_set)
    folder = exported(client, save, data_dir)
    fake_hub(monkeypatch, folder)
    stand_in(monkeypatch, tmp_path, "0, GPU-1111aaaa, Card, 1024, 0, 595.79, 8.6\n")
    response = client.post("/api/models/import", json={"repo_id": "someone/tiny-gpt"})
    assert response.status_code == 409
    assert "Run it on the CPU" in response.json()["error"]["message"]

    response = client.post(
        "/api/models/import", json={"repo_id": "someone/tiny-gpt", "on_cpu": True}
    )
    assert response.status_code == 202
    (folder / "model.safetensors").write_bytes(b"not the same bytes")
    models = data_dir / "models"
    before = set(models.iterdir()) if models.exists() else set()
    done = finished(client, response.json())
    assert done["status"] == "failed"
    assert "checksum" in done["error"]
    assert db.scalar(select(Model).where(Model.source == "hub")) is None
    assert (set(models.iterdir()) if models.exists() else set()) == before


def test_benchmarks_are_refused_below_their_size(client, training_set):  # noqa: F811
    model = make_model(client, training_set)
    plan = client.get(f"/api/benchmarks/plan?model_id={model['id']}").json()
    assert {row["group"] for row in plan["allowed"]} == {harness.TINY}
    assert len(plan["allowed"]) + len(plan["refused"]) == len(harness.BENCHMARKS)
    assert plan["seconds_per_pass"] is None
    response = client.post("/api/benchmarks", json={"model_id": model["id"], "tasks": ["piqa"]})
    assert response.status_code == 409
    assert "chance-level" in response.json()["error"]["message"]


def mid(db, monkeypatch) -> Model:
    model = Model(
        name="mid",
        n_layer=12,
        d_model=768,
        n_head=12,
        ctx_len=1024,
        vocab_size=50257,
        param_count=150_000_000,
        config={},
        source="hub",
        artifact_uri="models/none",
    )
    db.add(model)
    db.commit()

    class Loaded:
        name, checkpoint_id, device, half = "mid", None, "cpu", False

    monkeypatch.setattr("forge.measuring.load", lambda *args, **more: Loaded())
    return model


def test_every_benchmark_is_listed_once_with_its_set():
    assert len(harness.BY_TASK) == len(harness.BENCHMARKS)
    for one in harness.BENCHMARKS:
        assert one.questions > 0 and one.parts >= 1, one.task
        assert one.chance is None or 0 <= one.chance < 1, one.task
    # a set is listed in one piece, so the page can group in order
    sets = [one.group for one in harness.BENCHMARKS]
    starts = [name for place, name in enumerate(sets) if place == 0 or sets[place - 1] != name]
    assert len(starts) == len(set(sets))
    assert sum(one.quick for one in harness.BENCHMARKS) == 5


def test_a_benchmark_in_parts_is_summed_by_its_questions():
    results = {
        "results": {
            "set": {"alias": "set"},
            "one": {"acc,none": 0.5, "acc_stderr,none": 0.05},
            "two": {"acc,none": 1.0, "acc_stderr,none": 0.0},
        },
        "group_subtasks": {"set": ["one", "two"]},
        "n-samples": {"one": {"effective": 100}, "two": {"effective": 300}},
    }
    row = harness.scores_from(results, [harness.Benchmark("set", "Set", 0.5, 0)])[0]
    assert row["score"] == pytest.approx(0.875) and row["questions"] == 400
    assert row["high"] - row["score"] == pytest.approx(1.96 * 100 * 0.05 / 400)


def test_plain_text_is_scored_in_bits_per_byte():
    results = {
        "results": {"wikitext": {"bits_per_byte,none": 1.2, "bits_per_byte_stderr,none": "N/A"}},
        "n-samples": {"wikitext": {"effective": 62}},
    }
    row = harness.scores_from(results, [harness.BY_TASK["wikitext"]])[0]
    assert row["metric"] == "bits_per_byte" and row["score"] == 1.2
    assert row["chance"] is None and row["low"] is None and row["questions"] == 62


def test_a_later_run_keeps_the_scores_of_earlier_ones(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    right = {"hellaswag": 0.3, "piqa": 0.6}

    def fake_evaluate(loaded, tasks, limit, **how):
        return {
            "results": {task: {"acc,none": right[task], "acc_stderr,none": 0.01} for task in tasks},
            "n-samples": {task: {"effective": limit or 500} for task in tasks},
        }

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    for tasks, limit in ((["hellaswag", "piqa"], None), (["piqa"], 40)):
        body = {"model_id": str(model.id), "tasks": tasks, "limit": limit}
        done = finished(client, client.post("/api/benchmarks", json=body).json())
        assert done["status"] == "completed", done
        right["piqa"] = 0.7

    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    scores = side["benchmark"]["scores"]
    assert [row["name"] for row in scores] == ["HellaSwag", "PIQA"]
    assert scores[0]["limit"] is None and scores[0]["questions"] == 500
    assert scores[1]["score"] == 0.7 and scores[1]["limit"] == 40
    plan = client.get(f"/api/benchmarks/plan?model_id={model.id}").json()
    assert plan["seconds_per_pass"] > 0


def piqa_twice(client, db, monkeypatch) -> Model:
    # a full run of two benchmarks, then a quick look at PIQA alone that scores higher
    model = mid(db, monkeypatch)
    right = {"hellaswag": 0.3, "piqa": 0.6}

    def fake_evaluate(loaded, tasks, limit, **how):
        return {
            "results": {task: {"acc,none": right[task], "acc_stderr,none": 0.01} for task in tasks},
            "n-samples": {task: {"effective": limit or 500} for task in tasks},
        }

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    for tasks, limit in ((["hellaswag", "piqa"], None), (["piqa"], 40)):
        body = {"model_id": str(model.id), "tasks": tasks, "limit": limit}
        done = finished(client, client.post("/api/benchmarks", json=body).json())
        assert done["status"] == "completed", done
        right["piqa"] = 0.7
    return model


def benchmark_of(client, model: Model) -> dict:
    return client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]["benchmark"]


def test_every_run_of_a_model_is_listed_newest_first(client, db, monkeypatch):
    model = piqa_twice(client, db, monkeypatch)
    runs = benchmark_of(client, model)["runs"]
    assert [(run["benchmarks"], run["limit"]) for run in runs] == [(1, 40), (2, None)]


def test_deleting_a_run_brings_back_the_scores_before_it(client, db, monkeypatch):
    model = piqa_twice(client, db, monkeypatch)
    newest = benchmark_of(client, model)["runs"][0]
    assert client.delete(f"/api/benchmarks/runs/{newest['job_id']}").status_code == 204
    left = benchmark_of(client, model)
    assert len(left["runs"]) == 1
    piqa = next(row for row in left["scores"] if row["task"] == "piqa")
    assert piqa["score"] == 0.6 and piqa["limit"] is None


def test_deleting_a_run_takes_its_rows_out_of_the_history(client, db, monkeypatch):
    model = piqa_twice(client, db, monkeypatch)
    assert len(client.get("/api/eval-results?result_type=benchmark").json()) == 3
    newest = benchmark_of(client, model)["runs"][0]
    client.delete(f"/api/benchmarks/runs/{newest['job_id']}")
    kept = client.get("/api/eval-results?result_type=benchmark").json()
    assert sorted(row["benchmark_name"] for row in kept) == ["HellaSwag", "PIQA"]
    assert newest["job_id"] not in {row["evaluation_id"] for row in kept}


def test_deleting_a_run_removes_the_answers_it_kept(client, db, monkeypatch):
    model = piqa_twice(client, db, monkeypatch)
    newest = benchmark_of(client, model)["runs"][0]
    spot = harness.answers_file(newest["job_id"], "piqa")
    spot.parent.mkdir(parents=True, exist_ok=True)
    spot.write_text("{}\n", encoding="utf-8")
    client.delete(f"/api/benchmarks/runs/{newest['job_id']}")
    assert not spot.parent.exists()


def test_a_run_that_is_still_going_is_not_deleted(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    body = {"model_id": str(model.id), "tasks": ["piqa"]}
    waiting = client.post("/api/benchmarks", json=body).json()
    assert client.delete(f"/api/benchmarks/runs/{waiting['id']}").status_code == 409
    assert client.get(f"/api/jobs/{waiting['id']}").status_code == 200


def test_only_a_benchmark_run_is_deleted_this_way(client):
    done = speed_test(client, shape=SHAPE, sequences_per_step=2)
    refused = client.delete(f"/api/benchmarks/runs/{done['id']}")
    assert refused.status_code == 404
    assert refused.json()["error"]["message"] == "Benchmark run not found."
    assert client.get(f"/api/jobs/{done['id']}").status_code == 200


def test_whole_texts_stay_out_of_the_time_guess(client, db, monkeypatch):
    from forge.compare_api import _pace
    from forge.models import Job

    model = mid(db, monkeypatch)

    def fake_evaluate(loaded, tasks, limit, **how):
        numbers = {"bits_per_byte,none": 1.2, "bits_per_byte_stderr,none": "N/A"}
        return {"results": {"wikitext": numbers}, "n-samples": {"wikitext": {"effective": 5}}}

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    body = {"model_id": str(model.id), "tasks": ["wikitext"]}
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "completed", done
    assert done["result"]["seconds_per_pass"] is None

    row = {"task": "wikitext", "name": "WikiText", "metric": "bits_per_byte", "score": 1.2}
    old = {"model_id": str(model.id), "scores": [row], "seconds_per_pass": 26.0}
    db.add(Job(job_type="benchmark", status="completed", result=old))
    db.commit()
    assert _pace(db, model.id) is None


def test_scores_from_another_save_point_are_not_mixed_in(db):
    from datetime import UTC, datetime, timedelta

    from forge.compare_api import _benchmark
    from forge.models import Job

    model_id, old, new = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    now = datetime.now(UTC)
    for age, save, task in ((2, old, "piqa"), (1, new, "hellaswag"), (0, new, "copa")):
        row = {"task": task, "name": task, "metric": "acc", "score": 0.5, "low": None}
        db.add(
            Job(
                job_type="benchmark",
                status="completed",
                completed_at=now - timedelta(hours=age),
                result={
                    "model_id": str(model_id),
                    "checkpoint_id": str(save),
                    "scores": [{**row, "high": None, "chance": 0.5}],
                },
            )
        )
    db.commit()
    found = _benchmark(db, model_id)
    assert found is not None and found.checkpoint_id == new
    assert [row.task for row in found.scores] == ["hellaswag", "copa"]


def test_a_mid_size_model_gets_its_benchmarks_with_intervals(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    plan = client.get(f"/api/benchmarks/plan?model_id={model.id}").json()
    assert {"HellaSwag", "PIQA", "BLiMP (grammar)"} <= {row["name"] for row in plan["allowed"]}
    assert {"ARC-Challenge", "MMLU"} <= {row["name"] for row in plan["refused"]}
    assert all("about 1 billion" in row["reason"] for row in plan["refused"])
    first = next(row for row in plan["allowed"] if row["task"] == "hellaswag")
    assert first["group"] == harness.SENSE and first["quick"] and first["questions"] == 10042
    seen = {}

    def fake_evaluate(loaded, tasks, limit, **how):
        seen.setdefault("tasks", []).extend(tasks)
        seen["limit"] = limit
        return {
            "results": {
                "hellaswag": {"acc,none": 0.3, "acc_norm,none": 0.31, "acc_norm_stderr,none": 0.01},
                "piqa": {"acc,none": 0.6, "acc_stderr,none": 0.02},
            },
            "n-samples": {"hellaswag": {"effective": 100}, "piqa": {"effective": 50}},
        }

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    response = client.post(
        "/api/benchmarks",
        json={"model_id": str(model.id), "tasks": ["hellaswag", "piqa"], "limit": 50},
    )
    assert response.status_code == 202, response.text
    done = finished(client, response.json())
    assert done["status"] == "completed", done
    assert seen == {"tasks": ["hellaswag", "piqa"], "limit": 50}
    first = done["result"]["scores"][0]
    assert first["metric"] == "acc_norm" and first["chance"] == 0.25
    assert first["low"] == pytest.approx(0.31 - 1.96 * 0.01)
    assert first["high"] == pytest.approx(0.31 + 1.96 * 0.01)
    assert first["questions"] == 100

    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    assert side["benchmark"]["scores"][1]["name"] == "PIQA"
    assert side["license"] is None and side["bits_per_byte"] is None


def test_a_run_says_how_it_was_measured(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    model.chat = True
    db.commit()
    seen = {}

    def fake_evaluate(loaded, tasks, limit, **how):
        seen.update(how)
        return {
            "results": {"piqa": {"acc,none": 0.6, "acc_stderr,none": 0.02}},
            "n-samples": {"piqa": {"effective": 50}},
            "n-shot": {"piqa": 5},
            "cut": {"piqa": 3},
        }

    monkeypatch.setattr(harness, "evaluate", fake_evaluate)
    body = {"model_id": str(model.id), "tasks": ["piqa"], "fewshot": 5, "chat": True}
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "completed", done
    assert seen["fewshot"] == 5 and seen["chat"] is True and seen["keep"]
    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    note = side["benchmark"]["scores"][0]["note"]
    assert note == "5 examples shown first, chat layout, 3 too long for the model"
    plan = client.get(f"/api/benchmarks/plan?model_id={model.id}").json()
    assert plan["chat"] is True
    assert next(row for row in plan["refused"] if row["name"] == "GPQA")

    model.chat = False
    db.commit()
    assert client.post("/api/benchmarks", json=body).status_code == 422


def test_getting_the_questions_needs_no_trained_model(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    got = []
    monkeypatch.setattr(harness, "fetch", got.extend)
    monkeypatch.setattr(harness, "evaluate", lambda *args, **how: pytest.fail("no model run"))
    body = {"model_id": str(model.id), "tasks": ["piqa", "copa"], "fetch_only": True}
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "completed", done
    assert got == ["piqa", "copa"] and done["result"]["fetched"] == got
    side = client.get(f"/api/compare?model_ids={model.id}").json()["models"][0]
    assert side["benchmark"] is None


def test_a_locked_question_set_says_how_to_unlock_it(client, db, monkeypatch):
    model = mid(db, monkeypatch)

    def locked(*args, **how):
        raise FileNotFoundError("Dataset 'someone/exam' is a gated dataset on the Hub.")

    monkeypatch.setattr(harness, "evaluate", locked)
    body = {"model_id": str(model.id), "tasks": ["piqa"]}
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "failed"
    assert "someone/exam are locked" in done["error"] and "hf auth login" in done["error"]


def test_with_no_internet_the_questions_already_here_are_used(client, db, monkeypatch):
    model = mid(db, monkeypatch)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    tries = []

    def flaky(loaded, tasks, limit, **how):
        tries.append(harness.os.environ.get("HF_HUB_OFFLINE"))
        if len(tries) == 1:
            raise ConnectionError("no route to the hub")
        return {
            "results": {"piqa": {"acc,none": 0.6, "acc_stderr,none": 0.02}},
            "n-samples": {"piqa": {"effective": 50}},
        }

    monkeypatch.setattr(harness, "evaluate", flaky)
    body = {"model_id": str(model.id), "tasks": ["piqa"]}
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "completed", done
    assert tries == [None, "1"]

    def down(*args, **how):
        raise ValueError("Couldn't find cache for someone/exam")

    monkeypatch.setattr(harness, "evaluate", down)
    done = finished(client, client.post("/api/benchmarks", json=body).json())
    assert done["status"] == "failed" and "not on this computer yet" in done["error"]


@needs_hf
def test_two_models_answer_the_same_prompts_the_same_way(
    client,
    training_set,
    data_dir,
    monkeypatch,  # noqa: F811
):
    ours, _, save = trained(client, training_set)
    fake_hub(monkeypatch, exported(client, save, data_dir))
    theirs = imported(client)
    body = {
        "model_ids": [ours["id"], theirs["id"]],
        "prompts": ["Lesson 1.", "Text for"],
        "temperature": 0.9,
        "top_k": 20,
        "max_new_tokens": 8,
        "seed": 3,
    }
    first = finished(client, client.post("/api/prompt-comparisons", json=body).json())
    assert first["status"] == "completed", first
    rows = first["result"]["rows"]
    assert [row["prompt"] for row in rows] == ["Lesson 1.", "Text for"]
    assert all(len(row["answers"]) == 2 and row["answers"][0] == row["answers"][1] for row in rows)
    again = finished(client, client.post("/api/prompt-comparisons", json=body).json())
    assert again["result"]["rows"] == rows

    compared = client.get(f"/api/compare?model_ids={ours['id']}&model_ids={theirs['id']}").json()
    assert [side["source"] for side in compared["models"]] == ["forge", "hub"]
    assert compared["models"][0]["tokens_seen"] > 0
    assert compared["models"][1]["license"] == "mit"
    assert len(compared["prompt_runs"]) == 2


def test_prompt_comparison_needs_two_trained_models(client, training_set):  # noqa: F811
    first = make_model(client, training_set, name="a")
    second = make_model(client, training_set, name="b")
    body = {"model_ids": [first["id"], second["id"]], "prompts": ["Hi"]}
    response = client.post("/api/prompt-comparisons", json=body)
    assert response.status_code == 409
    assert "not been trained" in response.json()["error"]["message"]
    same = client.post("/api/prompt-comparisons", json={**body, "model_ids": [first["id"]] * 2})
    assert same.status_code == 422
    assert jobs.run_pending() == 0


def test_prompt_comparison_can_use_a_saved_prompt_set(client, training_set):
    first = make_model(client, training_set, name="a")
    second = make_model(client, training_set, name="b")
    saved = client.post("/api/prompt-sets", json={"name": "river", "prompts": ["Lesson 1."]})
    assert saved.status_code == 201, saved.text
    body = {"model_ids": [first["id"], second["id"]], "prompt_set_id": saved.json()["id"]}
    # the set is found; the models are not trained, so it stops there
    response = client.post("/api/prompt-comparisons", json=body)
    assert response.status_code == 409
    assert "not been trained" in response.json()["error"]["message"]
    empty = client.post("/api/prompt-comparisons", json={**body, "prompt_set_id": None})
    assert empty.json()["error"]["code"] == "no_prompts"


@needs_hf
def test_bits_per_byte_scores_an_imported_model(client, training_set, data_dir, monkeypatch):
    _, _, save = trained(client, training_set)
    fake_hub(monkeypatch, exported(client, save, data_dir))
    theirs = imported(client)
    response = client.post(
        "/api/bpb-evaluations",
        json={"model_id": theirs["id"], "dataset_id": training_set["dataset_id"]},
    )
    assert response.status_code == 201, response.text
    measured = response.json()
    assert measured["status"] == "completed", measured
    assert measured["model_source"] == "imported" and measured["bpb"] > 0
    side = client.get(f"/api/compare?model_ids={theirs['id']}").json()["models"][0]
    assert side["bits_per_byte"] == pytest.approx(measured["bpb"])


def test_bits_per_byte_reads_our_save_points(client, training_set):
    _, run, _ = trained(client, training_set)
    response = client.post(f"/api/runs/{run['id']}/bpb")
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "completed", response.json()
    assert client.get(f"/api/runs/{run['id']}").json()["bpb"] > 0


@needs_hf
def test_prompt_set_evaluation_answers_with_the_trained_model(client, training_set):
    ours, _, _ = trained(client, training_set)
    saved = client.post("/api/prompt-sets", json={"name": "lessons", "prompts": ["Lesson 2."]})
    body = {"model_id": ours["id"], "prompt_set_id": saved.json()["id"], "max_new_tokens": 6}
    done = client.post("/api/evaluations", json=body).json()
    assert done["status"] == "completed", done
    assert "Evaluated response" not in done["results"][0]["output"]
    # the same seed and weights give the same answer
    again = client.post("/api/evaluations", json=body).json()
    assert again["results"][0]["output"] == done["results"][0]["output"]

    untrained = make_model(client, training_set, name="blank")
    failed = client.post("/api/evaluations", json={**body, "model_id": untrained["id"]}).json()
    assert failed["status"] == "failed" and "not been trained" in failed["error"]
