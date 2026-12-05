import uuid

import pytest
from test_train_api import _trained, chat_source, create
from test_train_api import quiet as quiet  # noqa: PLC0414

from forge import jobs
from forge.models import Checkpoint, Run

pytest.importorskip("torch")
pytest.importorskip("tokenizers")


def compared(client, *model_ids) -> dict:
    asked = "&".join(f"model_ids={model_id}" for model_id in model_ids)
    return client.get(f"/api/compare?{asked}").json()


def measure(client, model_id, text, **more) -> dict:
    body = {"model_id": str(model_id), "dataset_id": text, **more}
    measured = client.post("/api/bpb-evaluations", json=body).json()
    assert measured["status"] == "completed", measured
    return measured


def test_a_fine_tune_is_compared_fairly_with_its_base(client, db):
    base = _trained(client, db)
    run = create(client, chat_source(client, db), name="tuned", base_model_id=str(base.id)).json()
    assert jobs.run_pending() == 3
    both = compared(client, run["model_id"], base.id)
    tuned, plain = both["models"]

    start = db.get(Checkpoint, db.get(Run, uuid.UUID(run["id"])).init_checkpoint_id)
    assert tuned["base_name"] == "base"
    assert tuned["tokens_before"] == start.metrics["tokens_seen"] > 0
    assert plain["base_name"] is None and plain["tokens_before"] is None

    assert tuned["loss_on"] == "talks, answers only" and plain["loss_on"] == "source"
    assert both["loss_same_text"] is False and both["bits_same_text"] is None

    quick = {"sample_bytes": 1000, "device": "cpu"}
    first = measure(client, run["model_id"], tuned["text_id"], **quick)
    assert 0 < first["scored_bytes"] <= 1000 and first["settings"]["sample_bytes"] == 1000
    slow = measure(client, base.id, tuned["text_id"], **quick)
    # on the card it is the same measure, held the way the card allows
    fast = measure(client, base.id, tuned["text_id"], sample_bytes=1000, device="auto")
    assert fast["bpb"] == pytest.approx(slow["bpb"], rel=1e-3)
    measure(client, base.id, plain["text_id"])
    both = compared(client, run["model_id"], base.id)
    assert both["bits_same_text"] is True
    assert both["models"][0]["bits_on"] == both["models"][1]["bits_on"]
    assert both["models"][0]["bits_per_byte"] == pytest.approx(first["bpb"])

    alone = compared(client, base.id)
    assert alone["bits_same_text"] is None and alone["loss_same_text"] is None
    assert alone["models"][0]["bits_on"] != both["models"][1]["bits_on"]


def test_two_measures_on_different_text_are_marked(client, db):
    base = _trained(client, db)
    run = create(client, chat_source(client, db), name="tuned", base_model_id=str(base.id)).json()
    assert jobs.run_pending() == 3
    tuned, plain = compared(client, run["model_id"], base.id)["models"]
    measure(client, run["model_id"], tuned["text_id"])
    measure(client, base.id, plain["text_id"])
    assert compared(client, run["model_id"], base.id)["bits_same_text"] is False
