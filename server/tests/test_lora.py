import json
import uuid
from array import array

import pytest
from sqlalchemy import select, update
from test_train_api import _trained, chat_source, create, kinds
from test_train_api import quiet as quiet  # noqa: PLC0414

from forge import jobs, measuring
from forge.core.metrics import load_native_model
from forge.models import Checkpoint, DatasetBuild, Job, Model, Run

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from forge.train import trainer  # noqa: E402

TEMPLATE = (
    "{% for message in messages %}<{{ message['role'] }}>{{ message['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


def best_of(db, model_id) -> Checkpoint:
    found = db.scalar(
        select(Checkpoint).join(Run).where(Run.model_id == model_id, Checkpoint.is_best)
    )
    assert found is not None
    return found


def newest(db, run) -> dict:
    found = trainer.latest_checkpoint(db, uuid.UUID(run["id"]))
    assert found is not None
    return trainer.load_checkpoint(found)


def tuned(client, db, base, name="tuned", **body):
    response = create(client, chat_source(client, db, name=f"{name} talks"), name=name, **body)
    assert response.status_code == 201, response.text
    run = response.json()
    model = db.get(Model, uuid.UUID(run["model_id"]))
    assert model is not None and model.parent_id == base.id
    return run, model


def their_model(db, data_dir, name="theirs") -> Model:
    """A tiny model as if it was imported from the hub, with its own vocabulary."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    words = Tokenizer(models.BPE())
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    words.train_from_iterator(
        ["What is lesson 1 about? Lesson 1 is about real snapshots. <user> <assistant>"] * 5,
        trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    row_id = uuid.uuid4()
    folder = data_dir / "models" / str(row_id)
    folder.mkdir(parents=True)
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=words, eos_token="<|endoftext|>", chat_template=TEMPLATE
    )
    fast.save_pretrained(folder)
    shape = {"n_layer": 1, "d_model": 32, "n_head": 2}
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=len(fast),
            n_positions=128,
            n_embd=shape["d_model"],
            n_layer=shape["n_layer"],
            n_head=shape["n_head"],
        )
    )
    model.save_pretrained(folder, safe_serialization=True)
    row = Model(
        id=row_id,
        name=name,
        source="hub",
        chat=True,
        ctx_len=128,
        vocab_size=len(fast),
        param_count=sum(weight.numel() for weight in model.parameters()),
        artifact_uri=folder.relative_to(data_dir).as_posix(),
        **shape,
    )
    db.add(row)
    db.commit()
    return row


def logits(model_id):
    loaded = measuring.load(model_id, None, "cpu")
    with torch.no_grad():
        return loaded.model(torch.arange(20).unsqueeze(0)).logits


def test_lora_trains_small_added_weights_and_the_base_stays_as_it_was(client, db, data_dir):
    base = _trained(client, db)
    before = logits(base.id)
    run, model = tuned(client, db, base, base_model_id=str(base.id), method="lora")
    start = best_of(db, base.id)
    assert model.config["method"] == "lora"
    assert model.config["base"] == {"model_id": str(base.id), "checkpoint_id": str(start.id)}
    assert "with LoRA" in model.description
    # the base's vocabulary: no new one is learned
    assert kinds(db)[4:] == ["snapshot_create", "dataset_build", "train_run"]

    assert jobs.run_pending() == 3
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done
    save = best_of(db, model.id)
    state = trainer.load_checkpoint(save)
    assert state["format"] == trainer.LORA_FORMAT
    assert state["model"] and all("lora_" in name for name in state["model"])
    assert any(
        weight.abs().sum() > 0 for name, weight in state["model"].items() if "lora_B" in name
    )
    assert save.size_bytes < start.size_bytes

    db.expire_all()
    assert torch.equal(logits(base.id), before), "the base did not change"
    mine = logits(model.id)
    assert not torch.allclose(mine, before), "the tuned model answers its own way"

    # exported whole: the added weights are folded into a copy of the base
    job = client.post(f"/api/checkpoints/{save.id}/export")
    assert job.status_code == 202, job.text
    assert jobs.run_pending() == 1
    out = client.get(f"/api/jobs/{job.json()['id']}").json()
    assert out["status"] == "completed", out
    whole = transformers.GPT2LMHeadModel.from_pretrained(data_dir / out["result"]["folder"])
    with torch.no_grad():
        theirs = whole.eval()(torch.arange(20).unsqueeze(0)).logits
    assert torch.allclose(theirs, mine, atol=1e-5)
    # and scored like any model made here
    scored, _, _ = load_native_model(db, model.id, None)
    with torch.no_grad():
        assert torch.allclose(scored(torch.arange(20).unsqueeze(0)).logits, mine, atol=1e-5)


def test_a_stopped_lora_run_goes_on_from_its_save_point(client, db, monkeypatch):
    base = _trained(client, db)
    run, model = tuned(client, db, base, base_model_id=str(base.id), method="lora")
    real_report = jobs.report

    def stop_at_ten(job_id, completed, total, message):
        if completed == 10:
            db.execute(update(Job).where(Job.id == job_id).values(cancel_requested=True))
            db.commit()
        real_report(job_id, completed, total, message)

    monkeypatch.setattr(trainer, "report", stop_at_ten)
    assert jobs.run_pending() == 3
    assert client.get(f"/api/runs/{run['id']}").json()["status"] == "stopped"
    half = newest(db, run)
    assert half["step"] == 10
    monkeypatch.setattr(trainer, "report", real_report)
    assert client.post(f"/api/runs/{run['id']}/resume").status_code == 200
    assert jobs.run_pending() == 1
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed" and done["current_step"] == 20
    db.expire_all()
    whole = newest(db, run)
    assert whole["step"] == 20 and set(whole["model"]) == set(half["model"])


def test_a_lora_model_holds_its_base_and_is_no_base_itself(client, db):
    base = _trained(client, db)
    run, model = tuned(client, db, base, base_model_id=str(base.id), method="lora")
    start = best_of(db, base.id)
    assert trainer._held(db, start.run_id) == {start.id}
    bucket = chat_source(client, db, name="more talks")
    again = create(client, bucket, name="b", base_model_id=str(model.id))
    assert again.json()["error"]["code"] == "lora_base"
    alone = create(client, bucket, name="c", method="lora")
    assert alone.json()["error"]["code"] == "method_needs_base"
    gone = client.delete(f"/api/models/{base.id}")
    assert gone.status_code == 409


def test_lora_on_an_imported_model_learns_only_the_answers(client, db, data_dir):
    base = their_model(db, data_dir)
    full = create(client, chat_source(client, db, name="a"), name="no", base_model_id=str(base.id))
    assert full.json()["error"]["code"] == "hub_base"
    run, model = tuned(client, db, base, base_model_id=str(base.id), method="lora")
    assert model.config["base"] == {"model_id": str(base.id), "checkpoint_id": None}
    assert run["fine_tune"] and run["base_model_name"] == base.name
    assert model.chat and model.vocab_size == base.vocab_size
    assert jobs.run_pending() == 3
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done

    row = db.get(Run, uuid.UUID(run["id"]))
    build = db.get(DatasetBuild, row.build_id)
    manifest_path = data_dir / build.manifest_uri
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["vocab_size"] == base.vocab_size
    marks = (manifest_path.parent / manifest["splits"]["train"]["learn"]).read_bytes()
    assert len(marks) == manifest["splits"]["train"]["tokens"]
    assert 0 < sum(marks) < len(marks), "answers are learned, questions are not"

    loaded = measuring.load(model.id, None, "cpu")
    assert loaded.chat and loaded.tokenizer.chat_template == TEMPLATE
    assert not torch.allclose(logits(model.id), logits(base.id))


def test_a_big_vocabulary_is_kept_in_four_bytes(tmp_path):
    ids = [70_000, 1, 2, 65_536, 5, 6]
    array("I", ids).tofile((tmp_path / "train.bin").open("wb"))
    array("B", [0, 0, 1, 1, 0, 1]).tofile((tmp_path / "train.learn").open("wb"))
    manifest = {
        "format": "forge-uint32-le-v1",
        "splits": {"train": {"file": "train.bin", "learn": "train.learn"}},
    }
    text = trainer.split_file(tmp_path, manifest, "train")
    x, y = text.rows([0], 5)
    assert x.tolist() == [ids[:5]]
    assert y.tolist() == [[-1, 2, 65_536, -1, 6]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="QLoRA needs an NVIDIA card")
def test_qlora_trains_on_a_model_packed_into_four_bits(client, db):
    pytest.importorskip("bitsandbytes")
    base = _trained(client, db)
    run, model = tuned(client, db, base, base_model_id=str(base.id), method="qlora", device="cuda")
    assert model.config["method"] == "qlora"
    assert jobs.run_pending() == 3
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["status"] == "completed", done
    # the real peak is kept next to what was planned
    assert done["metrics"]["peak_memory_bytes"] > 0
    assert done["metrics"]["planned_memory_bytes"] > 0
    state = trainer.load_checkpoint(best_of(db, model.id))
    assert all("lora_" in name for name in state["model"])
    assert not torch.allclose(logits(model.id), logits(base.id))
