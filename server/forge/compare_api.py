import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from forge import harness
from forge.db import get_session
from forge.errors import ApiError
from forge.jobs_api import queue_task
from forge.measuring import pick_checkpoint
from forge.models import BpbEvaluation, Checkpoint, Dataset, Job, Model, PromptSet, Run
from forge.schemas import (
    BenchmarkCreate,
    BenchmarkInfo,
    BenchmarkPlanOut,
    BenchmarkRefusal,
    BenchmarkResult,
    BenchmarkScore,
    CompareModel,
    CompareOut,
    JobOut,
    PromptCompareCreate,
    PromptCompareResult,
)

router = APIRouter(tags=["comparing"])


def _model(session: Session, model_id: uuid.UUID) -> Model:
    model = session.get(Model, model_id)
    if model is None:
        raise ApiError(404, "not_found", "Model not found.")
    return model


def _measurable(session: Session, model: Model) -> None:
    if model.source == "forge" and pick_checkpoint(session, model.id) is None:
        raise ApiError(
            409,
            "not_trained",
            f"{model.name} has not been trained yet, so there is nothing to ask.",
        )


@router.get("/benchmarks/plan", response_model=BenchmarkPlanOut)
def benchmark_plan(model_id: uuid.UUID, session: Session = Depends(get_session)):
    model = _model(session, model_id)
    allowed, refused = harness.plan(model.param_count, None)
    return BenchmarkPlanOut(
        parameters=model.param_count,
        allowed=[
            BenchmarkInfo(
                task=b.task,
                name=b.name,
                chance=b.chance,
                group=b.group,
                questions=b.questions,
                parts=b.parts,
                quick=b.quick,
                locked=b.locked,
            )
            for b in allowed
        ],
        refused=[BenchmarkRefusal(**row) for row in refused],
        seconds_per_pass=_pace(session, model.id),
        chat=model.chat,
    )


@router.post("/benchmarks", response_model=JobOut, status_code=202)
def start_benchmark(payload: BenchmarkCreate, session: Session = Depends(get_session)) -> JobOut:
    model = _model(session, payload.model_id)
    unknown = [task for task in payload.tasks or [] if task not in harness.BY_TASK]
    if unknown:
        raise ApiError(422, "unknown_benchmark", f"There is no benchmark called {unknown[0]!r}.")
    allowed, refused = harness.plan(model.param_count, payload.tasks)
    if not allowed:
        raise ApiError(409, "too_small", refused[0]["reason"])
    if payload.chat and not model.chat:
        raise ApiError(422, "not_chat", f"{model.name} has no chat layout to use.")
    if not payload.fetch_only:
        _measurable(session, model)
    return queue_task(
        session,
        "benchmark",
        {
            "model_id": str(model.id),
            "checkpoint_id": str(payload.checkpoint_id) if payload.checkpoint_id else None,
            "tasks": payload.tasks,
            "limit": payload.limit,
            "device": payload.device,
            "fewshot": payload.fewshot,
            "chat": payload.chat,
            "fetch_only": payload.fetch_only,
            "target_name": f"Benchmarks, {model.name}",
        },
    )


@router.post("/prompt-comparisons", response_model=JobOut, status_code=202)
def start_prompt_comparison(
    payload: PromptCompareCreate, session: Session = Depends(get_session)
) -> JobOut:
    first, second = (_model(session, model_id) for model_id in payload.model_ids)
    if first.id == second.id:
        raise ApiError(422, "same_model", "Choose two different models.")
    prompts = list(payload.prompts)
    if payload.prompt_set_id:
        saved = session.get(PromptSet, payload.prompt_set_id)
        if saved is None:
            raise ApiError(404, "not_found", "That prompt set was deleted.")
        # a copy, so editing the set later does not change this comparison
        prompts = [str(prompt) for prompt in saved.prompts][:20]
    if not prompts:
        raise ApiError(422, "no_prompts", "Write at least one prompt or choose a prompt set.")
    for model in (first, second):
        _measurable(session, model)
    return queue_task(
        session,
        "prompt_compare",
        {
            "model_ids": [str(first.id), str(second.id)],
            "prompts": prompts,
            "settings": {
                "temperature": payload.temperature,
                "top_k": payload.top_k,
                "max_new_tokens": payload.max_new_tokens,
                "seed": payload.seed,
            },
            "device": payload.device,
            "target_name": f"{first.name} and {second.name}",
        },
    )


def _finished(session: Session, kind: str) -> list[Job]:
    return list(
        session.scalars(
            select(Job)
            .where(Job.job_type == kind, Job.status == "completed")
            .order_by(Job.completed_at.desc())
        )
    )


def _runs(session: Session, model_id: uuid.UUID) -> list[Job]:
    return [
        job
        for job in _finished(session, "benchmark")
        if job.result.get("model_id") == str(model_id) and job.result.get("scores")
    ]


def _pace(session: Session, model_id: uuid.UUID) -> float | None:
    # a short run is mostly loading the questions, so the fastest run is the closest
    paces = [job.result.get("seconds_per_pass") for job in _runs(session, model_id)]
    return min((pace for pace in paces if pace), default=None)


def _benchmark(session: Session, model_id: uuid.UUID) -> BenchmarkResult | None:
    runs = _runs(session, model_id)
    if not runs:
        return None
    newest = runs[0].result
    checkpoint = newest.get("checkpoint_id")
    # keep each benchmark's newest score, from the same save point only
    scores: dict[str, dict] = {}
    for job in runs:
        if job.result.get("checkpoint_id") != checkpoint:
            continue
        for row in job.result.get("scores", []):
            scores.setdefault(row["task"], {"limit": job.result.get("limit"), **row})
    order = {one.task: place for place, one in enumerate(harness.BENCHMARKS)}
    return BenchmarkResult(
        job_id=runs[0].id,
        finished_at=runs[0].completed_at,
        checkpoint_id=uuid.UUID(checkpoint) if checkpoint else None,
        limit=newest.get("limit"),
        harness_version=newest.get("harness_version"),
        scores=[
            BenchmarkScore(**row)
            for row in sorted(scores.values(), key=lambda row: order.get(row["task"], len(order)))
        ],
        refused=newest.get("refused", []),
    )


def _read(session: Session, model_id: uuid.UUID) -> int:
    return session.scalar(select(func.max(Run.tokens_seen)).where(Run.model_id == model_id)) or 0


def _before(session: Session, model: Model) -> tuple[int | None, str | None]:
    """Word pieces the models it was fine-tuned from had read, and the nearest one's name."""
    total, name, walked = 0, None, set()
    while model.parent_id and model.id not in walked:
        walked.add(model.id)
        parent = session.get(Model, model.parent_id)
        if parent is None:
            break
        name = name or parent.name
        # the save point it started from says how much was read by then
        start = session.scalar(
            select(Run.init_checkpoint_id)
            .where(Run.model_id == model.id, Run.init_checkpoint_id.is_not(None))
            .order_by(Run.created_at)
        )
        saved = session.get(Checkpoint, start) if start else None
        total += (saved.metrics.get("tokens_seen") if saved else None) or _read(session, parent.id)
        model = parent
    return total or None, name


def _loss(session: Session, model: Model) -> tuple[float | None, str | None, tuple | None]:
    """The best validation loss, the text it was measured on, and a key for that text."""
    run = session.scalar(
        select(Run)
        .where(Run.model_id == model.id, Run.eval_loss.is_not(None))
        .order_by(Run.eval_loss)
    )
    if run is None:
        return None, None, None
    text = session.get(Dataset, run.dataset_id) if run.dataset_id else None
    if text is None:
        return run.eval_loss, None, None
    # a chat fine-tune is scored on the answers only
    answers = bool(run.hyperparams.get("chat"))
    name = _name(text)
    return run.eval_loss, f"{name}, answers only" if answers else name, (text.id, answers)


def _name(text: Dataset) -> str:
    return text.config.get("bucket_name") or text.name


def _measured(session: Session, model: Model) -> list[BpbEvaluation]:
    return list(
        session.scalars(
            select(BpbEvaluation)
            .where(
                BpbEvaluation.model_id == model.id,
                BpbEvaluation.status == "completed",
                BpbEvaluation.bpb.is_not(None),
            )
            .order_by(BpbEvaluation.completed_at.desc())
        )
    )


def _text(measure: BpbEvaluation) -> tuple:
    return measure.dataset_id, (measure.settings or {}).get("sample_bytes")


def _bits(session: Session, models: list[Model]) -> list[BpbEvaluation | None]:
    """Each model's newest bits per byte, on the same text for both when there is one."""
    found = [_measured(session, model) for model in models]
    if len(found) == 2:
        for mine in found[0]:
            for theirs in found[1]:
                if _text(mine) == _text(theirs):
                    return [mine, theirs]
    return [rows[0] if rows else None for rows in found]


def _side(session: Session, model: Model, measure: BpbEvaluation | None) -> CompareModel:
    best, loss_on, key = _loss(session, model)
    seen = session.scalar(select(func.max(Run.tokens_seen)).where(Run.model_id == model.id))
    before, base_name = _before(session, model)
    scored = session.get(Dataset, measure.dataset_id) if measure and measure.dataset_id else None
    hub = model.config.get("hub") or {}
    return CompareModel(
        id=model.id,
        name=model.name,
        source=model.source,
        parameters=model.param_count,
        vocab_size=model.vocab_size,
        ctx_len=model.ctx_len,
        license=hub.get("license"),
        tokens_seen=seen if model.source == "forge" else None,
        tokens_before=before,
        base_name=base_name,
        best_val_loss=best,
        loss_on=loss_on,
        text_id=key[0] if key else None,
        bits_per_byte=measure.bpb if measure else None,
        bits_on=(_name(scored) if scored else measure.dataset_name) if measure else None,
        benchmark=_benchmark(session, model.id),
    )


@router.get("/compare", response_model=CompareOut)
def compare(
    model_ids: list[uuid.UUID] = Query(min_length=1, max_length=2),
    session: Session = Depends(get_session),
) -> CompareOut:
    models = [_model(session, model_id) for model_id in model_ids]
    wanted = {str(model.id) for model in models}
    prompt_runs = []
    for job in _finished(session, "prompt_compare"):
        if len(wanted) == 2 and set(job.payload.get("model_ids", [])) != wanted:
            continue
        if len(wanted) == 1 and not wanted & set(job.payload.get("model_ids", [])):
            continue
        prompt_runs.append(
            PromptCompareResult(
                job_id=job.id,
                finished_at=job.completed_at,
                settings=job.result.get("settings", {}),
                model_names=[side["name"] for side in job.result.get("models", [])],
                rows=job.result.get("rows", []),
            )
        )
    bits = _bits(session, models)
    keys = [_loss(session, model)[2] for model in models]
    two = len(models) == 2
    return CompareOut(
        models=[
            _side(session, model, measure) for model, measure in zip(models, bits, strict=True)
        ],
        prompt_runs=prompt_runs,
        loss_same_text=keys[0] == keys[1] if two and all(keys) else None,
        bits_same_text=_text(bits[0]) == _text(bits[1]) if two and bits[0] and bits[1] else None,
    )
