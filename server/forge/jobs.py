import importlib
import logging
import os
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from time import time

from filelock import FileLock, Timeout
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from forge.config import ensure_data_dir, get_settings
from forge.db import get_engine
from forge.models import Dataset, DatasetBuild, Job, Tokenizer
from forge.schemas import JobPayload, JobProgress

log = logging.getLogger(__name__)

ARTIFACT_TYPES = ("tokenizer_train", "dataset_build")
OWN_ROW_TYPES = ("dataset_import", "snapshot_create", "eval")
TASKS = {
    "train_run": "forge.train.loop",
    "speed_test": "forge.train.speed",
    "model_import": "forge.hub",
    "model_export": "forge.train.export",
    "benchmark": "forge.harness",
    "prompt_compare": "forge.prompts",
}
RUNNER_TYPES = (*ARTIFACT_TYPES, *OWN_ROW_TYPES, *TASKS)


class Canceled(Exception):
    """The user asked us to stop; throw away unfinished artifacts."""


class JobFailed(Exception):
    """A plain reason a person can act on, shown as is."""


def target_for(session: Session, job: Job) -> Tokenizer | DatasetBuild:
    target_id = JobPayload.model_validate(job.payload).target_id
    kind = Tokenizer if job.job_type == "tokenizer_train" else DatasetBuild
    target = session.get(kind, target_id)
    if target is None:
        raise ValueError("The item this job was building no longer exists.")
    return target


def artifact_directory(target: Tokenizer | DatasetBuild) -> Path:
    folder = "tokenizers" if isinstance(target, Tokenizer) else "builds"
    return get_settings().data_dir / folder / str(target.id)


def _discard(target: Tokenizer | DatasetBuild) -> None:
    # A ready build is immutable, including during recovery.
    if target.status == "ready":
        return
    directory = artifact_directory(target)
    for path in (directory, directory.with_name(directory.name + ".tmp")):
        if path.exists():
            shutil.rmtree(path)


def _lock() -> FileLock:
    return FileLock(ensure_data_dir() / "runner.lock")


def _recover_unlocked(session: Session) -> None:
    # Holding the OS lock proves no old runner is still writing. A PID alone
    # cannot prove that: the OS may have reused it since the previous crash.
    running = select(Job).where(Job.status == "running", Job.job_type.in_(RUNNER_TYPES))
    for job in session.scalars(running):
        if job.job_type in TASKS:
            _recover_task(session, job)
            continue
        if job.job_type in ("dataset_import", "snapshot_create", "eval"):
            job.status = "cancelled" if job.cancel_requested else "failed"
            job.error = (
                "Canceled before the operation was finished."
                if job.cancel_requested
                else "The background process stopped unexpectedly. Retry this job."
            )
            job.pid = None
            job.completed_at = datetime.now(UTC)
            if job.job_type == "snapshot_create":
                target_id = JobPayload.model_validate(job.payload).target_id
                target = session.get(Dataset, target_id)
                if target and target.status != "ready":
                    target.status = "failed"
            elif job.job_type == "eval":
                if job.payload.get("eval_type") == "bpb":
                    bpb_eval_id = job.payload.get("bpb_eval_id")
                    if bpb_eval_id:
                        from forge.models import BpbEvaluation

                        bpb_obj = session.get(BpbEvaluation, uuid.UUID(bpb_eval_id))
                        if bpb_obj and bpb_obj.status != "completed":
                            bpb_obj.status = "failed"
                            bpb_obj.error = job.error
                else:
                    eval_id = job.payload.get("evaluation_id")
                    if eval_id:
                        from forge.models import Evaluation

                        eval_obj = session.get(Evaluation, uuid.UUID(eval_id))
                        if eval_obj and eval_obj.status != "completed":
                            eval_obj.status = "failed"
                            eval_obj.error = job.error
            continue
        target = target_for(session, job)
        if target.status == "ready":
            job.status = "completed"
        else:
            _discard(target)
            job.status = target.status = "cancelled" if job.cancel_requested else "failed"
            job.error = target.error = (
                "Canceled before the artifact was finished."
                if job.cancel_requested
                else "The background process stopped unexpectedly. Retry this job."
            )
        job.pid = None
        job.completed_at = datetime.now(UTC)
    session.commit()


def _task_module(job_type: str):
    return importlib.import_module(TASKS[job_type])


def _recover_task(session: Session, job: Job) -> None:
    # the process doing it is gone: say so, and let the task tidy its own rows
    message = (
        "Canceled before it finished."
        if job.cancel_requested
        else "The app stopped before this job finished."
    )
    recover = getattr(_task_module(job.job_type), "recover", None)
    if recover is not None:
        message = recover(session, job) or message
    job.status = "cancelled" if job.cancel_requested else "failed"
    job.error = message
    job.pid = None
    job.completed_at = datetime.now(UTC)


def recover_jobs() -> None:
    try:
        with _lock().acquire(timeout=0), Session(get_engine()) as session:
            _recover_unlocked(session)
    except Timeout:
        return  # the runner is alive and owns its current job


def start_runner() -> None:
    # Each enqueue gets a wake-up process. Waiting for the lock avoids losing a
    # newly queued job in the small window where an older runner is exiting.
    # This is a local lab queue (~10 jobs/day), not a fleet of workers.
    log_path = ensure_data_dir() / "jobs.log"
    settings = get_settings()
    database_url = settings.database_url
    if settings.database_path is not None:
        database_url = f"sqlite:///{settings.database_path.resolve()}"
    with log_path.open("ab") as output:
        subprocess.Popen(
            [sys.executable, "-m", "forge.jobs"],
            cwd=Path(__file__).resolve().parents[1],
            env={
                **os.environ,
                "FORGE_DATA_DIR": str(settings.data_dir.resolve()),
                "FORGE_DATABASE_URL": database_url,
            },
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=(subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
            if os.name == "nt"
            else 0,
        )


PROGRESS_STALE_SECONDS = 30


def visible_progress(job: Job) -> JobProgress:
    progress = JobProgress.model_validate(job.progress)
    if (
        job.status != "running"
        or job.cancel_requested
        or progress.sampled_at is None
        or time() - progress.sampled_at > PROGRESS_STALE_SECONDS
    ):
        progress.eta_seconds = None
    return progress


def report(
    job_id: uuid.UUID,
    completed: int,
    total: int,
    message: str,
    *,
    phase: str | None = None,
    unit: str | None = None,
    processed: int = 0,
    imported: int = 0,
    skipped: int = 0,
    failed: int = 0,
) -> None:
    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        if job is None or job.cancel_requested:
            raise Canceled()
        now = time()
        previous = job.progress
        samples = []
        if unit and phase:
            if (
                previous.get("phase") == phase
                and previous.get("unit") == unit
                and previous.get("_attempt") == job.attempts
            ):
                samples = [
                    (stamp, count)
                    for stamp, count in previous.get("_samples", [])
                    if 0 <= now - stamp <= PROGRESS_STALE_SECONDS and count <= completed
                ]
            if not samples or (now > samples[-1][0] and completed > samples[-1][1]):
                samples = [*samples[-5:], (now, completed)]
        eta = None
        if len(samples) > 1 and samples[-1][1] == completed < total:
            elapsed = samples[-1][0] - samples[0][0]
            delta = completed - samples[0][1]
            if elapsed > 0 and delta > 0:
                eta = (total - completed) * elapsed / delta
        job.progress = JobProgress(
            phase=phase,
            unit=unit,
            eta_seconds=eta,
            sampled_at=samples[-1][0] if samples else None,
            completed=completed,
            total=total,
            message=message,
            processed=processed,
            imported=imported,
            skipped=skipped,
            failed=failed,
        ).model_dump() | {"_attempt": job.attempts, "_samples": samples}
        session.commit()


def execute_job(job_id: uuid.UUID) -> None:
    # The queue lock is held by run_pending for the whole operation. Only small
    # database transactions stay open; tokenizing never holds a write lock.
    directory: Path | None = None
    temporary: Path | None = None
    target_id: uuid.UUID | None = None

    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        if job is not None and job.job_type in TASKS:
            kind = job.job_type
        else:
            kind = None
    if kind is not None:
        execute_task(job_id)
        return

    with Session(get_engine()) as session:
        session.execute(text("BEGIN IMMEDIATE"))
        job = session.get(Job, job_id)
        if job is None or job.status != "pending":
            return
        kind = job.job_type
        # read now: the row is detached once this session closes
        eval_type = job.payload.get("eval_type")
        if kind in ("dataset_import", "snapshot_create", "eval"):
            if job.cancel_requested:
                job.status = "cancelled"
                job.completed_at = datetime.now(UTC)
                if kind == "snapshot_create":
                    target_id = JobPayload.model_validate(job.payload).target_id
                    target = session.get(Dataset, target_id)
                    if target and target.status != "ready":
                        target.status = "failed"
                elif kind == "eval":
                    if job.payload.get("eval_type") == "bpb":
                        bpb_eval_id = job.payload.get("bpb_eval_id")
                        if bpb_eval_id:
                            from forge.models import BpbEvaluation

                            bpb_eval = session.get(BpbEvaluation, uuid.UUID(bpb_eval_id))
                            if bpb_eval and bpb_eval.status != "completed":
                                bpb_eval.status = "cancelled"
                    else:
                        eval_id = job.payload.get("evaluation_id")
                        if eval_id:
                            from forge.models import Evaluation

                            ev = session.get(Evaluation, uuid.UUID(eval_id))
                            if ev and ev.status != "completed":
                                ev.status = "cancelled"
                session.commit()
                return
            job.status = "running"
            job.pid = os.getpid()
            job.attempts += 1
            job.started_at = datetime.now(UTC)
            job.error = None
            if kind == "snapshot_create":
                target_id = JobPayload.model_validate(job.payload).target_id
                target = session.get(Dataset, target_id)
                if target and target.status != "ready":
                    target.status = "processing"
            elif kind == "eval":
                if job.payload.get("eval_type") == "bpb":
                    bpb_eval_id = job.payload.get("bpb_eval_id")
                    if bpb_eval_id:
                        from forge.models import BpbEvaluation

                        bpb_eval = session.get(BpbEvaluation, uuid.UUID(bpb_eval_id))
                        if bpb_eval and bpb_eval.status != "completed":
                            bpb_eval.status = "running"
                            bpb_eval.started_at = datetime.now(UTC)
                else:
                    eval_id = job.payload.get("evaluation_id")
                    if eval_id:
                        from forge.models import Evaluation

                        ev = session.get(Evaluation, uuid.UUID(eval_id))
                        if ev and ev.status != "completed":
                            ev.status = "running"
                            ev.started_at = datetime.now(UTC)
            session.commit()
        else:
            target = target_for(session, job)
            if job.cancel_requested:
                job.status = target.status = "cancelled"
                job.completed_at = datetime.now(UTC)
                session.commit()
                return
            job.status, target.status = "running", "building"
            job.pid = os.getpid()
            job.attempts += 1
            job.started_at = datetime.now(UTC)
            job.error = target.error = None
            session.commit()
            directory = artifact_directory(target)
            temporary = directory.with_name(directory.name + ".tmp")
            target_id = target.id

    if kind == "dataset_import":
        from forge.dataset_import import import_dataset

        try:
            import_dataset(job_id)
            with Session(get_engine()) as session:
                session.execute(text("BEGIN IMMEDIATE"))
                job = session.get(Job, job_id)
                assert job is not None
                if job.cancel_requested:
                    raise Canceled()
                job.status = "completed"
                job.pid = None
                job.completed_at = datetime.now(UTC)
                session.commit()
        except Exception as problem:
            log.exception("import job failed job_id=%s", job_id)
            with Session(get_engine()) as session:
                job = session.get(Job, job_id)
                assert job is not None
                canceled = isinstance(problem, Canceled) or job.cancel_requested
                job.status = "cancelled" if canceled else "failed"
                job.error = (
                    "Canceled before the import was finished."
                    if canceled
                    else f"Could not finish this import: {problem}"
                )
                job.pid = None
                job.completed_at = datetime.now(UTC)
                session.commit()
        return

    if kind == "snapshot_create":
        from forge.snapshots import execute_snapshot_job

        try:
            execute_snapshot_job(job_id)
        except Exception:
            # it marked itself failed; keep the runner alive for the jobs waiting behind it
            log.exception("snapshot job failed job_id=%s", job_id)
        return

    if kind == "eval":
        if eval_type == "bpb":
            from forge.core.metrics import execute_bpb_eval_job

            execute_bpb_eval_job(job_id)
            return

        from forge.eval import execute_eval_job

        execute_eval_job(job_id)
        return

    from forge.builds import build_dataset, train_tokenizer

    assert directory is not None and temporary is not None and target_id is not None
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        if kind == "tokenizer_train":
            result = train_tokenizer(job_id, target_id, temporary)
        else:
            result = build_dataset(job_id, target_id, temporary)
        with Session(get_engine()) as session:
            # Cancel and publish must not pass each other. Take SQLite's write
            # lock before the final check, then publish and commit together.
            session.execute(text("BEGIN IMMEDIATE"))
            job = session.get(Job, job_id)
            assert job is not None
            if job.cancel_requested:
                raise Canceled()
            target = target_for(session, job)
            temporary.rename(directory)
            if isinstance(target, Tokenizer):
                target.vocab_size = result["vocab_size"]
                target.trained_on = result["trained_on"]
                target.artifact_uri = (
                    (directory / "tokenizer.json").relative_to(get_settings().data_dir).as_posix()
                )
            else:
                target.stats = result["stats"]
                target.manifest_uri = (
                    (directory / "manifest.json").relative_to(get_settings().data_dir).as_posix()
                )
            target.status, job.status = "ready", "completed"
            job.pid = None
            job.completed_at = datetime.now(UTC)
            session.commit()
    except Exception as problem:
        log.exception("job failed job_id=%s", job_id)
        with Session(get_engine()) as session:
            job = session.get(Job, job_id)
            assert job is not None
            target = target_for(session, job)
            _discard(target)
            canceled = isinstance(problem, Canceled) or job.cancel_requested
            job.status = target.status = "cancelled" if canceled else "failed"
            job.error = target.error = (
                "Canceled before the artifact was finished."
                if canceled
                else f"Could not finish this job: {problem}"
            )
            job.pid = None
            job.completed_at = datetime.now(UTC)
            session.commit()


def execute_task(job_id: uuid.UUID) -> None:
    # each task module has run(job_id) -> result dict, and may have
    # finish(job_id, status, message) to update its own rows at the end
    with Session(get_engine()) as session:
        session.execute(text("BEGIN IMMEDIATE"))
        job = session.get(Job, job_id)
        if job is None or job.status != "pending":
            return
        if job.cancel_requested:
            job.status = "cancelled"
            job.completed_at = datetime.now(UTC)
            session.commit()
            return
        job.status = "running"
        job.pid = os.getpid()
        job.attempts += 1
        job.started_at = datetime.now(UTC)
        job.error = None
        session.commit()
        kind = job.job_type
    module = _task_module(kind)
    finish = getattr(module, "finish", None)
    try:
        result = module.run(job_id)
    except BaseException as problem:
        canceled = isinstance(problem, Canceled)
        if isinstance(problem, JobFailed | Canceled):
            message = str(problem) or "Canceled before it finished."
        else:
            log.exception("job failed job_id=%s", job_id)
            message = f"Could not finish this job: {problem}"
        with Session(get_engine()) as session:
            job = session.get(Job, job_id)
            assert job is not None
            canceled = canceled or job.cancel_requested
            job.status = "cancelled" if canceled else "failed"
            job.error = message
            job.pid = None
            job.completed_at = datetime.now(UTC)
            session.commit()
        if finish is not None:
            finish(job_id, "cancelled" if canceled else "failed", message)
        if not isinstance(problem, Exception):
            raise
        return
    with Session(get_engine()) as session:
        job = session.get(Job, job_id)
        assert job is not None
        job.status = "completed"
        job.result = result or {}
        job.pid = None
        job.completed_at = datetime.now(UTC)
        session.commit()
    if finish is not None:
        finish(job_id, "completed", None)


def enqueue_task(session: Session, kind: str, payload: dict) -> Job:
    if kind not in TASKS:
        raise ValueError(f"unknown task {kind!r}")
    job = Job(job_type=kind, payload=payload)
    session.add(job)
    session.commit()
    return job


def run_pending() -> int:
    done = 0
    with _lock():
        with Session(get_engine()) as session:
            _recover_unlocked(session)
        while True:
            with Session(get_engine()) as session:
                job_id = session.scalar(
                    select(Job.id)
                    .where(Job.status == "pending", Job.job_type.in_(RUNNER_TYPES))
                    .order_by(Job.created_at, Job.id)
                    .limit(1)
                )
            if job_id is None:
                return done
            execute_job(job_id)
            done += 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from forge import jobs as imported

    imported.run_pending()
