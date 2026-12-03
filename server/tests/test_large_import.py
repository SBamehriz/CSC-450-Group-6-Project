import uuid
from email.message import Message

import pytest
from sqlalchemy import select, update

from forge import buckets, dataset_import, jobs
from forge.models import Document, Job

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ROWS = 120_000


@pytest.fixture(autouse=True)
def offline_hub(monkeypatch, tmp_path):
    """Two Parquet files served as if they were the hub's copy of a split."""
    monkeypatch.setattr(jobs, "start_runner", lambda: None)
    monkeypatch.setattr(buckets, "validate_import_params", lambda *args: None)
    monkeypatch.setattr(dataset_import, "resolve_dataset", lambda name: (name, "c0ffee" * 7))
    monkeypatch.setattr(dataset_import, "inspect_dataset", _no_schema)
    monkeypatch.setattr(dataset_import, "TARGET_FILES", 6)
    stories: list[str | None] = [
        f"Once upon a time story {index} had a small red boat." for index in range(ROWS)
    ]
    stories[10], stories[11], stories[12] = "   ", None, stories[13]
    files = {}
    for part, rows in enumerate((stories[: ROWS // 2], stories[ROWS // 2 :])):
        path = tmp_path / f"hub-{part}.parquet"
        pq.write_table(pa.table({"text": rows, "label": [0] * len(rows)}), path)
        files[f"https://hub/{part}.parquet"] = path
    monkeypatch.setattr(dataset_import, "data_file_urls", lambda *args: [])
    monkeypatch.setattr(dataset_import, "parquet_urls", lambda *args: list(files))
    monkeypatch.setattr(
        dataset_import, "download", lambda url, path: path.write_bytes(files[url].read_bytes())
    )


def _no_schema(name):
    raise RuntimeError("offline")


def start(client, limit, start_row=0, bucket=None):
    bucket = bucket or client.post("/api/buckets", json={"name": "stories"}).json()
    response = client.post(
        f"/api/buckets/{bucket['id']}/import",
        json={
            "dataset": "someone/stories",
            "config": "default",
            "split": "train",
            "text_column": "text",
            "limit": limit,
            "start_row": start_row,
        },
    )
    assert response.status_code == 201, response.text
    assert jobs.run_pending() == 1
    return bucket, client.get(f"/api/jobs/{response.json()['id']}").json()


def test_big_import_reads_parquet_and_packs_rows_into_files(client, db, data_dir):
    bucket, job = start(client, ROWS)
    assert job["status"] == "completed", job
    progress = job["progress"]
    assert progress["processed"] == ROWS
    assert progress["skipped"] == 3 and progress["failed"] == 0
    assert progress["imported"] == ROWS - 3

    documents = list(
        db.scalars(select(Document).where(Document.bucket_id == uuid.UUID(bucket["id"])))
    )
    assert len(documents) == 6
    assert "rows 0 to" in sorted(d.source_note for d in documents)[0]
    text = "".join(
        (data_dir / "files" / document.text_uri).read_text(encoding="utf-8")
        for document in documents
    )
    assert "story 119999 had" in text and text.count("story 13 had") == 1
    assert not (data_dir / "imports" / job["id"]).exists()


def test_big_import_stops_at_its_limit(client, db):
    bucket, job = start(client, 70_000)
    assert job["status"] == "completed", job
    assert job["progress"]["processed"] == 70_000


def _all_text(db, data_dir, bucket):
    documents = db.scalars(select(Document).where(Document.bucket_id == uuid.UUID(bucket["id"])))
    return [
        (document, (data_dir / "files" / document.text_uri).read_text(encoding="utf-8"))
        for document in documents
    ]


def test_an_import_can_start_at_a_chosen_row(client, db, data_dir, monkeypatch):
    fetched = []
    real_download = dataset_import.download

    def counted(url, path):
        fetched.append(url)
        real_download(url, path)

    monkeypatch.setattr(dataset_import, "download", counted)
    bucket, job = start(client, 30_000, start_row=70_000)
    assert job["status"] == "completed", job
    assert job["progress"]["processed"] == 30_000
    read = _all_text(db, data_dir, bucket)
    text = "".join(words for _, words in read)
    assert "story 70000 had" in text and "story 99999 had" in text
    assert "story 69999 had" not in text and "story 100000 had" not in text
    assert "rows 70000 to" in sorted(document.source_note for document, _ in read)[0]
    assert fetched == ["https://hub/0.parquet", "https://hub/1.parquet"]

    # a file whose row count is known is skipped without a download
    fetched.clear()
    monkeypatch.setattr(dataset_import, "_row_count", lambda url: ROWS // 2)
    _, job = start(client, 5, start_row=ROWS // 2, bucket={"id": bucket["id"]})
    assert job["status"] == "completed", job
    assert fetched == ["https://hub/1.parquet"]


def test_the_next_part_of_a_dataset_brings_no_row_twice(client, db, data_dir):
    bucket, job = start(client, 60_000)
    assert job["status"] == "completed", job
    _, job = start(client, None, start_row=60_000, bucket=bucket)
    assert job["status"] == "completed", job
    assert job["progress"]["processed"] == ROWS - 60_000
    text = "".join(words for _, words in _all_text(db, data_dir, bucket))
    for index in (0, 59_999, 60_000, ROWS - 1):
        assert text.count(f"story {index} had") == 1, index


def test_a_start_row_past_the_end_says_so(client, db):
    _, job = start(client, 10, start_row=ROWS + 5)
    assert job["status"] == "failed", job
    assert "only has" in job["error"]


def test_a_small_import_keeps_one_row_per_file(client, db):
    bucket, job = start(client, 5)
    assert job["status"] == "completed", job
    documents = list(
        db.scalars(select(Document).where(Document.bucket_id == uuid.UUID(bucket["id"])))
    )
    assert len(documents) == 5


def test_no_parquet_copy_falls_back_to_rows_and_waits_when_told_to(client, monkeypatch):
    def no_copy(*args):
        raise dataset_import.NoParquetCopy("someone/stories")

    monkeypatch.setattr(dataset_import, "parquet_urls", no_copy)
    monkeypatch.setattr(dataset_import.time, "sleep", lambda seconds: None)
    observed = []
    report = dataset_import.report

    def capture(job_id, **values):
        observed.append(values)
        report(job_id, **values)

    monkeypatch.setattr(dataset_import, "report", capture)
    asked = []

    class Rows:
        def __init__(self, request, timeout):
            asked.append(request.full_url)
            if len(asked) == 1:
                raise dataset_import.urllib.error.HTTPError(
                    request.full_url, 429, "Too Many Requests", Message(), None
                )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"rows": [{"row_idx": 0, "row": {"text": "A short story."}}]}'

    monkeypatch.setattr(dataset_import.urllib.request, "urlopen", Rows)
    _, job = start(client, 1, start_row=40)
    assert job["status"] == "completed", job
    assert len(asked) == 2 and all("/rows?" in url and "offset=40&" in url for url in asked)
    scans = [step for step in observed if step["message"] == "Processing rows"]
    assert [step["completed"] for step in scans] == [0, 1]
    assert all(step["total"] == 0 for step in scans)
    assert any(step["phase"] == "backoff" for step in observed)


def test_rows_service_measures_the_rate_across_batches(client, monkeypatch):
    now = 100
    cursor = 40
    live = []
    real_report = dataset_import.report

    def no_copy(*args):
        raise dataset_import.NoParquetCopy()

    def rows(url, headers, on_backoff):
        nonlocal now, cursor
        assert f"offset={cursor}&" in url
        now += 2
        row = {"row_idx": cursor, "row": {"text": f"Story number {cursor}."}}
        cursor += 1
        return {"rows": [row], "num_rows_total": 43}

    def report(job_id, **values):
        real_report(job_id, **values)
        if values["message"] == "Fetching rows from Hugging Face":
            live.append(client.get(f"/api/jobs/{job_id}").json()["progress"])

    monkeypatch.setattr(dataset_import, "parquet_urls", no_copy)
    monkeypatch.setattr(dataset_import, "_rows", rows)
    monkeypatch.setattr(dataset_import, "report", report)
    monkeypatch.setattr(jobs, "time", lambda: now)
    _, job = start(client, 10, start_row=40)
    assert job["status"] == "completed", job
    assert job["progress"]["processed"] == job["progress"]["total"] == 3
    assert live[-1]["completed"] == 2
    assert live[-1]["eta_seconds"] == (3 - 2) / ((2 - 1) / 2)


def test_cancelled_big_import_leaves_no_download_behind(client, db, data_dir, monkeypatch):
    real_report = dataset_import.report

    def stop(job_id, **kwargs):
        if kwargs.get("completed", 0) >= 10_000:
            db.execute(update(Job).where(Job.id == job_id).values(cancel_requested=True))
            db.commit()
        real_report(job_id, **kwargs)

    monkeypatch.setattr(dataset_import, "report", stop)
    _, job = start(client, ROWS)
    assert job["status"] == "cancelled", job
    assert not (data_dir / "imports" / job["id"]).exists()


def test_each_data_file_is_closed_before_it_is_deleted(client, monkeypatch):
    import os
    from pathlib import Path

    real_unlink = Path.unlink
    still_open = []

    def careful_unlink(self, missing_ok=False):
        if self.suffix == ".parquet":
            for fd in os.listdir("/proc/self/fd"):
                try:
                    if os.readlink(f"/proc/self/fd/{fd}") == str(self):
                        still_open.append(self.name)
                except OSError:
                    pass
        real_unlink(self, missing_ok=missing_ok)

    if not Path("/proc/self/fd").is_dir():
        pytest.skip("needs /proc to see open files")
    monkeypatch.setattr(Path, "unlink", careful_unlink)
    _, job = start(client, ROWS)
    assert job["status"] == "completed", job
    assert still_open == []
