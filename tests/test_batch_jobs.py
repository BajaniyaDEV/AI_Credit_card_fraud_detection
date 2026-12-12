from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO

from fastapi.testclient import TestClient

from backend.database import (
	BATCH_COMPLETED,
	BATCH_FAILED,
	BATCH_PROCESSING,
	BATCH_QUEUED,
	INTERRUPTED_JOB_MESSAGE,
	BatchJob,
	SessionLocal,
)
from backend.main import _resolve_stored_path, app
from src.schemas import RAW_TRANSACTION_COLUMNS


VALID_CSV = (",".join(RAW_TRANSACTION_COLUMNS) + "\n" + "\n".join(",".join(["0"] * len(RAW_TRANSACTION_COLUMNS)) for _ in range(3)) + "\n").encode()


def _create_job(client: TestClient) -> str:
	created = client.post("/predict/batch/jobs", files={"file": ("batch.csv", BytesIO(VALID_CSV), "text/csv")})
	assert created.status_code == 202, created.text
	return created.json()["job_id"]


def test_batch_job_metadata_is_stored_in_the_database() -> None:
	with TestClient(app) as client:
		job_id = _create_job(client)
		status = client.get(f"/predict/batch/jobs/{job_id}").json()

	with SessionLocal() as session:
		job = session.get(BatchJob, job_id)

	assert status["status"] == BATCH_COMPLETED
	assert status["total"] == status["processed"] == 3
	assert status["download_url"] == f"/predict/batch/jobs/{job_id}/download"
	assert job is not None
	assert (job.status, job.total_rows, job.processed_rows) == (BATCH_COMPLETED, 3, 3)
	assert job.created_at is not None and job.finished_at is not None
	assert job.output_path and _resolve_stored_path(job.output_path).name == f"{job_id}.csv"
	assert _resolve_stored_path(job.output_path).is_file()


def test_completed_job_is_still_downloadable_after_a_restart() -> None:
	with TestClient(app) as client:
		job_id = _create_job(client)

	# A new TestClient runs the startup hook again, like a restarted API process.
	with TestClient(app) as restarted:
		status = restarted.get(f"/predict/batch/jobs/{job_id}")
		download = restarted.get(f"/predict/batch/jobs/{job_id}/download")

	assert status.json()["status"] == BATCH_COMPLETED
	assert download.status_code == 200
	assert download.text.splitlines()[0].startswith("transaction_id,prediction,fraud_probability")
	assert len(download.text.strip().splitlines()) == 4


def test_jobs_running_during_a_restart_are_marked_failed() -> None:
	with SessionLocal() as session:
		session.add_all(
			[
				BatchJob(id="interrupted01", filename="a.csv", status=BATCH_PROCESSING, total_rows=10, processed_rows=5),
				BatchJob(id="interrupted02", filename="b.csv", status=BATCH_QUEUED, total_rows=10),
				BatchJob(
					id="finished0001",
					filename="c.csv",
					status=BATCH_COMPLETED,
					total_rows=1,
					processed_rows=1,
					finished_at=datetime.now(UTC),
				),
			]
		)
		session.commit()

	with TestClient(app) as client:
		running = client.get("/predict/batch/jobs/interrupted01").json()
		queued = client.get("/predict/batch/jobs/interrupted02").json()
		finished = client.get("/predict/batch/jobs/finished0001").json()
		download = client.get("/predict/batch/jobs/interrupted01/download")

	assert running["status"] == queued["status"] == BATCH_FAILED
	assert running["error"] == INTERRUPTED_JOB_MESSAGE
	assert running["finished_at"] is not None
	assert running["processed"] == 5
	assert finished["status"] == BATCH_COMPLETED
	assert download.status_code == 409


def test_unknown_job_and_missing_result_file() -> None:
	with TestClient(app) as client:
		job_id = _create_job(client)
		with SessionLocal() as session:
			_resolve_stored_path(session.get(BatchJob, job_id).output_path).unlink()
		missing_file = client.get(f"/predict/batch/jobs/{job_id}/download")
		unknown = client.get("/predict/batch/jobs/doesnotexist")

	assert missing_file.status_code == 410
	assert unknown.status_code == 404
