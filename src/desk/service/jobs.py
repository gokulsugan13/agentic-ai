"""Stateless background job queue & checkpointed multi-worker execution (Challenge 15)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from desk.service.tenant import IdentityContext


class DurableJobQueue:
    """SQLite/Postgres-ready job queue with worker lease recovery so long jobs survive worker restarts."""

    def __init__(self, db_path: Path, sandbox_root: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sandbox_root = sandbox_root
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    checkpoint_step INTEGER NOT NULL DEFAULT 0,
                    total_steps INTEGER NOT NULL DEFAULT 4,
                    worker_id TEXT,
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    ts TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _now(self) -> str:
        return dt.datetime.now(dt.timezone.utc).isoformat()

    def _emit_event(self, conn: sqlite3.Connection, job_id: str, event_type: str, detail: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO job_events (job_id, event_type, detail_json, ts) VALUES (?, ?, ?, ?)",
            (job_id, event_type, json.dumps(detail), self._now()),
        )

    def submit(self, identity: IdentityContext, task_type: str, payload: dict[str, Any], total_steps: int = 4) -> str:
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        now = self._now()
        # Provision per-session sandbox folder
        (self.sandbox_root / job_id).mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, 'QUEUED', 0, ?, NULL, NULL, ?, ?)",
                (job_id, identity.tenant_id, identity.user_id, task_type, json.dumps(payload), total_steps, now, now),
            )
            self._emit_event(conn, job_id, "queued", {"tenant_id": identity.tenant_id, "task_type": task_type})
            conn.commit()
        return job_id

    def get_job(self, job_id: str, *, tenant_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        if tenant_id and row["tenant_id"] != tenant_id:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        d["result"] = json.loads(d.pop("result_json")) if d["result_json"] else None
        return d

    def get_events(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event_type, detail_json, ts FROM job_events WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
        return [{"event": r["event_type"], "detail": json.loads(r["detail_json"]), "ts": r["ts"]} for r in rows]

    def requeue_orphaned_jobs(self) -> int:
        """Called when a worker restarts: moves in-progress RUNNING jobs back to QUEUED from last checkpoint."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'QUEUED', worker_id = NULL, updated_at = ? WHERE status = 'RUNNING'",
                (self._now(),),
            )
            conn.commit()
            return cur.rowcount

    def process_one(
        self,
        worker_id: str,
        *,
        crash_at_step: int | None = None,
        step_sleep_s: float = 0.01,
    ) -> str | None:
        """Claim one QUEUED job atomically and advance it step-by-step with checkpoints."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT job_id, checkpoint_step, total_steps, task_type, payload_json, tenant_id FROM jobs WHERE status = 'QUEUED' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            job_id = row["job_id"]
            conn.execute(
                "UPDATE jobs SET status = 'RUNNING', worker_id = ?, updated_at = ? WHERE job_id = ?",
                (worker_id, self._now(), job_id),
            )
            self._emit_event(conn, job_id, "claimed", {"worker_id": worker_id, "resume_from_step": row["checkpoint_step"]})
            conn.commit()

        start_step = int(row["checkpoint_step"])
        total_steps = int(row["total_steps"])

        for step in range(start_step + 1, total_steps + 1):
            time.sleep(step_sleep_s)
            if crash_at_step is not None and step == crash_at_step:
                # Worker dies abruptly mid-job without marking COMPLETED!
                raise RuntimeError(f"Simulated worker crash ({worker_id}) at step {step}")
            with self._lock, self._connect() as conn:
                conn.execute(
                    "UPDATE jobs SET checkpoint_step = ?, updated_at = ? WHERE job_id = ?",
                    (step, self._now(), job_id),
                )
                self._emit_event(conn, job_id, "step_checkpoint", {"worker_id": worker_id, "step": step})
                conn.commit()

        final_res = {
            "job_id": job_id,
            "tenant_id": row["tenant_id"],
            "task_type": row["task_type"],
            "completed_steps": total_steps,
            "completed_by": worker_id,
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'COMPLETED', result_json = ?, updated_at = ? WHERE job_id = ?",
                (json.dumps(final_res), self._now(), job_id),
            )
            self._emit_event(conn, job_id, "completed", final_res)
            conn.commit()
        return job_id
