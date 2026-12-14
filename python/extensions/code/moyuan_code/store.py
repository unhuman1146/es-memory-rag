"""Durable task checkpoints and metadata-only request receipts."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .index import json_text
from .scheduler import Task

APPLICATION_ID = 0x4D594344
SCHEMA_VERSION = 1


class CheckpointConflict(RuntimeError):
    pass


class Store:
    def __init__(self, path: Path, scope: str):
        self.path = path
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            app = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if app == 0 and version == 0 and not db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' LIMIT 1"
            ).fetchone():
                db.execute("CREATE TABLE scope (id TEXT NOT NULL)")
                db.execute("INSERT INTO scope VALUES (?)", (scope,))
                db.execute("""CREATE TABLE tasks (
                    id TEXT PRIMARY KEY, revision INTEGER NOT NULL, state TEXT NOT NULL
                )""")
                db.execute("""CREATE TABLE receipts (
                    seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, status TEXT NOT NULL,
                    audit TEXT NOT NULL, failure TEXT
                )""")
                db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif app != APPLICATION_ID or version != SCHEMA_VERSION:
                raise ValueError("expected an ES-Mind Code checkpoint database")
            elif db.execute("SELECT id FROM scope").fetchone()[0] != scope:
                raise PermissionError("checkpoint database belongs to a different worktree or principal")
        with closing(self._open()) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("could not enable WAL for Code checkpoints")

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        try:
            db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            db.close()
            raise
        return db

    def save(self, task: Task, expected: int) -> int:
        body = json_text(asdict(task))
        with closing(self._open()) as db, db:
            if expected == 0:
                change = db.execute(
                    "INSERT INTO tasks VALUES (?, 1, ?) ON CONFLICT(id) DO NOTHING",
                    (task.task_id, body),
                )
            else:
                change = db.execute(
                    "UPDATE tasks SET revision=revision+1, state=? WHERE id=? AND revision=?",
                    (body, task.task_id, expected),
                )
            if change.rowcount != 1:
                raise CheckpointConflict(f"task checkpoint changed: {task.task_id}")
        return expected + 1

    def load(self, task_id: str) -> tuple[Task, int]:
        with closing(self._open()) as db:
            row = db.execute("SELECT state, revision FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        data = json.loads(row[0])
        for key in ("focus", "constraints", "progress", "source_symbols", "source_paths", "prefetch_paths"):
            data[key] = tuple(data.get(key, ()))
        return Task(**data), row[1]

    def prepare(self, request_id: str, audit: dict) -> None:
        with closing(self._open()) as db, db:
            db.execute("INSERT INTO receipts(id,status,audit) VALUES (?, 'prepared', ?)",
                       (request_id, json_text(audit)))

    def finish(self, request_id: str, status: str, failure: str | None = None) -> None:
        with closing(self._open()) as db, db:
            updated = db.execute(
                "UPDATE receipts SET status=?, failure=? WHERE id=? AND status='prepared'",
                (status, failure, request_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError("request receipt was already finalized")

    def previous(self, task_id: str | None = None) -> dict:
        query = "SELECT audit FROM receipts WHERE status='received'"
        params = ()
        if task_id is not None:
            query += " AND json_extract(audit, '$.task')=?"
            params = (task_id,)
        with closing(self._open()) as db:
            row = db.execute(query + " ORDER BY seq DESC LIMIT 1", params).fetchone()
        return json.loads(row[0]) if row else {}

    def audits(self) -> list[dict]:
        with closing(self._open()) as db:
            return [
                dict(json.loads(audit), request_id=request_id, status=status, failure=failure)
                for request_id, status, audit, failure in db.execute(
                    "SELECT id,status,audit,failure FROM receipts ORDER BY seq"
                )
            ]
