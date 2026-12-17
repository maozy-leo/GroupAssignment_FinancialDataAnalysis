"""Durable local run records and content-addressed Parquet artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import duckdb
import pandas as pd


DEFAULT_HOME = Path(__file__).resolve().parents[1] / "runtime" / "research"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class Workspace:
    """Store run metadata in SQLite and atomically publish checked result tables."""

    def __init__(self, home: Path = DEFAULT_HOME) -> None:
        self.objects = home / "objects"
        self.objects.mkdir(exist_ok=True, parents=True)
        self.database = home / "runs.sqlite3"
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, record TEXT NOT NULL)"
            )
            pending = connection.execute(
                "SELECT record FROM runs WHERE json_extract(record, '$.status') "
                "IN ('queued', 'running')"
            ).fetchall()
            for (raw,) in pending:
                state = json.loads(raw)
                if not _alive(state["owner"]):
                    state["status"] = "failed"
                    state["error"] = "执行进程已结束，可用原参数重试"
                    connection.execute(
                        "UPDATE runs SET record=? WHERE id=?",
                        (json.dumps(state), state["run_id"]),
                    )


    def save(self, record: dict) -> None:
        """Checkpoint a run without updating any other experiment.

        Args:
            record: JSON-safe run including committed artifact references.

        Returns:
            None. The checkpoint is visible after transaction commit.
        """
        raw = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "INSERT INTO runs VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET record = excluded.record",
                (record["run_id"], raw),
            )


    def get(self, run_id: str) -> dict:
        """Load one persisted run.

        Args:
            run_id: Opaque experiment identifier.

        Returns:
            The record or a clear lookup error.
        """
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute("SELECT record FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise ValueError("没有找到指定的研究记录")
        return json.loads(row[0])


    def history(self, limit: int = 20) -> list[dict]:
        """Read recent runs in reverse order of submission.

        Args:
            limit: Maximum number of records, between 1 and 200.

        Returns:
            Independent copies of the stored records.
        """
        if not 1 <= limit <= 200:
            raise ValueError("limit 应在 1 到 200 之间")
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                "SELECT record FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]


    def publish(self, tables: dict[str, pd.DataFrame]) -> dict:
        """Write immutable artifacts before publishing their references.

        Args:
            tables: Named task tables, each [observations, fields].

        Returns:
            Manifest keyed by table name. Files with identical bytes share an ID.
        """
        manifest: dict = {}
        with duckdb.connect() as connection:
            for name, frame in tables.items():
                temporary = self.objects / f"{uuid4().hex}.part"
                try:
                    connection.from_df(frame).write_parquet(str(temporary))
                    digest = _digest(temporary)
                    path = self.objects / f"{digest}.parquet"
                    temporary.replace(path)
                    manifest[name] = {
                        "sha256": digest,
                        "rows": len(frame),
                        "columns": list(frame.columns),
                    }
                finally:
                    temporary.unlink(missing_ok=True)
        return manifest


    def read(self, reference: dict) -> pd.DataFrame:
        """Verify the persisted digest before using an artifact.

        Args:
            reference: An entry from a saved task's artifact manifest.

        Returns:
            The original table [observations, fields] in its saved order.
        """
        digest = reference["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("无效的研究产物引用")
        path = self.objects / f"{digest}.parquet"
        if not path.is_file() or _digest(path) != digest:
            raise ValueError("研究产物不存在或校验失败，请重新执行")
        with duckdb.connect() as connection:
            return connection.read_parquet(str(path)).df()
