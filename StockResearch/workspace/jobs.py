"""Run long local UI operations in independently recoverable worker processes."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


OPERATIONS = {"sync_market_day", "backfill_history", "factor_backtest", "portfolio_backtest", "sync_library_factors", "newsroom_refresh"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorkspaceJobs:
    """Persist job ownership, parameters, outcome and errors across page reloads."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory).resolve()
        self.database = self.directory / "jobs.sqlite3"
        with closing(self._connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, operation TEXT NOT NULL, payload TEXT NOT NULL,
                status TEXT NOT NULL, pid INTEGER, created_at TEXT NOT NULL,
                finished_at TEXT, result TEXT, error TEXT)""")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=25, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    def submit(self, operation: str, payload: dict) -> dict:
        """Start one worker for a request or return its identical running job.

        Args:
            operation: A registered operation name.
            payload: JSON-serializable, operation-specific parameters.

        Returns:
            Job ID, status and timestamps for polling. Completed jobs can be rerun.
        """
        if operation not in OPERATIONS or not isinstance(payload, dict):
            raise ValueError("未知后台操作或参数格式错误。")
        encoded = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM jobs WHERE operation=? AND payload=? AND status='running'",
                (operation, encoded),
            ).fetchall()
            for row in existing:
                if self._alive(row["pid"]):
                    db.commit()
                    return self.get(row["id"])
                self._mark_lost(db, row["id"])

            identifier = uuid.uuid4().hex
            # The child waits on the write lease before reading its committed request.
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "StockResearch.workspace.jobs",
                    str(self.directory),
                    identifier,
                ],
                cwd=Path(__file__).resolve().parents[2],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            db.execute(
                "INSERT INTO jobs(id,operation,payload,status,pid,created_at) VALUES (?,?,?,'running',?,?)",
                (identifier, operation, encoded, worker.pid, _now()),
            )
            db.commit()
        return self.get(identifier)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return False
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    @staticmethod
    def _mark_lost(connection: sqlite3.Connection, identifier: str) -> None:
        connection.execute(
            "UPDATE jobs SET status='failed',error=?,finished_at=? WHERE id=? AND status='running'",
            ("后台进程已退出。已提交的数据可继续使用。", _now(), identifier),
        )

    def get(self, identifier: str) -> dict:
        """Read one job from the durable journal and detect terminated workers.

        Args:
            identifier: Job ID returned by submit.

        Returns:
            Public state and the operation result or its failure details.
        """
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise ValueError("找不到该后台任务。")
            if row["status"] == "running" and not self._alive(row["pid"]):
                self._mark_lost(db, identifier)
                row = db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
        return {
            key: row[key]
            for key in ("id", "operation", "status", "created_at", "finished_at", "error")
        } | {
            "result": json.loads(row["result"]) if row["result"] else None,
        }

    def latest(self, operation: str) -> dict | None:
        """Return the last job for a registered operation when reopening its page."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id FROM jobs WHERE operation=? ORDER BY rowid DESC LIMIT 1", (operation,)
            ).fetchone()
        return self.get(row[0]) if row else None

    def execute(self, identifier: str) -> None:
        """Execute a registered request in the child owning its PID.

        Args:
            identifier: Job ID allocated by the parent request handler.
        """
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
            db.commit()
            if row is None or row["pid"] != os.getpid() or row["status"] != "running":
                return
            try:
                payload = json.loads(row["payload"])
                if row["operation"] == "sync_market_day":
                    from ..datahub import DataHub

                    include_capital = payload.pop("include_capital", not payload.get("as_of"))
                    result = DataHub(self.directory).sync_latest(**payload)
                    if include_capital and result.get("date") and result.get("observed"):
                        from ..equity_data import sync_latest

                        try:
                            result["equity_capital"] = sync_latest(self.directory, result["date"])
                        except Exception as error:
                            # Prices already have an atomic publication independent of this provider.
                            result["equity_capital"] = {"state": "failed", "error": str(error)}
                elif row["operation"] == "backfill_history":
                    from ..storage.warehouse_backfill import run_backfill

                    report = run_backfill(self.directory / "warehouse", max_retries=16)
                    if not report["verified"]:
                        raise ValueError(report["backfill"]["reason"])
                    result = {"verified": True, "symbols": report["verified_symbols"]}
                elif row["operation"] == "newsroom_refresh":
                    from ..newsroom.desk import NewsDesk
                    from ..service import ResearchService

                    result = NewsDesk(ResearchService(self.directory)).refresh(**payload)
                elif row["operation"] == "sync_library_factors":
                    from ..service import ResearchService

                    library = ResearchService(self.directory).factors.library
                    result = {"revisions": library.sync(**payload)}
                elif row["operation"] == "portfolio_backtest":
                    from ..backtesting.portfolio import run_portfolio_backtest
                    from ..service import ResearchService

                    result = run_portfolio_backtest(ResearchService(self.directory), payload)
                else:
                    from ..backtesting.lab import run_factor_backtest
                    from ..service import ResearchService

                    result = run_factor_backtest(ResearchService(self.directory), payload)
                outcome = json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=str,
                )
                db.execute(
                    "UPDATE jobs SET status='completed',result=?,finished_at=? WHERE id=?",
                    (outcome, _now(), identifier),
                )
            except Exception as error:
                db.execute(
                    "UPDATE jobs SET status='failed',error=?,finished_at=? WHERE id=?",
                    (str(error), _now(), identifier),
                )


if __name__ == "__main__":
    WorkspaceJobs(Path(sys.argv[1])).execute(sys.argv[2])
