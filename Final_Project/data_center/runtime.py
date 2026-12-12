"""Coordinate the local dashboard's read connections with its synchronization process."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread

import duckdb

from .market import MarketReader

SYNC_SCRIPT = Path(__file__).with_name("sync_market.py")
DATABASE = SYNC_SCRIPT.parents[1] / "database" / "market.duckdb"


class SyncInProgress(RuntimeError):
    """The synchronization process has reserved the database."""


@dataclass(frozen=True)
class SyncStatus:
    """Browser-visible progress and generation of the last finished attempt."""

    running: bool = False
    generation: int = 0
    message: str = ""


class DataCenter:
    """Manage one local database and one concurrent sync job across browser tabs."""

    def __init__(self, database: Path) -> None:
        self.database = database.resolve()
        self._condition = Condition()
        self._readers = 0
        self._status = SyncStatus()

    @contextmanager
    def reader(self) -> Iterator[MarketReader]:
        """Yield a read-only market reader, closing it before allowing a writer.

        Returns:
            A context manager for a connection-scoped reader.

        Raises:
            SyncInProgress: If a sync has started waiting for exclusive access.
        """
        with self._condition:
            if self._status.running:
                raise SyncInProgress("同步进行中，完成后将自动刷新行情。")
            self._readers += 1

        try:
            with duckdb.connect(str(self.database), read_only=True) as connection:
                yield MarketReader(connection)
        finally:
            with self._condition:
                self._readers -= 1
                self._condition.notify_all()

    @property
    def status(self) -> SyncStatus:
        """Return an immutable snapshot of the current sync state."""
        with self._condition:
            return self._status

    def start_sync(self) -> None:
        """Schedule the existing CLI once, coalescing clicks while it is active."""
        with self._condition:
            if self._status.running:
                return
            self._status = SyncStatus(True, self._status.generation, "正在同步已收盘交易日…")
            Thread(target=self._run_sync, name="market-sync", daemon=True).start()

    def _run_sync(self) -> None:
        """Wait for active queries, run the project script and publish its outcome."""
        with self._condition:
            self._condition.wait_for(lambda: self._readers == 0)

        try:
            process = subprocess.run(
                [sys.executable, str(SYNC_SCRIPT), "--database", str(self.database)],
                capture_output=True,
                text=True,
                check=False,
            )
            if process.returncode == 0:
                message = process.stdout.strip().splitlines()[-1]
            else:
                detail = (process.stderr or process.stdout).strip().splitlines()
                reason = detail[-1] if detail else f"退出码 {process.returncode}"
                message = f"同步失败，可重试。{reason}"
        except (OSError, UnicodeError, IndexError) as error:
            message = f"同步结果读取失败：{error}"

        with self._condition:
            self._status = SyncStatus(False, self._status.generation + 1, message)
