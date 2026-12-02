"""Finish one initialized full-market warehouse and atomically publish its physical audit."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from StockResearch.feeds.provider_session import ProviderError
from StockResearch.feeds.universe import write_universe
from StockResearch.storage.warehouse import MarketWarehouse
from StockResearch.storage.warehouse_access import DEFAULT_DIRECTORY, _manifest, audit_warehouse


_ACCESS_DENIED = re.compile(
    r"100010(?:02|04|05|06|07|08|09|11)|供应商拒绝|黑名单|权限不足|并发限制|"
    r"权限拒绝|访问受限|账号封禁|blacklist|access denied|forbidden|permission denied",
    re.IGNORECASE,
)
_TRANSIENT = re.compile(
    r"10001001|1000200[1-8]|超时|未登录|会话已失效|登录失败|网络|连接|"
    r"timeout|timed out|socket|connection|broken pipe|temporary failure",
    re.IGNORECASE,
)


class BackfillBusy(RuntimeError):
    """Another supervisor owns this warehouse."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(message: str) -> None:
    print(f"[{_now()}] {message}", file=sys.stderr, flush=True)


def _wait_for_sync(warehouse: MarketWarehouse) -> dict:
    """Wait out any current writer and read its committed progress while holding a shared lease.

    Args:
        warehouse: Initialized historical stock database.

    Returns:
        Durable queue state after any external download completed, failed, or exited.
    """
    with (warehouse.directory / "sync.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            _log("正在等待已运行的下载进程释放 sync.lock。")
            fcntl.flock(lock, fcntl.LOCK_SH)
        return warehouse.status()


def _current_stop(warehouse: MarketWarehouse, status: dict) -> dict | None:
    """Recognize a provider stop unless a later network publication supersedes it.

    Args:
        warehouse: Durable source of timestamped successful stock commits.
        status: Last queue state observed after waiting for its lease.

    Returns:
        Timestamp and message, or None if a later real network commit superseded it.
        A local snapshot import can finish during a ban, so it cannot clear a provider stop.
    """
    stop = status.get("last_provider_stop")
    if not stop:
        return None
    with warehouse._connection() as db:
        resumed = db.execute(
            """SELECT EXISTS (
                   SELECT 1 FROM jobs WHERE status='complete' AND updated_at > ?::TIMESTAMPTZ
                   AND NOT coalesce(json_exists(listing, '$.snapshot_source'), false)
               )""",
            [stop["at"]],
        ).fetchone()[0]
    return None if resumed else stop


@dataclass
class BackfillRun:
    """Bound retries and record what happened during this single supervisor invocation."""

    warehouse: MarketWarehouse
    batch_size: int = 8
    max_retries: int = 3
    retry_delay: float = 60.0
    started_at: str = field(default_factory=_now, init=False)
    attempts: int = field(default=0, init=False)
    retries: list[dict] = field(default_factory=list, init=False)
    previous_data_errors: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.batch_size <= 64:
            raise ValueError(f"batch_size 应在 1..64 范围内，实际为 {self.batch_size}。")
        if not 0 <= self.max_retries <= 20 or not 0 <= self.retry_delay <= 3600:
            raise ValueError("max_retries 应在 0..20、retry_delay 应在 0..3600 秒范围内。")

    def _retry(self, reason: str) -> bool:
        if len(self.retries) >= self.max_retries:
            return False
        delay = min(self.retry_delay * 2 ** len(self.retries), 3600)
        self.retries.append({"at": _now(), "reason": reason, "delay_seconds": delay})
        _log(f"{reason}；{delay:g} 秒后重试。")
        time.sleep(delay)
        return True

    def _drain(self) -> str:
        """Finish pending partitions or return the reason a bounded, unattended run must stop."""
        last_handled_stop = None
        while True:
            status = _wait_for_sync(self.warehouse)
            if not status["pending"] and not status["failed"]:
                return "没有待下载股票，核对物理表。"
            stop = _current_stop(self.warehouse, status)
            if stop and stop != last_handled_stop:
                message = stop["message"]
                if _ACCESS_DENIED.search(message) or not _TRANSIENT.search(message):
                    return message
                if not self._retry(message):
                    return f"达到重试上限。{message}"
                last_handled_stop = stop
                continue

            self.attempts += 1
            _log(f"继续下载，已完成 {status['complete']}/{status['total']} 只。")
            try:
                status = self.warehouse.sync(batch_size=self.batch_size, workers=1)
            except ValueError as error:
                # A manual sync may win the handoff after our shared lease is released.
                if isinstance(error.__cause__, BlockingIOError):
                    self.attempts -= 1
                    continue
                message = str(error)
                if isinstance(error, ProviderError) and not _ACCESS_DENIED.search(message):
                    if _TRANSIENT.search(message) and self._retry(message):
                        # Do not charge the persistent record for this same exception twice.
                        recorded = self.warehouse.status().get("last_provider_stop")
                        if recorded and recorded["message"] == message:
                            last_handled_stop = recorded
                        continue
                return message

            if not status["pending"] and not status["failed"]:
                return "下载队列已完成，核对物理表。"
            errors = status["errors"]
            for symbol, detail in errors.items():
                if _ACCESS_DENIED.search(detail):
                    return f"{symbol} 被供应商拒绝：{detail}"
            data_errors = {code: msg for code, msg in errors.items() if not _TRANSIENT.search(msg)}
            repeated = [
                code
                for code, msg in data_errors.items()
                if self.previous_data_errors.get(code) == msg
            ]
            if repeated:
                code = sorted(repeated)[0]
                return f"{code} 连续两次发生相同数据错误：{data_errors[code]}"
            self.previous_data_errors = data_errors
            detail = next(iter(errors.items()), None)
            reason = f"剩余 {status['pending']} 只待下载、{status['failed']} 只失败"
            if detail:
                reason += f"，示例 {detail[0]}：{detail[1]}"
            if not self._retry(reason):
                return f"达到重试上限。{reason}"

    def finish(self) -> dict[str, Any]:
        """Resume validated work, independently audit committed tables and publish one JSON result.

        Returns:
            Audit fields including verified and run diagnostics. Network and data errors leave
            committed partitions available; a later invocation reads the durable job ledger.
        """
        manifest = None
        report = {"verified": False}
        try:
            manifest = _manifest(self.warehouse.directory / "universe.json")
            reason = self._drain()
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
        if manifest is not None:
            try:
                report = audit_warehouse(self.warehouse, manifest)
            except Exception as error:
                report["audit_error"] = f"{type(error).__name__}: {error}"
        report["backfill"] = {
            "started_at": self.started_at,
            "finished_at": _now(),
            "sync_attempts": self.attempts,
            "retries": self.retries,
            "reason": reason,
        }
        try:
            report["backfill"]["status"] = self.warehouse.status()
        except Exception as error:
            report["backfill"]["status_error"] = f"{type(error).__name__}: {error}"
        write_universe(report, self.warehouse.directory / "audit.json")
        return report


def run_backfill(
    directory: Path,
    batch_size: int = 8,
    max_retries: int = 3,
    retry_delay: float = 60.0,
) -> dict[str, Any]:
    """Wait for an external sync, resume pending work, and prove coverage once.

    Args:
        directory: Initialized directory with market.duckdb and fingerprinted universe.json.
        batch_size: Stocks submitted to each single-connection SDK batch (1 to 64).
        max_retries: Maximum backup attempts after recoverable errors.
        retry_delay: Initial backoff in seconds; doubled on each retry, up to one hour.

    Returns:
        Full audit report, saved atomically as audit.json even for an incomplete warehouse.

    Raises:
        BackfillBusy: A supervisor already owns the directory.
        ValueError: The directory is uninitialized or retry settings are invalid.
    """
    if not (directory / "market.duckdb").is_file():
        raise ValueError(f"未找到 {directory / 'market.duckdb'}，请先初始化历史股票仓库。")
    with (directory / "backfill.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BackfillBusy(f"{directory} 已有收尾进程。") from error
        return BackfillRun(
            MarketWarehouse(directory),
            batch_size,
            max_retries,
            retry_delay,
        ).finish()


def main() -> None:
    """Run one supervisor and require positive physical verification for exit code zero."""
    parser = argparse.ArgumentParser(description="接手股票仓库下载，完成后保存物理审计结果并退出。")
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=60.0)
    options = parser.parse_args()
    try:
        report = run_backfill(
            options.directory,
            options.batch_size,
            options.max_retries,
            options.retry_delay,
        )
    except BackfillBusy as error:
        parser.exit(3, f"{error}\n")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
