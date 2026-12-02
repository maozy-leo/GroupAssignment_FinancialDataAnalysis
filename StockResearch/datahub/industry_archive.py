"""Resumable, single-owner monthly industry archive with a physical integrity report."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from time import sleep
from typing import TYPE_CHECKING

from ..provider_session import ProviderError
from ..universe import write_universe
from .provider import is_transient_error
from .storage import _digest

if TYPE_CHECKING:
    from .hub import DataHub


def archive_summary(hub: DataHub) -> dict:
    """Read the last atomic progress summary without scanning stock or industry tables."""
    path = hub.side.directory / "sector-history.json"
    if not path.exists():
        return {}
    status = json.loads(path.read_text())
    if status["state"] in {"running", "retrying"}:
        with (hub.side.directory / "sector-history.lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return status
            status["state"] = "interrupted"
    return status


def _physical_report(
    hub: DataHub,
    start: str,
    end: str,
    targets: list[str],
) -> dict:
    """Recompute each persisted classification digest in one-vintage memory batches."""
    report = hub.sector_coverage(start, end)
    evidence = []
    invalid = list(report["invalid"])
    with hub.side.connection() as db:
        for day in targets:
            recorded = db.execute(
                "SELECT digest FROM sector_vintages WHERE as_of=?", [day]
            ).fetchone()
            if not recorded:
                continue
            rows = db.execute(
                """SELECT as_of::VARCHAR AS as_of,date::VARCHAR AS date,symbol,industry,classification
                FROM industries WHERE as_of=? ORDER BY symbol""",
                [day],
            ).df()
            actual = _digest([rows])
            if actual != recorded[0]:
                invalid.append(day)
            evidence.append(
                {
                    "as_of": day,
                    "source_date_min": rows.date.min(),
                    "source_date_max": rows.date.max(),
                    "rows": len(rows),
                    "content_sha256": actual,
                }
            )
    report["invalid"] = sorted(set(invalid))
    report["verified"] = report["required"] - len(report["missing"]) - len(report["invalid"])
    report["complete"] = report["complete"] and not invalid
    report["source"] = "BaoStock query_stock_industry(date=as_of)"
    report["vintages"] = evidence
    return report


def acquire(
    hub: DataHub,
    start: str,
    end: str,
    targets: list[str],
) -> dict:
    """Download fixed historical as-ofs, resume interrupted observations, then verify the result.

    Args:
        hub: Local frozen and incremental stores.
        start: Inclusive start of the requested archival scope.
        end: Fixed observation cutoff, never changed during retries.
        targets: Sorted trading dates from the already verified exchange calendar.

    Returns:
        Final sector coverage audit and source digests.
    """
    directory = hub.side.directory
    with (directory / "sector-history.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("行业归档已有运行实例。") from error
        with hub.side.connection() as db:
            saved = {
                r[0] for r in db.execute("SELECT as_of::VARCHAR FROM sector_vintages").fetchall()
            }
        completed = set(targets) & saved
        priority = {targets[0], targets[len(targets) // 2], targets[-1]}
        queue = [
            d
            for d in [*sorted(priority), *(d for d in targets if d not in priority)]
            if d not in completed
        ]
        state = {
            "state": "running",
            "start": start,
            "end": end,
            "pid": os.getpid(),
            "required": len(targets),
            "verified": len(completed),
            "error": None,
            "source": "BaoStock query_stock_industry(date=as_of)",
        }

        def record(stage: str, error: str | None = None) -> None:
            state.update(
                state=stage,
                error=error,
                updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            write_universe(state, directory / "sector-history.json")

        record("running")
        try:
            for day in queue:
                delay = 60
                while True:
                    state["as_of"] = day
                    record("running")
                    try:
                        hub.sync_sectors(day)
                        break
                    except ProviderError as error:
                        if not is_transient_error(str(error)):
                            raise
                        record("retrying", str(error))
                        sleep(delay)
                        delay = min(600, delay * 2)
                completed.add(day)
                state["verified"] = len(completed)
                record("running")
            report = _physical_report(
                hub,
                start,
                end,
                targets,
            )
            state["verified"] = report["verified"]
            write_universe(report, directory / "sector-audit.json")
            if not report["complete"]:
                raise ValueError("行业归档的证券数量、来源日期或内容指纹未通过审计。")
            record("complete")
            return report
        except Exception as error:
            record("failed", str(error))
            raise
