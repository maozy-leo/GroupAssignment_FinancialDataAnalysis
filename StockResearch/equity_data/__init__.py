"""Daily stock capital and source reconciliation."""

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from .source import SourceDenied
from .verification import QuoteArchive

from .store import EquityStore


def sync_latest(directory: Path | str, day: str) -> dict:
    """Synchronize one verified local market date and return its source coverage receipt.

    Args:
        directory: Active Quant Lab workspace path.
        day: Published Shanghai exchange session in ISO date format.

    Returns:
        Date, observed/expected stocks, and complete/partial/unpublished status.
    """
    store = EquityStore(directory)
    result = store.sync_day(day, retry_partial=True)
    if date.fromisoformat(day) >= datetime.now(
        ZoneInfo("Asia/Shanghai")
    ).date() - timedelta(days=7):
        try:
            result["verification_snapshot"] = QuoteArchive(store).capture(day)
        except (requests.RequestException, SourceDenied, ValueError) as error:
            result["verification_snapshot"] = {
                "date": day,
                "state": "unavailable",
                "error": str(error),
            }
    return result
