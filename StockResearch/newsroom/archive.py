"""Immutable timestamped news snapshots in the local Quant Lab workspace."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def fingerprint(values: object) -> str:
    """Compute a stable fingerprint of normalized JSON-compatible evidence."""
    raw = json.dumps(
        values,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256(raw.encode()).hexdigest()


class NewsArchive:
    """Store one completed observation atomically; historical scores start at observation time."""

    def __init__(self, workspace: Path) -> None:
        self.directory = Path(workspace) / "newsroom"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "observations.sqlite3"
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reports(
                  id TEXT PRIMARY KEY,scope TEXT NOT NULL,available_at TEXT NOT NULL,
                  profile TEXT NOT NULL,document TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS timeline ON reports(scope,available_at DESC);
            """)

    def connect(self) -> sqlite3.Connection:
        """Open a short-lived connection with a bounded writer timeout."""
        return sqlite3.connect(self.database, timeout=15, isolation_level=None)

    def save(self, report: dict) -> dict:
        """Atomically publish a snapshot and return its first-observed version on retry.

        Args:
            report: Completed evidence/assessment with content ID and timestamp.

        Returns:
            Stored immutable report with its original availability timestamp.
        """
        with closing(self.connect()) as db:
            db.execute(
                "INSERT OR IGNORE INTO reports VALUES(?,?,?,?,?)",
                [
                    report["id"],
                    report["scope"],
                    report["available_at"],
                    report["profile"],
                    json.dumps(report, ensure_ascii=False, allow_nan=False),
                ],
            )
        return self.get(report["id"])

    def get(self, identifier: str) -> dict:
        """Read the immutable evidence and model assessment identified by a report ID."""
        with closing(self.connect()) as db:
            row = db.execute("SELECT document FROM reports WHERE id=?", [identifier]).fetchone()
        if not row:
            raise ValueError("找不到指定舆情快照。")
        return json.loads(row[0])

    def history(
        self,
        scope: str,
        limit: int = 40,
        profile: str | None = None,
    ) -> list[dict]:
        """Read recent snapshots for a stock or for the market in reverse availability order."""
        if not 1 <= limit <= 100:
            raise ValueError("limit 应为 1 至 100。")
        with closing(self.connect()) as db:
            records = db.execute(
                """SELECT document FROM reports WHERE scope=? AND (? IS NULL OR profile=?)
                   ORDER BY available_at DESC,id DESC LIMIT ?""",
                [scope, profile, profile, limit],
            ).fetchall()
        return [json.loads(row[0]) for row in records]

    def factor_reports(self, profile: str) -> list[dict]:
        """Select the latest fully sourced, classified sample per stock and Shanghai decision date."""
        with closing(self.connect()) as db:
            rows = db.execute(
                """
                SELECT id,scope,available_at,balance,events FROM (
                  SELECT id,scope,available_at,
                    json_extract(document,'$.metrics.balance') AS balance,
                    json_extract(document,'$.metrics.events') AS events,
                    row_number() OVER(
                      PARTITION BY scope,substr(available_at,1,10) ORDER BY available_at DESC,id DESC
                    ) AS rank FROM reports WHERE profile=? AND scope!='market'
                    AND json_extract(document,'$.metrics.relevant')>0
                    AND json_extract(document,'$.complete_sources')=1
                ) WHERE rank=1 ORDER BY available_at,scope
            """,
                [profile],
            ).fetchall()
        return [
            {
                "id": identifier,
                "scope": scope,
                "available_at": available_at,
                "metrics": {"balance": balance, "events": events},
            }
            for identifier, scope, available_at, balance, events in rows
        ]
