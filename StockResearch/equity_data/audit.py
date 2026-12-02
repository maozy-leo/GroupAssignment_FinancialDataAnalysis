"""Reconcile independently distributed market observations without rewriting either source."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import json
from uuid import uuid4

import numpy as np
import pandas as pd

from .store import EquityStore
from .verification import QuoteArchive


@dataclass(frozen=True)
class Check:
    """Named rule with transparent tolerance, provenance, and measurement units."""

    key: str
    label: str
    kind: str
    observed: str
    reference: str
    unit: str
    absolute_tolerance: float
    relative_tolerance: float


CHECKS = (
    Check(
        "close",
        "不复权收盘价",
        "cross_source",
        "BaoStock 收盘价",
        "东方财富收盘价",
        "元/股",
        0.005,
        0.0,
    ),
    Check(
        "pb",
        "市净率 MRQ",
        "cross_source",
        "BaoStock PB",
        "东方财富 PB",
        "倍",
        0.001,
        0.005,
    ),
    Check(
        "turnover",
        "流通 A 股换手率",
        "mixed_source",
        "BaoStock 换手率",
        "BaoStock 成交股数 ÷ 东方财富流通 A 股 × 100",
        "百分点",
        0.002,
        0.005,
    ),
    Check(
        "total_shares",
        "总股本",
        "cross_source",
        "东方财富总股本",
        "腾讯总股本",
        "股",
        0,
        0,
    ),
    Check(
        "circulating_a_shares",
        "流通 A 股",
        "cross_source",
        "东方财富流通 A 股",
        "腾讯流通 A 股",
        "股",
        0,
        0,
    ),
    Check(
        "published_total_cap",
        "公开总市值",
        "cross_source",
        "东方财富总市值",
        "腾讯收盘总市值",
        "元",
        500000,
        0,
    ),
    Check(
        "published_circulating_cap",
        "公开流通市值",
        "cross_source",
        "东方财富流通 A 股市值",
        "腾讯收盘流通 A 股市值",
        "元",
        500000,
        0,
    ),
    Check(
        "total_market_cap",
        "总市值恒等式",
        "source_identity",
        "东方财富总市值",
        "东方财富总股本 × A 股收盘价",
        "元",
        1.0,
        1e-7,
    ),
    Check(
        "circulating_a_market_cap",
        "流通 A 股市值恒等式",
        "source_identity",
        "东方财富流通 A 股市值",
        "东方财富流通 A 股 × 收盘价",
        "元",
        1.0,
        1e-7,
    ),
)
CHECK_VERSION = 2

AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audits(id VARCHAR PRIMARY KEY, date DATE, created_at TIMESTAMPTZ, summary JSON);
CREATE TABLE IF NOT EXISTS audit_issues(
    id VARCHAR, field VARCHAR, symbol VARCHAR, status VARCHAR,
    observed DOUBLE, reference DOUBLE, delta DOUBLE, tolerance DOUBLE);
"""


def compare_day(observations: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Evaluate all rules against the entire dated roster, preserving reasons for missing coverage.

    Args:
        observations: Frame indexed by eligible stock code, including both providers' raw values.

    Returns:
        Rule summaries including coverage counts and a detail frame for every gap or difference.
    """
    reference_turn = (
        observations.volume.div(
            observations.circulating_a_shares.where(
                observations.circulating_a_shares.gt(0)
            )
        )
        * 100
    )
    pairs = [
        (observations.close, observations.source_close),
        (observations["baostock.pb_mrq"], observations.source_pb),
        (
            observations["baostock.turn"],
            reference_turn.where(observations.tradable.eq(True)),
        ),
        (observations.total_shares, observations.tencent_total_shares),
        (observations.circulating_a_shares, observations.tencent_circulating_a_shares),
        (observations.total_market_cap, observations.tencent_total_market_cap),
        (
            observations.circulating_a_market_cap,
            observations.tencent_circulating_a_market_cap,
        ),
        (
            observations.total_market_cap,
            observations.total_shares * observations.source_close,
        ),
        (
            observations.circulating_a_market_cap,
            observations.circulating_a_shares * observations.source_close,
        ),
    ]
    summaries = []
    issues = []
    for rule, (observed, reference) in zip(CHECKS, pairs, strict=True):
        tolerance = np.maximum(
            rule.absolute_tolerance, rule.relative_tolerance * reference.abs()
        )
        delta = observed - reference
        matched = delta.abs().le(tolerance)
        missing_observed, missing_reference = observed.isna(), reference.isna()
        status = np.select(
            [
                missing_observed & missing_reference,
                missing_observed,
                missing_reference,
                matched,
            ],
            ["missing_both", "missing_observed", "missing_reference", "matched"],
            default="difference",
        )
        details = pd.DataFrame(
            {
                "field": rule.key,
                "status": status,
                "observed": observed,
                "reference": reference,
                "delta": delta,
                "tolerance": tolerance,
            },
            index=observations.index,
        )
        counts = details.status.value_counts()
        measured = int(counts.get("matched", 0) + counts.get("difference", 0))
        summaries.append(
            asdict(rule)
            | {
                "eligible": len(details),
                "compared": measured,
                "matched": int(counts.get("matched", 0)),
                "differences": int(counts.get("difference", 0)),
                "unavailable": len(details) - measured,
            }
        )
        issues.append(details.loc[details.status.ne("matched")].reset_index())
    return summaries, pd.concat(issues, ignore_index=True)


class AuditLog:
    """Run cross-source and source-internal checks and retain the exact reported discrepancies."""

    def __init__(self, store: EquityStore) -> None:
        self.store = store
        self.quotes = QuoteArchive(store)
        with store.connect(write=True) as db:
            db.execute(AUDIT_SCHEMA)

    def run(self, day: str) -> dict:
        """Reconcile and atomically persist a dated audit, including unmatched equities.

        Args:
            day: ISO stock date already published in the equity store.

        Returns:
            Versioned immutable audit identifier, rule tolerances, per-rule coverage and counts.
        """
        day = date.fromisoformat(day).isoformat()
        receipt = self.store.receipt(day)
        if not receipt:
            raise ValueError(f"{day} 尚无已发布的股本与市值分区。")
        hub = self.store.hub
        roster = hub.symbols(day).set_index("symbol")
        if roster.empty:
            raise ValueError(f"{day} 缺少当日有效上市股票清单，无法核对覆盖。")
        bars = hub.bars(None, day, day).set_index("symbol")[
            ["close", "volume", "tradable"]
        ]
        keys = ["baostock.pb_mrq", "baostock.turn"]
        factors = hub.factors(
            None,
            day,
            day,
            keys,
        ).set_index("symbol")[keys]
        capital = (
            self.store.observations(day, day).set_index("symbol").drop(columns="date")
        )
        quotes = self.quotes.observations(day).set_index("symbol")
        inputs = roster.join([capital, bars, factors, quotes])
        # Nullable BIGINTs propagate pd.NA to comparisons; float NaN gives one explicit gap status.
        numeric = inputs.columns.difference(["name", "tradable"])
        inputs = inputs.astype({column: "float64" for column in numeric})
        checks, details = compare_day(inputs)

        audit_id = uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        summary = {
            "id": audit_id,
            "date": day,
            "created_at": created,
            "version": CHECK_VERSION,
            "expected": len(roster),
            "capital_rows": len(capital),
            "local_bar_rows": len(bars),
            "tencent_rows": len(quotes),
            "checks": checks,
        }
        with self.store.connect(write=True) as db:
            db.begin()
            db.execute(
                "INSERT INTO audits VALUES(?,?,?,?)",
                [audit_id, day, created, json.dumps(summary)],
            )
            if len(details):
                details["id"] = audit_id
                db.register("detail_rows", details)
                db.execute("INSERT INTO audit_issues BY NAME SELECT * FROM detail_rows")
            db.commit()
        return summary

    def latest(self, day: str) -> dict | None:
        """Return the most recent immutable audit for an ISO stock date if one exists."""
        day = date.fromisoformat(day).isoformat()
        with self.store.connect() as db:
            row = db.execute(
                "SELECT summary FROM audits WHERE date=? ORDER BY created_at DESC LIMIT 1",
                [day],
            ).fetchone()
        return json.loads(row[0]) if row else None

    def details(
        self,
        audit_id: str,
        status: str | None,
        limit: int,
        offset: int,
    ) -> dict:
        """Read a reproducible page of discrepancies or missing values from a saved audit.

        Args:
            audit_id: Immutable audit ID.
            status: Optional difference, missing_observed, missing_reference, or missing_both.
            limit: Page size from 1 to 1000.
            offset: Nonnegative offset into deterministic rule and stock order.

        Returns:
            Summary, total selected issues, and their page with native null values.
        """
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("limit 应在 1 至 1000 之间，offset 应非负。")
        if status and status not in {
            "difference",
            "missing_observed",
            "missing_reference",
            "missing_both",
        }:
            raise ValueError("未知的差异类型。")
        clause = " WHERE id=?" + (" AND status=?" if status else "")
        params = [audit_id, status] if status else [audit_id]
        with self.store.connect() as db:
            row = db.execute(
                "SELECT summary FROM audits WHERE id=?", [audit_id]
            ).fetchone()
            if not row:
                raise KeyError(audit_id)
            total = db.execute(
                "SELECT count(*) FROM audit_issues" + clause, params
            ).fetchone()[0]
            records = db.execute(
                "SELECT * EXCLUDE(id) FROM audit_issues"
                + clause
                + " ORDER BY field,symbol LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).df()
        return {
            "audit": json.loads(row[0]),
            "total": total,
            "limit": limit,
            "offset": offset,
            "issues": json.loads(
                records.to_json(orient="records", double_precision=15)
            ),
        }
