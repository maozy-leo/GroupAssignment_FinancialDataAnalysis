"""Initialize, maintain and audit the full-market daily warehouse."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, NamedTuple

import duckdb
import pandas as pd

from StockResearch.storage.warehouse import FACTOR_KEYS, MarketWarehouse


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "runtime" / "warehouse"


def _manifest(path: Path) -> dict[str, Any]:
    """Load a universe manifest after checking its immutable content fingerprint."""
    if not path.is_file():
        raise ValueError(f"找不到历史股票池与日历清单 {path}。")
    document = json.loads(path.read_text(encoding="utf-8"))
    payload = {k: v for k, v in document.items() if k not in {"content_sha256", "created_at"}}
    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if hashlib.sha256(serialized.encode()).hexdigest() != document.get("content_sha256"):
        raise ValueError("历史股票池清单内容与指纹不符。")
    return document


class _KeyCounts(NamedTuple):
    """Physical counts for a single stock across both tables."""

    bar_rows: int = 0
    factor_rows: int = 0
    duplicate_bar_keys: int = 0
    duplicate_factor_keys: int = 0
    unpaired_keys: int = 0
    invalid_dates: int = 0


def _key_counts(
    db: duckdb.DuckDBPyConnection,
    symbols: list[str],
    expected: dict[str, dict],
) -> dict[str, _KeyCounts]:
    """Count source keys, including differences that equal row totals conceal.

    Args:
        db: Open warehouse reader with a stable view for the entire audit.
        symbols: Sorted union of registered, expected and physically stored codes.
        expected: Effective dates and expected trading days keyed by security.

    Returns:
        Counts by symbol, including dates outside the listing's trading calendar.
    """
    ranges = pd.DataFrame(
        [
            (symbol, item["first_session"], item["last_session"])
            for symbol, item in expected.items()
        ],
        columns=["symbol", "first_day", "last_day"],
    )
    db.register("audit_ranges", ranges)
    # Batch the date-key join so verifying a full vintage does not materialize all keys in RAM.
    observed: dict[str, _KeyCounts] = {}
    for offset in range(0, len(symbols), 256):
        first, last = symbols[offset], symbols[min(offset + 255, len(symbols) - 1)]
        records = db.execute(
            """
            WITH b AS (
                SELECT symbol, date, count(*) AS nb FROM bars
                WHERE symbol BETWEEN ? AND ? GROUP BY symbol, date
            ), f AS (
                SELECT symbol, date, count(*) AS nf FROM daily_factors
                WHERE symbol BETWEEN ? AND ? GROUP BY symbol, date
            ), paired AS (
                SELECT symbol, date, nb, nf FROM b FULL OUTER JOIN f USING(symbol, date)
            )
            SELECT x.symbol, coalesce(sum(nb), 0)::BIGINT, coalesce(sum(nf), 0)::BIGINT,
                   coalesce(sum(nb-1), 0)::BIGINT, coalesce(sum(nf-1), 0)::BIGINT,
                   count(*) FILTER (WHERE nb IS NULL OR nf IS NULL),
                   count(*) FILTER (
                       WHERE s.date IS NULL OR a.symbol IS NULL OR
                             x.date NOT BETWEEN a.first_day::DATE AND a.last_day::DATE
                   )
            FROM paired x LEFT JOIN sessions s USING(date) LEFT JOIN audit_ranges a USING(symbol)
            GROUP BY x.symbol
            """,
            [first, last, first, last],
        ).fetchall()
        observed.update({row[0]: _KeyCounts(*row[1:]) for row in records})
    return observed


def _factor_coverage(db: duckdb.DuckDBPyConnection) -> tuple[int, dict[str, dict[str, int]]]:
    """Count NULLs and nonfinite values for each Double column in one physical scan.

    Args:
        db: Consistent DuckDB reader.

    Returns:
        Number of stored rows and each factor's finite, null and nonfinite counts.
    """
    aggregates = ["count(*)"]
    for key in FACTOR_KEYS:
        column = '"' + key.replace('"', '""') + '"'
        aggregates.extend([f"count({column})", f"count(*) FILTER (WHERE NOT isfinite({column}))"])
    counters = db.execute("SELECT " + ", ".join(aggregates) + " FROM daily_factors").fetchone()
    factor_rows = counters[0]
    factors = {}
    for index, key in enumerate(FACTOR_KEYS):
        count, invalid = counters[2 * index + 1 : 2 * index + 3]
        factors[key] = {"valid": count - invalid, "null": factor_rows - count, "nonfinite": invalid}
    return factor_rows, factors


def _stock_coverage(
    expected: dict[str, dict],
    jobs: dict[str, tuple[str, int]],
    observed: dict[str, _KeyCounts],
) -> list[dict[str, Any]]:
    """Reconcile the immutable listing intervals, job ledger and measured tables.

    Args:
        expected: Historical listing windows keyed by stock.
        jobs: Download status and claimed row count keyed by stock.
        observed: Actual rows and date-key anomalies for every stored stock.

    Returns:
        One annotated record per expected, physically present or registered stock.
    """
    coverage = []
    for symbol in sorted(expected.keys() | jobs.keys() | observed.keys()):
        counts = observed.get(symbol, _KeyCounts())
        status, job_rows = jobs.get(symbol, ("unregistered", 0))
        expected_rows = expected[symbol]["expected_rows"] if symbol in expected else None
        verified = (
            expected_rows is not None
            and status == "complete"
            and expected_rows == counts.bar_rows == counts.factor_rows == job_rows
            and counts.duplicate_bar_keys == counts.duplicate_factor_keys == 0
            and counts.unpaired_keys == counts.invalid_dates == 0
        )
        coverage.append(
            {
                "symbol": symbol,
                "status": status,
                "expected_rows": expected_rows,
                "job_rows": job_rows,
                **counts._asdict(),
                "verified": verified,
            }
        )
    return coverage


def audit_warehouse(
    warehouse: MarketWarehouse,
    manifest: dict[str, Any],
    *,
    per_symbol: bool = False,
) -> dict[str, Any]:
    """Verify physical keys and numerical coverage against the independent historical calendar.

    Args:
        warehouse: Local daily stock and factor database.
        manifest: Verified listing windows, sessions and per-security expected counts.
        per_symbol: Include all stock-level counts in addition to a sample of outstanding issues.

    Returns:
        A coverage report. Verification requires complete stock/date keys in both tables,
        matching jobs and dates, at least one finite observation per factor and no infinities or
        stored NaNs. SQL NULLs are reported separately, e.g. for warmup or unavailable estimates.
    """
    expected = {item["symbol"]: item for item in manifest["listings"]}
    with warehouse._connection() as db:
        scope = db.execute("SELECT start_day::VARCHAR, end_day::VARCHAR FROM settings").fetchone()
        calendar = [
            r[0] for r in db.execute("SELECT date::VARCHAR FROM sessions ORDER BY date").fetchall()
        ]
        jobs = {
            symbol: (status, count)
            for symbol, status, count in db.execute(
                "SELECT symbol, status, bar_count FROM jobs"
            ).fetchall()
        }
        stored_symbols = db.execute(
            "SELECT DISTINCT symbol FROM bars UNION SELECT DISTINCT symbol FROM daily_factors"
        ).fetchall()
        symbols = sorted(
            expected.keys() | jobs.keys() | {r[0] for r in stored_symbols if r[0] is not None}
        )
        observed = _key_counts(db, symbols, expected)
        null_symbols = {
            table: db.execute(f"SELECT count(*) FROM {table} WHERE symbol IS NULL").fetchone()[0]
            for table in ("bars", "daily_factors")
        }
        factor_rows, factors = _factor_coverage(db)

    coverage = _stock_coverage(expected, jobs, observed)
    issues = [item for item in coverage if not item["verified"]]
    calendar_matches = calendar == manifest["sessions"]
    scope_matches = scope == (manifest["start"], manifest["end"])
    usable_factors = all(item["valid"] and not item["nonfinite"] for item in factors.values())
    row_count = sum(item["bar_rows"] for item in coverage) + null_symbols["bars"]
    verified = (
        not issues
        and not any(null_symbols.values())
        and calendar_matches
        and scope_matches
        and usable_factors
        and row_count == factor_rows == manifest["expected_rows"]
    )
    report = {
        "verified": verified,
        "start": manifest["start"],
        "end": manifest["end"],
        "source_manifest_sha256": manifest["content_sha256"],
        "expected_symbols": len(expected),
        "verified_symbols": len(coverage) - len(issues),
        "symbols_with_issues": len(issues),
        "scope_matches": scope_matches,
        "calendar_matches": calendar_matches,
        "sessions": len(calendar),
        "expected_rows": manifest["expected_rows"],
        "bar_rows": row_count,
        "factor_rows": factor_rows,
        "factor_cells": factor_rows * len(factors),
        "null_symbol_rows": null_symbols,
        "duplicate_bar_keys": sum(item["duplicate_bar_keys"] for item in coverage),
        "duplicate_factor_keys": sum(item["duplicate_factor_keys"] for item in coverage),
        "unpaired_keys": sum(item["unpaired_keys"] for item in coverage),
        "invalid_dates": sum(item["invalid_dates"] for item in coverage),
        "factors": factors,
        "first_issues": issues[:20],
    }
    if per_symbol:
        report["per_symbol"] = coverage
    return report


def main() -> None:
    """Run a warehouse operation and emit progress or verification results as JSON."""
    parser = argparse.ArgumentParser(description="维护沪深股票日频行情与全量因子仓库。")
    parser.add_argument("operation", choices=("init", "sync", "status", "audit"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--universe", type=Path, help="默认使用仓库目录中的 universe.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="本次最多获取的股票数量")
    parser.add_argument("--skip-errors", action="store_true", help="本次只处理尚未下载的股票")
    parser.add_argument("--per-symbol", action="store_true", help="审计时列出每只股票的实际覆盖")
    parser.add_argument(
        "--require-complete", action="store_true", help="审计未通过时返回非零退出码"
    )
    options = parser.parse_args()

    if options.operation != "init" and not (options.directory / "market.duckdb").is_file():
        parser.error("仓库尚未初始化，请先执行 init。")
    warehouse = MarketWarehouse(options.directory)
    if options.operation == "sync":
        report = warehouse.sync(
            batch_size=options.batch_size,
            workers=options.workers,
            retry_errors=not options.skip_errors,
            limit=options.limit,
        )
    elif options.operation == "status":
        report = warehouse.status()
    else:
        manifest = _manifest(options.universe or options.directory / "universe.json")
        if options.operation == "init":
            report = warehouse.initialize(
                [record["symbol"] for record in manifest["listings"]],
                manifest["start"],
                manifest["end"],
                universe=manifest,
            )
        else:
            report = audit_warehouse(warehouse, manifest, per_symbol=options.per_symbol)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if options.operation == "audit" and options.require_complete and not report["verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
