"""Publish immutable, stock-batched reads and calculations from the local daily warehouse."""

from __future__ import annotations

import json
from pathlib import Path

from ..factor_sources import DEFINITIONS
from ..market import _normalized_symbols
from ..warehouse import MarketWarehouse
from .definitions import BUILTINS, EXTRA_TA, native_extra
from .store import FactorLibrary, Partition, _fingerprint


def sync_parameters(keys: list[str], symbols: list[str] | None, batch_size: int) -> dict:
    """Validate and normalize a sync request identically in the worker, HTTP API and data center."""
    if not isinstance(keys, list) or not keys or any(k not in BUILTINS for k in keys):
        raise ValueError("keys 应包含已登记的开源因子。")
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("batch_size 须为 1..64 的整数。")
    if symbols is not None and not isinstance(symbols, list):
        raise ValueError("symbols 应为股票代码列表。")
    return {
        "keys": sorted(set(keys)),
        "symbols": _normalized_symbols(symbols) if symbols is not None else None,
        "batch_size": batch_size,
    }


def _extra_parts(
    library: FactorLibrary,
    warehouse: MarketWarehouse,
    key: str,
    stocks: list[str],
    digests: dict[str, str],
) -> list[Partition]:
    """Reuse or compute a bounded set of native-ta stock partitions with complete warmup."""
    spec = BUILTINS[key]
    tokens = {symbol: _fingerprint([spec.metadata(), symbol, digests[symbol]]) for symbol in stocks}
    with library.connection() as db:
        found = db.execute(
            "SELECT metadata FROM partitions WHERE token IN (SELECT unnest(?))",
            [list(tokens.values())],
        ).fetchall()
    parts = [Partition(**json.loads(row[0])) for row in found]
    remaining = sorted(set(stocks) - {part.symbol for part in parts})
    if not remaining:
        return parts
    with warehouse._connection() as db:
        bars = db.execute(
            "SELECT b.* FROM bars b WHERE symbol IN (SELECT unnest(?)) ORDER BY symbol,date",
            [remaining],
        ).df()
    frame = native_extra(bars, key)
    for symbol, stock in frame.groupby("symbol", sort=True):
        with library.connection(write=True) as db:
            parts.append(library.save_partition(db, stock, tokens[symbol]))
    return parts


def sync_factors(
    library: FactorLibrary,
    keys: list[str],
    symbols: list[str] | None,
    batch_size: int,
) -> list[dict]:
    """Publish selected open-source factors over complete locally verified stock partitions.

    Args:
        library: Destination catalog with its separate writable database.
        keys: Selected built-in factor identifiers.
        symbols: Exact requested stocks, or all currently complete historical partitions.
        batch_size: Number of whole stock histories per read/compute batch.

    Returns:
        Immutable revision manifests, with valid and missing cell counts.
        The existing 24 wide columns remain in place. Other ta values are computed and cached.
    """
    scope_request = sync_parameters(keys, symbols, batch_size)
    keys = scope_request["keys"]
    codes = scope_request["symbols"]
    path = library.workspace / "warehouse"
    if not (path / "market.duckdb").is_file():
        raise ValueError("请先在本地数据中心下载股票历史行情。")
    warehouse = MarketWarehouse(path)
    with warehouse._connection() as db:
        records = db.execute(
            "SELECT symbol,source_sha256,bar_count FROM jobs WHERE status='complete' "
            "AND (?::VARCHAR[] IS NULL OR symbol IN (SELECT unnest(?::VARCHAR[]))) ORDER BY symbol",
            [codes, codes],
        ).fetchall()
        scope = db.execute("SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings").fetchone()
    stocks = [r[0] for r in records]
    if not stocks or (codes is not None and stocks != codes):
        raise ValueError("所选股票的历史行情尚未全部完成。")
    digests = {symbol: token for symbol, token, _ in records}
    row_counts = {symbol: count for symbol, _, count in records}
    historical = [key for key in keys if key in DEFINITIONS]
    selected_parts: dict[str, list[Partition]] = {key: [] for key in keys}
    for offset in range(0, len(stocks), batch_size):
        batch = stocks[offset : offset + batch_size]
        if historical:
            counts = ",".join(f'count("{key}")' for key in historical)
            with warehouse._connection() as db:
                stats = db.execute(
                    f"SELECT symbol,min(date),max(date),count(*),{counts} FROM daily_factors "
                    "WHERE symbol IN (SELECT unnest(?)) GROUP BY symbol",
                    [batch],
                ).fetchall()
            if len(stats) != len(batch):
                raise ValueError("因子宽表与完整股票批次不匹配。")
            for symbol, start, end, rows, *valid in stats:
                if row_counts[symbol] != rows:
                    raise ValueError(f"{symbol} 的因子观测行数与已核对行情不一致。")
                for key, count in zip(historical, valid, strict=True):
                    selected_parts[key].append(
                        Partition(
                            symbol,
                            digests[symbol],
                            str(start),
                            str(end),
                            rows,
                            count,
                        )
                    )
        for key in keys:
            if key in EXTRA_TA:
                selected_parts[key].extend(
                    _extra_parts(
                        library,
                        warehouse,
                        key,
                        batch,
                        digests,
                    )
                )
    lineage = {
        "source": "BaoStock 历史股票分区",
        "warehouse_start": scope[0],
        "warehouse_end": scope[1],
        "availability_basis": "上海收盘后夜间决策约定；下载日可见的供应商版本",
    }
    with library.connection(write=True) as db:
        return [
            library.save_release(
                db,
                BUILTINS[key],
                selected_parts[key],
                "warehouse" if key in DEFINITIONS else "library",
                lineage,
            )
            for key in keys
        ]


def live_coverage(workspace: Path, day: str | None = None) -> dict:
    """Report DataHub's observed latest session and per-factor numeric/null coverage for that date."""
    from ..datahub import DataHub

    return DataHub(workspace).factor_coverage(day)


def publish_audited_history(library: FactorLibrary, batch_size: int = 32) -> list[dict]:
    """Publish the 24 frozen columns only after all historical partitions pass their physical audit.

    Args:
        library: Destination library belonging to the warehouse workspace.
        batch_size: Maximum number of stock histories per scan.

    Returns:
        One immutable full-market release per factor with coverage and a data fingerprint.

    Raises:
        ValueError: If expected stock-day keys or factor counts are incomplete.
    """
    import fcntl

    from ..warehouse_access import _manifest, audit_warehouse

    folder = library.workspace / "warehouse"
    if not (folder / "market.duckdb").is_file():
        raise ValueError("找不到本地历史行情库。")
    warehouse = MarketWarehouse(folder)
    # A running supervisor releases this lock only after its retries and final audit.
    with (folder / "backfill.lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        with (folder / "sync.lock").open("ab") as stock_lease:
            fcntl.flock(stock_lease, fcntl.LOCK_SH)
            audit = audit_warehouse(warehouse, _manifest(folder / "universe.json"))
            if not audit["verified"]:
                raise ValueError(
                    f"全市场历史仍待核验：{audit['verified_symbols']}/{audit['expected_symbols']} 只通过。"
                )
            return library.sync(sorted(DEFINITIONS), batch_size=batch_size)
