"""Resumable, stock-partitioned BaoStock daily bar and factor warehouse."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from StockResearch.storage.factor_sources import DEFINITIONS
from StockResearch.storage.factors import FactorStore
from StockResearch.storage.market import (
    BAR_FIELDS,
    MarketError,
    StockMarket,
    _check_quotes,
    _coverage,
    _normalized_symbols,
    _requested_range,
)
from StockResearch.feeds.provider_session import ProviderError, fetch_baostock


FACTOR_KEYS = tuple(sorted(DEFINITIONS))
_FACTOR_LINEAGE = (
    "market_snapshot_id",
    "market_content_sha256",
    "factor_keys",
    "definitions",
    "versions",
    "availability",
    "missing_policy",
)
_FACTOR_COLUMNS = ", ".join(f'"{key}" DOUBLE' for key in FACTOR_KEYS)
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS settings(start_day DATE, end_day DATE, created_at TIMESTAMPTZ);
CREATE TABLE IF NOT EXISTS jobs (
    symbol VARCHAR PRIMARY KEY, status VARCHAR DEFAULT 'pending', bar_count BIGINT DEFAULT 0,
    listing JSON, sdk_version VARCHAR, source_sha256 VARCHAR, updated_at TIMESTAMPTZ,
    error VARCHAR, universe_listing JSON
);
CREATE TABLE IF NOT EXISTS sessions(date DATE PRIMARY KEY);
CREATE TABLE IF NOT EXISTS bars(
    date DATE, symbol VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, preclose DOUBLE,
    adj_open DOUBLE, adj_high DOUBLE, adj_low DOUBLE, adj_close DOUBLE, adj_factor DOUBLE,
    volume BIGINT, amount DOUBLE, tradable BOOLEAN, is_st BOOLEAN
);
CREATE TABLE IF NOT EXISTS daily_factors(date DATE, symbol VARCHAR, {_FACTOR_COLUMNS});
CREATE TABLE IF NOT EXISTS exports(snapshot_id VARCHAR PRIMARY KEY, lineage JSON);
"""


@dataclass
class _StockBlock:
    """Rows for one atomic download, ready for a single writer transaction."""

    bars: pd.DataFrame
    factors: pd.DataFrame
    listings: list[dict]
    sessions: list[str]
    version: str


def _verify_snapshot_digest(
    header: dict,
    observation_csv: str,
    snapshot_id: str,
    recorded_sha256: str,
) -> None:
    """Verify stored values and metadata against the source snapshot's published hash.

    Args:
        header: Market or factor version metadata used by its publisher.
        observation_csv: Exact, canonical CSV serialization of the source observations.
        snapshot_id: Registered content-addressed source ID.
        recorded_sha256: Full SHA-256 from the source manifest.

    Raises:
        ValueError: If the source ID or stored observations no longer verify.
    """
    digest = hashlib.sha256(json.dumps(header, ensure_ascii=False, sort_keys=True).encode())
    digest.update(observation_csv.encode())
    if digest.hexdigest() != recorded_sha256 or not snapshot_id.endswith(
        "_" + recorded_sha256[:24]
    ):
        raise ValueError(f"源快照 {snapshot_id} 的内容 SHA-256 校验失败。")


def _verified_price_rows(
    market: StockMarket,
    prices: dict,
    specs: dict[str, dict],
    sessions: list[str],
) -> tuple[pd.DataFrame, list[dict]]:
    """Verify source price content and all expected historical stock/date observations.

    Args:
        market: Immutable Quant Lab daily price database.
        prices: Snapshot manifest to independently verify.
        specs: Target warehouse's listing intervals keyed by stock code.
        sessions: Target warehouse's exchange calendar.

    Returns:
        Source bars [stock-day observations, 16 fields] and listing records.
    """
    codes = prices["symbols"]
    with market._connection() as db:
        listings = (
            db.execute(
                """SELECT symbol,name,ipo_date::VARCHAR AS ipo_date,
               coalesce(delist_date::VARCHAR,'') AS delist_date,listing_status
               FROM listings WHERE snapshot_id=? ORDER BY symbol""",
                [prices["snapshot_id"]],
            )
            .df()
            .to_dict("records")
        )
    bars = (
        market.bars(prices["snapshot_id"])[BAR_FIELDS]
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    _check_quotes(bars)
    bar_dates = bars.date.dt.strftime("%Y-%m-%d")
    if (
        len(bars) != prices["row_count"]
        or [r["symbol"] for r in listings] != codes
        or set(bars.symbol) != set(codes)
    ):
        raise ValueError("源行情行数或股票清单不匹配。")
    for code, dates in bar_dates.groupby(bars.symbol):
        spec = specs[code]
        expected = [day for day in sessions if spec["first_session"] <= day <= spec["last_session"]]
        if dates.tolist() != expected or len(dates) != spec["expected_rows"]:
            raise ValueError(f"源行情未覆盖 {code} 的全部有效交易日。")
    header = dict(
        provider="BaoStock",
        protocol=1,
        start=prices["requested_start"],
        end=prices["requested_end"],
        listings=listings,
        calendar=sessions,
    )
    _verify_snapshot_digest(
        header,
        bars.to_csv(index=False, float_format="%.15g", lineterminator="\n"),
        prices["snapshot_id"],
        prices["content_sha256"],
    )
    return bars, listings


def _verified_factor_rows(
    store: FactorStore,
    manifest: dict,
    bars: pd.DataFrame,
) -> pd.DataFrame:
    """Validate all source factor cells, including missing observations, and pivot them.

    Args:
        store: Quant Lab factor database.
        manifest: Published factor metadata referencing the same market snapshot.
        bars: Verified bar keys for this source.

    Returns:
        Wide frame [stock-day observations, 2 identifiers and 24 factors].
    """
    source_id = manifest["factor_snapshot_id"]
    keys = manifest["factor_keys"]
    if tuple(keys) != FACTOR_KEYS or manifest["definitions"] != [
        DEFINITIONS[k].metadata() for k in keys
    ]:
        raise ValueError("源因子版本须包含当前定义的全部 24 个因子。")
    with store._connection() as db:
        cells = db.execute(
            "SELECT date,symbol,factor_key,value FROM factor_observations WHERE factor_snapshot_id=?",
            [source_id],
        ).df()
    if len(cells) != len(bars) * len(keys) or len(cells) != manifest["row_count"]:
        raise ValueError("源因子观测数与逐股逐日的完整因子面板不符。")
    values = cells.pivot(index=["date", "symbol"], columns="factor_key", values="value")
    if set(values.columns) != set(keys):
        raise ValueError("源因子数据含缺失或未知的因子代码。")
    values = values[keys].sort_index()
    expected = bars.set_index(["date", "symbol"]).sort_index().index
    if not values.index.equals(expected) or np.isinf(values.to_numpy()).any():
        raise ValueError("因子时间与股票索引、或数值范围异常。")
    lineage = {key: manifest[key] for key in _FACTOR_LINEAGE}
    if "warehouse" in manifest:
        lineage["warehouse"] = manifest["warehouse"]
    _verify_snapshot_digest(
        lineage,
        values.to_csv(na_rep="NULL", float_format="%.17g", lineterminator="\n"),
        source_id,
        manifest["content_sha256"],
    )
    return values.reset_index().sort_values(["symbol", "date"]).reset_index(drop=True)


def _download(
    symbols: list[str],
    start: str,
    end: str,
    universe: dict,
) -> _StockBlock:
    """Fetch and verify the complete stock intervals before computing their 24 factors.

    Args:
        symbols: Canonical codes in this bounded batch.
        start: Fixed warehouse start date.
        end: Fixed warehouse end date.
        universe: Verified stock listing intervals and real exchange calendar.

    Returns:
        Aligned daily bars, factors, and source information ready to commit.
    """
    from StockResearch.storage.warehouse_factors import compute_daily_factors

    specs = {code: universe["listings"][code] for code in symbols if code in universe["listings"]}
    request = {"symbols": symbols, "start": start, "end": end, "include_fundamentals": True}
    if len(specs) == len(symbols):
        request.update(
            stock_ranges={s: [r["first_session"], r["last_session"]] for s, r in specs.items()},
            known_listings=list(specs.values()),
            known_sessions=universe["sessions"],
            adjustment_method="events",
        )
    payload = fetch_baostock("baostock_feed", request, 90 + 25 * len(symbols))
    bars = pd.DataFrame(payload["bars"]).sort_values(["symbol", "date"])
    listings = sorted(payload["listings"], key=lambda item: item["symbol"])
    for listing in listings:
        listing["adjustment_method"] = request.get("adjustment_method", "provider")
    if set(bars.symbol) != set(symbols) or [item["symbol"] for item in listings] != sorted(symbols):
        raise MarketError("下载股票与请求不符。")
    if specs:
        bounds = pd.DataFrame(specs.values()).set_index("symbol")
        first = bars.symbol.map(bounds.first_session)
        last = bars.symbol.map(bounds.last_session)
        bars = bars.loc[first.isna() | (bars.date.ge(first) & bars.date.le(last))]
        for item in listings:
            spec = specs.get(item["symbol"])
            if not spec:
                continue
            sessions = [
                d for d in payload["sessions"] if spec["first_session"] <= d <= spec["last_session"]
            ]
            actual = bars.loc[bars.symbol == item["symbol"], "date"].tolist()
            if actual != sessions or len(actual) != spec["expected_rows"]:
                missing = sorted(set(sessions) - set(actual))
                raise MarketError(
                    f"{item['symbol']} 请求范围应有 {spec['expected_rows']} 行，实得 {len(actual)}，首个缺失日 {next(iter(missing), '无')}。"
                )
            if sessions[0] > payload["sessions"][0]:
                item["ipo_date"] = max(item["ipo_date"], sessions[0])
    bars = bars.reset_index(drop=True)
    _check_quotes(bars)
    _coverage(bars, payload["sessions"], listings)
    factors = compute_daily_factors(bars)
    if not set(("date", "symbol", *FACTOR_KEYS)) <= set(factors.columns):
        raise ValueError("因子计算未返回全部 24 个约定字段。")
    factors = factors[["date", "symbol", *FACTOR_KEYS]].copy()
    bars["date"] = pd.to_datetime(bars["date"])
    factors["date"] = pd.to_datetime(factors["date"])
    factors = factors.sort_values(["symbol", "date"]).reset_index(drop=True)
    if not factors[["date", "symbol"]].equals(bars[["date", "symbol"]]):
        raise ValueError("因子计算结果未逐股逐日对齐行情。")
    if np.isinf(factors[list(FACTOR_KEYS)].to_numpy(dtype=float)).any():
        raise ValueError("因子结果含无穷值。")
    return _StockBlock(
        bars[BAR_FIELDS],
        factors,
        listings,
        payload["sessions"],
        payload["sdk_version"],
    )


class MarketWarehouse:
    """Store complete single-stock histories and their full factor panel in bounded batches."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "market.duckdb"
        if not self.database.exists():
            with self._connection(write=True) as db:
                db.execute(_SCHEMA)

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        # A full download spans many short commits. Release DuckDB's file handle
        # between commits so other processes can query durable progress and bars.
        import fcntl

        with (self.directory / "database.lock").open("ab") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as db:
                db.execute("SET threads=2")
                yield db

    def initialize(
        self,
        symbols: list[str],
        start: str,
        end: str,
        universe: dict | None = None,
    ) -> dict:
        """Register stocks for a fixed historical vintage without replacing completed rows.

        Args:
            symbols: Canonical Shanghai and Shenzhen A-share identifiers.
            start: Inclusive requested calendar start.
            end: Inclusive date, clipped to the latest closed market day.
            universe: Optional verified exchange calendar and stock listing intervals.

        Returns:
            Progress for the warehouse after idempotent registration.
        """
        stocks = pd.DataFrame({"symbol": _normalized_symbols(symbols)})
        first, last = _requested_range(start, end)
        with self._connection(write=True) as db:
            db.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS universe_listing JSON")
            db.execute("BEGIN")
            scope = db.execute(
                "SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings"
            ).fetchone()
            if scope and scope != (first, last):
                raise ValueError("该仓库已经固定下载起止日，请使用另一目录保存不同时间版本。")
            if not scope:
                db.execute("INSERT INTO settings VALUES (?,?, current_timestamp)", [first, last])
            db.register("new_stocks", stocks)
            db.execute(
                "INSERT INTO jobs(symbol) SELECT symbol FROM new_stocks ON CONFLICT DO NOTHING"
            )
            if universe:
                if (universe["start"], universe["end"]) != (first, last):
                    raise ValueError("全市场清单日期不匹配。")
                selected = set(stocks.symbol)
                rows = [
                    (item["symbol"], json.dumps(item, ensure_ascii=False))
                    for item in universe["listings"]
                    if item["symbol"] in selected
                ]
                if len(rows) != len(selected):
                    raise ValueError("股票不在已验证的清单中。")
                db.register("source_listings", pd.DataFrame(rows, columns=["symbol", "spec"]))
                mismatch = db.execute(
                    "SELECT count(*) FROM jobs j JOIN source_listings s USING(symbol) WHERE j.universe_listing IS NOT NULL AND j.universe_listing::VARCHAR <> s.spec"
                ).fetchone()[0]
                if mismatch:
                    raise ValueError("证券代码有效期或基础信息已变化，请使用新仓库版本。")
                db.execute(
                    "UPDATE jobs SET universe_listing=s.spec FROM source_listings s WHERE jobs.symbol=s.symbol AND jobs.universe_listing IS NULL"
                )
                stored = [
                    r[0]
                    for r in db.execute(
                        "SELECT date::VARCHAR FROM sessions ORDER BY date"
                    ).fetchall()
                ]
                if stored and stored != universe["sessions"]:
                    raise ValueError("交易日历已变化，请使用新仓库版本。")
                if not stored:
                    db.register("known_days", pd.DataFrame({"date": universe["sessions"]}))
                    db.execute("INSERT INTO sessions SELECT * FROM known_days")
            db.execute("COMMIT")
        return self.status()

    def progress_state(self, progress: dict) -> str:
        """Describe the live historical download and its final coverage verification.

        Args:
            progress: Queue and date totals returned by status().

        Returns:
            downloading, supervised, awaiting_audit, verified or paused.
            A completed download requires matching audited rows, symbols and dates.
        """
        import fcntl

        for name, state in (("sync.lock", "downloading"), ("backfill.lock", "supervised")):
            lease_path = self.directory / name
            if lease_path.is_file():
                with lease_path.open("rb") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return state
        if not progress["total"] or progress["complete"] != progress["total"]:
            return "paused"
        audit_path = self.directory / "audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if (
                audit.get("verified")
                and audit.get("verified_symbols") == progress["total"]
                and audit.get("bar_rows") == progress["bars"]
                and audit.get("start") == progress["start"]
                and audit.get("end") == progress["end"]
            ):
                return "verified"
        return "awaiting_audit"

    def status(self) -> dict:
        """Return durable symbol/row counts and individual failures, including a live download."""
        with self._connection() as db:
            scope = db.execute(
                "SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings"
            ).fetchone()
            groups = dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())
            rows = db.execute("SELECT coalesce(sum(bar_count),0) FROM jobs").fetchone()[0]
            errors = dict(
                db.execute(
                    "SELECT symbol,error FROM jobs WHERE status='failed' ORDER BY symbol"
                ).fetchall()
            )
            has_stop_log = db.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name='download_stops'"
            ).fetchone()[0]
            stop = None
            if has_stop_log:
                stop = db.execute(
                    """SELECT stopped_at::VARCHAR, message FROM download_stops
                       ORDER BY stopped_at DESC LIMIT 1"""
                ).fetchone()
        return {
            "total": sum(groups.values()),
            "complete": groups.get("complete", 0),
            "failed": len(errors),
            "pending": groups.get("pending", 0),
            "bars": int(rows),
            "factor_rows": int(rows),
            "start": scope[0] if scope else None,
            "end": scope[1] if scope else None,
            "database_bytes": self.database.stat().st_size,
            "errors": errors,
            "last_provider_stop": {"at": stop[0], "message": stop[1]} if stop else None,
        }

    def import_verified_snapshot(
        self,
        market: StockMarket,
        store: FactorStore,
        market_snapshot_id: str,
        factor_snapshot_id: str,
    ) -> dict:
        """Import an existing complete research snapshot into registered historical jobs.

        Args:
            market: Source Quant Lab immutable BaoStock database.
            store: Source Quant Lab factor database.
            market_snapshot_id: Original full-range price snapshot to verify.
            factor_snapshot_id: Version of the 24 factors based on those exact prices.

        Returns:
            Source lineage, newly committed stocks, and counts from this transaction.

        Notes:
            The source snapshot is read into memory. Each symbol's entire warehouse
            horizon must be present. Concurrent imports and downloads accept the
            first verified publication for a stock.
        """
        prices = market.describe(market_snapshot_id)
        factors = store.describe(factor_snapshot_id)
        if (
            prices["source"] != "BaoStock"
            or prices["snapshot_id"] != market_snapshot_id
            or factors["factor_snapshot_id"] != factor_snapshot_id
            or factors["market_snapshot_id"] != market_snapshot_id
            or factors["market_content_sha256"] != prices["content_sha256"]
            or factors["symbols"] != prices["symbols"]
        ):
            raise ValueError("源行情和因子不是同一 BaoStock 股票快照版本。")
        codes = prices["symbols"]
        with self._connection() as db:
            scope = db.execute(
                "SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings"
            ).fetchone()
            sessions = [
                r[0]
                for r in db.execute("SELECT date::VARCHAR FROM sessions ORDER BY date").fetchall()
            ]
            jobs = db.execute(
                "SELECT symbol,universe_listing FROM jobs WHERE symbol IN (SELECT unnest(?))",
                [codes],
            ).fetchall()
        if scope != (prices["requested_start"], prices["requested_end"]):
            raise ValueError("源快照与目标仓库的起止日期不一致。")
        if not sessions or set(codes) != {code for code, listing in jobs if listing}:
            raise ValueError("需要在仓库登记待导入股票的真实上市范围和交易日历。")
        specs = {code: json.loads(listing) for code, listing in jobs}
        bars, listings = _verified_price_rows(
            market,
            prices,
            specs,
            sessions,
        )
        values = _verified_factor_rows(store, factors, bars)
        source = {
            "market_snapshot_id": market_snapshot_id,
            "market_sha256": prices["content_sha256"],
            "market_fetched_at": prices["created_at"],
            "factor_snapshot_id": factor_snapshot_id,
            "factor_sha256": factors["content_sha256"],
            "factor_created_at": factors["created_at"],
            "factor_versions": factors["versions"],
        }
        for listing in listings:
            listing["snapshot_source"] = source
        accepted = self._publish(
            _StockBlock(
                bars,
                values,
                listings,
                sessions,
                prices["sdk_version"],
            )
        )
        return {
            "source": source,
            "imported": accepted,
            "already_complete": sorted(set(codes) - set(accepted)),
            "bars": int(bars.symbol.isin(accepted).sum()),
            "factor_columns": len(FACTOR_KEYS),
        }

    def _publish(self, block: _StockBlock) -> list[str]:
        """Commit bars, corresponding factor rows and completion marks in one transaction."""
        bars = block.bars
        factors = block.factors
        metadata = {item["symbol"]: item for item in block.listings}
        batch_info = []
        for symbol, group in bars.groupby("symbol", sort=False):
            signature = hashlib.sha256(
                pd.util.hash_pandas_object(group, index=False).to_numpy().tobytes()
            )
            signature.update(
                pd.util.hash_pandas_object(factors.loc[group.index], index=False)
                .to_numpy()
                .tobytes()
            )
            batch_info.append(
                (
                    symbol,
                    len(group),
                    json.dumps(metadata[symbol], ensure_ascii=False),
                    signature.hexdigest(),
                )
            )
        summary = pd.DataFrame(batch_info, columns=["symbol", "bar_count", "listing", "digest"])
        with self._connection(write=True) as db:
            db.execute("BEGIN")
            db.register("candidate_batch", summary)
            jobs = db.execute(
                "SELECT c.symbol, j.status FROM candidate_batch c LEFT JOIN jobs j USING (symbol)"
            ).fetchall()
            if any(status is None for _, status in jobs):
                raise ValueError("未登记的股票不能写入仓库。")
            accepted = sorted(symbol for symbol, status in jobs if status != "complete")
            if not accepted:
                db.execute("COMMIT")
                return []
            db.register("completed_batch", summary[summary.symbol.isin(accepted)])
            existing = [
                r[0]
                for r in db.execute("SELECT date::VARCHAR FROM sessions ORDER BY date").fetchall()
            ]
            if existing and existing != block.sessions:
                raise MarketError("提供方交易日历与此仓库已固定的日历版本不一致。")
            if not existing:
                db.register("calendar_batch", pd.DataFrame({"date": block.sessions}))
                db.execute("INSERT INTO sessions SELECT * FROM calendar_batch")
            db.register("incoming_bars", bars[bars.symbol.isin(accepted)])
            db.register("incoming_factors", factors[factors.symbol.isin(accepted)])
            db.execute("INSERT INTO bars BY NAME SELECT * FROM incoming_bars")
            db.execute("INSERT INTO daily_factors BY NAME SELECT * FROM incoming_factors")
            db.execute(
                """UPDATE jobs SET status='complete',bar_count=c.bar_count,listing=c.listing,
                          sdk_version=?,source_sha256=c.digest,updated_at=current_timestamp,error=NULL
                          FROM completed_batch c WHERE jobs.symbol=c.symbol""",
                [block.version],
            )
            db.execute("COMMIT")
        return accepted

    def _run_queue(self, stocks: list[str], config: dict) -> None:
        """Bound both in-flight SDK workers and queued data; isolate failed symbols by bisection."""
        size = config["batch_size"]
        queue = deque(stocks[i : i + size] for i in range(0, len(stocks), size))
        active = {}
        consecutive_transport_errors = 0
        with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
            while active or queue:
                while queue and len(active) < config["workers"]:
                    batch = queue.popleft()
                    # A verified local import may have completed queued stocks since startup.
                    with self._connection() as db:
                        batch = [
                            row[0]
                            for row in db.execute(
                                """SELECT symbol FROM jobs WHERE symbol IN (SELECT unnest(?))
                                   AND status<>'complete' ORDER BY symbol""",
                                [batch],
                            ).fetchall()
                        ]
                    if not batch:
                        continue
                    future = pool.submit(
                        _download,
                        batch,
                        config["start"],
                        config["end"],
                        config["universe"],
                    )
                    active[future] = batch
                ready, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    batch = active.pop(future)
                    try:
                        self._publish(future.result())
                        consecutive_transport_errors = 0
                    except (ProviderError, ValueError) as error:
                        if isinstance(error, ProviderError) and any(
                            code in str(error) for code in ("10001005", "10001006", "10001011")
                        ):
                            for outstanding in active:
                                outstanding.cancel()
                            raise ProviderError(
                                f"供应商拒绝本次访问，已停止全市场下载并保留进度。{error}"
                            ) from error
                        transient = isinstance(error, ProviderError) and any(
                            phrase in str(error).lower()
                            for phrase in (
                                "超时",
                                "未登录",
                                "登录失败",
                                "网络",
                                "连接",
                                "socket",
                                "timed out",
                                "connection",
                                "broken pipe",
                            )
                        )
                        if transient:
                            consecutive_transport_errors += 1
                            if consecutive_transport_errors >= max(5, config["workers"] * 2):
                                for outstanding in active:
                                    outstanding.cancel()
                                raise ProviderError(
                                    f"连续 {consecutive_transport_errors} 批出现供应商网络故障，已暂停请求。"
                                    f"已提交数据保留，重启 sync 会继续。最后错误：{error}"
                                ) from error
                        if len(batch) == 1:
                            with self._connection(write=True) as db:
                                db.execute(
                                    "UPDATE jobs SET status='failed',updated_at=current_timestamp,error=? WHERE symbol=? AND status<>'complete'",
                                    [str(error), batch[0]],
                                )
                        else:
                            mid = len(batch) // 2
                            queue.extendleft((batch[mid:], batch[:mid]))

    def sync(
        self,
        batch_size: int = 8,
        workers: int = 1,
        retry_errors: bool = True,
        limit: int | None = None,
    ) -> dict:
        """Download pending stocks and all factor rows, with one lock for the queue owner.

        Args:
            batch_size: Stocks fetched and published per task.
            workers: Number of batch workers. BaoStock network access is serialized.
            retry_errors: Include symbols failed in an earlier invocation.
            limit: Optional maximum number of symbols claimed by this invocation.

        Returns:
            Durable progress, including any failed codes and source errors.
        """
        import fcntl

        if not 1 <= batch_size <= 64 or not 1 <= workers <= 16 or (limit is not None and limit < 1):
            raise ValueError("batch_size=1..64，workers=1..16，limit 应为正整数。")
        with (self.directory / "sync.lock").open("ab") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("本地仓库已有下载进程，请读取 status 查看进度。") from error
            status = self.status()
            if not status["start"]:
                raise ValueError("请先初始化下载区间与股票池。")
            states = ["pending", "failed"] if retry_errors else ["pending"]
            with self._connection() as db:
                result = db.execute(
                    "SELECT symbol,universe_listing FROM jobs WHERE status IN (SELECT unnest(?)) ORDER BY symbol",
                    [states],
                ).fetchall()
                calendar = [
                    r[0]
                    for r in db.execute(
                        "SELECT date::VARCHAR FROM sessions ORDER BY date"
                    ).fetchall()
                ]
                universe = {
                    "listings": {code: json.loads(spec) for code, spec in result if spec},
                    "sessions": calendar,
                }
            try:
                self._run_queue(
                    [row[0] for row in result][:limit],
                    {**status, "workers": workers, "batch_size": batch_size, "universe": universe},
                )
            except ProviderError as error:
                with self._connection(write=True) as db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS download_stops(stopped_at TIMESTAMPTZ,message VARCHAR)"
                    )
                    db.execute(
                        "INSERT INTO download_stops VALUES(current_timestamp,?)", [str(error)]
                    )
                raise
        return self.status()

    def retry_symbol(self, symbol: str) -> dict:
        """Verify and publish a single failed partition alongside an existing full queue.

        Args:
            symbol: Registered A-share identifier with a previous failure.

        Returns:
            Whether the retry inserted rows, their count, and the stock code.
            A committed symbol is idempotent and makes no further provider requests.
        """
        code = _normalized_symbols([symbol])[0]
        with self._connection() as db:
            row = db.execute(
                """SELECT status,universe_listing,bar_count,start_day::VARCHAR,
                end_day::VARCHAR FROM jobs CROSS JOIN settings WHERE symbol=?""",
                [code],
            ).fetchone()
            if row and row[0] == "complete":
                return {"symbol": code, "inserted": False, "bars": row[2]}
            if not row or row[0] != "failed" or not row[1]:
                raise ValueError("仅支持重试清单内已失败的证券分区。")
            calendar = [
                r[0]
                for r in db.execute("SELECT date::VARCHAR FROM sessions ORDER BY date").fetchall()
            ]
        try:
            block = _download(
                [code],
                row[3],
                row[4],
                {"listings": {code: json.loads(row[1])}, "sessions": calendar},
            )
        except (ProviderError, ValueError) as error:
            with self._connection(write=True) as db:
                db.execute(
                    "UPDATE jobs SET error=?,updated_at=current_timestamp WHERE symbol=? AND status='failed'",
                    [str(error), code],
                )
            raise
        inserted = self._publish(block)
        return {"symbol": code, "inserted": bool(inserted), "bars": len(block.bars)}

    def read(
        self,
        symbols: list[str],
        start: str,
        end: str,
        table: str = "bars",
    ) -> pd.DataFrame:
        """Read selected stocks and dates from bars or the 24-column daily_factors.

        Args:
            symbols: Required subset of published stock codes.
            start: Inclusive first requested date.
            end: Inclusive last requested date.
            table: Storage table, 'bars' or 'daily_factors'.

        Returns:
            Rows [observations, fields], sorted by day and stock.
        """
        codes = _normalized_symbols(symbols)
        if table not in {"bars", "daily_factors"}:
            raise ValueError("只支持 bars 或 daily_factors。")
        _requested_range(start, end)
        with self._connection() as db:
            scope = db.execute(
                "SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings"
            ).fetchone()
            if not scope or start < scope[0] or end > scope[1]:
                raise ValueError("请求日期超出仓库固定范围。")
            complete = db.execute(
                "SELECT count(*) FROM jobs WHERE status='complete' AND symbol IN (SELECT unnest(?))",
                [codes],
            ).fetchone()[0]
            if complete != len(codes):
                raise ValueError("所选股票尚未全部成功下载。")
            return db.execute(
                f"SELECT * FROM {table} WHERE symbol IN (SELECT unnest(?)) AND date BETWEEN ? AND ? ORDER BY date,symbol",
                [codes, start, end],
            ).df()

    def covers(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> bool:
        """Check complete stock partitions and date bounds without reading any bar rows.

        Args:
            symbols: Requested A-share codes.
            start: First calendar date, inclusive.
            end: Last calendar date, inclusive.

        Returns:
            True if the warehouse spans this request and each stock is complete.
        """
        codes = _normalized_symbols(symbols)
        _requested_range(start, end)
        with self._connection() as db:
            count = db.execute(
                """SELECT count(*) FROM jobs CROSS JOIN settings WHERE status='complete'
                   AND symbol IN (SELECT unnest(?)) AND start_day<=? AND end_day>=?""",
                [codes, start, end],
            ).fetchone()[0]
        return count == len(codes)

    def read_export_factors(
        self,
        snapshot_id: str,
        keys: list[str],
        manifest: dict,
    ) -> tuple[pd.DataFrame, dict] | None:
        """Load already warmed factor values used by a registered research export.

        Args:
            snapshot_id: Immutable price snapshot created via publish_subset.
            keys: Selected factor columns, in the required output order.
            manifest: Price snapshot metadata, including universe, dates and coverage.

        Returns:
            Factor frame indexed by (date, symbol), plus source history and partition
            fingerprints. Returns None if the price snapshot has no warehouse export.
        """
        if not keys or len(set(keys)) != len(keys) or not set(keys).issubset(FACTOR_KEYS):
            raise ValueError("需要指定唯一且已登记的因子列。")
        codes = _normalized_symbols(manifest["symbols"])
        arguments = [codes, manifest["start"], manifest["end"]]
        columns = ", ".join(f'"{key}"' for key in keys)
        bounds = "WHERE symbol IN (SELECT unnest(?)) AND date BETWEEN ? AND ? ORDER BY date,symbol"
        with self._connection() as db:
            record = db.execute(
                "SELECT lineage FROM exports WHERE snapshot_id=?", [snapshot_id]
            ).fetchone()
            if not record:
                return None
            if (
                manifest["snapshot_id"] != snapshot_id
                or snapshot_id != "bs_" + manifest["content_sha256"][:24]
            ):
                raise ValueError("研究快照的行情版本与来源摘要不符。")
            partitions = json.loads(record[0])
            current = dict(
                db.execute(
                    """SELECT symbol,source_sha256 FROM jobs WHERE status='complete'
                   AND symbol IN (SELECT unnest(?))""",
                    [codes],
                ).fetchall()
            )
            if set(partitions) != set(codes) or any(
                current.get(code) != partitions[code]["sha256"] for code in codes
            ):
                raise ValueError("所需股票的完整历史分区或来源摘要与导出版本不符。")
            scope = db.execute(
                "SELECT start_day::VARCHAR,end_day::VARCHAR FROM settings"
            ).fetchone()
            values = db.execute(
                f"SELECT date,symbol,{columns} FROM daily_factors {bounds}", arguments
            ).df()
            bar_keys = db.execute(f"SELECT date,symbol FROM bars {bounds}", arguments).df()
        ids = ["date", "symbol"]
        if (
            len(values) != manifest["row_count"]
            or values.duplicated(ids).any()
            or not values[ids].equals(bar_keys)
        ):
            raise ValueError("仓库因子的股票、交易日或行数与导出行情不一致。")
        provenance = {
            "history_start": scope[0],
            "history_end": scope[1],
            "stock_partitions": partitions,
        }
        return values.set_index(ids), provenance

    def publish_subset(
        self,
        market: StockMarket,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Create a validated, research-compatible price snapshot without another network download.

        Args:
            market: Target Quant Lab StockMarket outside the warehouse.
            symbols: Published stocks to include, selected before loading into RAM.
            start: Inclusive first date.
            end: Inclusive last date.

        Returns:
            Content-addressed StockMarket snapshot ID; exports maps it to per-stock source digests.
        """
        if market.database == self.database.resolve():
            raise ValueError("研究快照库与全市场仓库需要不同路径。")
        codes = _normalized_symbols(symbols)
        bars = self.read(codes, start, end)
        bars["date"] = bars["date"].dt.strftime("%Y-%m-%d")
        with self._connection() as db:
            rows = db.execute(
                "SELECT symbol,listing,sdk_version,source_sha256,updated_at::VARCHAR FROM jobs WHERE symbol IN (SELECT unnest(?)) ORDER BY symbol",
                [codes],
            ).fetchall()
            calendar = [
                r[0]
                for r in db.execute(
                    "SELECT date::VARCHAR FROM sessions WHERE date BETWEEN ? AND ? ORDER BY date",
                    [start, end],
                ).fetchall()
            ]
        version = ", ".join(sorted({row[2] for row in rows}))
        batch = {
            "warehouse_reference": self.directory.resolve() == market.database.parent / "warehouse",
            "bars": bars.to_dict("records"),
            "sessions": calendar,
            "listings": [
                {
                    key: value
                    for key, value in json.loads(row[1]).items()
                    if key in {"symbol", "name", "ipo_date", "delist_date", "listing_status"}
                }
                for row in rows
            ],
            "sdk_version": version,
        }
        snapshot_id = market._publish(
            batch,
            codes,
            start,
            end,
        )
        lineage = {}
        for code, listing_json, _, digest, timestamp in rows:
            listing = json.loads(listing_json)
            source = listing.get("snapshot_source")
            entry = {
                "sha256": digest,
                "fetched_at": source["market_fetched_at"] if source else timestamp,
                "committed_at": timestamp,
                "adjustment_method": "source_snapshot"
                if source
                else listing.get("adjustment_method", "provider"),
            }
            if source:
                entry["snapshot_source"] = source
            if listing.get("adjustment_evidence"):
                entry["adjustment_evidence"] = listing["adjustment_evidence"]
            lineage[code] = entry
        with self._connection(write=True) as db:
            db.execute(
                "INSERT INTO exports VALUES (?,?) ON CONFLICT DO NOTHING",
                [snapshot_id, json.dumps(lineage)],
            )
        return snapshot_id
