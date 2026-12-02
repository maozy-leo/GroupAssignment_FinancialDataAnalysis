"""Durable definitions, immutable dataset revisions and point-in-time reads."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import duckdb
import numpy as np
import pandas as pd

from ..market import _normalized_symbols
from .definitions import BUILTINS, Definition, nightly_time


_SCHEMA = """
CREATE TABLE IF NOT EXISTS registry(
    factor_key VARCHAR, version VARCHAR, spec JSON NOT NULL,
    registered_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY(factor_key,version));
CREATE VIEW IF NOT EXISTS factor_definitions AS
SELECT factor_key, version, registered_at,
       spec->>'$.label' AS label, spec->>'$.description' AS description,
       spec->>'$.formula' AS formula, spec->>'$.unit' AS unit,
       spec->>'$.source' AS source, spec->>'$.source_url' AS source_url,
       spec->>'$.availability' AS availability
FROM registry;
CREATE TABLE IF NOT EXISTS releases(
    revision VARCHAR PRIMARY KEY, factor_key VARCHAR, created_at TIMESTAMPTZ DEFAULT now(),
    metadata JSON NOT NULL);
CREATE TABLE IF NOT EXISTS members(revision VARCHAR, symbol VARCHAR, token VARCHAR);
CREATE TABLE IF NOT EXISTS partitions(token VARCHAR PRIMARY KEY, metadata JSON NOT NULL);
CREATE TABLE IF NOT EXISTS samples(
    token VARCHAR NOT NULL, date DATE NOT NULL, symbol VARCHAR NOT NULL,
    value DOUBLE, available_at TIMESTAMPTZ NOT NULL);
"""
FIELDS = ["date", "symbol", "value", "available_at"]


def _json(document: Any) -> str:
    return json.dumps(
        document,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fingerprint(document: Any) -> str:
    return hashlib.sha256(_json(document).encode()).hexdigest()


@dataclass(frozen=True)
class Partition:
    symbol: str
    token: str
    start: str
    end: str
    rows: int
    valid: int


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a stock-date slice without silently inventing dates, units or availability.

    Args:
        frame: Long observations [n, date/symbol/value/available_at], one row per stock-date.

    Returns:
        Deterministically ordered frame of nullable doubles, ISO dates and UTC instants.
    """
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not set(FIELDS).issubset(frame.columns)
    ):
        raise ValueError(f"观测必须包含实际记录及字段 {FIELDS}。")
    result = frame[FIELDS].copy()
    if result[["symbol", "date", "available_at"]].isna().any().any():
        raise ValueError("股票、日期、可用时间均不能为空。")
    result["symbol"] = result["symbol"].astype(str).str.strip().str.upper()
    _normalized_symbols(result["symbol"].unique().tolist())
    dates = pd.to_datetime(result["date"], errors="raise")
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("date 必须是不带时区且没有日内时间的交易日。")
    times = [pd.Timestamp(value) for value in result["available_at"]]
    if any(moment.tz is None or moment.nanosecond for moment in times):
        raise ValueError("available_at 必须有明确时区，精度至微秒。")
    result["available_at"] = pd.to_datetime(times, utc=True).astype("datetime64[us, UTC]")
    if (result.available_at.dt.tz_convert("Asia/Shanghai").dt.date < dates.dt.date).any():
        raise ValueError("因子可用时间不能早于观测日。")
    result["date"] = dates.dt.date
    result["value"] = pd.to_numeric(result["value"], errors="raise").astype("float64")
    if np.isinf(result["value"]).any() or result.duplicated(["symbol", "date"]).any():
        raise ValueError("因子观测含无穷值或同股同日重复。")
    return result.sort_values(["symbol", "date"]).reset_index(drop=True)


def _time(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError("as_of 必须包含明确时区。")
    return stamp.tz_convert("UTC")


class FactorLibrary:
    """Serve queryable local factors from immutable warehouse partitions and research writes."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.database = self.workspace / "factor_library.duckdb"
        with self.connection(write=True) as db:
            db.execute(_SCHEMA)
            stored = dict(
                db.execute("SELECT factor_key||':'||version, spec FROM registry").fetchall()
            )
            for spec in BUILTINS.values():
                marker = f"{spec.factor_key}:{spec.version}"
                if marker not in stored:
                    self._register(db, spec)
                elif json.loads(stored[marker]) != asdict(spec):
                    raise ValueError(f"内置因子 {marker} 元数据已改变，应创建新定义版本。")

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        """Hold one process-safe local reader or transactional writer for a short database operation."""
        with self.database.with_suffix(".lock").open("ab") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as db:
                db.execute("SET timezone='UTC'")
                if write:
                    db.begin()
                yield db
                if write:
                    db.commit()

    @staticmethod
    def _register(db: duckdb.DuckDBPyConnection, spec: Definition) -> None:
        key = [spec.factor_key, spec.version]
        found = db.execute(
            "SELECT spec FROM registry WHERE factor_key=? AND version=?", key
        ).fetchone()
        if found and json.loads(found[0]) != asdict(spec):
            raise ValueError(
                f"{spec.factor_key} 版本 {spec.version} 已登记不同定义，请指定新版本。"
            )
        if not found:
            db.execute(
                "INSERT INTO registry(factor_key,version,spec) VALUES(?,?,?)",
                [*key, _json(asdict(spec))],
            )

    def register(self, definition: Definition) -> dict:
        """Register an immutable research.* definition before its first observation batch."""
        if not definition.factor_key.startswith("research."):
            raise ValueError("自定义因子应使用 research.* 命名空间。")
        with self.connection(write=True) as db:
            self._register(db, definition)
        return definition.metadata()

    def catalog(self, query: str = "") -> list[dict]:
        """Search the latest registered definitions by key, name or description.

        Args:
            query: Optional literal, case-insensitive substring.

        Returns:
            Matching definitions with their units, formula, source and availability.
        """
        with self.connection() as db:
            rows = db.execute(
                """WITH current_specs AS (
                    SELECT factor_key, spec FROM registry QUALIFY row_number() OVER
                    (PARTITION BY factor_key ORDER BY registered_at DESC, version DESC) = 1
                ) SELECT spec FROM current_specs
                  WHERE contains(lower(concat_ws(' ', factor_key, spec->>'$.label', spec->>'$.description')),
                                 lower(?))
                  ORDER BY factor_key""",
                [query.strip()],
            ).fetchall()
        return [Definition(**json.loads(row[0])).metadata() for row in rows]

    def revisions(self, key: str) -> list[dict]:
        """Return previously published immutable revisions, latest first, for one key."""
        with self.connection() as db:
            rows = db.execute(
                "SELECT metadata,created_at::VARCHAR FROM releases WHERE factor_key=? ORDER BY created_at DESC,revision DESC",
                [key],
            ).fetchall()
        return [
            {**json.loads(data), "created_at": pd.Timestamp(at).isoformat()} for data, at in rows
        ]

    def latest_revision(self, key: str, market: dict | None = None) -> str | None:
        """Return the latest release; a market scope requires all its stocks and date range.

        Args:
            key: Registered identifier.
            market: Optional fixed market manifest used when automatically binding built-ins.

        Returns:
            Compatible immutable revision ID, or None to allow native computation.
        """
        with self.connection() as db:
            if market is None:
                row = db.execute(
                    "SELECT revision FROM releases WHERE factor_key=? ORDER BY created_at DESC,revision DESC LIMIT 1",
                    [key],
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT r.revision FROM releases r WHERE factor_key=? "
                    "AND (metadata->>'start') <= ? AND (metadata->>'end') >= ? "
                    "AND (SELECT count(*) FROM members m WHERE m.revision=r.revision "
                    "AND m.symbol IN (SELECT unnest(?))) = ? "
                    "ORDER BY created_at DESC,revision DESC LIMIT 1",
                    [
                        key,
                        market["start"],
                        market["end"],
                        market["symbols"],
                        len(market["symbols"]),
                    ],
                ).fetchone()
        return row[0] if row else None

    def describe(self, key: str, revision: str | None = None) -> dict:
        """Resolve one key and optional frozen dataset revision, or fail when unavailable."""
        with self.connection() as db:
            row = db.execute(
                "SELECT metadata,created_at::VARCHAR FROM releases WHERE factor_key=? AND (? IS NULL OR revision=?) "
                "ORDER BY created_at DESC,revision DESC LIMIT 1",
                [key, revision, revision],
            ).fetchone()
        if not row:
            raise ValueError(f"因子 {key} 尚无对应发布数据 {revision or ''}。")
        return {**json.loads(row[0]), "created_at": pd.Timestamp(row[1]).isoformat()}

    @staticmethod
    def save_partition(db: duckdb.DuckDBPyConnection, frame: pd.DataFrame, token: str) -> Partition:
        """Store a validated single-stock partition or reuse its exact content-addressed token."""
        part = Partition(
            symbol=str(frame.symbol.iloc[0]),
            token=token,
            start=str(frame.date.min())[:10],
            end=str(frame.date.max())[:10],
            rows=len(frame),
            valid=int(frame.value.count()),
        )
        exists = db.execute("SELECT metadata FROM partitions WHERE token=?", [token]).fetchone()
        if exists:
            if json.loads(exists[0]) != asdict(part):
                raise ValueError("相同分区指纹对应不同观测范围。")
            return part
        db.register("incoming_values", frame[FIELDS])
        db.execute(
            "INSERT INTO samples SELECT ?,date,symbol,value,available_at FROM incoming_values",
            [token],
        )
        db.execute("INSERT INTO partitions VALUES(?,?)", [token, _json(asdict(part))])
        return part

    @staticmethod
    def revision_id(
        definition: Definition,
        kind: str,
        lineage: dict,
        parts: list[Partition],
    ) -> str:
        return "fl_" + _fingerprint([asdict(definition), kind, lineage, [asdict(p) for p in parts]])

    @staticmethod
    def save_release(
        db: duckdb.DuckDBPyConnection,
        definition: Definition,
        parts: list[Partition],
        kind: str,
        lineage: dict,
    ) -> dict:
        """Expose one fully assembled revision atomically; unreferenced staged pieces stay private."""
        if not parts or len({part.symbol for part in parts}) != len(parts):
            raise ValueError("发布版本需要每只股票恰好一个有效分区。")
        parts = sorted(parts, key=lambda p: p.symbol)
        revision = FactorLibrary.revision_id(
            definition,
            kind,
            lineage,
            parts,
        )
        rows, valid = sum(p.rows for p in parts), sum(p.valid for p in parts)
        meta = {
            "revision": revision,
            "factor_key": definition.factor_key,
            "definition": asdict(definition),
            "storage": kind,
            "lineage": lineage,
            "start": min(p.start for p in parts),
            "end": max(p.end for p in parts),
            "rows": rows,
            "valid": valid,
            "missing": rows - valid,
            "symbol_count": len(parts),
        }
        if not db.execute("SELECT 1 FROM releases WHERE revision=?", [revision]).fetchone():
            memberships = pd.DataFrame(
                [(revision, p.symbol, p.token) for p in parts],
                columns=["revision", "symbol", "token"],
            )
            db.register("incoming_members", memberships)
            db.execute("INSERT INTO members SELECT * FROM incoming_members")
            db.execute(
                "INSERT INTO releases(revision,factor_key,metadata) VALUES(?,?,?)",
                [revision, definition.factor_key, _json(meta)],
            )
        return meta

    def publish(
        self,
        definition: Definition,
        observations: pd.DataFrame,
        lineage: dict,
        *,
        base_revision: str | None = None,
    ) -> dict:
        """Publish or replay a custom immutable dataset in one transaction.

        Args:
            definition: Descriptive, versioned research.* formula.
            observations: [stock-days, date/symbol/value/available_at]. NULL values are retained.
            lineage: Nonempty JSON object naming the source run, datasets or external input.
            base_revision: Optional current revision to extend. Incoming keys replace prior values
                including explicit NULLs. A stale base cannot overwrite a concurrent release.

        Returns:
            Reproducible data revision, visible only after every partition is committed.
        """
        if (
            not definition.factor_key.startswith("research.")
            or not isinstance(lineage, dict)
            or not lineage
        ):
            raise ValueError("发布需要 research.* 定义及非空 lineage。")
        _json(lineage)
        frame = _normalize(observations)
        with self.connection(write=True) as db:
            self._register(db, definition)
            previous = {}
            if base_revision is not None:
                base = db.execute(
                    "SELECT metadata FROM releases WHERE revision=? AND factor_key=?",
                    [base_revision, definition.factor_key],
                ).fetchone()
                if not base or json.loads(base[0])["definition"]["version"] != definition.version:
                    raise ValueError("base_revision 与当前因子及定义版本不匹配。")
                prior = db.execute(
                    "SELECT p.metadata FROM members m JOIN partitions p USING(token) "
                    "WHERE m.revision=?",
                    [base_revision],
                ).fetchall()
                prior_parts = [Partition(**json.loads(row[0])) for row in prior]
                previous = {part.symbol: part for part in prior_parts}
                lineage = {**lineage, "base_revision": base_revision}
            parts = []
            for symbol, stock in frame.groupby("symbol", sort=True):
                old = previous.pop(symbol, None)
                if old:
                    prior_frame = db.execute(
                        "SELECT date,symbol,value,available_at FROM samples WHERE token=?",
                        [old.token],
                    ).df()
                    prior_frame["date"] = prior_frame.date.dt.date
                    stock = (
                        pd.concat([prior_frame, stock], ignore_index=True)
                        .drop_duplicates(["date", "symbol"], keep="last")
                        .sort_values("date")
                    )
                content = stock[FIELDS].to_csv(
                    index=False,
                    float_format="%.17g",
                    na_rep="NULL",
                    lineterminator="\n",
                )
                token = hashlib.sha256(content.encode()).hexdigest()
                parts.append(self.save_partition(db, stock, token))
            parts.extend(previous.values())
            head = db.execute(
                "SELECT revision FROM releases WHERE factor_key=? ORDER BY created_at DESC,revision DESC LIMIT 1",
                [definition.factor_key],
            ).fetchone()
            if base_revision is not None and head[0] != base_revision:
                ordered = sorted(parts, key=lambda part: part.symbol)
                replay_id = self.revision_id(
                    definition,
                    "library",
                    lineage,
                    ordered,
                )
                exists = db.execute(
                    "SELECT metadata FROM releases WHERE revision=?", [replay_id]
                ).fetchone()
                if exists:
                    return json.loads(exists[0])
                raise ValueError("base_revision 已过期，当前版本已被其他写入更新。")
            return self.save_release(
                db,
                definition,
                parts,
                "library",
                lineage,
            )

    def sync(
        self,
        keys: list[str],
        symbols: list[str] | None = None,
        batch_size: int = 16,
    ) -> list[dict]:
        """Register selected warehouse factors and materialize any additional ta factors in stock batches."""
        from .warehouse_sync import sync_factors

        return sync_factors(
            self,
            keys,
            symbols,
            batch_size,
        )

    def coverage(self, day: str | None = None, key: str | None = None) -> dict:
        """Compare latest available factor values with that trading day's historical universe.

        Args:
            day: Optional local market as-of date; defaults to the latest observed session.
            key: Optional factor filter. Source and locally published factors both expose counts.

        Returns:
            Source-date, expected/observed stock counts, and per-factor numeric and missing coverage.
        """
        from .warehouse_sync import live_coverage

        registered = {item["factor_key"] for item in self.catalog()}
        if key is not None and key not in registered:
            raise ValueError(f"未知因子 {key}。")
        report = live_coverage(self.workspace, day)
        if not report.get("date"):
            return report
        desired = [key] if key else sorted(registered)
        metrics = {}
        for name in desired:
            if name in report["factors"]:
                observed = report["observed"]
                item = dict(report["factors"][name])
                valid = item["valid"]
            else:
                revision = self.latest_revision(name)
                frame = (
                    self.query(
                        name,
                        report["date"],
                        report["date"],
                        revision=revision,
                        limit=100000,
                    )
                    if revision
                    else None
                )
                observed = 0 if frame is None else len(frame)
                valid = 0 if frame is None else int(frame.value.count())
                item = {"valid": valid, "missing": observed - valid}
            metrics[name] = {
                **item,
                "observed": observed,
                "unobserved": max(0, report["expected"] - observed),
            }
        return {**report, "factors": metrics}

    def latest_observations(
        self,
        key: str,
        day: str | None = None,
        *,
        symbols: list[str] | None = None,
        as_of: str | None = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        """Read actual rows on the last locally observed trading day on or before day.

        Args:
            key: Registered provider or research factor identifier.
            day: Optional inclusive date bound, defaults to the latest local session.
            symbols: Optional list of ordinary A-share codes.
            as_of: Optional timezone-qualified information cutoff.
            limit: Maximum observation rows, from 1 to 100,000.

        Returns:
            Date/symbol/value/available_at/factor_key/revision/source, ordered by symbol.
            Native DataHub reads have no immutable release ID. Other factors return the
            observations available in the current publication for that exact day.
        """
        from ..datahub import DataHub
        from ..factor_sources import DEFINITIONS

        if type(limit) is not int or not 1 <= limit <= 100_000:
            raise ValueError("limit 应在 1..100000 内。")
        if key not in {item["factor_key"] for item in self.catalog()}:
            raise ValueError(f"未知因子 {key}。")
        codes = _normalized_symbols(symbols) if symbols is not None else None
        cutoff = _time(as_of) if as_of else None
        hub = DataHub(self.workspace)
        session = hub.day(day)["date"]
        empty = pd.DataFrame(columns=[*FIELDS, "factor_key", "revision", "source"])
        if not session:
            return empty
        if key not in DEFINITIONS:
            revision = self.latest_revision(key)
            if revision is None:
                return empty
            return self.query(
                key,
                session,
                session,
                symbols=codes,
                revision=revision,
                as_of=as_of,
                limit=limit,
            )
        values = hub.factors(
            codes,
            session,
            session,
            [key],
        ).rename(columns={key: "value"})
        values["available_at"] = nightly_time(values.date).dt.tz_convert("UTC")
        if cutoff is not None:
            values = values.loc[values.available_at <= cutoff]
        return (
            values.sort_values("symbol")
            .head(limit)
            .assign(factor_key=key, revision=None, source=BUILTINS[key].source)
        )

    def query(
        self,
        key: str,
        start: str | None = None,
        end: str | None = None,
        *,
        symbols: list[str] | None = None,
        revision: str | None = None,
        as_of: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> pd.DataFrame:
        """Return a bounded page with original observation dates, UTC availability and lineage.

        Args:
            key: Namespaced factor key.
            start: Inclusive ISO observation date, defaults to the revision's first day.
            end: Inclusive ISO observation date, defaults to its last day.
            symbols: Optional ordinary SH/SZ A-shares.
            revision: Exact revision; omission selects the latest publication for this key.
            as_of: Optional timezone-qualified timestamp; later-available rows are withheld.
            limit: Page size (1 to 100,000).
            offset: Nonnegative offset into stable date/symbol order.

        Returns:
            Long table [rows, date/symbol/value/available_at/factor_key/revision/source].
        """
        if not isinstance(limit, int) or not 1 <= limit <= 100_000 or offset < 0:
            raise ValueError("limit 应在 1..100000 内，offset 应为非负整数。")
        meta = self.describe(key, revision)
        dates = (start or meta["start"], end or meta["end"])
        if date.fromisoformat(dates[0]) > date.fromisoformat(dates[1]):
            raise ValueError("start 不能晚于 end。")
        symbols = _normalized_symbols(symbols) if symbols is not None else None
        with self.connection() as db:
            members = db.execute(
                "SELECT symbol,token FROM members WHERE revision=? AND (?::VARCHAR[] IS NULL OR symbol IN (SELECT unnest(?::VARCHAR[])))",
                [meta["revision"], symbols, symbols],
            ).df()
        if meta["storage"] == "warehouse":
            from ..warehouse import MarketWarehouse

            path = self.workspace / "warehouse"
            if not (path / "market.duckdb").is_file():
                raise ValueError("已登记的行情仓库不可用。")
            reader = MarketWarehouse(path)._connection()
            body = f"""SELECT f.date,f.symbol,f."{key}" AS value,
                timezone('Asia/Shanghai', f.date + TIME '23:59:00') AS available_at
                FROM daily_factors f JOIN selected m USING(symbol)"""
        else:
            reader = self.connection()
            body = "SELECT date,s.symbol,value,available_at FROM samples s JOIN selected m USING(symbol,token)"
        with reader as db:
            db.register("selected", members)
            if meta["storage"] == "warehouse":
                changed = db.execute(
                    "SELECT count(*) FROM selected m LEFT JOIN jobs j USING(symbol) WHERE "
                    "j.source_sha256 IS DISTINCT FROM m.token OR j.status IS DISTINCT FROM 'complete'"
                ).fetchone()[0]
                if changed:
                    raise ValueError("仓库股票分区缺失或指纹已变化，无法重放原因子版本。")
            result = db.execute(
                f"SELECT * FROM ({body}) q WHERE date BETWEEN ? AND ? "
                "AND (?::TIMESTAMPTZ IS NULL OR available_at <= ?::TIMESTAMPTZ) "
                "ORDER BY date,symbol LIMIT ? OFFSET ?",
                [
                    *dates,
                    _time(as_of) if as_of else None,
                    _time(as_of) if as_of else None,
                    limit,
                    offset,
                ],
            ).df()
        result["available_at"] = pd.to_datetime(result["available_at"], utc=True)
        return result.assign(
            factor_key=key, revision=meta["revision"], source=meta["definition"]["source"]
        )

    def panel(
        self,
        key: str,
        revision: str,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """Align a frozen revision to daily Shanghai decision times, respecting late publications.

        Args:
            key: Factor identifier.
            revision: Immutable fl_ revision.
            prices: Market grid [trade dates, selected stock codes]. Daily signals form after 23:59.
        Returns:
            Float64 [trade dates, stock codes] with NULL where unavailable. Late observations
            appear on the earliest eligible decision date, with the latest observed day winning ties.
        """
        if prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
            raise ValueError("prices 需要按日期升序的非空且唯一的交易日索引。")
        meta = self.describe(key, revision)
        dates = pd.DatetimeIndex(prices.index).normalize()
        cutoff = (
            dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=23, minutes=59)
        ).tz_convert("UTC")
        output = pd.DataFrame(
            np.nan,
            index=prices.index,
            columns=prices.columns,
            dtype=float,
        )
        if dates[-1].date().isoformat() < meta["start"]:
            return output
        previous_decision = dates[0].tz_localize("Asia/Shanghai") - pd.Timedelta(microseconds=1)
        if (self.workspace / "warehouse" / "market.duckdb").is_file() or (
            self.workspace / "datahub" / "daily.duckdb"
        ).is_file():
            from ..datahub import DataHub

            previous_days = DataHub(self.workspace).sessions(
                (dates[0] - pd.Timedelta(days=45)).date().isoformat(),
                (dates[0] - pd.Timedelta(days=1)).date().isoformat(),
            )
            if previous_days:
                previous_decision = pd.Timestamp(
                    previous_days[-1], tz="Asia/Shanghai"
                ) + pd.Timedelta(hours=23, minutes=59)
        codes = list(prices.columns)
        # Read earlier observation dates too: a delayed release may first become usable in this window.
        for start_index in range(0, len(codes), 16):
            subset = codes[start_index : start_index + 16]
            offset = 0
            while True:
                frame = self.query(
                    key,
                    end=dates[-1].date().isoformat(),
                    symbols=subset,
                    revision=meta["revision"],
                    limit=25_000,
                    offset=offset,
                )
                if frame.empty:
                    break
                ready = cutoff.searchsorted(pd.DatetimeIndex(frame.available_at))
                # A weekend/holiday release first enters the following exchange decision window.
                eligible = (ready < len(cutoff)) & (frame.available_at > previous_decision)
                block = frame.loc[eligible].copy()
                if not block.empty:
                    block["effective"] = dates[ready[eligible]]
                    latest = block.drop_duplicates(["effective", "symbol"], keep="last")
                    for symbol, stock in latest.groupby("symbol"):
                        output.loc[stock.effective, symbol] = stock.value.to_numpy()
                offset += len(frame)
                if len(frame) < 25_000:
                    break
        return output.where(prices.notna())

    def import_run(
        self,
        service: Any,
        run_id: str,
        node_id: str,
        definition: Definition,
    ) -> dict:
        """Publish the completed node's date-by-stock signals with original run and market lineage."""
        from .research import import_signals

        return import_signals(
            self,
            service,
            run_id,
            node_id,
            definition,
        )
