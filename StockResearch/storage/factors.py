"""Versioned stock factor snapshots tied to a specific, immutable market universe."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cached_property, lru_cache
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

import duckdb
import numpy as np
import pandas as pd

from StockResearch.storage.factor_sources import DEFINITIONS, local_values, remote_values
from StockResearch.factor_library import FactorLibrary
from StockResearch.factor_library.definitions import BUILTINS, EXTRA_TA, Definition, native_extra
from StockResearch.storage.market import BAR_FIELDS, StockMarket


_FACTOR_LOCK = RLock()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS factor_snapshots (
    factor_snapshot_id VARCHAR PRIMARY KEY,
    market_snapshot_id VARCHAR NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    metadata JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS factor_observations (
    factor_snapshot_id VARCHAR NOT NULL,
    factor_key VARCHAR NOT NULL,
    date DATE NOT NULL,
    symbol VARCHAR NOT NULL,
    value DOUBLE,
    PRIMARY KEY(factor_snapshot_id, factor_key, date, symbol)
);
"""


class FactorStore:
    """Persist provider observations and open-source factor calculations in DuckDB."""

    def __init__(self, market: StockMarket, database: Path | None = None) -> None:
        self.market = market
        self.database = database or market.database.with_name("factors.duckdb")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as connection:
            connection.execute(_SCHEMA)

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        # Serialize writers across CLI and web processes. Provider I/O happens outside the lock.
        with _FACTOR_LOCK, self.database.with_suffix(".lock").open("ab") as lockfile:
            if os.name == "posix":
                import fcntl

                fcntl.flock(lockfile, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with duckdb.connect(str(self.database), read_only=not write) as connection:
                yield connection

    @cached_property
    def library(self) -> FactorLibrary:
        """Access the workspace's shared registry and immutable published signal observations."""
        return FactorLibrary(self.database.parent)

    @lru_cache(maxsize=16)
    def _matches_warehouse(self, market_id: str) -> bool:
        """Verify that automatic library inputs share the research snapshot's exact price observations."""
        from StockResearch.storage.warehouse import MarketWarehouse

        folder = self.library.workspace / "warehouse"
        if not (folder / "market.duckdb").is_file():
            return False
        manifest = self.market.describe(market_id)
        history = MarketWarehouse(folder)
        if not history.covers(manifest["symbols"], manifest["start"], manifest["end"]):
            return False
        frozen = (
            self.market.bars(market_id)[BAR_FIELDS]
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        latest = history.read(manifest["symbols"], manifest["start"], manifest["end"])[
            BAR_FIELDS
        ].reset_index(drop=True)
        return frozen.equals(latest)

    def current_library_revision(self, key: str, market: dict) -> str | None:
        """Use recorded native export provenance before considering independently published inputs."""
        if key not in BUILTINS:
            return self.library.latest_revision(key)
        candidate = self.library.latest_revision(key, market)
        if not candidate:
            return None
        if key in DEFINITIONS:
            # An identical price tape cannot prove the vintage of a reported valuation or
            # the original warmup history of an export. Keep its exact source if present.
            if key.startswith("baostock.") or self._has_registered_export(market["snapshot_id"]):
                return None
        return candidate if self._matches_warehouse(market["snapshot_id"]) else None

    def _has_registered_export(self, market_id: str) -> bool:
        """Check for a frozen DataHub or historical warehouse export without reading its values."""
        from StockResearch.datahub.storage import Sidecar
        from StockResearch.storage.warehouse import MarketWarehouse

        folder = self.market.database.parent
        sources = []
        if (folder / "datahub" / "daily.duckdb").is_file():
            sources.append(Sidecar(folder / "datahub").connection)
        if (folder / "warehouse" / "market.duckdb").is_file():
            sources.append(MarketWarehouse(folder / "warehouse")._connection)
        for connect in sources:
            with connect() as db:
                if db.execute("SELECT 1 FROM exports WHERE snapshot_id=?", [market_id]).fetchone():
                    return True
        return False

    def catalog(self) -> list[dict[str, str]]:
        """Return all registered factor keys, sources, units, labels and definitions."""
        return self.library.catalog()

    def snapshots(self, market_snapshot_id: str | None = None) -> list[dict[str, Any]]:
        """List immutable manifests, newest first.

        Args:
            market_snapshot_id: Optional restriction to a given price universe and version.

        Returns:
            One decoded manifest per factor snapshot.
        """
        query = "SELECT metadata FROM factor_snapshots"
        arguments = []
        if market_snapshot_id is not None:
            query += " WHERE market_snapshot_id=?"
            arguments.append(market_snapshot_id)
        with self._connection() as connection:
            records = connection.execute(query + " ORDER BY created_at DESC", arguments).fetchall()
        return [json.loads(record[0]) for record in records]

    def describe(self, factor_snapshot_id: str) -> dict[str, Any]:
        """Read the provenance, coverage and schema of a single snapshot.

        Args:
            factor_snapshot_id: Published immutable factor snapshot ID.

        Returns:
            Manifest containing market version, factor definitions, units and coverage.
        """
        with self._connection() as connection:
            row = connection.execute(
                "SELECT metadata FROM factor_snapshots WHERE factor_snapshot_id=?",
                [factor_snapshot_id],
            ).fetchone()
        if row is None:
            raise ValueError(f"因子快照 {factor_snapshot_id!r} 不存在。")
        return json.loads(row[0])

    def materialize(
        self,
        market_snapshot_id: str,
        factor_keys: list[str],
        *,
        library_revisions: dict[str, str] | None = None,
    ) -> str:
        """Fetch or calculate stock factors and atomically commit a new version.

        Args:
            market_snapshot_id: Existing immutable stock price snapshot.
            factor_keys: Unique keys selected from catalog(), across any supported providers.
            library_revisions: Optional exact shared library revisions (fl_*) for selected keys.

        Returns:
            Content-addressed ID shared by repeat ingestions of identical inputs and values.
        """
        if not isinstance(factor_keys, list) or not factor_keys:
            raise ValueError("factor_keys 应为包含至少一个已登记因子的列表。")
        available = {item["factor_key"] for item in self.catalog()}
        if not all(isinstance(key, str) and key in available for key in factor_keys):
            raise ValueError("factor_keys 包含未知因子，请先查看因子目录。")
        keys = sorted(set(factor_keys))
        if len(keys) != len(factor_keys):
            raise ValueError("factor_keys 中的因子代码应唯一。")
        manifest = self.market.describe(market_snapshot_id)
        pins = dict(library_revisions or {})
        if set(pins) - set(keys):
            raise ValueError("library_revisions 包含未选择的因子。")
        for key in keys:
            if key not in pins:
                current = self.current_library_revision(key, manifest)
                if current:
                    pins[key] = current
        if pins or any(key not in DEFINITIONS for key in keys):
            return self._library_snapshot(manifest, keys, pins)
        values, provenance = self._source_values(manifest, keys)
        return self._publish(manifest, values, warehouse_source=provenance)

    def _source_values(self, manifest: dict, keys: list[str]) -> tuple[pd.DataFrame, dict | None]:
        """Read the exact exported observations or compute the original source factors without writing."""
        market_snapshot_id = manifest["snapshot_id"]
        warehouse_directory = self.market.database.parent / "warehouse"
        export = None
        if (self.market.database.parent / "datahub" / "daily.duckdb").is_file():
            from StockResearch.datahub import DataHub

            export = DataHub(self.market.database.parent).research_factors(
                market_snapshot_id, keys, manifest
            )
        elif (warehouse_directory / "market.duckdb").is_file():
            from StockResearch.storage.warehouse import MarketWarehouse

            export = MarketWarehouse(warehouse_directory).read_export_factors(
                market_snapshot_id, keys, manifest
            )
        if export is not None:
            return export
        bars = self.market.bars(market_snapshot_id)
        bars["date"] = pd.to_datetime(bars["date"]).astype("datetime64[ns]")
        bars = bars.set_index(["date", "symbol"]).sort_index()
        requested = [key for key in keys if key.startswith("baostock.")]
        local = [key for key in keys if key not in requested]
        sources = []
        if requested:
            sources.append(remote_values(bars, requested))
        if local:
            sources.append(local_values(bars, local))

        # Halt-day prices may be unchanged marks. Avoid claiming a tradeable observation.
        values = pd.concat(sources, axis=1)[keys].astype(float).where(bars["tradable"], axis=0)
        if np.isinf(values.to_numpy()).any():
            raise ValueError("因子结果包含无穷值，无法发布版本。")
        empty = values.columns[values.isna().all()].tolist()
        if empty:
            raise ValueError(f"因子在该股票池与时间范围内没有有效观测：{', '.join(empty)}。")
        return values, None

    def _library_snapshot(
        self,
        manifest: dict,
        keys: list[str],
        pins: dict[str, str],
    ) -> str:
        """Align published signals to the market grid and freeze their actual nightly availability."""
        market_id = manifest["snapshot_id"]
        bars = self.market.bars(market_id)
        prices = self.market.prices(market_id)
        index = bars.set_index(["date", "symbol"]).sort_index().index
        values = pd.DataFrame(index=index)
        source_keys = [key for key in keys if key in DEFINITIONS and key not in pins]
        provenance = None
        if source_keys:
            source, provenance = self._source_values(manifest, source_keys)
            values[source_keys] = source.reindex(index)
        for key in keys:
            if key in pins:
                panel = self.library.panel(key, pins[key], prices)
                values[key] = (
                    panel.rename_axis(index="date", columns="symbol").stack().reindex(index)
                )
            elif key in EXTRA_TA:
                result = native_extra(bars, key).set_index(["date", "symbol"])["value"]
                values[key] = result.reindex(index)
            elif key not in source_keys:
                raise ValueError(f"自定义因子 {key} 尚无观测版本，请先发布。")
        if values.isna().all().any():
            raise ValueError(
                f"在当前行情与可用时点内无有效观测：{values.columns[values.isna().all()].tolist()}"
            )
        return self._publish(
            manifest,
            values[keys],
            warehouse_source=provenance,
            library_revisions=pins,
        )

    def _publish(
        self,
        market: dict[str, Any],
        values: pd.DataFrame,
        warehouse_source: dict | None = None,
        library_revisions: dict[str, str] | None = None,
    ) -> str:
        """Fingerprint provenance and normalized observations before publishing in one transaction."""
        keys = list(values)
        providers = {key.split(".")[0] for key in keys}
        versions = {
            "quant_lab_factor_protocol": "1",
            "pandas": version("pandas"),
            "numpy": version("numpy"),
        }
        if "qlib" in providers:
            versions["qlib_formulas"] = "v0.9.7"
        for dependency in providers & {"ta", "baostock"}:
            versions[dependency] = version(dependency)
        definitions = []
        for key in keys:
            if key in (library_revisions or {}):
                frozen = self.library.describe(key, library_revisions[key])["definition"]
                definitions.append(Definition(**frozen).metadata())
            elif key in DEFINITIONS:
                definitions.append(DEFINITIONS[key].metadata())
            else:
                definitions.append(BUILTINS[key].metadata())
        lineage = {
            "market_snapshot_id": market["snapshot_id"],
            "market_content_sha256": market["content_sha256"],
            "factor_keys": keys,
            "definitions": definitions,
            "versions": versions,
            "availability": "日线收盘后使用；保留下载日可见的历史值。",
            "missing_policy": "缺失、停牌、未预热和无定义的值留空。",
        }
        if library_revisions:
            lineage["library_revisions"] = library_revisions
        if warehouse_source is not None:
            lineage["warehouse"] = warehouse_source
        digest = hashlib.sha256(json.dumps(lineage, ensure_ascii=False, sort_keys=True).encode())
        digest.update(
            values.to_csv(na_rep="NULL", float_format="%.17g", lineterminator="\n").encode()
        )
        signature = digest.hexdigest()
        snapshot_id = f"fac_{signature[:24]}"
        created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        coverage = [
            {
                "factor_key": key,
                "rows": len(values),
                "valid": int(values[key].count()),
                "missing": int(values[key].isna().sum()),
                "by_symbol": {
                    symbol: int(count)
                    for symbol, count in values[key].groupby(level="symbol").count().items()
                },
            }
            for key in keys
        ]
        metadata = {
            **lineage,
            "factor_snapshot_id": snapshot_id,
            "content_sha256": signature,
            "created_at": created_at,
            "symbols": market["symbols"],
            "start": market["start"],
            "end": market["end"],
            "row_count": values.size,
            "coverage": coverage,
        }
        observations = values.reset_index().melt(
            id_vars=["date", "symbol"],
            var_name="factor_key",
            value_name="value",
        )
        with self._connection(write=True) as connection:
            connection.begin()
            exists = connection.execute(
                "SELECT 1 FROM factor_snapshots WHERE factor_snapshot_id=?", [snapshot_id]
            ).fetchone()
            if not exists:
                connection.execute(
                    "INSERT INTO factor_snapshots VALUES (?,?,?,?)",
                    [
                        snapshot_id,
                        market["snapshot_id"],
                        created_at,
                        json.dumps(metadata, ensure_ascii=False),
                    ],
                )
                connection.register("factor_batch", observations)
                connection.execute(
                    "INSERT INTO factor_observations BY NAME SELECT ? AS factor_snapshot_id, * FROM factor_batch",
                    [snapshot_id],
                )
            connection.commit()
        return snapshot_id

    def panel(
        self,
        factor_snapshot_id: str,
        factor_key: str,
        market_snapshot_id: str,
    ) -> pd.DataFrame:
        """Load a single immutable factor as a research-ready signal.

        Args:
            factor_snapshot_id: Factor version returned by materialize().
            factor_key: Key included in the pinned factor version.
            market_snapshot_id: Active experiment's market version.

        Returns:
            Float64 matrix [exchange sessions, market symbols]. Listing gaps,
            unavailable observations and signal warmup appear as NaN.
        """
        manifest = self.describe(factor_snapshot_id)
        if manifest["market_snapshot_id"] != market_snapshot_id:
            raise ValueError("因子快照和研究行情快照版本不一致。")
        if factor_key not in manifest["factor_keys"]:
            raise ValueError(f"因子快照没有包含 {factor_key!r}。")
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT date, symbol, value FROM factor_observations
                   WHERE factor_snapshot_id=? AND factor_key=? ORDER BY date, symbol""",
                [factor_snapshot_id, factor_key],
            ).df()
        panel = rows.pivot(index="date", columns="symbol", values="value")
        panel.columns.name = None
        calendar = self.market.prices(market_snapshot_id)
        return panel.reindex(index=calendar.index, columns=calendar.columns).astype(float)
