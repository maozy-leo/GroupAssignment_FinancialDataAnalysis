"""Size stock-day data using real observations and the warehouse's physical column layouts."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import duckdb


_BLOCK_BYTES = 262_144
_LAYOUTS = ("bars", "single_factor", "wide_factors", "indexed_long_factors")
_DEFAULT_HOME = Path(__file__).resolve().parents[1] / "runtime"


def _literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _column(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _materialize_sample(
    connection: duckdb.DuckDBPyConnection,
    factor_snapshot: str | None,
    max_symbols: int,
) -> dict[str, Any]:
    """Select a bounded real universe and construct corresponding warehouse layouts.

    Args:
        connection: In-memory connection with read-only market and factor stores attached.
        factor_snapshot: Specific factor snapshot or None to use the richest published one.
        max_symbols: Maximum sampled stocks, chosen in canonical code order.

    Returns:
        Source identifiers, dates, actual stock-day count, symbols and factor keys.
    """
    if factor_snapshot:
        row = connection.execute(
            "SELECT metadata FROM f.factor_snapshots WHERE factor_snapshot_id = ?",
            [factor_snapshot],
        ).fetchone()
    else:
        row = connection.execute(
            "SELECT metadata FROM f.factor_snapshots "
            "ORDER BY json_array_length(metadata, '$.factor_keys') DESC, created_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        raise ValueError("没有可用于容量标定的真实因子快照。")

    metadata = json.loads(row[0])
    symbols = sorted(metadata["symbols"])[:max_symbols]
    connection.execute("CREATE TEMP TABLE universe(symbol VARCHAR PRIMARY KEY)")
    connection.executemany("INSERT INTO universe VALUES (?)", [(symbol,) for symbol in symbols])
    market_id = metadata["market_snapshot_id"]
    manifest = json.loads(connection.execute(
        "SELECT metadata FROM m.snapshots WHERE snapshot_id=?", [market_id]
    ).fetchone()[0])
    if manifest.get("warehouse_reference"):
        from ..datahub import DataHub

        path = connection.execute("SELECT path FROM duckdb_databases() WHERE database_name='m'").fetchone()[0]
        frame = DataHub(Path(path).parent).bars(symbols, manifest["requested_start"], manifest["requested_end"])
        connection.register("source_observations", frame)
        connection.execute("CREATE TEMP TABLE sampled_bars AS SELECT * FROM source_observations ORDER BY symbol,date")
        connection.unregister("source_observations")
    else:
        connection.execute(
            "CREATE TEMP TABLE sampled_bars AS "
            "SELECT b.* EXCLUDE(snapshot_id) FROM m.bars b JOIN universe USING(symbol) "
            "WHERE b.snapshot_id = ? ORDER BY symbol, date",
            [metadata["market_snapshot_id"]],
        )
    connection.execute(
        "CREATE TEMP TABLE sampled_long AS "
        "SELECT b.* FROM f.factor_observations b JOIN universe USING(symbol) "
        "WHERE b.factor_snapshot_id = ? ORDER BY factor_key, date, symbol",
        [metadata["factor_snapshot_id"]],
    )
    connection.execute(
        "CREATE TEMP TABLE sampled_wide AS PIVOT sampled_long ON factor_key USING first(value) "
        "GROUP BY symbol, date ORDER BY symbol, date"
    )
    single_key = (
        "qlib.ma20" if "qlib.ma20" in metadata["factor_keys"] else metadata["factor_keys"][0]
    )
    connection.execute(
        f"CREATE TEMP TABLE sampled_single AS "
        f"SELECT symbol,date,{_column(single_key)} FROM sampled_wide ORDER BY symbol,date"
    )
    first, last, rows = connection.execute(
        "SELECT min(date), max(date), count(*) FROM sampled_bars"
    ).fetchone()
    missing = connection.execute(
        "SELECT count(*) FROM sampled_bars b FULL JOIN sampled_wide f USING (date,symbol) "
        "WHERE b.symbol IS NULL OR f.symbol IS NULL"
    ).fetchone()[0]
    if rows == 0 or missing:
        raise ValueError("行情与因子快照没有一致的股票日覆盖，无法标定。")
    return {
        "market_snapshot_id": metadata["market_snapshot_id"],
        "factor_snapshot_id": metadata["factor_snapshot_id"],
        "symbols": symbols,
        "start": first.isoformat(),
        "end": last.isoformat(),
        "stock_days": rows,
        "factor_keys": metadata["factor_keys"],
        "single_factor_key": single_key,
    }


def _write_layout(
    connection: duckdb.DuckDBPyConnection,
    layout: str,
    path: Path,
    include_rows: bool,
) -> int:
    """Checkpoint an isolated DuckDB file to measure allocated data and fixed overhead.

    Args:
        connection: Connection containing sampled sorted source tables.
        layout: Warehouse bars, one factor, all wide factors or the legacy indexed long table.
        path: Fresh destination database file in the experiment temporary directory.
        include_rows: Insert observations if true, otherwise create an identical empty table.

    Returns:
        Logical on-disk bytes after detach and checkpoint (including the file header).
    """
    source = {
        "bars": "sampled_bars",
        "single_factor": "sampled_single",
        "wide_factors": "sampled_wide",
        "indexed_long_factors": "sampled_long",
    }[layout]
    columns = connection.execute(f"DESCRIBE {source}").fetchall()
    schema = ", ".join(f"{_column(name)} {kind}" for name, kind, *_ in columns)
    if layout == "indexed_long_factors":
        schema += ", PRIMARY KEY(factor_snapshot_id, factor_key, date, symbol)"
    connection.execute(f"ATTACH {_literal(path)} AS trial (BLOCK_SIZE {_BLOCK_BYTES})")
    try:
        connection.execute(f"CREATE TABLE trial.observations({schema})")
        if include_rows:
            connection.execute(f"INSERT INTO trial.observations SELECT * FROM {source}")
        connection.execute("CHECKPOINT trial")
    finally:
        connection.execute("DETACH trial")
    return path.stat().st_size


def _read_probe(path: Path, operation: str) -> dict[str, int]:
    """Measure RSS in an isolated reader and report owned dataframe bytes if materialized.

    Args:
        path: A benchmark database with one observations table.
        operation: aggregate, stream, prices, or frame.

    Returns:
        Process peak RSS (OS high-water mark) and pandas deep memory bytes.
        RSS includes Python, pandas and DuckDB allocations and is specific to the sample.
    """
    import pandas as pd  # Include the same interpreter/library baseline in every measurement.

    def peak_rss() -> int:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)

    baseline = peak_rss()
    frame_bytes = 0
    index_bytes = 0
    with duckdb.connect(str(path), read_only=True) as reader:
        reader.execute("SET threads = 2")
        if operation == "aggregate":
            reader.execute(
                "SELECT symbol, avg(adj_close) FROM observations GROUP BY symbol"
            ).fetchall()
        elif operation == "stream":
            cursor = reader.execute("SELECT symbol, date, adj_close FROM observations")
            while batch := cursor.fetchmany(1024):
                sum(row[2] for row in batch)
        else:
            if operation == "prices":
                frame: pd.DataFrame = (
                    reader.sql(
                        "PIVOT observations ON symbol USING first(adj_close) GROUP BY date ORDER BY date"
                    )
                    .df()
                    .set_index("date")
                )
            else:
                frame = reader.sql("SELECT * FROM observations").df()
            frame_bytes = int(frame.memory_usage(index=True, deep=True).sum())
            index_bytes = int(frame.index.memory_usage(deep=True))
    return {
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak_rss(),
        "frame_bytes": frame_bytes,
        "index_bytes": index_bytes,
    }


def measure_capacity(
    home: Path,
    stock_days: int,
    max_symbols: int = 8,
    factor_snapshot: str | None = None,
) -> dict[str, Any]:
    """Benchmark available history and project a single market vintage to a row count.

    Args:
        home: Workspace containing market.duckdb and factors.duckdb.
        stock_days: Number of observed (stock, trading date) pairs in the target universe.
        max_symbols: Number of actual stocks to sample, between one and thirty-two.
        factor_snapshot: Optional immutable factor version from the local store.

    Returns:
        Sample coverage, projected checkpointed bytes by layout and separate reader RSS.
        Projected disk sizes exclude write-ahead logs, temporary space and saved experiments.
        OS process peaks are reported only for the sample and are never scaled by row count.
    """
    if stock_days < 1 or not 1 <= max_symbols <= 32:
        raise ValueError("stock_days 必须为正数，max_symbols 必须在 1 至 32 之间。")
    for name in ("market", "factors"):
        if not (home / f"{name}.duckdb").is_file():
            raise ValueError(f"{home} 中缺少 {name}.duckdb。")

    with (
        tempfile.TemporaryDirectory(prefix="quant_lab_capacity_") as folder,
        duckdb.connect() as db,
    ):
        root = Path(folder)
        db.execute("SET threads = 2")
        # ATTACH holds DuckDB's OS read lock until DETACH. Coordinate with the
        # stores' writers, then release both source files before the RSS subprocesses.
        with ExitStack() as sources:
            for alias, name in (("m", "market"), ("f", "factors")):
                lease = sources.enter_context((home / f"{name}.lock").open("ab"))
                fcntl.flock(lease, fcntl.LOCK_SH)
                db.execute(f"ATTACH {_literal(home / f'{name}.duckdb')} AS {alias} (READ_ONLY)")
                sources.callback(db.execute, f"DETACH {alias}")
            sample = _materialize_sample(db, factor_snapshot, max_symbols)
        layouts = {}
        for layout in _LAYOUTS:
            empty = _write_layout(
                db,
                layout,
                root / f"empty_{layout}.duckdb",
                False,
            )
            size = _write_layout(
                db,
                layout,
                root / f"{layout}.duckdb",
                True,
            )
            unit = (size - empty) / sample["stock_days"]
            layouts[layout] = {
                "empty_file_bytes": empty,
                "observed_file_bytes": size,
                "bytes_per_stock_day": unit,
                "projected_bytes": math.ceil(unit * stock_days) + empty,
            }
        probes = {}
        for name, layout, operation in (
            ("sql_aggregate", "bars", "aggregate"),
            ("stream_1024", "bars", "stream"),
            ("adjusted_close_matrix", "bars", "prices"),
            ("bars_frame", "bars", "frame"),
            ("single_factor_frame", "single_factor", "frame"),
            ("wide_factor_frame", "wide_factors", "frame"),
            ("indexed_long_factor_frame", "indexed_long_factors", "frame"),
        ):
            response = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "StockResearch.capacity",
                    "--probe",
                    str(root / f"{layout}.duckdb"),
                    operation,
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[2],
            )
            probes[name] = json.loads(response.stdout)
        row_frames = (
            "bars_frame",
            "single_factor_frame",
            "wide_factor_frame",
            "indexed_long_factor_frame",
        )
        frames = {
            name: math.ceil(
                (probes[name]["frame_bytes"] - probes[name]["index_bytes"])
                * stock_days
                / sample["stock_days"]
            )
            + probes[name]["index_bytes"]
            for name in row_frames
        }
        return {
            "sample": sample,
            "target_stock_days": stock_days,
            "duckdb_version": duckdb.__version__,
            "block_bytes": _BLOCK_BYTES,
            "disk_layouts": layouts,
            "sample_reader_memory": probes,
            "projected_pandas_frame_bytes": frames,
            "float64_payload_bytes": {
                "one_value_per_stock_day": stock_days * 8,
                "all_factors_per_stock_day": stock_days * 8 * len(sample["factor_keys"]),
            },
        }


def main() -> None:
    """Run the read-only capacity benchmark or an isolated internal memory probe."""
    parser = argparse.ArgumentParser(description="以本地真实股票日及因子值估计仓库容量。")
    parser.add_argument("--home", type=Path, default=_DEFAULT_HOME)
    parser.add_argument("--stock-days", type=int, help="预期已上市股票与交易日的组合数量")
    parser.add_argument("--max-symbols", type=int, default=8)
    parser.add_argument("--factor-snapshot")
    parser.add_argument("--probe", nargs=2, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.probe:
        result = _read_probe(Path(options.probe[0]), options.probe[1])
    elif options.stock_days:
        result = measure_capacity(
            home=options.home,
            stock_days=options.stock_days,
            max_symbols=options.max_symbols,
            factor_snapshot=options.factor_snapshot,
        )
    else:
        parser.error("请指定 --stock-days。")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
