"""Build immutable market or simulated DuckDB snapshots from the course caches."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from FinalProject.contracts import MARKET, SIMULATED
from FinalProject.data.repository import DEFAULT_DB

PROJECT = Path(__file__).resolve().parents[1]
COURSE = PROJECT.parents[1] / "Assignments" / "Group_Final_Assignment"
ASSIGNMENT_DB = PROJECT.parent / "Assignment1" / "data" / "data.duckdb"
VERSION = "1.0"
QUOTE_FIELDS = ["close", "open", "high", "low", "volume", "amount"]
INSTRUMENT_FIELDS = [
    "instrument_id",
    "name",
    "asset_class",
    "price_basis",
    "native_frequency",
]


@dataclass(frozen=True)
class SourceBatch:
    """Rows from one named source. The raw grain is one asset and observation date."""

    source_id: str
    rows: pd.DataFrame
    is_curve: bool = False


def _weekly_stocks(path: Path) -> SourceBatch:
    """Convert course weekly stock matrix columns into individually keyed quotes.

    Args:
        path: CSV with a date column and exchange-prefixed ticker columns.

    Returns:
        One quote per week and ticker, preserving missing cells for the audit.
    """
    wide = pd.read_csv(path)
    rows = wide.melt(id_vars="date", var_name="symbol", value_name="close")
    rows["instrument_id"] = rows["symbol"].str[3:] + "." + rows["symbol"].str[:2].str.upper()
    rows["name"] = rows["instrument_id"]
    rows["asset_class"] = "stock"
    rows["price_basis"] = "course_weekly_unspecified"
    rows["native_frequency"] = "weekly"
    return SourceBatch("course/price_matrix.csv", rows)


def _etf_bars(path: Path) -> SourceBatch:
    """Map Chinese quote and volume headers to the market-bar schema.

    Args:
        path: Course 50ETF forward-adjusted daily quote CSV.

    Returns:
        Normalized ETF source batch with native daily frequency.
    """
    names = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
    }
    rows = pd.read_csv(path).rename(columns=names)
    rows["instrument_id"] = "510050.SH"
    rows["name"] = "50ETF"
    rows["asset_class"] = "etf"
    rows["price_basis"] = "forward_adjusted"
    rows["native_frequency"] = "daily"
    return SourceBatch("course/etf_510050_daily.csv", rows)


def _assignment_sources(path: Path) -> list[SourceBatch]:
    """Import index, ETF and government yield observations from Assignment 1.

    Args:
        path: Existing read-only Assignment 1 DuckDB database.

    Returns:
        Separate batches for market prices and decimal government yields.
    """
    with duckdb.connect(str(path), read_only=True) as connection:
        prices = connection.execute("""
            SELECT CASE WHEN asset_id = 'POLICY_BOND_7_10_PROXY' THEN '511520.SH'
                        ELSE substr(symbol, 3) || '.' || upper(substr(symbol, 1, 2))
                   END AS instrument_id,
                   asset_name AS name, asset_class, return_type AS price_basis,
                   'daily' AS native_frequency, trade_date AS date, close
            FROM index_daily JOIN assets USING (asset_id)
        """).df()
        yields = connection.execute("""
            SELECT 'CN_GOV' AS curve_id, tenor_years, trade_date AS date, yield_decimal
            FROM gov_yield_daily
        """).df()
    return [
        SourceBatch("Assignment1/index_daily", prices),
        SourceBatch("Assignment1/gov_yield_daily", yields, is_curve=True),
    ]


def _simulated_bars(path: Path) -> SourceBatch:
    """Validate the simulation marker and retain the actual synthetic asset IDs.

    Args:
        path: Course synthetic daily price CSV.

    Returns:
        A daily quote batch explicitly labeled with a synthetic price basis.
    """
    rows = pd.read_csv(path).rename(columns={"code": "instrument_id"})
    if set(rows["source"]) != {"SIMULATED"}:
        raise ValueError(f"Expected 'source' = SIMULATED in {path.name}.")
    rows["native_frequency"] = "daily"
    rows["asset_class"] = "simulated_security"
    rows["price_basis"] = "synthetic"
    return SourceBatch("course_simulation/daily_prices.csv", rows)


def _insert_frame(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
) -> None:
    connection.register("input_rows", frame)
    try:
        connection.execute(f"INSERT INTO {table} BY NAME SELECT * FROM input_rows")
    finally:
        connection.unregister("input_rows")


def _publish_batch(
    connection: duckdb.DuckDBPyConnection,
    snapshot_id: str,
    batch: SourceBatch,
) -> None:
    """Validate dates, identifiers, quotes and duplicate keys before storing a batch.

    Args:
        connection: Database connection inside a snapshot publication transaction.
        snapshot_id: Immutable snapshot identifier.
        batch: Raw normalized quotes or yields from one source.

    Returns:
        None. Inserts validated rows and one audit entry into the transaction.
    """
    rows = batch.rows.copy()
    rows["date"] = pd.to_datetime(rows["date"], errors="raise").dt.normalize()
    if rows.empty or rows["date"].isna().any():
        raise ValueError(f"Missing observation dates in {batch.source_id}.")
    value = "yield_decimal" if batch.is_curve else "close"
    rows[value] = pd.to_numeric(rows[value], errors="raise")
    missing = rows[value].isna()
    if missing.any() and batch.source_id != "course/price_matrix.csv":
        raise ValueError(f"Unexpected missing {value} in {batch.source_id}.")
    missing_counts = rows.loc[missing].groupby("date").size()
    details = {
        "missing_assets_by_date": {d.date().isoformat(): int(n) for d, n in missing_counts.items()}
    }
    accepted = rows.loc[~missing].copy()
    if accepted.empty or not np.isfinite(accepted[value]).all():
        raise ValueError(f"Expected finite {value} observations in {batch.source_id}.")

    if batch.is_curve:
        keys = ["curve_id", "tenor_years", "date"]
        observed = accepted[[*keys, value]].drop_duplicates()
        table = "yield_observations"
        date_column = "observation_date"
    else:
        if (accepted["close"] <= 0).any():
            raise ValueError(f"Nonpositive close in {batch.source_id}.")
        metadata = accepted[INSTRUMENT_FIELDS].drop_duplicates().copy()
        if metadata.isna().any().any() or metadata["instrument_id"].duplicated().any():
            raise ValueError(f"Inconsistent instrument metadata in {batch.source_id}.")
        metadata["snapshot_id"] = snapshot_id
        metadata["source_id"] = batch.source_id
        _insert_frame(connection, "instruments", metadata)
        accepted = accepted.rename(columns={"native_frequency": "frequency"})
        keys = ["instrument_id", "frequency", "date"]
        observed = accepted.reindex(columns=[*keys, *QUOTE_FIELDS]).drop_duplicates()
        optional_quotes = observed[QUOTE_FIELDS[1:]].apply(pd.to_numeric, errors="raise")
        if (
            np.isinf(optional_quotes.to_numpy(dtype=float)).any()
            or (optional_quotes < 0).any().any()
        ):
            raise ValueError(f"Invalid optional quote, volume or amount in {batch.source_id}.")
        table = "market_bars"
        date_column = "bar_date"

    if observed.duplicated(keys).any():
        raise ValueError(f"Conflicting observations for the same key in {batch.source_id}.")
    # Times are local to Shanghai. Weekly observations retain the source Sunday
    # label; yields are conservatively available at the end of their date.
    close_hour = 23 if batch.is_curve else 15
    observed["available_at"] = observed["date"] + pd.Timedelta(hours=close_hour)
    observed["snapshot_id"] = snapshot_id
    _insert_frame(connection, table, observed.rename(columns={"date": date_column}))
    connection.execute(
        "INSERT INTO ingestion_audit VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            snapshot_id,
            batch.source_id,
            len(rows),
            len(observed),
            len(accepted) - len(observed),
            int(missing.sum()),
            observed["date"].min(),
            observed["date"].max(),
            json.dumps(details),
        ],
    )


def ingest_snapshot(
    database: Path = DEFAULT_DB,
    course_dir: Path = COURSE,
    assignment_db: Path = ASSIGNMENT_DB,
    snapshot_id: str = MARKET,
    data_kind: str = "market",
) -> str:
    """Publish an immutable input snapshot, or reuse its validated existing version.

    Args:
        database: Destination DuckDB file.
        course_dir: Directory containing the two extracted course caches.
        assignment_db: Read-only Assignment 1 source database.
        snapshot_id: Stable identifier to pin in research requests.
        data_kind: Either 'market' or 'simulated'.

    Returns:
        The immutable snapshot identifier.

    Raises:
        ValueError: If inputs change under an existing ID or validation fails.
    """
    if data_kind == "market":
        root = course_dir / "课程真实缓存_2026"
        files = [
            root / "price_matrix.csv",
            root / "hw2_data/etf_510050_daily.csv",
            assignment_db,
        ]
    elif data_kind == "simulated":
        files = [course_dir / "示例数据_2026/data/daily_prices.csv"]
    else:
        raise ValueError(f"Expected 'data_kind' to be market or simulated, got {data_kind!r}.")
    checksums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    database.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database)) as connection:
        connection.execute("BEGIN TRANSACTION")
        connection.execute(Path(__file__).with_name("schema.sql").read_text())
        existing = connection.execute(
            "SELECT data_kind, transform_version, source_checksums FROM data_snapshots WHERE snapshot_id=?",
            [snapshot_id],
        ).fetchone()
        if existing:
            if existing[:2] != (data_kind, VERSION) or json.loads(existing[2]) != checksums:
                raise ValueError(
                    f"Inputs changed for immutable snapshot {snapshot_id!r}; choose a new ID."
                )
            connection.execute("COMMIT")
            return snapshot_id

        if data_kind == "market":
            batches = [
                _weekly_stocks(files[0]),
                _etf_bars(files[1]),
                *_assignment_sources(assignment_db),
            ]
        else:
            batches = [_simulated_bars(files[0])]
        for batch in batches:
            _publish_batch(connection, snapshot_id, batch)
        connection.execute(
            "INSERT INTO data_snapshots (snapshot_id, data_kind, transform_version, source_checksums) "
            "VALUES (?, ?, ?, ?)",
            [snapshot_id, data_kind, VERSION, json.dumps(checksums, sort_keys=True)],
        )
        connection.execute("COMMIT")
    return snapshot_id


def main() -> None:
    """Build both course snapshots using configurable source and destination paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--course-dir", type=Path, default=COURSE)
    parser.add_argument("--assignment-db", type=Path, default=ASSIGNMENT_DB)
    args = parser.parse_args()
    for snapshot, kind in [(MARKET, "market"), (SIMULATED, "simulated")]:
        print(
            ingest_snapshot(
                database=args.database,
                course_dir=args.course_dir,
                assignment_db=args.assignment_db,
                snapshot_id=snapshot,
                data_kind=kind,
            )
        )


if __name__ == "__main__":
    main()
