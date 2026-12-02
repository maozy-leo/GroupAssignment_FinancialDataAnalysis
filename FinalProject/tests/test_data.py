"""Snapshot publication, cutoff and provenance checks on course data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd

from FinalProject.contracts import MARKET, ResearchError, SIMULATED
from FinalProject.data import MarketRepository
from FinalProject.data.ingest import ingest_snapshot
from FinalProject.data.refresh import fetch_or_cache_closes
from utils.findata_lib import DataSourceError


class MarketDataTests(unittest.TestCase):
    """Exercise the same data API used by the research workflow."""

    def setUp(self) -> None:
        self.repository = MarketRepository()

    def test_alignment_and_cutoff(self) -> None:
        panel = self.repository.prices(
            instruments=["600036.SH", "000300.SH"],
            frequency="weekly",
            end="2024-10-31",
            snapshot_id=MARKET,
        )
        self.assertEqual(panel.index[-1], pd.Timestamp("2024-10-27"))
        self.assertTrue((panel.index.dayofweek == 6).all())
        daily = self.repository.prices(
            instruments=["000300.SH"],
            frequency="daily",
            end="2024-10-27",
            snapshot_id=MARKET,
        )
        self.assertEqual(panel.iloc[-1, 1], daily.iloc[-1, 0])
        self.assertFalse(panel.isna().any().any())

    def test_market_and_simulated_are_isolated(self) -> None:
        for snapshot, kind in [(SIMULATED, "simulated"), (MARKET, "market")]:
            info = self.repository.status(
                instruments=["000300.SH"],
                frequency="daily",
                end="2025-01-10",
                snapshot_id=snapshot,
            )
            self.assertEqual(info["data_kind"], kind)
            self.assertEqual(info["access_mode"], "cache")
        with self.assertRaises(ResearchError):
            self.repository.prices(
                instruments=["511520.SH"],
                frequency="daily",
                end="2025-01-10",
                snapshot_id=SIMULATED,
            )

    def test_missing_stock_weeks_are_auditable(self) -> None:
        report = self.repository.status(
            instruments=["600036.SH"],
            frequency="weekly",
            end="2024-11-03",
            snapshot_id=MARKET,
        )
        gaps = report["weekly_source_gaps"]
        self.assertEqual(len(gaps), 11)
        self.assertEqual(sum(row["source_missing_cells"] for row in gaps), 55)
        self.assertIn("该周无基准交易记录", {row["calendar_evidence"] for row in gaps})

    def test_reimport_and_atomic_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "sample.duckdb"
            source = Path(directory) / "示例数据_2026/data"
            source.mkdir(parents=True)
            sample = pd.DataFrame(
                [
                    {
                        "code": code,
                        "name": code,
                        "date": date,
                        "close": price,
                        "source": "SIMULATED",
                    }
                    for code in ("600036.SH", "510300.SH")
                    for date, price in [
                        ("2024-01-02", 10.0),
                        ("2024-01-03", 10.1),
                        ("2024-01-04", 10.2),
                    ]
                ]
            )
            destination = source / "daily_prices.csv"
            pd.concat([sample, sample.iloc[:1]]).to_csv(destination, index=False)
            options = {
                "database": database,
                "course_dir": Path(directory),
                "snapshot_id": SIMULATED,
                "data_kind": "simulated",
            }
            ingest_snapshot(**options)
            ingest_snapshot(**options)
            with duckdb.connect(str(database), read_only=True) as connection:
                counts = connection.execute("""
                    SELECT instrument_id, count(*), min(bar_date), max(bar_date)
                    FROM market_bars GROUP BY instrument_id ORDER BY instrument_id
                """).fetchall()
                self.assertGreaterEqual(len(counts), 2)
                self.assertTrue(all(row[1] == 3 and row[2] < row[3] for row in counts))
                self.assertEqual(
                    connection.execute("SELECT duplicate_rows FROM ingestion_audit").fetchone()[0],
                    1,
                )
            conflicting = sample.iloc[:1].assign(close=12345.0)
            pd.concat([sample, conflicting]).to_csv(destination, index=False)
            with self.assertRaisesRegex(ValueError, "Inputs changed"):
                ingest_snapshot(**options)
            with self.assertRaisesRegex(ValueError, "Conflicting observations"):
                ingest_snapshot(**{**options, "snapshot_id": "conflicting"})
            with duckdb.connect(str(database), read_only=True) as connection:
                self.assertEqual(
                    connection.execute("SELECT count(*) FROM data_snapshots").fetchone()[0],
                    1,
                )
                self.assertEqual(
                    connection.execute("SELECT count(*) FROM market_bars").fetchone()[0],
                    len(sample),
                )

    def test_yields_and_native_frequency(self) -> None:
        yields = self.repository.load_yields(
            tenor_years=10,
            start="2025-01-01",
            end="2025-01-31",
            snapshot_id=MARKET,
        )
        self.assertTrue(yields["yield_decimal"].between(0.0, 0.1).all())
        with self.assertRaisesRegex(ResearchError, "周频"):
            self.repository.prices(
                instruments=["600036.SH"],
                frequency="daily",
                end="2024-11-03",
                snapshot_id=MARKET,
            )

    def test_live_failure_uses_only_market_cache(self) -> None:
        with patch("utils.findata_lib.get_etf_price", side_effect=DataSourceError("offline")):
            result = fetch_or_cache_closes(
                repository=self.repository,
                instrument_id="510050.SH",
                start="2025-01-01",
                end="2025-01-10",
            )
        self.assertEqual(result.access_mode, "cache")
        self.assertEqual(result.source, MARKET)
        self.assertEqual(result.prices.index[0], pd.Timestamp("2025-01-02"))
