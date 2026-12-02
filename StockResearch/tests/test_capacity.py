"""Read-only size and memory measurements over published observations."""

from pathlib import Path
import fcntl
import tempfile
import unittest
from unittest.mock import patch

import duckdb

from StockResearch.capacity import measure_capacity
from StockResearch.factors import FactorStore
from StockResearch.market import DEFAULT_DB, StockMarket


class CapacityTests(unittest.TestCase):
    def test_source_leases_end_before_sizing_temporary_layouts(self) -> None:
        """A size benchmark leaves the shared workspace available to writers after sampling."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("market", "factors"):
            with duckdb.connect(str(folder / f"{name}.duckdb")) as db:
                db.execute("CREATE TABLE marker(id INTEGER)")

        def assert_leases(shared: bool) -> None:
            for name in ("market", "factors"):
                with (folder / f"{name}.lock").open("ab") as lease:
                    if shared:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def sample(db: duckdb.DuckDBPyConnection, snapshot: str | None, count: int) -> dict:
            self.assertTrue(
                {"m", "f"} <= {row[1] for row in db.sql("PRAGMA database_list").fetchall()}
            )
            assert_leases(True)
            return {"stock_days": 1}

        def sizing(db: duckdb.DuckDBPyConnection, *args: object) -> None:
            self.assertFalse(
                {"m", "f"} & {row[1] for row in db.sql("PRAGMA database_list").fetchall()}
            )
            assert_leases(False)
            raise StopIteration

        with (
            patch("StockResearch.capacity._materialize_sample", side_effect=sample),
            patch("StockResearch.capacity._write_layout", side_effect=sizing),
            self.assertRaises(StopIteration),
        ):
            measure_capacity(folder, 1)

    def test_missing_inputs_and_invalid_scope(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            empty_directory = Path(folder)
            with self.assertRaisesRegex(ValueError, "stock_days"):
                measure_capacity(empty_directory, 0)
            with self.assertRaisesRegex(ValueError, "max_symbols"):
                measure_capacity(empty_directory, 20, 33)
            with self.assertRaisesRegex(ValueError, "market.duckdb"):
                measure_capacity(empty_directory, 20)

    def test_calibrate_from_real_observations(self) -> None:
        """Verify block accounting and linear byte projections on an actual stock sample."""
        factor_path = DEFAULT_DB.with_name("factors.duckdb")
        if not DEFAULT_DB.is_file() or not factor_path.is_file():
            self.skipTest("标定测试需本地行情与真实因子快照。")
        with FactorStore(StockMarket(DEFAULT_DB), factor_path)._connection() as source:
            snapshot = source.execute(
                "SELECT 1 FROM factor_snapshots WHERE json_array_length(metadata,'$.factor_keys') > 1"
                " LIMIT 1"
            ).fetchone()
        if not snapshot:
            self.skipTest("标定测试需含多个因子观测的已发布快照。")
        target_stock_days = 2_000_000
        report = measure_capacity(DEFAULT_DB.parent, target_stock_days, 2)
        rows = report["sample"]["stock_days"]
        self.assertGreater(rows, 0)
        for layout in report["disk_layouts"].values():
            increment = layout["observed_file_bytes"] - layout["empty_file_bytes"]
            self.assertGreaterEqual(increment, 0)
            self.assertEqual(layout["bytes_per_stock_day"], increment / rows)
            self.assertGreaterEqual(layout["projected_bytes"], layout["observed_file_bytes"])
        self.assertEqual(report["float64_payload_bytes"]["one_value_per_stock_day"], 16_000_000)
        self.assertGreater(
            report["projected_pandas_frame_bytes"]["wide_factor_frame"],
            report["projected_pandas_frame_bytes"]["single_factor_frame"],
        )
        for probe in report["sample_reader_memory"].values():
            self.assertGreaterEqual(probe["peak_rss_bytes"], probe["baseline_rss_bytes"])
