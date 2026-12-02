"""Read-only size and memory measurements over published observations."""

from pathlib import Path
import tempfile
import unittest

import duckdb

from StockResearch.capacity import measure_capacity
from StockResearch.market import DEFAULT_DB


class CapacityTests(unittest.TestCase):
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
        with duckdb.connect(str(factor_path), read_only=True) as source:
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
