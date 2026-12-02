"""Check that stock-market caps preserve the candlestick calendar and original source gaps."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
from dash import dcc

from StockResearch.market_view.analytics import MarketReader
from StockResearch.market_view.ui import _capital_panel


class StockCapitalWindowTests(TestCase):
    """Verify unit conversion, optional rendering and exact stock/window scoping."""

    def setUp(self) -> None:
        self.days = ["2025-04-01", "2025-04-02", "2025-04-03"]
        self.reader = object.__new__(MarketReader)
        self.reader.hub = Mock(directory=Path("."))
        self.reader.hub.sessions.return_value = self.days
        self.frame = pd.DataFrame(
            {
                "date": pd.to_datetime([self.days[0], self.days[2]]),
                "total_market_cap": [1.123e10, 1.234e10],
                "circulating_a_market_cap": [1.005e10, None],
            }
        )

    def test_calendar_alignment_keeps_gap_and_independent_nulls(self) -> None:
        with patch("StockResearch.equity_data.store.EquityStore") as store:
            store.return_value.observations.return_value = self.frame
            result = self.reader.capital("600036.SH", self.days[-1], 3)
            store.return_value.observations.assert_called_once_with(
                self.days[0], self.days[-1], ["600036.SH"]
            )
        self.assertEqual(result["missing_dates"], [self.days[1]])
        self.assertEqual(result["observed_sessions"], 2)
        self.assertEqual(
            result["valid_counts"], {"total_market_cap": 2, "circulating_a_market_cap": 1}
        )
        self.assertIsNone(result["rows"][1]["total_market_cap"])
        self.assertIsNone(result["rows"][2]["circulating_a_market_cap"])
        panel = _capital_panel(result)
        graph = next(child for child in panel.children if isinstance(child, dcc.Graph))
        total, circulating = graph.figure.data
        self.assertEqual(list(total.x), self.days)
        self.assertEqual(list(total.y), [112.3, None, 123.4])
        self.assertEqual(list(circulating.y), [100.5, None, None])
        self.assertFalse(total.connectgaps)

    def test_empty_archive_stays_informative_without_an_empty_chart(self) -> None:
        with patch("StockResearch.equity_data.store.EquityStore") as store:
            store.return_value.observations.return_value = self.frame.head(0)
            result = self.reader.capital("600036.SH", self.days[-1], 2)
        self.assertEqual(result["observed_sessions"], 0)
        self.assertEqual(result["missing_dates"], self.days[-2:])
        panel = _capital_panel(result)
        self.assertFalse(any(isinstance(child, dcc.Graph) for child in panel.children))
        self.assertIn("没有可绘制", panel.children[1].children)

    def test_oversized_window_rejected_before_archive_access(self) -> None:
        with patch("StockResearch.equity_data.store.EquityStore") as store:
            with self.assertRaisesRegex(ValueError, "250"):
                self.reader.capital("600036.SH", self.days[-1], 251)
            store.assert_not_called()
