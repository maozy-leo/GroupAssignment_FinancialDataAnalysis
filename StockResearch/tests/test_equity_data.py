"""Stock capital partition integrity and independent close checks using real published fields."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flask import Flask

from StockResearch.equity_data.api import register_api
from StockResearch.equity_data.audit import AuditLog
from StockResearch.equity_data.coverage import coverage
from StockResearch.equity_data.baostock_prices import (
    MissingWindow,
    _remaining,
    fetch_window,
    fill_baostock_prices,
    missing_windows,
)
from StockResearch.equity_data.source import SourceDenied
from StockResearch.equity_data.disclosures import share_intervals
from StockResearch.equity_data.query import CapitalResearch
import pandas as pd
from StockResearch.equity_data.gap_prices import available_closes, raw_closes
from StockResearch.equity_data.source import FIELDS, normalize_day
from StockResearch.equity_data.store import EquityStore
from StockResearch.equity_data.verification import parse_quotes


DAY = "2026-12-02"
BAOSTOCK = Path(__file__).parent / "fixtures" / "baostock_daily_20261202.json"
# Eastmoney RPT_VALUEANALYSIS_DET, fetched after the same session as the BaoStock fixture.
EASTMONEY = [
    dict(
        zip(
            FIELDS,
            [
                "002653.SZ",
                DAY,
                1140402480,
                537556608,
                67409190592.8,
                31774971098.88,
                59.11,
                11.31310407,
            ],
        )
    ),
    dict(
        zip(
            FIELDS,
            [
                "600000.SH",
                DAY,
                33305838300,
                33305838300,
                341717900958,
                341717900958,
                10.26,
                0.45001014,
            ],
        )
    ),
    dict(
        zip(
            FIELDS,
            [
                "600180.SH",
                DAY,
                1086627464,
                1086627464,
                880168245.84,
                880168245.84,
                0.81,
                0.42880745,
            ],
        )
    ),
]


class EquityDataTests(unittest.TestCase):
    """Verify durable checkpoints, missing stocks, tolerances and public reads."""

    def setUp(self) -> None:
        self.store = EquityStore(Path(self.enterContext(TemporaryDirectory())))
        packet = json.loads(BAOSTOCK.read_text())
        self.store.hub.side.save_calendar(packet)
        self.store.hub.side.save_day(packet)
        self.symbols = set(self.store.hub.symbols(DAY).symbol)
        self.audits = AuditLog(self.store)

    def test_partition_coverage_resume_no_network(self) -> None:
        frame = normalize_day(EASTMONEY[:2], DAY, self.symbols)
        with patch(
            "StockResearch.equity_data.store.daily_report", return_value=frame
        ) as remote:
            self.assertEqual(self.store.sync_day(DAY)["state"], "partial")
            self.assertEqual(self.store.sync_day(DAY)["observed"], 2)
            remote.assert_called_once()
        self.assertEqual(self.store.status()["source_missing"], 1)
        self.assertEqual(
            self.store.observations(DAY, DAY, ["002653.SZ"]).iat[0, 2], 1140402480
        )
        for records in [
            EASTMONEY * 2,
            [dict(EASTMONEY[0], TRADE_DATE="2020-01-03")],
            [dict(EASTMONEY[0], TOTAL_SHARES=2.5)],
        ]:
            with self.assertRaises(ValueError):
                normalize_day(records, DAY, self.symbols)

    def test_partial_refresh_preserves_published_rows_and_adds_missing(self) -> None:
        first = normalize_day(EASTMONEY[:1], DAY, self.symbols)
        complete = normalize_day(EASTMONEY, DAY, self.symbols)
        self.store.publish(DAY, 3, first)
        complete.loc[complete.symbol.eq("002653.SZ"), "source_close"] = 123
        with patch(
            "StockResearch.equity_data.store.daily_report", return_value=complete
        ):
            self.assertEqual(
                self.store.sync_day(DAY, retry_partial=True)["state"], "complete"
            )
        self.assertEqual(
            self.store.observations(DAY, DAY, ["002653.SZ"]).source_close.iat[0], 59.11
        )

    def test_disclosures_gap_only_no_future_announcement(self) -> None:
        stock = "002653.SZ"
        events = [
            {
                "SECUCODE": stock,
                "END_DATE": "2026-11-28",
                "NOTICE_DATE": "2026-11-25",
                "INFO_CODE": "prior",
                "TOTAL_SHARES": 2000,
                "LISTED_A_SHARES": 1800,
            },
            {
                "SECUCODE": stock,
                "END_DATE": "2026-12-01",
                "NOTICE_DATE": "2026-12-01",
                "INFO_CODE": "second",
                "TOTAL_SHARES": 3000,
                "LISTED_A_SHARES": 2100,
            },
        ]
        listing = pd.DataFrame(
            [{"symbol": stock, "first_session": "2026-11-28", "last_session": DAY}]
        ).set_index("symbol")
        intervals = share_intervals(events, listing)
        self.assertEqual(str(intervals[0]["valid_to"]), "2026-11-30")
        self.assertEqual(str(intervals[1]["valid_from"]), DAY)
        rows = pd.DataFrame(intervals)
        with self.store.connect(write=True) as db:
            db.register("test_intervals", rows)
            db.execute(
                "INSERT INTO disclosure_intervals BY NAME SELECT * FROM test_intervals"
            )
        self.store.publish(DAY, 3, normalize_day(EASTMONEY[1:], DAY, self.symbols))
        query = CapitalResearch(self.store)
        derived = query.page(
            DAY,
            DAY,
            [stock],
            "with_disclosures",
            1,
            0,
        )["rows"][0]
        self.assertEqual(derived["notice_date"], "2026-12-01")
        self.assertEqual(derived["total_market_cap"], 3000 * 59.11)
        measured = coverage(self.store, DAY, DAY)
        self.assertEqual(measured["disclosure_with_both_caps"], 1)
        self.assertEqual(measured["remaining_both_caps"], 0)
        self.assertEqual(derived["price_source"], "BaoStock")
        self.assertEqual(
            query.page(
                DAY,
                DAY,
                [stock],
                "published",
                1,
                0,
            )["total"],
            0,
        )
        self.store.publish(DAY, 3, normalize_day(EASTMONEY, DAY, self.symbols))
        observed = query.page(
            DAY,
            DAY,
            [stock],
            "with_disclosures",
            1,
            0,
        )
        self.assertEqual(observed["total"], 1)
        self.assertEqual(observed["rows"][0]["observation_basis"], "published")

    def test_audit_retains_differences_gaps_and_origin(self) -> None:
        records = deepcopy(EASTMONEY)
        records[0]["CLOSE_PRICE"] += 0.1
        records[0]["PB_MRQ"] = None
        self.store.publish(DAY, 3, normalize_day(records, DAY, self.symbols))
        report = self.audits.run(DAY)
        checks = {row["key"]: row for row in report["checks"]}
        self.assertEqual(checks["close"]["differences"], 1)
        self.assertEqual(checks["pb"]["unavailable"], 2)
        self.assertEqual(checks["total_market_cap"]["kind"], "source_identity")
        self.assertEqual(checks["turnover"]["compared"], 2)
        self.assertEqual(checks["published_total_cap"]["compared"], 0)
        issues = self.audits.details(
            report["id"],
            "difference",
            100,
            0,
        )
        self.assertIn("002653.SZ", [row["symbol"] for row in issues["issues"]])
        self.assertEqual(self.audits.latest(DAY)["id"], report["id"])

    def test_gap_prices_real_dates_unadjusted_only_and_source_priority(self) -> None:
        code = "002653.SZ"
        with patch("StockResearch.equity_data.gap_prices.requests.get") as remote:
            remote.return_value.status_code = 200
            remote.return_value.json.return_value = {
                "code": 0,
                "data": {"sz002653": {"qfqday": [[DAY, "5", "10"]]}},
            }
            with self.assertRaisesRegex(ValueError, "复权"):
                raw_closes(
                    code,
                    DAY,
                    DAY,
                    {DAY},
                )
            remote.return_value.json.return_value = {
                "code": 0,
                "data": {"sz002653": {"day": [[DAY, "59.22", "59.11"]]}},
            }
            frame = raw_closes(
                code,
                DAY,
                DAY,
                {DAY},
            )
        with self.store.connect(write=True) as db:
            db.register("fixture_close", frame)
            db.execute("INSERT INTO gap_prices BY NAME SELECT * FROM fixture_close")
        quotes = available_closes(
            self.store,
            DAY,
            DAY,
            [code],
        )
        self.assertEqual(quotes.price_source.iat[0], "BaoStock")
        self.assertEqual(quotes.tencent_close.iat[0], quotes.baostock_close.iat[0])
        with self.store.hub.side.connection(write=True) as db:
            db.execute("DELETE FROM bars WHERE symbol=?", [code])
        fallback = available_closes(
            self.store,
            DAY,
            DAY,
            [code],
        )
        self.assertEqual(fallback.price_source.iat[0], "Tencent")
        self.assertEqual(fallback.close.iat[0], 59.11)

    def test_baostock_missing_window_is_strictly_bound_to_requested_dates(self) -> None:
        for seconds in [1, 31, float("nan")]:
            with self.assertRaisesRegex(ValueError, "lease_seconds"):
                fill_baostock_prices(
                    self.store,
                    DAY,
                    DAY,
                    lease_seconds=seconds,
                )
        stock = "002653.SZ"
        request = MissingWindow(stock, (DAY,))
        spanning = MissingWindow(stock, ("2026-12-01", DAY, "2026-12-03"))
        self.assertEqual(
            _remaining(self.store, spanning),
            [
                MissingWindow(stock, ("2026-12-01",)),
                MissingWindow(stock, ("2026-12-03",)),
            ],
        )
        row = pd.DataFrame(
            [{"code": "sz.002653", "date": DAY, "close": "59.11", "adjustflag": "3"}]
        )
        with patch(
            "StockResearch.equity_data.baostock_prices._query_rows", return_value=row
        ):
            observed = fetch_window(request)
            self.assertEqual(observed.close.iat[0], 59.11)
            row.loc[0, "adjustflag"] = "2"
            with self.assertRaisesRegex(ValueError, "复权"):
                fetch_window(request)
        self.store.publish(DAY, 3, normalize_day(EASTMONEY[1:], DAY, self.symbols))
        with self.store.connect(write=True) as db:
            db.execute(
                "INSERT INTO disclosure_intervals VALUES(?,?,?,?,?,?,?,?)",
                [stock, DAY, DAY, "2026-12-01", "2026-11-30", None, 100, 90],
            )
        self.assertEqual(missing_windows(self.store, DAY, DAY), [])
        with self.store.hub.side.connection(write=True) as db:
            db.execute("DELETE FROM bars WHERE symbol=?", [stock])
        self.assertEqual(missing_windows(self.store, DAY, DAY), [request])
        with self.store.connect(write=True) as db:
            db.register("observed", observed)
            db.execute("INSERT INTO baostock_gap_prices BY NAME SELECT * FROM observed")
        self.assertEqual(missing_windows(self.store, DAY, DAY), [])

    def test_provider_waf_stops_historical_price_reads(self) -> None:
        with patch("StockResearch.equity_data.gap_prices.requests.get") as remote:
            remote.return_value.status_code = 501
            remote.return_value.text = "https://waf.tencent.com/501page.html"
            with self.assertRaises(SourceDenied):
                raw_closes(
                    "002653.SZ",
                    DAY,
                    DAY,
                    {DAY},
                )
            remote.assert_called_once()

    def test_verified_snapshot_skips_intraday_and_wrong_date(self) -> None:
        columns = [""] * 88
        columns[2], columns[30] = "002653", "20261202161445"
        columns[44:46] = ["317.75", "674.09"]
        columns[72:74] = ["537556608", "1140402480"]

        def response() -> str:
            return 'v_sz002653="' + "~".join(columns) + '";'

        accepted = parse_quotes(response(), DAY, self.symbols)
        self.assertEqual(accepted[0]["tencent_total_shares"], 1140402480)
        self.assertEqual(accepted[0]["tencent_total_market_cap"], 67409000000)
        self.assertFalse(parse_quotes(response(), "2026-12-01", self.symbols))
        columns[30] = "20261202145000"
        self.assertFalse(parse_quotes(response(), DAY, self.symbols))
        with self.assertRaises(ValueError):
            parse_quotes(response(), DAY, {"600036.SH"})

    def test_api_has_explicit_units_and_saved_audit_pagination(self) -> None:
        self.store.publish(DAY, 3, normalize_day(EASTMONEY, DAY, self.symbols))
        app = Flask(__name__)
        register_api(app, self.store, self.audits)
        client = app.test_client()
        prefix = "/api/v1/equity-data"
        export = client.get(
            prefix + "/export.csv",
            query_string={"symbol": "002653.SZ", "start": DAY, "end": DAY},
        )
        self.assertEqual(export.status_code, 200)
        self.assertIn("observation_basis", export.text)
        self.assertIn("002653.SZ", export.text)
        self.assertEqual(client.get(prefix + "/export.csv").status_code, 400)
        self.assertEqual(client.get(prefix + "/status").json["rows"], 3)
        counts = client.get(
            prefix + "/coverage", query_string={"start": DAY, "end": DAY}
        )
        self.assertEqual(counts.json["expected_stock_days_on_examined_dates"], 3)
        self.assertEqual(counts.json["published_rows"], 3)
        self.assertEqual(client.get(prefix + "/coverage").status_code, 400)
        page = client.get(
            prefix + "/observations", query_string={"date": DAY, "limit": 1}
        ).json
        self.assertEqual(
            (page["total"], len(page["rows"]), page["cash_unit"]), (3, 1, "CNY")
        )
        self.assertEqual(client.get(prefix + "/observations?date=bad").status_code, 400)
        identifier = client.post(prefix + "/audits", json={"date": DAY}).json["id"]
        self.assertEqual(
            client.get(prefix + f"/audits/{identifier}?limit=0").status_code, 400
        )
        self.assertEqual(
            client.get(prefix + f"/audits/{identifier}?limit=1").json["total"] > 0, True
        )
        self.assertEqual(client.post(prefix + "/audits", json={}).status_code, 400)
