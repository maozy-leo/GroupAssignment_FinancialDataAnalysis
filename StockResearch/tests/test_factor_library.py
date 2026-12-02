"""Published factor protocol, causal reuse, concurrency and real warehouse-native equivalence."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flask import Flask
import numpy as np
import pandas as pd

from StockResearch.factor_inputs import bind_factors
from StockResearch.factor_library import Definition, FactorLibrary
from StockResearch.factor_library.api import register_api
from StockResearch.market import DEFAULT_DB
from StockResearch.service import ResearchService
from StockResearch.tests.market_fixture import copy_archive
from StockResearch.warehouse import MarketWarehouse


class LibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lib = FactorLibrary(self.root)
        self.spec = Definition(
            "research.example",
            "v1",
            "已发布信号",
            "测试可用时间",
            "x",
            "比率",
            "测试源",
            "行内时间",
        )
        self.frame = pd.DataFrame(
            [
                ("2024-03-11", "600036.SH", 1.5, "2024-03-12T09:30:00+08:00"),
                ("2024-03-13", "600036.SH", None, "2024-03-13T23:59:00+08:00"),
            ],
            columns=["date", "symbol", "value", "available_at"],
        )

    def test_concurrent_publish_revisions_nulls_and_available_time(self) -> None:
        def publish(_: int) -> dict:
            return self.lib.publish(self.spec, self.frame, {"vendor": "fixture"})

        with ThreadPoolExecutor(max_workers=3) as pool:
            releases = list(pool.map(publish, range(4)))
        identifier = releases[0]["revision"]
        self.assertEqual({r["revision"] for r in releases}, {identifier})
        self.assertEqual((releases[0]["valid"], releases[0]["missing"]), (1, 1))
        self.assertEqual(len(self.lib.revisions(self.spec.factor_key)), 1)
        limited = self.lib.query(self.spec.factor_key, as_of="2024-03-11T23:59:00+08:00")
        self.assertTrue(limited.empty)
        prices = pd.DataFrame(
            1.0, index=pd.date_range("2024-03-11", periods=3), columns=["600036.SH"]
        )
        matrix = self.lib.panel(self.spec.factor_key, identifier, prices)
        np.testing.assert_allclose(matrix.iloc[:, 0], [np.nan, 1.5, np.nan], equal_nan=True)
        changed = self.frame.copy()
        changed.loc[0, "value"] = 2.0
        next_release = self.lib.publish(self.spec, changed, {"vendor": "fixture"})
        self.assertNotEqual(identifier, next_release["revision"])
        frozen = self.lib.query(self.spec.factor_key, revision=identifier)
        self.assertEqual(frozen.value.iloc[0], 1.5)
        with self.assertRaisesRegex(ValueError, "不同定义"):
            self.lib.publish(replace(self.spec, formula="y"), self.frame, {"vendor": "fixture"})
        self.assertEqual(len(self.lib.revisions(self.spec.factor_key)), 2)

    def test_incremental_merge_is_idempotent_and_rejects_stale_competing_writes(self) -> None:
        initial = self.lib.publish(self.spec, self.frame, {"vendor": "fixture"})
        incoming = self.frame.iloc[:1].assign(
            date="2024-03-14", available_at="2024-03-14T18:00:00+08:00", value=3.0
        )
        identifier = initial["revision"]
        extension = self.lib.publish(
            self.spec,
            incoming,
            {"increment": "day1"},
            base_revision=identifier,
        )
        self.assertEqual((extension["rows"], extension["valid"]), (3, 2))
        with self.assertRaisesRegex(ValueError, "过期"):
            self.lib.publish(
                self.spec,
                incoming.assign(value=4.0),
                {"increment": "day1"},
                base_revision=identifier,
            )
        self.assertEqual(len(self.lib.revisions(self.spec.factor_key)), 2)
        self.lib.publish(
            self.spec,
            incoming.assign(value=5.0),
            {"increment": "day2"},
            base_revision=extension["revision"],
        )
        self.assertEqual(
            self.lib.publish(
                self.spec,
                incoming,
                {"increment": "day1"},
                base_revision=identifier,
            ),
            extension,
        )
        self.assertEqual(len(self.lib.revisions(self.spec.factor_key)), 3)

    def test_validation_and_http(self) -> None:
        for frame in [
            pd.concat([self.frame, self.frame]),
            self.frame.assign(value=np.inf),
            self.frame.assign(available_at="2024-03-13"),
            self.frame.assign(symbol="510300.SH"),
        ]:
            with self.assertRaises(ValueError):
                self.lib.publish(self.spec, frame, {"vendor": "fixture"})
        self.assertFalse(self.lib.revisions(self.spec.factor_key))
        service = ResearchService(self.root)
        app = Flask(__name__)
        register_api(app, service)
        client = app.test_client()
        results = client.get("/api/v1/factor-library").json
        self.assertEqual(len(results), 26)
        base = "/api/v1/factor-library"
        response = client.post(
            base + "/publish",
            json={
                "definition": asdict(self.spec),
                "lineage": {"vendor": "fixture"},
                "observations": json.loads(self.frame.to_json(orient="records")),
            },
        )
        self.assertEqual(response.status_code, 200, response.data)
        obs = client.get(base + "/observations/research.example?symbol=600036.SH&limit=1")
        self.assertEqual(obs.json[0]["value"], 1.5)
        self.assertEqual(
            client.get(base + "/observations/research.example?limit=0").status_code, 400
        )
        self.assertEqual(client.get(base + "/latest/no.such").status_code, 400)
        self.assertEqual(client.get(base + "/latest/baostock.pb_mrq").json, [])
        with patch.object(
            service.jobs, "submit", return_value={"id": "j", "status": "running"}
        ) as submit:
            queued = client.post(
                base + "/sync", json={"keys": ["ta.ema20"], "symbols": ["600036.SH"]}
            )
            self.assertEqual(queued.status_code, 202, queued.data)
            self.assertEqual(queued.json["id"], "j")
            submit.assert_called_once_with(
                "sync_library_factors",
                {"keys": ["ta.ema20"], "symbols": ["600036.SH"], "batch_size": 16},
            )
            self.assertEqual(
                client.post(base + "/sync", json={"keys": ["invalid"]}).status_code, 400
            )

    def test_weekend_release_enters_next_exchange_decision(self) -> None:
        from StockResearch.datahub import DataHub

        hub = DataHub(self.root)
        with hub.side.connection(write=True) as db:
            db.execute("INSERT INTO calendar VALUES ('2024-03-08',true),('2024-03-11',true)")
        friday = self.frame.iloc[:1].assign(
            date="2024-03-08", available_at="2024-03-09T12:00:00+08:00"
        )
        release = self.lib.publish(self.spec, friday, {"vendor": "calendar"})
        prices = pd.DataFrame([10.0], index=pd.to_datetime(["2024-03-11"]), columns=["600036.SH"])
        matrix = self.lib.panel(self.spec.factor_key, release["revision"], prices)
        self.assertEqual(matrix.iloc[0, 0], 1.5)

    def test_real_market_warehouse_sync_snapshot_and_ta_parity(self) -> None:
        """Verify native ta and Qlib on one actual verified stock; only the test database is changed."""
        source_path = DEFAULT_DB.parent / "warehouse"
        if not (source_path / "market.duckdb").is_file():
            self.skipTest("需要含有实际股票分区的历史仓库。")
        raw = MarketWarehouse(source_path)
        with raw._connection() as db:
            job = db.execute(
                "SELECT symbol,source_sha256,bar_count FROM jobs WHERE status='complete' AND bar_count>60 LIMIT 1"
            ).fetchone()
            if not job:
                self.skipTest("源仓库没有至少60日的完成分区。")
            code, digest, length = job
            bars = db.execute("SELECT * FROM bars WHERE symbol=? ORDER BY date", [code]).df()
            factors = db.execute(
                "SELECT * FROM daily_factors WHERE symbol=? ORDER BY date", [code]
            ).df()
        target = MarketWarehouse(self.root / "warehouse")
        target.initialize(
            [code], bars.date.min().date().isoformat(), bars.date.max().date().isoformat()
        )
        with target._connection(write=True) as db:
            db.register("prices", bars)
            db.register("stock_factors", factors)
            db.execute("INSERT INTO bars BY NAME SELECT * FROM prices")
            db.execute("INSERT INTO daily_factors BY NAME SELECT * FROM stock_factors")
            db.execute(
                "UPDATE jobs SET source_sha256=?,bar_count=?,status='complete'", [digest, length]
            )
        keys = ["qlib.ma20", "baostock.pb_mrq", "ta.ema20"]
        one = self.lib.sync(keys, batch_size=1)
        self.assertEqual(one, self.lib.sync(keys[::-1], batch_size=1))
        from ta.trend import EMAIndicator

        rows = self.lib.query("ta.ema20", limit=5000)
        expected = EMAIndicator(bars.adj_close, window=20).ema_indicator().where(bars.tradable)
        np.testing.assert_allclose(rows.value, expected, equal_nan=True)
        actual = self.lib.query("qlib.ma20", limit=5000)
        np.testing.assert_allclose(actual.value, factors["qlib.ma20"], equal_nan=True)
        latest = self.lib.latest_observations("baostock.pb_mrq")
        self.assertEqual(latest.iloc[0].date, bars.iloc[-1].date)
        self.assertEqual(latest.iloc[0].value, factors.iloc[-1]["baostock.pb_mrq"])
        self.assertIsNone(latest.iloc[0].revision)
        early = self.lib.latest_observations("ta.ema20", as_of="2019-01-02T09:30:00+08:00")
        self.assertTrue(early.empty)
        with target._connection(write=True) as db:
            db.execute("UPDATE jobs SET source_sha256='mutated'")
        with self.assertRaisesRegex(ValueError, "指纹"):
            self.lib.query("qlib.ma20")

    def test_graph_node_export_and_frozen_replay(self) -> None:
        if not DEFAULT_DB.is_file():
            self.skipTest("需要现有真实研究行情。")
        copy_archive(DEFAULT_DB, self.root)
        service = ResearchService(self.root)
        matches = [
            m
            for m in service.market.snapshots()
            if m["start"] <= "2024-01-02" and m["end"] >= "2024-04-30"
        ]
        if not matches:
            self.skipTest("需覆盖2024年春的真实股票样本。")
        market_id = matches[0]["snapshot_id"]
        unpublished = replace(self.spec, factor_key="research.awaiting_values")
        self.lib.register(unpublished)
        with self.assertRaisesRegex(ValueError, "尚无观测版本"):
            service.factors.materialize(market_id, ["qlib.kmid", unpublished.factor_key])
        self.assertEqual(service.factors.snapshots(), [])
        from StockResearch.datahub import DataHub

        DataHub(self.root)
        with (
            patch.object(DataHub, "research_factors", side_effect=ValueError("来源摘要错误")),
            patch(
                "StockResearch.factors.remote_values",
                side_effect=AssertionError("禁止回退至网络"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "来源摘要"):
                service.factors.materialize(market_id, ["baostock.pb_mrq"])
        self.assertEqual(service.factors.snapshots(), [])
        source = {
            "id": "momentum",
            "tool": "expression",
            "inputs": {"prices": "market"},
            "params": {"formula": "rank(ret(close, 5))"},
        }
        run_id = service.run(
            {"name": "五日相对强度", "nodes": [source]},
            market_id,
            "2024-02-01",
            "2024-04-30",
        )
        initial = self.lib.import_run(
            service,
            run_id,
            "momentum",
            self.spec,
        )
        revision = initial["revision"]
        self.assertEqual(initial["lineage"]["run_id"], run_id)
        factor = {
            "id": "saved",
            "tool": "factor",
            "inputs": {"prices": "market"},
            "params": {"provider": "research", "name": "example", "library_revision": revision},
        }
        service.validate({"name": "重读本地因子", "nodes": [factor]})
        panels, bindings = bind_factors(service.factors, market_id, [factor])
        self.assertEqual(bindings["saved"]["library_revision"], revision)
        run_rows = service.table(run_id, "momentum", "signals")
        value = run_rows.iloc[0]
        self.assertAlmostEqual(
            panels["saved"].at[pd.Timestamp(value.date), value.symbol], value.value
        )
        self.lib.publish(self.spec, self.frame, {"source": "separate revision"})
        replay, exact = bind_factors(
            service.factors,
            market_id,
            [factor],
            bindings,
        )
        pd.testing.assert_frame_equal(replay["saved"], panels["saved"])
        self.assertEqual(exact, bindings)
