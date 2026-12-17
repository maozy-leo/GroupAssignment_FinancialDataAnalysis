#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check for Final_Project/agents/data_agent.py.

Runs every data tool on normal inputs, typical bad parameters and empty
results, asserts key numbers against market.duckdb and e_analysis/data/events.csv,
checks repeat-call determinism, and prints PASS/FAIL with timings.

Run from any directory:
    python agents/checks/selfcheck_data_tools.py
or
    python -m agents.checks.selfcheck_data_tools
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
for _p in (str(PROJECT_ROOT), str(AGENTS_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# The 17 data tools owned by data_agent.py.  This is deliberately a fixed list
# (not the total registry length): TOOL_REGISTRY is shared with analysis agents, so the
# selfcheck asserts that these 17 are present and decorated, not the total count.
DATA_TOOL_NAMES = frozenset({
    "get_data_status", "get_trading_calendar", "query_sql",
    "load_prices", "load_fundamentals", "load_panel", "load_returns", "search_symbols",
    "data_quality_report", "detect_events", "price_limits", "asof_lookup",
    "build_benchmark", "describe_universe", "build_st_events",
    "get_forward_returns", "get_event_features",
})

try:
    from agents import data_agent as da
    from agents.tool_runtime import TOOL_REGISTRY
except Exception:  # run as a plain script
    import data_agent as da  # type: ignore
    from tool_runtime import TOOL_REGISTRY  # type: ignore


RESULTS: list[tuple[str, bool, str, float]] = []


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def call(name: str, **kwargs) -> dict:
    out = TOOL_REGISTRY[name](**kwargs)
    if not isinstance(out, str):
        raise AssertionError(f"{name} 返回类型不是 str：{type(out).__name__}")
    obj = json.loads(out)
    if not isinstance(obj, dict):
        raise AssertionError(f"{name} 返回不是 JSON 对象")
    return obj


def run(name: str, fn) -> None:
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        ok = True
    except Exception as exc:  # noqa: BLE001
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
        if os.environ.get("SELFCHECK_TRACE"):
            traceback.print_exc()
    dt = time.perf_counter() - t0
    RESULTS.append((name, ok, detail, dt))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({dt:.2f}s)" + (f" | {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# Expected facts
# ---------------------------------------------------------------------------
EXPECTED_ROWS = 8_048_582
EXPECTED_START = "2020-01-02"
EXPECTED_END = "2026-12-11"
EXPECTED_DATES = 1683
EXPECTED_SYMBOLS = 5455
EXPECTED_INDUSTRIES = 85
EVENTS_CSV = PROJECT_ROOT / "e_analysis" / "data" / "events.csv"
MATCHED_CSV = PROJECT_ROOT / "e_analysis" / "data" / "matched.csv"
DB_PATH = None


def test_contract_list() -> str:
    expect(len(DATA_TOOL_NAMES) == 17, f"数据工具名单应有 17 个，实际 {len(DATA_TOOL_NAMES)}")
    missing = sorted(DATA_TOOL_NAMES - set(TOOL_REGISTRY))
    expect(not missing, f"TOOL_REGISTRY 缺少数据工具：{missing}")
    # Do not assert the registry total: it is shared with analysis agents
    # (st_event_study in t10, future agents may add more).  Assert the 17-tool
    # subset is present, callable and source-decorated with @tool.
    src_path = Path(da.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    decorated = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "tool":
                    decorated.add(node.name)
                elif (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name)
                      and dec.func.id == "tool"):
                    decorated.add(node.name)
    missing_deco = sorted(DATA_TOOL_NAMES - decorated)
    expect(not missing_deco, f"数据工具缺少 @tool 装饰：{missing_deco}")
    for n in sorted(DATA_TOOL_NAMES):
        expect(callable(TOOL_REGISTRY[n]), f"{n} 在 registry 中不可调用")
        expect(callable(getattr(da, n, None)), f"{n} 不是 data_agent 的模块属性")
        doc = getattr(TOOL_REGISTRY[n], "__doc__", "") or ""
        expect("Args:" in doc and "Returns:" in doc, f"{n} docstring 缺少 Args/Returns")
        expect('{"error"' in doc or "error" in doc.lower(), f"{n} docstring 未说明失败 error")
    return f"{len(DATA_TOOL_NAMES)} 个数据工具均为 @tool 且已注册（子集断言，不依赖 registry 总数）"


def test_get_data_status() -> str:
    o = call("get_data_status")
    expect("error" not in o, o.get("error", ""))
    expect(o["tables"]["prices"] == EXPECTED_ROWS, f"prices 行数 {o['tables']['prices']}")
    expect(o["tables"]["fundamentals"] == EXPECTED_ROWS, f"fundamentals 行数")
    expect(o["date_range"]["start"] == EXPECTED_START and o["date_range"]["end"] == EXPECTED_END, "日期范围")
    expect(o["n_trading_dates"] == EXPECTED_DATES, "交易日数")
    expect(o["n_symbols"] == EXPECTED_SYMBOLS, "股票数")
    expect(o["n_industries"] == EXPECTED_INDUSTRIES, "行业数")
    expect(isinstance(o["has_stock_names"], bool), "has_stock_names 应为 bool")
    if o["has_stock_names"]:
        expect(o["tables"]["stock_names"] == o["n_stock_names"] and o["n_stock_names"] > 0,
               "stock_names 表/计数不一致")
        expect(o["n_stock_names_missing"] == 0, f"简称缺失 {o['n_stock_names_missing']}")
        expect(o["n_symbols_with_stock_name"] == EXPECTED_SYMBOLS,
               f"有简称的价格股票数 {o['n_symbols_with_stock_name']}")
        expect(abs(o["stock_name_coverage_pct"] - 100.0) < 0.01,
               f"简称覆盖率 {o['stock_name_coverage_pct']}")
    else:
        expect(o["tables"]["stock_names"] == 0 and o["n_stock_names"] == 0,
               "无 stock_names 时计数应为 0")
        expect(o["n_symbols_with_stock_name"] == 0 and o["n_stock_names_missing"] == 0,
               "无 stock_names 时覆盖字段应为 0")
    expect(o["boards"]["BJ"] == 0, "应无 .BJ")
    expect(abs(o["industry_missing_pct"] - 0.56) < 0.02, "行业缺失率")
    expect(o["data_state"] == "真实" and o["is_simulated"] is False, "数据状态")
    return (f"tables={o['tables']['prices']}x2+stock_names={o['tables']['stock_names']}; "
            f"{o['date_range']['start']}..{o['date_range']['end']}; "
            f"{o['n_trading_dates']} dates; {o['n_symbols']} symbols; {o['n_industries']} industries; "
            f"has_stock_names={o['has_stock_names']}")


def test_get_trading_calendar() -> str:
    o = call("get_trading_calendar", start="2024-01-01", end="2024-12-31")
    expect("error" not in o, o.get("error", ""))
    expect(o["n_dates"] == 242, f"2024 交易日 {o['n_dates']}")
    expect(o["dates"][0] == "2024-01-02", o["dates"][0])
    expect(o["dates"][-1] == "2024-12-31", o["dates"][-1])
    return "2024 年 242 个交易日"


def test_query_sql() -> str:
    o = call("query_sql", sql="SELECT COUNT(*) AS n, MIN(date) AS mn, MAX(date) AS mx FROM prices")
    expect("error" not in o, o.get("error", ""))
    row = o["rows"][0]
    expect(int(row["n"]) == EXPECTED_ROWS, f"count={row['n']}")
    expect(str(row["mn"]) == EXPECTED_START and str(row["mx"]) == EXPECTED_END, "date range")
    # literal keyword inside a string should be allowed
    o2 = call("query_sql", sql="SELECT 'DROP TABLE x' AS s")
    expect(o2.get("rows") == [{"s": "DROP TABLE x"}], "字符串字面量被误拦截")
    # truncation + cache
    o3 = call("query_sql", sql="SELECT DISTINCT date FROM prices ORDER BY date", max_rows=5)
    expect("error" not in o3, o3.get("error", ""))
    expect(o3["truncated"] is True and o3["n_rows"] == 5, "query_sql 截断")
    expect(o3.get("saved_to") and (PROJECT_ROOT / o3["saved_to"]).exists(), "query_sql 缓存文件不存在")
    return f"count={row['n']}; 截断缓存={o3['saved_to']}"


def test_query_sql_replace_function() -> str:
    """F1 regression: REPLACE(...) is a read-only function and must be allowed."""
    o = call("query_sql", sql="SELECT REPLACE('abc','a','x') AS s")
    expect("error" not in o, o.get("error", ""))
    expect(o.get("rows") == [{"s": "xbc"}], f"REPLACE() 返回值异常：{o.get('rows')}")
    o2 = call("query_sql", sql="WITH x AS (SELECT REPLACE('abc','a','x') AS s) SELECT * FROM x")
    expect("error" not in o2 and o2.get("rows") == [{"s": "xbc"}], f"WITH+REPLACE() 被误拦：{o2}")
    # statement-level REPLACE must still be blocked (top-level and behind WITH)
    for sql in (
        "REPLACE INTO prices (date, symbol) VALUES (NULL, 'X')",
        "WITH x AS (SELECT 1 AS a) REPLACE INTO prices (date, symbol) VALUES (NULL, 'X')",
    ):
        bad = call("query_sql", sql=sql)
        expect("error" in bad and isinstance(bad["error"], str), f"语句级 REPLACE 未被拦截：{bad}")
    return "SELECT/WITH 内的 REPLACE() 放行；REPLACE INTO 与 WITH ... REPLACE INTO 仍拦截"


def test_load_prices() -> str:
    o = call("load_prices", symbols=["300325.SZ"], start="2021-01-25", end="2021-02-05")
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 10, f"n_rows={o['n_rows']}")
    rows = {r["date"]: r for r in o["rows"]}
    expect(rows["2021-02-01"]["tradable"] is False, "2021-02-01 应停牌")
    expect(rows["2021-02-02"]["is_st"] is True and rows["2021-02-02"]["tradable"] is True, "2021-02-02 应 ST+可交易")
    expect(rows["2021-02-02"]["close"] == 1.48 and rows["2021-02-02"]["adj_close"] == 1.48, "价格")
    expect("adj_factor" in o["rows"][0] and "is_st" in o["rows"][0], "字段缺失")
    return "300325.SZ 2021-01-25..2021-02-05 共 10 行；停牌/ST 字段正确"


def test_load_fundamentals() -> str:
    o = call("load_fundamentals", symbols=["300325.SZ"], start="2021-01-25", end="2021-02-05")
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 10, f"n_rows={o['n_rows']}")
    rows = {r["date"]: r for r in o["rows"]}
    expect(rows["2021-02-01"]["pe_ttm"] is None, "停牌日 PE 应为 null")
    expect(abs(rows["2021-01-29"]["pe_ttm"] + 2.888158) < 1e-6, "PE 值")
    expect(rows["2021-02-01"]["total_market_cap"] is not None, "停牌日总市值存在")
    return "停牌日 PE/PB 为空、市值存在；2021-01-29 PE=-2.888158"


def test_load_panel() -> str:
    o = call("load_panel", start="2021-01-25", end="2021-02-05", symbols=["300325.SZ"])
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 10, f"n_rows={o['n_rows']}")
    r = o["rows"][0]
    expect({"date", "symbol", "industry", "close", "adj_close", "volume", "tradable",
            "is_st", "total_market_cap", "pe_ttm", "pb_mrq"}.issubset(set(r)), "面板字段缺失")
    # full-market single-day panel should work and truncate/save when large
    o2 = call("load_panel", start="2024-12-31", end="2024-12-31", max_rows=5)
    expect("error" not in o2, o2.get("error", ""))
    expect(o2["n_rows"] == 5 and o2["truncated"] is True, "全市场单日面板应截断")
    expect(o2["n_rows_total"] > 1000, f"全市场单日行数={o2['n_rows_total']}")
    expect(o2.get("saved_to") and (PROJECT_ROOT / o2["saved_to"]).exists(), "全市场面板缓存不存在")
    return f"prices+fundamentals 面板 10 行；全市场单日 {o2['n_rows_total']} 行截断至 5 并落 CSV"


def test_load_returns() -> str:
    o = call("load_returns", symbols=["300325.SZ"], start="2021-01-25", end="2021-02-05")
    expect("error" not in o, o.get("error", ""))
    rows = {r["date"]: r for r in o["rows"]}
    expect(o["n_rows"] == 10, f"n_rows={o['n_rows']}")
    expect(rows["2021-02-01"]["ret"] == 0.0, f"停牌日 ret={rows['2021-02-01']['ret']}")
    expect(abs(rows["2021-02-02"]["ret"] + 0.2) < 1e-12, f"2021-02-02 ret={rows['2021-02-02']['ret']}")
    o2 = call("load_returns", symbols=["300325.SZ"], start="2021-01-25", end="2021-02-05", return_type="log")
    expect("error" not in o2, o2.get("error", ""))
    expect(o2["rows"][1]["ret"] is not None, "log 收益缺失")
    return "停牌日 ret=0；2021-02-02 ret=-0.2；simple/log 均可用"


def test_search_symbols() -> str:
    o = call("search_symbols", keyword="600", exchange="SH", limit=5)
    expect("error" not in o, o.get("error", ""))
    expect(o["n_matches"] == 5, f"n_matches={o['n_matches']}")
    expect(o["n_matches_total"] == 826, f"n_matches_total={o['n_matches_total']}")
    expect(o["truncated"] is True, "应截断")
    expect(all(m["symbol"].startswith("600") and m["symbol"].endswith(".SH") for m in o["matches"]), "匹配代码")
    expect(o["matches"][0]["symbol"] == "600000.SH", o["matches"][0]["symbol"])
    expect(isinstance(o["matches"][0].get("stock_name"), str) and bool(o["matches"][0]["stock_name"]),
           "代码检索结果应含 stock_name")
    return "搜索 600/SH: 前 5/826，首条 600000.SH（浦发银行）；含 stock_name"


def test_search_symbols_by_name() -> str:
    o = call("search_symbols", keyword="茅台")
    expect("error" not in o, o.get("error", ""))
    expect(o["n_matches_total"] >= 1, f"茅台 n_matches_total={o['n_matches_total']}")
    expect(any(m["symbol"] == "600519.SH" and "茅台" in (m.get("stock_name") or "")
               for m in o["matches"]), "茅台名称检索应返回 600519.SH/贵州茅台")
    o2 = call("search_symbols", keyword="600519", limit=1)
    expect("error" not in o2 and o2["matches"][0]["stock_name"] == "贵州茅台",
           "代码检索也应返回 stock_name=贵州茅台")
    return f"名称检索 茅台 -> {o['n_matches_total']} 条（600519.SH/贵州茅台）；代码检索含 stock_name"


def test_data_quality_full() -> str:
    o = call("data_quality_report", max_examples=1)
    expect("error" not in o, o.get("error", ""))
    c = o["checks"]
    expect(o["scope"]["n_price_rows"] == EXPECTED_ROWS and o["scope"]["n_fundamental_rows"] == EXPECTED_ROWS, "scope")
    expect(c["duplicate_keys"]["prices"] == 0 and c["duplicate_keys"]["fundamentals"] == 0, "duplicate")
    expect(c["calendar_gaps"]["n_missing_symbol_dates"] == 0, "calendar gaps")
    expect(c["high_lt_low"]["n"] == 0, "high<low")
    expect(c["nonpositive_prices"]["n"] == 0, "nonpositive")
    expect(c["zero_volume"]["n"] == 23729 and c["zero_volume"]["n_untradable"] == 23729, "zero volume")
    expect(c["extreme_returns"]["n"] == 5544, f"extreme={c['extreme_returns']['n']}")
    expect(c["suspension_runs"]["n_runs"] == 3332 and c["suspension_runs"]["max_length"] == 589, "suspension")
    expect(c["adj_factor_consistency"]["n_mismatch"] == 0, "adj mismatch")
    expect(c["adj_factor_consistency"]["max_abs_diff"] < 1e-9, "adj max diff")
    expect(c["fundamental_missing"]["industry"]["n_null"] == 45383, "industry null")
    expect(c["fundamental_missing"]["pe_ttm"]["n_null"] == 23729, "pe null")
    expect(o["overall_ok"] is True, "overall_ok")
    return (f"duplicate=0; gaps=0; high<low=0; zero_vol=23729; extreme={c['extreme_returns']['n']}; "
            f"suspension={c['suspension_runs']['n_runs']}/{c['suspension_runs']['max_length']}; "
            f"adj_maxdiff={c['adj_factor_consistency']['max_abs_diff']:.2e}; industry_null=45383")


def test_detect_events() -> str:
    # 2024 raw st_enter count = 95
    o = call("detect_events", types=["st_enter"], start="2024-01-01", end="2024-12-31", max_rows=500)
    expect("error" not in o, o.get("error", ""))
    expect(o["counts_by_type"]["st_enter"] == 95, f"2024 st_enter={o['counts_by_type']['st_enter']}")
    expect("2024-04-30" in {r["date"] for r in o["rows"]} or o["n_rows_total"] > 0, "rows")
    # all event types on one stock / short window
    o2 = call("detect_events", symbols=["300325.SZ"], start="2021-01-25", end="2021-02-05", max_rows=500)
    expect("error" not in o2, o2.get("error", ""))
    c = o2["counts_by_type"]
    expect(c["st_enter"] == 1, f"300325 st_enter={c['st_enter']}")
    expect(c["suspend_resume"] == 1, f"suspend_resume={c['suspend_resume']}")
    expect(c["suspend_start"] == 1, f"suspend_start={c['suspend_start']}")
    expect(c["limit_down"] == 1, f"limit_down={c['limit_down']}")
    expect(c["one_price_limit"] == 0, f"one_price_limit={c['one_price_limit']}")
    expect(c["extreme_move"] >= 1, f"extreme_move={c['extreme_move']}")
    expect(set(c) == set(da.EVENT_TYPES), "全部事件类型应返回 counts")
    return (f"2024 st_enter=95；300325 窗口：st_enter=1, suspend_start=1, suspend_resume=1, "
            f"limit_down=1, extreme_move={c['extreme_move']}")


def test_price_limits() -> str:
    o = call("price_limits", symbols=["300325.SZ"], start="2021-02-02", end="2021-02-02")
    expect("error" not in o, o.get("error", ""))
    r = o["rows"][0]
    expect(r["board"] == "chinext" and r["is_st"] is True, "板块/ST")
    expect(abs(r["limit_pct"] - 0.20) < 1e-12, f"limit_pct={r['limit_pct']}")
    expect(abs(r["limit_up"] - 2.22) < 1e-9 and abs(r["limit_down"] - 1.48) < 1e-9, "涨跌停价")
    expect(r["at_limit_down"] is True and r["at_limit_up"] is False, "触板标志")
    expect(r["one_price_limit_down"] is False and r["one_price_limit_up"] is False, "一字板标志")
    expect(r["prev_date"] == "2021-02-01", "prev_date")
    return "300325.SZ 2021-02-02 创业板 ST：前收 1.85 → 跌停 1.48；收盘 1.48 触跌停、非一字（high=1.58）"


def test_asof_lookup() -> str:
    o = call("asof_lookup", symbols=["300325.SZ"], as_of="2021-02-02",
             fields=["pe_ttm", "pb_mrq", "total_market_cap"])
    expect("error" not in o, o.get("error", ""))
    r = o["rows"][0]
    expect(r["source_dates"]["pe_ttm"] == "2021-01-29", r["source_dates"])
    expect(r["source_dates"]["pb_mrq"] == "2021-01-29", r["source_dates"])
    expect(r["source_dates"]["total_market_cap"] == "2021-02-01", r["source_dates"])
    expect(abs(r["values"]["pe_ttm"] + 2.888158) < 1e-6, r["values"])
    expect(abs(r["values"]["pb_mrq"] - 2.562924) < 1e-6, r["values"])
    expect(abs(r["values"]["total_market_cap"] - 1860624707.25) < 1e-3, r["values"])
    expect(r["age_days"]["pe_ttm"] == 4 and r["age_days"]["total_market_cap"] == 1, r["age_days"])
    # staleness
    o2 = call("asof_lookup", symbols=["300325.SZ"], as_of="2021-02-02",
              fields=["pe_ttm", "total_market_cap"], max_staleness_days=1)
    r2 = o2["rows"][0]
    expect("pe_ttm" in r2["stale_fields"] and r2["values"]["pe_ttm"] is None, "staleness")
    expect(r2["values"]["total_market_cap"] is not None, "mktcap age=1 应保留")
    return "PE/PB 来自 2021-01-29，市值来自 2021-02-01；max_staleness_days 生效"


def test_build_benchmark() -> str:
    o = call("build_benchmark", start="2021-01-25", end="2021-02-05", method="equal",
             universe=["300325.SZ", "600519.SH"])
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 10 and o["rows"][0]["date"] == "2021-01-25", "rows/date")
    expect(o["rows"][0]["n_constituents"] == 2, f"n_constituents={o['rows'][0]['n_constituents']}")
    expect(all(k in o["summary"] for k in ("cum_return", "ann_vol", "max_drawdown", "n_days")), "summary")
    o2 = call("build_benchmark", start="2021-01-25", end="2021-02-05", method="mcap",
              universe=["300325.SZ", "600519.SH"])
    expect("error" not in o2, o2.get("error", ""))
    expect(o2["rows"][0]["ret"] != o["rows"][0]["ret"], "mcap 与 equal 应不同")
    return f"equal 10 行；mcap 10 行；summary={o['summary']}"


def test_describe_universe() -> str:
    o = call("describe_universe", as_of="2024-12-31")
    expect("error" not in o, o.get("error", ""))
    q = call("query_sql", sql="SELECT COUNT(*) AS n FROM prices WHERE date = DATE '2024-12-31'")
    n_raw = int(q["rows"][0]["n"])
    expect(o["n_symbols"] == n_raw, f"n_symbols={o['n_symbols']} vs SQL={n_raw}")
    expect(o["n_tradable"] + o["n_suspended"] == o["n_symbols"], "tradable+suspended")
    expect(o["n_st"] <= o["n_symbols"], "n_st")
    expect(abs(sum(x["n_symbols"] for x in o["industry_distribution"]) - o["n_symbols"]) == 0, "industry sum")
    expect(abs(sum(x["n"] for x in o["board_distribution"]) - o["n_symbols"]) == 0, "board sum")
    return (f"{o['as_of']}: n={o['n_symbols']} (SQL={n_raw}); tradable={o['n_tradable']}; "
            f"suspended={o['n_suspended']}; st={o['n_st']}; industries={len(o['industry_distribution'])}")


def test_build_st_events() -> str:
    o = call("build_st_events")
    expect("error" not in o, o.get("error", ""))
    c = o["counts"]
    expect(c["n_events_raw"] == 643 and c["n_events_after_pre"] == 540, str(c))
    expect(c["n_events_after_post"] == 516 and c["n_events_final"] == 511, str(c))
    expect(c["n_events_dropped_pre"] == 103 and c["n_events_dropped_post"] == 24, str(c))
    expect(c["n_events_dropped_tradable"] == 5 and c["n_events_dropped_total"] == 132, str(c))
    table = pd.DataFrame(o["rows"])
    ev = pd.read_csv(EVENTS_CSV)
    expect(len(table) == 511 and len(ev) == 511, "事件行数")
    for col in ("event_id", "symbol", "event_date", "year", "industry", "n_pre", "n_post", "tradable"):
        expect(table[col].tolist() == ev[col].tolist(), f"{col} 与 e_analysis/data/events.csv 不一致")
    o2 = call("build_st_events", require_tradable=False)
    expect(o2["counts"]["n_events_final"] == 516, f"require_tradable=False final={o2['counts']['n_events_final']}")
    return "643→540→516→511；511 行与 e_analysis/data/events.csv 的 event_id/symbol/event_date 完全一致；require_tradable=False → 516"


def test_get_forward_returns() -> str:
    o = call("get_forward_returns", symbols=["300325.SZ"], signal_date="2021-01-29", horizons=[1, 5, 20])
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 3, f"n_rows={o['n_rows']}")
    rows = {r["horizon"]: r for r in o["rows"]}
    expect(rows[1]["exit_date"] == "2021-02-01", rows[1])
    expect(abs(rows[1]["fwd_return"] - 0.0) < 1e-12, rows[1])
    expect(rows[1]["exit_tradable"] is False, rows[1])
    # formula check using loaded prices
    p = call("load_prices", symbols=["300325.SZ"], start="2021-01-25", end="2021-03-05")
    pr = {r["date"]: r["adj_close"] for r in p["rows"]}
    h5 = rows[5]
    expect(abs(h5["fwd_return"] - (pr[h5["exit_date"]] / pr["2021-01-29"] - 1)) < 1e-12, "h=5 return")
    return "h=1: 2021-02-01 停牌收益 0；h=5 与 adj_close 手工复算一致"


def test_get_event_features() -> str:
    o = call("get_event_features", events=str(EVENTS_CSV), max_rows=1000)
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows"] == 511 and o["n_rows_total"] == 511, f"n_rows={o['n_rows']}/{o['n_rows_total']}")
    feat = pd.DataFrame(o["rows"])
    expect(len(feat) == 511, "features rows")
    matched = pd.read_csv(MATCHED_CSV)
    mt = matched[matched["is_treated"] == 1].copy()
    mm = mt.merge(feat, on=["event_id", "symbol"], how="left", suffixes=("_ref", "_new"), validate="one_to_one")
    expect(len(mm) == len(mt), "merge count")
    for c in ("log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"):
        a = pd.to_numeric(mm[c + "_ref"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(mm[c + "_new"], errors="coerce").to_numpy(float)
        ok = np.all((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=0.0, atol=1e-9))
        expect(bool(ok), f"{c} 与 e_analysis/data/matched.csv 不一致，maxdiff={np.nanmax(np.abs(a-b))}")
    row = feat[feat["event_id"] == "EV0002"].iloc[0]
    expect(abs(float(row["log_mktcap"]) - 21.3441781323947) < 1e-9, "EV0002 log_mktcap")
    expect(abs(float(row["pe_ttm"]) + 2.888158) < 1e-6, "EV0002 pe_ttm")
    expect(row["prev_tradable"] == False, "EV0002 prev_tradable 应为 false")  # noqa: E712
    # list input works too
    o2 = call("get_event_features", events=[{"event_id": "EV0002", "symbol": "300325.SZ",
                                             "event_date": "2021-02-02"}])
    expect("error" not in o2 and o2["n_rows"] == 1, "list input")
    return "511 事件 6 特征与 e_analysis/data/matched.csv 的 355 个 treated 行一致（atol 1e-9）；EV0002 校验通过"


def test_truncation_cache() -> str:
    o = call("load_prices", symbols=["600000.SH"], start="2020-01-02", end="2026-12-11", max_rows=3)
    expect("error" not in o, o.get("error", ""))
    expect(o["truncated"] is True and o["n_rows"] == 3, "truncated")
    expect(o["n_rows_total"] == 1683, f"total={o['n_rows_total']}")
    expect(o.get("saved_to") and (PROJECT_ROOT / o["saved_to"]).exists(), "cache 文件不存在")
    df = pd.read_csv(PROJECT_ROOT / o["saved_to"])
    expect(len(df) == 1683, f"cache rows={len(df)}")
    return f"load_prices max_rows=3 → truncated, 完整 CSV={o['saved_to']} ({len(df)} 行)"


def test_benchmark_full() -> str:
    o = call("build_benchmark", start="2020-01-02", end="2026-12-11", method="equal", max_rows=5)
    expect("error" not in o, o.get("error", ""))
    expect(o["n_rows_total"] == 1683 and o["truncated"] is True, "full benchmark")
    expect(o.get("saved_to") and (PROJECT_ROOT / o["saved_to"]).exists(), "benchmark cache")
    s = o["summary"]
    expect(s["n_days"] == 1683 and s["cum_return"] is not None and s["max_drawdown"] is not None, "summary")
    return f"全市场等权 1683 日：cum={s['cum_return']:.4f}, vol={s['ann_vol']:.4f}, mdd={s['max_drawdown']:.4f}"


def test_bad_params() -> str:
    cases = [
        ("load_prices", {"symbols": "300325"}),
        ("load_prices", {"symbols": "300325.SZ", "fields": ["nope"]}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2021-01-05", "end": "2021-01-01"}),
        ("load_prices", {"symbols": "300325.SZ", "max_rows": 0}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2021/01/01"}),
        ("load_fundamentals", {"symbols": "300325.SZ", "fields": ["nope"]}),
        ("load_panel", {"start": "2024-01-01", "end": "2024-12-31"}),
        ("load_returns", {"symbols": "300325.SZ", "return_type": "x"}),
        ("search_symbols", {"keyword": ""}),
        ("search_symbols", {"keyword": "600", "limit": 0}),
        ("query_sql", {"sql": "DROP TABLE prices"}),
        ("query_sql", {"sql": "SELECT 1; SELECT 2"}),
        ("query_sql", {"sql": "UPDATE prices SET close = 0"}),
        ("data_quality_report", {"checks": ["nope"]}),
        ("detect_events", {"types": ["nope"]}),
        ("detect_events", {"types": ["volume_spike"], "volume_field": "pe"}),
        ("price_limits", {"symbols": "300325.SZ", "limit_pct": 2}),
        ("asof_lookup", {"symbols": "300325.SZ", "as_of": "2021-02-02", "table": "nope"}),
        ("asof_lookup", {"symbols": "300325.SZ", "as_of": "2021-02-02", "fields": ["nope"]}),
        ("build_benchmark", {"start": "2021-01-01", "end": "2021-01-05", "method": "nope"}),
        ("describe_universe", {"as_of": "2024-13-01"}),
        ("build_st_events", {"min_pre": -1}),
        ("get_forward_returns", {"symbols": "300325.SZ", "signal_date": "2021-01-29", "horizons": [0]}),
        ("get_event_features", {"events": [{"symbol": "300325.SZ"}]}),
    ]
    for name, kw in cases:
        o = call(name, **kw)
        expect("error" in o and isinstance(o["error"], str) and o["error"], f"{name}({kw}) 未返回可读 error：{o}")
    return f"{len(cases)} 个错参/只读守卫用例均返回 error"


def test_empty_results() -> str:
    o = call("load_prices", symbols=["000000.SZ"], start="2021-01-01", end="2021-01-05")
    expect("error" not in o and o["n_rows"] == 0 and o["rows"] == [], "不存在代码应空结果")
    expect("000000.SZ" in o.get("missing_symbols", []), "missing_symbols")
    o2 = call("get_trading_calendar", start="2035-01-01", end="2035-12-31")
    expect("error" not in o2 and o2["n_dates"] == 0 and o2["dates"] == [], "无交易日应空")
    o3 = call("search_symbols", keyword="999999")
    expect("error" not in o3 and o3["n_matches"] == 0, "无匹配应空")
    o4 = call("build_st_events", min_pre=100000)
    expect("error" not in o4 and o4["counts"]["n_events_final"] == 0 and o4["n_rows"] == 0, "无事件应空")
    o5 = call("asof_lookup", symbols=["300325.SZ"], as_of="2020-01-01", fields=["pe_ttm"])
    expect("error" not in o5 and o5["rows"][0]["values"]["pe_ttm"] is None, "无历史应 null")
    return "load_prices/日历/search/build_st_events 空结果、asof 无历史 null 均非 error"


def _strip_volatile(obj: dict) -> dict:
    out = json.loads(json.dumps(obj, ensure_ascii=False, sort_keys=True))
    out.pop("elapsed_ms", None)
    return out


def test_determinism() -> str:
    specs = [
        ("get_data_status", {}),
        ("load_prices", {"symbols": ["300325.SZ"], "start": "2021-01-25", "end": "2021-02-05"}),
        ("load_returns", {"symbols": ["300325.SZ"], "start": "2021-01-25", "end": "2021-02-05"}),
        ("price_limits", {"symbols": ["300325.SZ"], "start": "2021-02-02", "end": "2021-02-02"}),
        ("asof_lookup", {"symbols": ["300325.SZ"], "as_of": "2021-02-02",
                         "fields": ["pe_ttm", "pb_mrq", "total_market_cap"]}),
        ("detect_events", {"types": ["st_enter"], "start": "2024-01-01", "end": "2024-12-31", "max_rows": 500}),
        ("build_st_events", {}),
        ("get_event_features", {"events": [{"event_id": "EV0002", "symbol": "300325.SZ",
                                            "event_date": "2021-02-02"}], "max_rows": 10}),
        ("query_sql", {"sql": "SELECT COUNT(*) AS n FROM prices WHERE is_st IS TRUE"}),
    ]
    diffs = []
    for name, kw in specs:
        a = _strip_volatile(call(name, **kw))
        b = _strip_volatile(call(name, **kw))
        if a != b:
            diffs.append(name)
    expect(not diffs, f"重复调用结果不一致：{diffs}")
    return f"{len(specs)} 个工具连续两次调用结果一致（忽略 elapsed_ms）"


def test_db_readonly() -> str:
    st = os.stat(da.resolve_db_path())
    expect(DB_PATH is not None and st.st_size == DB_PATH[0] and st.st_mtime_ns == DB_PATH[1],
           "market.duckdb 在自检过程中发生变化")
    return f"DB size/mtime 未变（{st.st_size} 字节）"


def main() -> int:
    global DB_PATH
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("=" * 72)
    print("agents/checks/selfcheck_data_tools.py — Final_Project/agents/data_agent.py")
    print("=" * 72)
    p = da.resolve_db_path()
    st = os.stat(p)
    DB_PATH = (st.st_size, st.st_mtime_ns)
    print(f"DB: {p}  ({st.st_size} bytes)")

    tests = [
        ("工具清单/契约/docstring", test_contract_list),
        ("get_data_status", test_get_data_status),
        ("get_trading_calendar", test_get_trading_calendar),
        ("query_sql", test_query_sql),
        ("query_sql REPLACE() 放行/REPLACE INTO 拦截", test_query_sql_replace_function),
        ("load_prices", test_load_prices),
        ("load_fundamentals", test_load_fundamentals),
        ("load_panel", test_load_panel),
        ("load_returns", test_load_returns),
        ("search_symbols", test_search_symbols),
        ("search_symbols 名称检索", test_search_symbols_by_name),
        ("data_quality_report (全市场)", test_data_quality_full),
        ("detect_events", test_detect_events),
        ("price_limits", test_price_limits),
        ("asof_lookup", test_asof_lookup),
        ("build_benchmark", test_build_benchmark),
        ("describe_universe", test_describe_universe),
        ("build_st_events", test_build_st_events),
        ("get_forward_returns", test_get_forward_returns),
        ("get_event_features", test_get_event_features),
        ("大输出截断/落 CSV", test_truncation_cache),
        ("build_benchmark (全市场，性能)", test_benchmark_full),
        ("典型错参数/只读守卫", test_bad_params),
        ("空结果/无匹配提示", test_empty_results),
        ("重复调用一致性", test_determinism),
        ("只读检查（DB size/mtime）", test_db_readonly),
    ]
    total_t0 = time.perf_counter()
    for name, fn in tests:
        run(name, fn)
    total = time.perf_counter() - total_t0
    passed = sum(1 for _, ok, _, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print("\n" + "=" * 72)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks, total {total:.2f}s")
    if failed:
        print("FAILED:")
        for name, ok, detail, _ in RESULTS:
            if not ok:
                print(f" - {name}: {detail}")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
