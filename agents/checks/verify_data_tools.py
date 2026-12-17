#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent acceptance verification for Final_Project/agents/data_agent.py (t8).

Run:
    python agents/checks/verify_data_tools.py

It does NOT use data_agent's internal SQL helpers for the numeric checks: the
expected values are recomputed from market.duckdb with independent SQL/pandas.
It calls the public tools through TOOL_REGISTRY.  It never writes to
market.duckdb or e_analysis/; temporary cache files created by the tools under
agents/cache/ are removed at the end (only files that did not exist before this
run are removed).

Exit code: 0 if all acceptance checks pass, 1 otherwise.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DB_PATH = WORKSPACE_ROOT / "market.duckdb"
E_ANALYSIS = PROJECT_ROOT / "e_analysis"
DATA_DIR = E_ANALYSIS / "data"
RESULTS_DIR = E_ANALYSIS / "results"
EVENTS_CSV = DATA_DIR / "events.csv"
MATCHED_CSV = DATA_DIR / "matched.csv"
TOOLS_MD = AGENTS_DIR / "TOOLS.md"
SELFCHECK = HERE / "selfcheck_data_tools.py"

sys.path.insert(0, str(AGENTS_DIR))
import data_agent as da  # noqa: E402
import tool_runtime as rt  # noqa: E402

TOOL_REGISTRY = rt.TOOL_REGISTRY
RESULTS: list[tuple[str, bool, str]] = []
FINDINGS: list[tuple[str, str, str]] = []  # (severity, title, required fix / evidence)
TIMINGS: dict[str, float] = {}
EXTRA_TIMINGS: dict[str, float] = {}

EXPECTED_DATA_TOOLS = [
    "get_data_status", "get_trading_calendar", "query_sql",
    "load_prices", "load_fundamentals", "load_panel", "load_returns", "search_symbols",
    "data_quality_report", "detect_events", "price_limits", "asof_lookup",
    "build_benchmark", "describe_universe", "build_st_events",
    "get_forward_returns", "get_event_features",
]

# Test windows
W_A = ("2021-01-25", "2021-02-10")   # 300325 ST + suspension; 002310/600000 normal
W_B = ("2024-07-15", "2024-07-24")   # 600000 ex-dividend 2024-07-18
W_P1 = ("2021-01-25", "2021-02-10")
W_P2 = ("2024-04-22", "2024-05-10")  # 002310 ST 2024-04-30, suspension 2024-04-29
W_STAR = ("2026-04-28", "2026-05-08")  # 688496 STAR ST 2026-04-30
W_ONEP = ("2024-01-02", "2024-01-05")  # 000564 one-price limit-up; 002021 one-price limit-down

CON = duckdb.connect(str(DB_PATH), read_only=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _reject_constant(x):
    raise ValueError(f"non-standard JSON numeric constant: {x}")


def call_tool(name: str, **kwargs):
    """Call a registered data tool; never raise. Return a result dict."""
    t0 = time.perf_counter()
    raw = None
    try:
        raw = TOOL_REGISTRY[name](**kwargs)
        dt = time.perf_counter() - t0
        if not isinstance(raw, str):
            raise TypeError(f"returned {type(raw).__name__}, expected str")
        obj = json.loads(raw, parse_constant=_reject_constant)
        if not isinstance(obj, dict):
            raise ValueError("top-level JSON is not an object")
        return {"ok": True, "obj": obj, "raw": raw, "dt": dt}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "obj": None, "raw": raw,
            "dt": time.perf_counter() - t0,
            "err": f"{type(exc).__name__}: {exc}",
        }


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def finding(severity: str, title: str, detail: str) -> None:
    FINDINGS.append((severity, title, detail))
    print(f"[FINDING:{severity}] {title} | {detail}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def qdf(sql: str, params=None) -> pd.DataFrame:
    return CON.execute(sql, params or []).df()


def q1(sql: str, params=None):
    return CON.execute(sql, params or []).fetchone()[0]


def table_rows(obj) -> list[dict]:
    rows = obj.get("rows")
    return rows if isinstance(rows, list) else []


def rows_df(obj) -> pd.DataFrame:
    rows = table_rows(obj)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fnum(x):
    """float or None, treating pandas/JSON nulls and NaN as None."""
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    return float(x)


def approx_equal(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
            if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
                return (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b))
            return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    except Exception:
        pass
    return a == b


# ---------------------------------------------------------------------------
# Snapshot before doing anything
# ---------------------------------------------------------------------------
CACHE_DIR = AGENTS_DIR / "cache"
CACHE_BEFORE = {p.name for p in CACHE_DIR.glob("*") if p.is_file()} if CACHE_DIR.exists() else set()
DB_BEFORE = (DB_PATH.stat().st_mtime_ns, DB_PATH.stat().st_size, sha256_file(DB_PATH))
AGENT_FILES = [AGENTS_DIR / n for n in ("data_agent.py", "tool_runtime.py", "__init__.py", "TOOLS.md")] + [SELFCHECK]
AGENT_HASH_BEFORE = {p.name: sha256_file(p) for p in AGENT_FILES}
AGENT_MTIME_BEFORE = {p.name: p.stat().st_mtime_ns for p in AGENT_FILES}
E_FILES = [EVENTS_CSV, MATCHED_CSV, RESULTS_DIR / "did_results.json",
           RESULTS_DIR / "robustness.csv", DATA_DIR / "psm_summary.json"]
E_HASH_BEFORE = {p.name: sha256_file(p) for p in E_FILES}
E_MTIME_BEFORE = {p.name: p.stat().st_mtime_ns for p in E_FILES}


# ---------------------------------------------------------------------------
# 1. Contract: TOOLS.md list, @tool, docstrings, registry
# ---------------------------------------------------------------------------
def section_contract() -> None:
    print("\n" + "=" * 76 + "\n1. CONTRACT: TOOLS.md tools / @tool / docstrings / registry\n" + "=" * 76)
    text = TOOLS_MD.read_text(encoding="utf-8")
    m = re.search(r"### 2\.0.*?(?=### 2\.1)", text, flags=re.S)
    tools_in_md = re.findall(r"^\|\s*\d+\s*\|\s*`([a-z_0-9]+)`\s*\|", m.group(0) if m else "", flags=re.M)
    check("contract: TOOLS.md 2.0 lists 17 data tools",
          len(tools_in_md) == 17 and set(tools_in_md) == set(EXPECTED_DATA_TOOLS),
          f"parsed={len(tools_in_md)} names={tools_in_md}")

    src = (AGENTS_DIR / "data_agent.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in tools_in_md if n not in funcs]
    check("contract: every TOOLS.md data tool exists in data_agent.py", not missing, f"missing={missing}")

    decorator_missing = []
    for n in tools_in_md:
        if n in funcs:
            decos = [ast.unparse(d) for d in funcs[n].decorator_list]
            if "tool" not in decos:
                decorator_missing.append(n)
    check("contract: every data tool is decorated with @tool", not decorator_missing, f"missing_decorator={decorator_missing}")

    reg_missing = [n for n in tools_in_md if n not in TOOL_REGISTRY or not callable(TOOL_REGISTRY[n])]
    attr_missing = [n for n in tools_in_md if not callable(getattr(da, n, None))]
    check("contract: all tools accessible via TOOL_REGISTRY and module attributes",
          not reg_missing and not attr_missing,
          f"registry_missing={reg_missing} attr_missing={attr_missing}; registry_size={len(TOOL_REGISTRY)}")
    check("contract: at least 12 tools implemented", len(TOOL_REGISTRY) >= 12, f"count={len(TOOL_REGISTRY)}")
    check("contract: registry exactly equals TOOLS.md list",
          set(TOOL_REGISTRY) == set(tools_in_md), f"registry={sorted(TOOL_REGISTRY)}")

    # docstring format: one-sentence purpose + Args + Returns (JSON; failure {"error"})
    bad_doc = []
    for n in tools_in_md:
        doc = (getattr(TOOL_REGISTRY.get(n), "__doc__", "") or "").strip()
        first = doc.splitlines()[0].strip() if doc else ""
        problems = []
        if not first or not (first.endswith("。") or first.endswith(".")):
            problems.append("first-line-not-sentence")
        if "Args:" not in doc:
            problems.append("no-Args")
        if "Returns:" not in doc:
            problems.append("no-Returns")
        if "JSON" not in doc:
            problems.append("no-JSON")
        if '{"error"' not in doc:
            problems.append('no-{"error"}')
        if problems:
            bad_doc.append((n, problems))
    check("contract: docstrings follow one-sentence + Args + Returns(JSON/error) format",
          not bad_doc, f"bad={bad_doc}")

    # call_tool smoke test
    r = call_tool("get_data_status")
    check("contract: call_tool/get_data_status works", r["ok"] and "error" not in r["obj"],
          f"err={r.get('err')} keys={list(r['obj'].keys())[:6] if r['ok'] else None}")
    try:
        out = rt.call_tool("get_data_status")
        ok_call_tool = isinstance(out, str) and "error" not in json.loads(out)
    except Exception as exc:  # noqa: BLE001
        ok_call_tool = False
        out = str(exc)
    check("contract: tool_runtime.call_tool dispatches a registered tool", ok_call_tool, "call_tool('get_data_status')")


# ---------------------------------------------------------------------------
# 2. Typical calls: every tool returns str + standard JSON; timings; data_state
# ---------------------------------------------------------------------------
TYPICAL = [
    ("get_data_status", {}),
    ("get_trading_calendar", {"start": "2024-01-01", "end": "2024-12-31"}),
    ("query_sql", {"sql": "SELECT COUNT(*) AS n FROM prices WHERE is_st IS TRUE"}),
    ("load_prices", {"symbols": ["300325.SZ"], "start": W_A[0], "end": W_A[1]}),
    ("load_fundamentals", {"symbols": ["300325.SZ"], "start": "2021-01-27", "end": "2021-02-03"}),
    ("load_panel", {"start": W_A[0], "end": W_A[1], "symbols": ["300325.SZ"]}),
    ("load_returns", {"symbols": ["300325.SZ"], "start": W_A[0], "end": W_A[1]}),
    ("search_symbols", {"keyword": "300325"}),
    ("data_quality_report", {}),
    ("detect_events", {"types": ["st_enter"], "max_rows": 1000}),
    ("price_limits", {"symbols": ["300325.SZ", "002310.SZ"], "start": W_P1[0], "end": W_P1[1]}),
    ("asof_lookup", {"symbols": ["300325.SZ"], "as_of": "2021-02-02"}),
    ("build_benchmark", {"start": W_A[0], "end": W_A[1], "method": "equal",
                         "universe": ["002310.SZ", "600000.SH"]}),
    ("describe_universe", {"as_of": "2024-04-30"}),
    ("build_st_events", {}),
    ("get_forward_returns", {"symbols": ["300325.SZ"], "signal_date": "2021-02-02", "horizons": [1, 5, 20]}),
    ("get_event_features", {"events": [{"event_id": "EV0002", "symbol": "300325.SZ", "event_date": "2021-02-02"}], "max_rows": 10}),
]
TYP = {}


def section_typical() -> None:
    print("\n" + "=" * 76 + "\n2a. TYPICAL CALLS: str -> json.loads, no error, data_state, timings\n" + "=" * 76)
    check("typical: all 17 data tools have a typical call", len(TYPICAL) == 17, f"n={len(TYPICAL)}")
    bad = []
    ds_bad = []
    for name, kwargs in TYPICAL:
        r = call_tool(name, **kwargs)
        TYP[name] = r
        TIMINGS[name] = r["dt"]
        obj = r["obj"] if r["ok"] else None
        problems = []
        if not r["ok"]:
            problems.append(r.get("err", "failed"))
        else:
            if "error" in obj:
                problems.append("error=" + str(obj.get("error")))
            if obj.get("data_state") != "真实" or obj.get("is_simulated") is not False:
                ds_bad.append(name)
                problems.append(f"data_state={obj.get('data_state')!r} is_simulated={obj.get('is_simulated')!r}")
        if problems:
            bad.append((name, problems))
        status = "ok" if not problems else "PROBLEM " + ";".join(problems)
        print(f"  [timing] {name:22s} {r['dt']:7.3f}s  {status}")
    check("typical: every tool returns a JSON object string without error/exception",
          not bad, f"bad={bad}")
    check("typical: every successful payload has data_state=真实, is_simulated=false",
          not ds_bad, f"bad={ds_bad}")

    slow = {k: v for k, v in TIMINGS.items() if v > 30.0}
    check("performance: no typical call exceeds 30s", not slow,
          f"max={max(TIMINGS.items(), key=lambda kv: kv[1])}; >30s={slow}")

    # A few extra representative performance calls (full-market benchmark, no truncation)
    t0 = time.perf_counter()
    r = call_tool("build_benchmark", start="2020-01-02", end="2026-12-11", method="equal", max_rows=2000)
    EXTRA_TIMINGS["build_benchmark_full_equal"] = time.perf_counter() - t0
    check("performance: full-market equal benchmark completes and returns 1683 days",
          r["ok"] and "error" not in r["obj"] and r["obj"].get("n_rows_total") == 1683,
          f"dt={EXTRA_TIMINGS['build_benchmark_full_equal']:.3f}s n={r['obj'].get('n_rows_total') if r['ok'] else None}")


# ---------------------------------------------------------------------------
# 3. Error paths (must return {"error": "..."} string, never raise)
# ---------------------------------------------------------------------------
BAD_GROUPS = {
    "symbol format (no suffix)": [
        ("load_prices", {"symbols": "300325"}),
        ("load_returns", {"symbols": "300325"}),
    ],
    "date format / order": [
        ("get_trading_calendar", {"start": "2021-01-05", "end": "2021-01-01"}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2021-01-05", "end": "2021-01-01"}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2021/01/01"}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2021-13-01"}),
        ("get_trading_calendar", {"start": "20210101"}),
    ],
    "unknown fields / params": [
        ("load_prices", {"symbols": "300325.SZ", "fields": ["nope"]}),
        ("load_fundamentals", {"symbols": "300325.SZ", "fields": ["nope"]}),
        ("asof_lookup", {"symbols": "300325.SZ", "as_of": "2021-02-02", "fields": ["nope"]}),
        ("get_event_features", {"events": [{"symbol": "300325.SZ", "event_date": "2021-02-02"}], "fields": ["nope"]}),
        ("load_panel", {"start": "2024-01-01", "end": "2024-12-31"}),
        ("price_limits", {"symbols": "300325.SZ", "limit_pct": 2}),
        ("detect_events", {"types": ["nope"]}),
        ("build_st_events", {"min_pre": -1}),
        ("get_forward_returns", {"symbols": "300325.SZ", "signal_date": "2021-01-29", "horizons": [0]}),
        ("get_event_features", {"events": [{"symbol": "300325.SZ"}]}),
        ("search_symbols", {"keyword": ""}),
        ("asof_lookup", {"symbols": "300325.SZ", "as_of": "2021-02-02", "table": "nope"}),
    ],
    "query_sql DDL/DML/write guards": [
        ("query_sql", {"sql": "DROP TABLE prices"}),
        ("query_sql", {"sql": "DELETE FROM prices WHERE symbol='300325.SZ'"}),
        ("query_sql", {"sql": "INSERT INTO prices SELECT * FROM prices LIMIT 1"}),
        ("query_sql", {"sql": "UPDATE prices SET close = 0"}),
        ("query_sql", {"sql": "CREATE TABLE _t8_tmp AS SELECT 1 AS x"}),
        ("query_sql", {"sql": "ALTER TABLE prices ADD COLUMN _t8 INT"}),
        ("query_sql", {"sql": "COPY prices TO 'x.csv'"}),
        ("query_sql", {"sql": "ATTACH 'x.duckdb' AS x"}),
        ("query_sql", {"sql": "PRAGMA database_list"}),
        ("query_sql", {"sql": "SET threads=1"}),
        ("query_sql", {"sql": "WITH x AS (SELECT 1 AS a) INSERT INTO prices SELECT * FROM prices LIMIT 1"}),
        ("query_sql", {"sql": "SELECT 1; SELECT 2"}),
    ],
    "query_sql bad SQL / bad args": [
        ("query_sql", {"sql": "SELECT * FROM no_such_table"}),
        ("query_sql", {"sql": "SELECT * FROM prices WHERE"}),
        ("query_sql", {"sql": "   "}),
        ("query_sql", {"sql": "SELECT 1", "max_rows": 0}),
        ("query_sql", {"sql": "SELECT 1", "timeout_seconds": 0}),
        ("query_sql", {"sql": "SELECT 1", "max_rows": 1001}),
    ],
}


def section_errors() -> None:
    print("\n" + "=" * 76 + "\n2b. ERROR PATHS: must return {'error': str}, no exception\n" + "=" * 76)
    for group, cases in BAD_GROUPS.items():
        failures = []
        for name, kwargs in cases:
            r = call_tool(name, **kwargs)
            o = r["obj"] if r["ok"] else None
            ok = bool(r["ok"] and isinstance(o.get("error"), str) and o["error"])
            if not ok:
                failures.append((name, kwargs, r.get("err"), o))
        check(f"errors: {group} ({len(cases)} cases) -> error JSON", not failures,
              f"failures={[(n, str(k)[:80], e, list(o.keys()) if isinstance(o, dict) else o) for n, k, e, o in failures]}")

    # empty / non-existent results are SUCCESS per TOOLS.md 4.7, not error
    cases = [
        ("load_prices", {"symbols": "999999.SZ", "start": "2021-01-01", "end": "2021-01-05"}),
        ("load_returns", {"symbols": "999999.SZ", "start": "2021-01-01", "end": "2021-01-05"}),
        ("load_prices", {"symbols": "300325.SZ", "start": "2035-01-01", "end": "2035-12-31"}),
        ("get_trading_calendar", {"start": "2035-01-01", "end": "2035-12-31"}),
        ("asof_lookup", {"symbols": "999999.SZ", "as_of": "2021-02-02", "fields": ["pe_ttm"]}),
        ("detect_events", {"types": ["st_enter"], "start": "2035-01-01", "end": "2035-12-31"}),
        ("query_sql", {"sql": "SELECT * FROM prices WHERE date BETWEEN DATE '2035-01-01' AND DATE '2035-12-31'"}),
        ("search_symbols", {"keyword": "999999"}),
    ]
    failures = []
    for name, kwargs in cases:
        r = call_tool(name, **kwargs)
        o = r["obj"] if r["ok"] else None
        if not r["ok"] or "error" in o:
            failures.append((name, kwargs, r.get("err"), o.get("error") if o else None))
    check("errors/nonexistent/empty: empty result is success (rows empty / null), not error",
          not failures, f"failures={failures}")
    # detail checks for missing symbols
    r = call_tool("load_prices", symbols="999999.SZ", start="2021-01-01", end="2021-01-05")
    o = r["obj"] if r["ok"] else {}
    check("empty: load_prices missing symbol lists it, rows=[]",
          r["ok"] and "error" not in o and o.get("n_rows") == 0 and o.get("rows") == []
          and "999999.SZ" in (o.get("missing_symbols") or []),
          f"missing_symbols={o.get('missing_symbols')} n_rows={o.get('n_rows')}")
    r = call_tool("get_trading_calendar", start="2035-01-01", end="2035-12-31")
    o = r["obj"] if r["ok"] else {}
    check("empty: trading calendar returns dates=[] and n_dates=0",
          r["ok"] and o.get("dates") == [] and o.get("n_dates") == 0, f"n={o.get('n_dates')}")

    # query_sql read-only allowed paths
    cases_ok = [
        ("SELECT COUNT(*) AS n, MIN(date) AS mn, MAX(date) AS mx FROM prices", None),
        ("WITH x AS (SELECT 1 AS a) SELECT * FROM x", None),
        ("SELECT 1 AS n -- DROP TABLE prices", None),           # comment must not trigger guard
        ("SELECT 'DROP TABLE prices' AS s", None),              # string literal must not trigger guard
        ("SELECT 1 AS n;", None),                               # trailing semicolon allowed
    ]
    bad = []
    for sql, _ in cases_ok:
        r = call_tool("query_sql", sql=sql)
        if not r["ok"] or "error" in r["obj"]:
            bad.append((sql, r.get("err"), r["obj"].get("error") if r["ok"] else None))
    check("query_sql: allowed read-only SELECT/WITH/comment/string/trailing-; execute", not bad, f"bad={bad}")
    r = call_tool("query_sql", sql="SELECT 1 AS a, 2 AS a")
    o = r["obj"] if r["ok"] else {}
    check("query_sql: duplicate column names get _2 suffix",
          r["ok"] and o.get("columns") == ["a", "a_2"], f"columns={o.get('columns')}")

    # oversized result > 200,000 rows should be an error (TOOLS.md 4.5)
    r = call_tool("query_sql", sql="SELECT * FROM prices", max_rows=100)
    o = r["obj"] if r["ok"] else {}
    check("query_sql: full 8,048,582-row SELECT is rejected by 200k hard cap",
          r["ok"] and isinstance(o.get("error"), str) and ("200000" in o.get("error", "") or "200,000" in o.get("error", "")),
          f"error={o.get('error')}")

    # truncation + cache consistency (creates one cache file; cleaned at end)
    r = call_tool("load_prices", symbols="600000.SH", start="2020-01-02", end="2026-12-11", max_rows=3)
    o = r["obj"] if r["ok"] else {}
    saved = o.get("saved_to")
    ok = bool(r["ok"] and o.get("truncated") is True and o.get("n_rows") == 3
              and o.get("n_rows_total") == 1683 and isinstance(saved, str) and saved.startswith("agents/cache/"))
    detail = f"truncated={o.get('truncated')} n_rows={o.get('n_rows')} total={o.get('n_rows_total')} saved_to={saved}"
    if ok:
        p = PROJECT_ROOT / saved
        try:
            df = pd.read_csv(p)
            ok = ok and len(df) == 1683 and list(df.columns)[:3] == ["date", "symbol", "open"]
            detail += f" cache_rows={len(df)}"
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail += f" cache_read_error={exc}"
    check("truncation/cache: load_prices max_rows=3 truncates, saved_to exists, full CSV has 1683 rows", ok, detail)

    # observation: the keyword guard over-blocks the read-only REPLACE() function
    r = call_tool("query_sql", sql="SELECT REPLACE('abc','a','x') AS s")
    if r["ok"] and "error" in r["obj"]:
        finding("low", "query_sql 的只读守卫会误拦 REPLACE() 函数",
                "SELECT REPLACE('abc','a','x') 返回 error: "
                + str(r["obj"].get("error"))
                + "；该语句是只读 SELECT。建议把 REPLACE 的拦截限定为语句级（REPLACE INTO），或对函数调用放行；"
                  "同类关键字（COMMENT/SET 等）也可用同样方式做函数名/语句区分。非阻塞。")
        print(f"  [observation] query_sql blocks REPLACE() function: {r['obj'].get('error')}")
    else:
        print("  [observation] query_sql allowed REPLACE() function")


# ---------------------------------------------------------------------------
# 4. Independent numeric helpers
# ---------------------------------------------------------------------------
RAW_EVENTS_SQL = """
WITH p AS (
    SELECT symbol, date, is_st, tradable,
           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn,
           COUNT(*) OVER (PARTITION BY symbol) AS nobs,
           LAG(is_st) OVER (PARTITION BY symbol ORDER BY date) AS prev_st
    FROM prices
)
SELECT symbol, date AS event_date, tradable, rn - 1 AS n_pre, nobs - rn AS n_post
FROM p
WHERE is_st IS TRUE AND prev_st IS FALSE
"""


def indep_raw_events() -> pd.DataFrame:
    df = qdf(RAW_EVENTS_SQL)
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df.sort_values(["event_date", "symbol"]).reset_index(drop=True)


def indep_returns(symbol: str, start: str, end: str, rtype: str = "simple") -> pd.DataFrame:
    expr = "adj_close / prev_adj_close - 1" if rtype == "simple" else "LN(adj_close / prev_adj_close)"
    sql = f"""
        WITH x AS (
            SELECT symbol, date, adj_close, tradable, is_st,
                   LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_adj_close
            FROM prices WHERE symbol = ?
        )
        SELECT date::VARCHAR AS date, symbol, adj_close, prev_adj_close,
               CASE WHEN prev_adj_close IS NULL THEN NULL
                    WHEN tradable IS FALSE THEN 0.0
                    WHEN prev_adj_close > 0 AND adj_close IS NOT NULL AND adj_close > 0 THEN {expr}
                    ELSE NULL END AS ret,
               tradable, is_st
        FROM x WHERE date >= ? AND date <= ? ORDER BY symbol, date
    """
    return qdf(sql, [symbol, start, end])


def indep_limits(symbols: list[str], start: str, end: str, override: float | None = None) -> pd.DataFrame:
    ph = ", ".join(["?"] * len(symbols))
    if override is None:
        pct_expr = """
            CASE
              WHEN symbol LIKE '%.SH' AND LEFT(symbol,3) IN ('688','689') THEN 0.20
              WHEN symbol LIKE '%.SH' AND LEFT(symbol,3) IN ('600','601','603','605')
                   THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
              WHEN symbol LIKE '%.SZ' AND LEFT(symbol,3) IN ('300','301','302')
                   THEN CASE WHEN date < DATE '2020-08-24' THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END ELSE 0.20 END
              WHEN symbol LIKE '%.SZ' AND LEFT(symbol,3) IN ('000','001','002','003')
                   THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
              WHEN symbol LIKE '%.BJ' THEN 0.30
              ELSE NULL END
        """
    else:
        pct_expr = f"{float(override):.10f}"
    sql = f"""
        WITH base AS (
            SELECT symbol, date, open, high, low, close, tradable, is_st, adj_factor,
                   LAG(close) OVER w AS prev_close,
                   LAG(adj_factor) OVER w AS prev_factor,
                   LAG(date) OVER w AS prev_date
            FROM prices WHERE symbol IN ({ph})
            WINDOW w AS (PARTITION BY symbol ORDER BY date)
        ), lim AS (
            SELECT *,
                   CASE WHEN symbol LIKE '%.SH' THEN CASE WHEN LEFT(symbol,3) IN ('688','689') THEN 'star'
                             WHEN LEFT(symbol,3) IN ('600','601','603','605') THEN 'main_sh' ELSE 'unknown' END
                        WHEN symbol LIKE '%.SZ' THEN CASE WHEN LEFT(symbol,3) IN ('300','301','302') THEN 'chinext'
                             WHEN LEFT(symbol,3) IN ('000','001','002','003') THEN 'main_sz' ELSE 'unknown' END
                        WHEN symbol LIKE '%.BJ' THEN 'bse' ELSE 'unknown' END AS board,
                   {pct_expr} AS limit_pct,
                   CASE WHEN prev_close IS NULL THEN NULL
                        WHEN prev_factor IS NOT NULL AND adj_factor IS NOT NULL AND adj_factor > 0
                             THEN prev_close * prev_factor / adj_factor
                        ELSE prev_close END AS prev_close_adj
            FROM base
        ), lim2 AS (
            SELECT *,
                   CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
                        ELSE ROUND(prev_close_adj * (1 + limit_pct), 2) END AS limit_up,
                   CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
                        ELSE ROUND(prev_close_adj * (1 - limit_pct), 2) END AS limit_down
            FROM lim
        )
        SELECT date::VARCHAR AS date, symbol, board, is_st, prev_date::VARCHAR AS prev_date,
               prev_close, prev_factor, adj_factor AS factor, prev_close_adj, limit_pct,
               limit_up, limit_down,
               CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND close IS NOT NULL
                         AND ABS(close - limit_up) <= 0.005 THEN TRUE ELSE FALSE END AS at_limit_up,
               CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND close IS NOT NULL
                         AND ABS(close - limit_down) <= 0.005 THEN TRUE ELSE FALSE END AS at_limit_down,
               CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                         AND ABS(high - low) <= 1e-6 AND ABS(high - limit_up) <= 0.005 THEN TRUE ELSE FALSE END AS one_price_limit_up,
               CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                         AND ABS(high - low) <= 1e-6 AND ABS(high - limit_down) <= 0.005 THEN TRUE ELSE FALSE END AS one_price_limit_down
        FROM lim2 WHERE date >= ? AND date <= ? ORDER BY symbol, date
    """
    return qdf(sql, [*symbols, start, end])


def indep_benchmark(symbols: list[str], start: str, end: str, method: str) -> tuple[pd.DataFrame, dict]:
    ph = ", ".join(["?"] * len(symbols))
    px = qdf(f"""
        SELECT p.symbol, p.date::VARCHAR AS date, p.adj_close, p.tradable, f.total_market_cap
        FROM prices p JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
        WHERE p.symbol IN ({ph}) ORDER BY p.symbol, p.date
    """, symbols)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["prev_mcap"] = px.groupby("symbol", sort=False)["total_market_cap"].shift(1)
    dates = qdf("SELECT DISTINCT date::VARCHAR AS date FROM prices WHERE date >= ? AND date <= ? ORDER BY 1",
                [start, end])
    sel = ((px["date"] >= start) & (px["date"] <= end) & (px["tradable"] == True)  # noqa: E712
           & px["prev_adj"].notna() & (px["prev_adj"] > 0)
           & px["adj_close"].notna() & (px["adj_close"] > 0))
    if method == "mcap":
        sel &= px["prev_mcap"].notna() & (px["prev_mcap"] > 0)
    sub = px.loc[sel].copy()
    sub["ret"] = sub["adj_close"] / sub["prev_adj"] - 1.0
    sub["w"] = 1.0 if method == "equal" else sub["prev_mcap"]
    sub["wr"] = sub["w"] * sub["ret"]
    if len(sub):
        g = sub.groupby("date", as_index=False).agg(wr=("wr", "sum"), wsum=("w", "sum"),
                                                    n_constituents=("w", "size"))
        g["ret"] = g["wr"] / g["wsum"]
        g = g[["date", "ret", "n_constituents"]]
    else:
        g = pd.DataFrame(columns=["date", "ret", "n_constituents"])
    daily = dates.merge(g, on="date", how="left")
    daily["n_constituents"] = daily["n_constituents"].fillna(0).astype(int)
    idx = (1.0 + daily["ret"].fillna(0.0)).cumprod()
    daily["index_level"] = idx
    valid = daily["ret"].dropna()
    summary = {
        "cum_return": float(idx.iloc[-1] - 1.0) if len(idx) else None,
        "ann_vol": float(valid.std(ddof=1) * math.sqrt(252)) if len(valid) >= 2 else None,
        "max_drawdown": float((idx / idx.cummax() - 1.0).min()) if len(idx) else None,
        "n_days": int(len(daily)),
    }
    return daily, summary


def indep_asof(symbol: str, table: str, fields: list[str], as_of: str,
               strict_before: bool = True, max_staleness_days: int | None = None) -> dict:
    op = "<" if strict_before else "<="
    vals, srcs, ages, stale = {}, {}, {}, []
    as_of_d = date.fromisoformat(as_of)
    for f in fields:
        row = CON.execute(
            f'SELECT date, "{f}" FROM {table} WHERE symbol = ? AND date {op} ? AND "{f}" IS NOT NULL '
            'ORDER BY date DESC LIMIT 1',
            [symbol, as_of_d],
        ).fetchone()
        if row is None:
            vals[f] = None; srcs[f] = None; ages[f] = None
            continue
        src, v = row
        age = (as_of_d - src).days
        vals[f] = v; srcs[f] = src.isoformat(); ages[f] = age
        if max_staleness_days is not None and age > max_staleness_days:
            stale.append(f); vals[f] = None
    return {"values": vals, "source_dates": srcs, "age_days": ages, "stale_fields": stale}


def indep_event_features(symbol: str, event_date: str) -> dict:
    df = qdf("""
        SELECT p.date::VARCHAR AS date, p.adj_close, p.amount, p.tradable,
               f.total_market_cap, f.pe_ttm, f.pb_mrq, f.circulating_a_market_cap
        FROM prices p JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
        WHERE p.symbol = ? AND p.date <= ? ORDER BY p.date
    """, [symbol, event_date])
    assert len(df) and df["date"].iloc[-1] == event_date, "event date row missing"
    n = len(df)
    df["rn"] = np.arange(1, n + 1)
    df["mkt_prev"] = df["total_market_cap"].ffill().shift(1)
    df["pe_prev"] = df["pe_ttm"].ffill().shift(1)
    df["pb_prev"] = df["pb_mrq"].ffill().shift(1)
    df["dret"] = df["adj_close"] / df["adj_close"].shift(1) - 1.0
    df["ret60"] = df["adj_close"].shift(1) / df["adj_close"].shift(61) - 1.0
    df["vol60"] = df["dret"].rolling(60).std(ddof=1).shift(1) * math.sqrt(252)
    df["turn"] = np.where(df["circulating_a_market_cap"] > 0,
                          df["amount"] / df["circulating_a_market_cap"], np.nan)
    df["turn20"] = df["turn"].rolling(20, min_periods=1).mean().shift(1)
    df["turn_valid"] = df["turn"].rolling(20, min_periods=1).count().shift(1)
    r = df.iloc[-1]
    out = {
        "log_mktcap": math.log(r["mkt_prev"]) if r["rn"] >= 2 and r["mkt_prev"] > 0 else None,
        "pe_ttm": r["pe_prev"] if r["rn"] >= 2 else None,
        "pb_mrq": r["pb_prev"] if r["rn"] >= 2 else None,
        "ret_60": r["ret60"] if r["rn"] >= 62 else None,
        "vol_60": r["vol60"] if r["rn"] >= 62 else None,
        "turnover_20": r["turn20"] if r["rn"] >= 21 else None,
        "turnover_valid_days": r["turn_valid"] if r["rn"] >= 21 else None,
        "prev_tradable": df["tradable"].iloc[-2] if n >= 2 else None,
    }
    return out


def indep_forward(symbol: str, signal_date: str, horizons: list[int], price_field: str = "adj_close") -> pd.DataFrame:
    df = qdf(f"""
        SELECT date::VARCHAR AS date, {price_field} AS price, tradable
        FROM prices WHERE symbol = ? AND date >= ? ORDER BY date
    """, [symbol, signal_date])
    pos = None
    for i, d in enumerate(df["date"].tolist()):
        if d == signal_date:
            pos = i
            break
    rows = []
    for h in sorted(horizons):
        if pos is None or pos + h >= len(df):
            rows.append({"symbol": symbol, "signal_date": signal_date, "horizon": h,
                         "entry_date": None if pos is None else signal_date,
                         "exit_date": None, "entry_price": None, "exit_price": None,
                         "fwd_return": None, "exit_tradable": None, "n_tradable_days": None, "valid": False})
            continue
        entry = df.iloc[pos]
        ex = df.iloc[pos + h]
        valid = bool(pd.notna(entry["price"]) and pd.notna(ex["price"]) and entry["price"] > 0 and ex["price"] > 0)
        rows.append({
            "symbol": symbol, "signal_date": signal_date, "horizon": h,
            "entry_date": signal_date, "exit_date": ex["date"],
            "entry_price": float(entry["price"]) if pd.notna(entry["price"]) else None,
            "exit_price": float(ex["price"]) if pd.notna(ex["price"]) else None,
            "fwd_return": (float(ex["price"]) / float(entry["price"]) - 1.0) if valid else None,
            "exit_tradable": bool(ex["tradable"]) if pd.notna(ex["tradable"]) else None,
            "n_tradable_days": int(df.iloc[pos + 1:pos + h + 1]["tradable"].fillna(False).astype(bool).sum()),
            "valid": valid,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Numeric verification
# ---------------------------------------------------------------------------
def section_numerics() -> None:
    print("\n" + "=" * 76 + "\n3. NUMERIC VERIFICATION (independent SQL/pandas)\n" + "=" * 76)

    # ---- get_data_status ----
    o = TYP["get_data_status"]["obj"]
    n_price = q1("SELECT COUNT(*) FROM prices")
    n_fund = q1("SELECT COUNT(*) FROM fundamentals")
    dmin, dmax, nd, ns = CON.execute("SELECT MIN(date), MAX(date), COUNT(DISTINCT date), COUNT(DISTINCT symbol) FROM prices").fetchone()
    n_ind = q1("SELECT COUNT(DISTINCT industry) FROM fundamentals")
    n_null_ind = q1("SELECT COUNT(*) FROM fundamentals WHERE industry IS NULL")
    boards = {str(r[1]).lstrip("."): int(r[0]) for r in CON.execute(
        "SELECT COUNT(DISTINCT symbol), RIGHT(symbol, 3) FROM prices GROUP BY 2").fetchall()}
    boards = {k: boards.get(k, 0) for k in ("SH", "SZ", "BJ")}
    st_rows = q1("SELECT COUNT(*) FROM prices WHERE is_st IS TRUE")
    st_syms = q1("SELECT COUNT(DISTINCT symbol) FROM prices WHERE is_st IS TRUE")
    untr = q1("SELECT COUNT(*) FROM prices WHERE tradable IS FALSE")
    tabs = [r[0] for r in CON.execute("SHOW TABLES").fetchall()]
    has_stock_names = "stock_names" in tabs
    exp = {
        "tables.prices": n_price, "tables.fundamentals": n_fund,
        "date_range.start": dmin.isoformat(), "date_range.end": dmax.isoformat(),
        "n_trading_dates": nd, "n_symbols": ns, "n_industries": n_ind,
        "industry_missing_pct": round(100.0 * n_null_ind / n_fund, 2),
        "boards": boards, "has_stock_names": has_stock_names,
        "st.n_st_rows": st_rows, "st.n_st_symbols": st_syms, "st.n_untradable_rows": untr,
    }
    mism = []
    for k, v in exp.items():
        cur = o
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if k == "boards":
            if cur != v: mism.append((k, cur, v))
        elif not approx_equal(cur, v, 0):
            mism.append((k, cur, v))
    check("get_data_status: row counts/date range/symbols/dates/industries/boards/ST all match independent SQL",
          not mism, f"mismatches={mism}")
    # stock_names table independently
    tabs = [r[0] for r in CON.execute("SHOW TABLES").fetchall()]
    check("get_data_status: has_stock_names matches actual SHOW TABLES", o.get("has_stock_names") == ("stock_names" in tabs),
          f"tables={tabs} has_stock_names={o.get('has_stock_names')}")
    if has_stock_names:
        n_sn, n_sn_missing = CON.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE stock_name IS NULL OR TRIM(stock_name) = '') FROM stock_names"
        ).fetchone()
        n_sn_syms = CON.execute(
            "SELECT COUNT(DISTINCT p.symbol) FROM prices p JOIN stock_names n ON n.symbol = p.symbol "
            "WHERE TRIM(COALESCE(n.stock_name, '')) <> ''"
        ).fetchone()[0]
        cov = round(100.0 * int(n_sn_syms) / int(ns), 2) if ns else None
        got = {
            "tables.stock_names": o.get("tables", {}).get("stock_names"),
            "n_stock_names": o.get("n_stock_names"),
            "n_stock_names_missing": o.get("n_stock_names_missing"),
            "n_symbols_with_stock_name": o.get("n_symbols_with_stock_name"),
            "stock_name_coverage_pct": o.get("stock_name_coverage_pct"),
        }
        want = {
            "tables.stock_names": int(n_sn),
            "n_stock_names": int(n_sn),
            "n_stock_names_missing": int(n_sn_missing),
            "n_symbols_with_stock_name": int(n_sn_syms),
            "stock_name_coverage_pct": cov,
        }
        check("get_data_status: stock_names table count/missing/covered price symbols/coverage match independent SQL",
              got == want and "stock_names" in o.get("note", ""),
              f"got={got} want={want}")

    # ---- build_st_events ----
    raw = indep_raw_events()
    n_raw = len(raw)
    after_pre = raw[raw["n_pre"] >= 250]
    after_post = after_pre[after_pre["n_post"] >= 60]
    final = after_post[after_post["tradable"] == True]  # noqa: E712
    indep_counts = {
        "n_events_raw": n_raw,
        "n_events_after_pre": len(after_pre),
        "n_events_after_post": len(after_post),
        "n_events_event_day_tradable": int(after_post["tradable"].sum()),
        "n_events_final": len(final),
    }
    o = TYP["build_st_events"]["obj"]
    mism = {k: (o.get("counts", {}).get(k), v) for k, v in indep_counts.items()
            if o.get("counts", {}).get(k) != v}
    check("build_st_events: counts 643→540→516→511 match independent SQL",
          not mism, f"indep={indep_counts}; mismatches={mism}")
    ev_csv = pd.read_csv(EVENTS_CSV, dtype={"event_date": str, "symbol": str})
    rows = rows_df(o)
    check("build_st_events: returns 511 rows, n_rows_total=511, truncated=false",
          len(rows) == 511 and o.get("n_rows_total") == 511 and o.get("truncated") is False,
          f"rows={len(rows)} n_rows_total={o.get('n_rows_total')} truncated={o.get('truncated')}")
    # row-by-row
    cols = ["event_id", "symbol", "event_date", "year", "industry", "n_pre", "n_post", "tradable"]
    ev_csv2 = ev_csv[cols].copy()
    rows2 = rows[cols].copy() if not rows.empty else pd.DataFrame(columns=cols)
    ev_csv2["n_pre"] = ev_csv2["n_pre"].astype(int); ev_csv2["n_post"] = ev_csv2["n_post"].astype(int)
    ev_csv2["year"] = ev_csv2["year"].astype(int); ev_csv2["tradable"] = ev_csv2["tradable"].astype(bool)
    if not rows2.empty:
        rows2["n_pre"] = rows2["n_pre"].astype(int); rows2["n_post"] = rows2["n_post"].astype(int)
        rows2["year"] = rows2["year"].astype(int); rows2["tradable"] = rows2["tradable"].astype(bool)
    merged = ev_csv2.merge(rows2, on="event_id", suffixes=("_csv", "_tool"), how="outer", indicator=True)
    diffs = []
    for c in ["symbol", "event_date", "year", "industry", "n_pre", "n_post", "tradable"]:
        a, b = merged[c + "_csv"], merged[c + "_tool"]
        if c in ("n_pre", "n_post", "year", "tradable"):
            eq = (a == b) | (a.isna() & b.isna())
        else:
            eq = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
        if not bool(eq.all()):
            diffs.append((c, merged.loc[~eq, ["event_id", c + "_csv", c + "_tool"]].head(5).to_dict("records")))
    check("build_st_events: 511 rows match e_analysis/data/events.csv row-by-row (8 columns)",
          merged["_merge"].eq("both").all() and not diffs,
          f"row_counts csv={len(ev_csv2)} tool={len(rows2)} diffs={diffs}")
    # parameterization
    r_nt = call_tool("build_st_events", require_tradable=False)
    o_nt = r_nt["obj"] if r_nt["ok"] else {}
    check("build_st_events(require_tradable=False): final=516, event_day_tradable remains 511",
          r_nt["ok"] and o_nt.get("counts", {}).get("n_events_final") == 516
          and o_nt.get("counts", {}).get("n_events_event_day_tradable") == 511,
          f"counts={o_nt.get('counts')}")
    r_all = call_tool("build_st_events", min_pre=0, min_post=0, require_tradable=False)
    o_all = r_all["obj"] if r_all["ok"] else {}
    check("build_st_events(min_pre=0,min_post=0,require_tradable=False): final=raw=643",
          r_all["ok"] and o_all.get("counts", {}).get("n_events_final") == n_raw == 643,
          f"counts={o_all.get('counts')} indep_raw={n_raw}")

    # ---- detect_events ----
    o = TYP["detect_events"]["obj"]
    det_rows = rows_df(o)
    det_pairs = set(zip(det_rows["symbol"], det_rows["date"])) if len(det_rows) else set()
    raw_pairs = set(zip(raw["symbol"], raw["event_date"].dt.strftime("%Y-%m-%d")))
    check("detect_events(st_enter, full): raw ST transitions = 643 and equal to independent SQL",
          len(det_rows) == n_raw == 643 and det_pairs == raw_pairs
          and o.get("counts_by_type") == {"st_enter": 643} and o.get("n_rows_total") == 643,
          f"tool={len(det_rows)} indep={n_raw} counts={o.get('counts_by_type')} n_total={o.get('n_rows_total')}")
    # filter the detected raw rows using independent n_pre/n_post/tradable; compare with events.csv final 511
    raw_key = raw.assign(date=raw["event_date"].dt.strftime("%Y-%m-%d"))
    final_key = set(zip(final["symbol"], final["event_date"].dt.strftime("%Y-%m-%d")))
    det_key = pd.DataFrame(list(det_pairs), columns=["symbol", "date"])
    det_filt = det_key.merge(raw_key[["symbol", "date", "n_pre", "n_post", "tradable"]], on=["symbol", "date"], how="left")
    det_final = set(zip(det_filt.loc[(det_filt["n_pre"] >= 250) & (det_filt["n_post"] >= 60)
                                    & (det_filt["tradable"] == True), "symbol"],  # noqa: E712
                        det_filt.loc[(det_filt["n_pre"] >= 250) & (det_filt["n_post"] >= 60)
                                     & (det_filt["tradable"] == True), "date"]))  # noqa: E712
    csv_final = set(zip(ev_csv["symbol"], ev_csv["event_date"]))
    check("detect_events(st_enter) + t1 filters = events.csv 511 (raw 643, not 511)",
          det_final == final_key == csv_final and len(csv_final) == 511,
          f"detect_filtered={len(det_final)} indep_final={len(final_key)} events.csv={len(csv_final)}")

    # one-price limit events for 000564/002021/002310 in 2024 (independent limits table)
    r_op = call_tool("detect_events", types=["one_price_limit"],
                     symbols=["000564.SZ", "002021.SZ", "002310.SZ"],
                     start="2024-01-01", end="2024-12-31", max_rows=2000)
    o_op = r_op["obj"] if r_op["ok"] else {}
    op_rows = rows_df(o_op)
    indep_op = indep_limits(["000564.SZ", "002021.SZ", "002310.SZ"], "2024-01-01", "2024-12-31")
    up = indep_op[indep_op["one_price_limit_up"] == True]  # noqa: E712
    dn = indep_op[indep_op["one_price_limit_down"] == True]  # noqa: E712
    expected_op = set(zip(up["symbol"], up["date"], ["up"] * len(up))) | set(zip(dn["symbol"], dn["date"], ["down"] * len(dn)))
    got_op = set(zip(op_rows["symbol"], op_rows["date"], op_rows["direction"])) if len(op_rows) else set()
    check("detect_events(one_price_limit): 000564/002021/002310 2024 matches independent limit calc",
          r_op["ok"] and "error" not in o_op and got_op == expected_op,
          f"tool={len(got_op)} indep={len(expected_op)} missing={sorted(expected_op - got_op)[:5]} extra={sorted(got_op - expected_op)[:5]}")
    # ST limit examples via detect_events limit_down/limit_up
    r_ld = call_tool("detect_events", types=["limit_down", "limit_up"],
                     symbols=["300325.SZ", "002310.SZ"], start="2021-01-01", end="2024-12-31", max_rows=2000)
    o_ld = r_ld["obj"] if r_ld["ok"] else {}
    ld_rows = rows_df(o_ld)
    ld_key = set(zip(ld_rows["symbol"], ld_rows["date"], ld_rows["type"])) if len(ld_rows) else set()
    indep_ld = indep_limits(["300325.SZ", "002310.SZ"], "2021-01-01", "2024-12-31")
    exp_ld = set()
    for rec in indep_ld.itertuples(index=False):
        if bool(rec.at_limit_up): exp_ld.add((rec.symbol, rec.date, "limit_up"))
        if bool(rec.at_limit_down): exp_ld.add((rec.symbol, rec.date, "limit_down"))
    check("detect_events(limit_up/down) 300325+002310 2021-2024 matches independent 5%/20% limit calc",
          r_ld["ok"] and "error" not in o_ld and ld_key == exp_ld,
          f"tool={len(ld_key)} indep={len(exp_ld)} missing={sorted(exp_ld - ld_key)[:5]} extra={sorted(ld_key - exp_ld)[:5]}")

    # ---- load_returns ----
    r = call_tool("load_returns", symbols=["002310.SZ", "600000.SH"], start=W_A[0], end=W_A[1])
    o = r["obj"] if r["ok"] else {}
    rows = rows_df(o)
    mism = []
    for sym in ["002310.SZ", "600000.SH"]:
        ind = indep_returns(sym, W_A[0], W_A[1], "simple")
        got = rows[rows["symbol"] == sym].reset_index(drop=True)
        if len(got) != len(ind):
            mism.append((sym, "n", len(got), len(ind))); continue
        for c in ["date", "adj_close", "prev_adj_close", "ret", "tradable", "is_st"]:
            for i in range(len(ind)):
                a, b = got.iloc[i][c], ind.iloc[i][c]
                if c in ("adj_close", "prev_adj_close", "ret"):
                    ok = approx_equal(fnum(a), fnum(b), 1e-12)
                elif c == "date":
                    ok = str(a) == str(b)
                else:
                    ok = bool(a) == bool(b)
                if not ok:
                    mism.append((sym, c, i, a, b))
    check("load_returns: 002310.SZ + 600000.SH 2021 window matches independent adj_close LAG returns",
          r["ok"] and not mism, f"mismatches={mism[:8]}")

    r = call_tool("load_returns", symbols=["002310.SZ", "600000.SH"], start=W_B[0], end=W_B[1])
    o = r["obj"] if r["ok"] else {}
    rows = rows_df(o)
    mism = []
    for sym in ["002310.SZ", "600000.SH"]:
        ind = indep_returns(sym, W_B[0], W_B[1], "simple")
        got = rows[rows["symbol"] == sym].reset_index(drop=True)
        if len(got) != len(ind):
            mism.append((sym, "n", len(got), len(ind))); continue
        for i in range(len(ind)):
            if not approx_equal(float(got.iloc[i]["ret"]), float(ind.iloc[i]["ret"]), 1e-12):
                mism.append((sym, "ret", i, got.iloc[i]["ret"], ind.iloc[i]["ret"]))
    check("load_returns: 002310.SZ + 600000.SH 2024 window matches independent returns",
          r["ok"] and not mism, f"mismatches={mism[:8]}")
    # ex-dividend day uses adj_close, not close
    ind_b = indep_returns("600000.SH", W_B[0], W_B[1], "simple").set_index("date")
    got_b = rows[rows["symbol"] == "600000.SH"].set_index("date")
    ex_ret = float(got_b.loc["2024-07-18", "ret"])
    close_pair = qdf("SELECT date::VARCHAR AS date, close, adj_close FROM prices WHERE symbol='600000.SH' AND date IN ('2024-07-17','2024-07-18') ORDER BY date")
    close_ret = float(close_pair["close"].iloc[1] / close_pair["close"].iloc[0] - 1)
    check("load_returns: 600000.SH ex-dividend 2024-07-18 uses adj_close (differs from close-based return)",
          abs(ex_ret - float(ind_b.loc["2024-07-18", "ret"])) <= 1e-12 and abs(ex_ret - close_ret) > 1e-3,
          f"tool_ret={ex_ret:.8f} adj_based={float(ind_b.loc['2024-07-18','ret']):.8f} close_based={close_ret:.8f}")
    # suspension = 0 and T-day -20%; first row null
    r = call_tool("load_returns", symbols="300325.SZ", start=W_A[0], end=W_A[1])
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o).set_index("date")
    check("load_returns: 300325.SZ 2021-02-01 suspended -> ret=0; 2021-02-02 -> -20%",
          r["ok"] and float(got.loc["2021-02-01", "ret"]) == 0.0
          and abs(float(got.loc["2021-02-02", "ret"]) + 0.2) < 1e-12,
          f"2021-02-01={got.loc['2021-02-01','ret']} 2021-02-02={got.loc['2021-02-02','ret']}")
    r = call_tool("load_returns", symbols="000001.SZ", start="2020-01-02", end="2020-01-03")
    o = r["obj"] if r["ok"] else {}
    first_raw = (o.get("rows") or [{}])[0]
    check("load_returns: first observation of a symbol has raw JSON ret=null",
          r["ok"] and first_raw.get("ret") is None and first_raw.get("date") == "2020-01-02",
          f"first={first_raw}")
    # log return one window
    r = call_tool("load_returns", symbols="600000.SH", start=W_B[0], end=W_B[1], return_type="log")
    o = r["obj"] if r["ok"] else {}
    ind = indep_returns("600000.SH", W_B[0], W_B[1], "log")
    got = rows_df(o).reset_index(drop=True)
    mism = [(i, got.iloc[i]["ret"], ind.iloc[i]["ret"]) for i in range(min(len(got), len(ind)))
            if not approx_equal(float(got.iloc[i]["ret"]), float(ind.iloc[i]["ret"]), 1e-12)]
    check("load_returns: log returns on 600000.SH 2024 window match independent LN(adj ratio)",
          r["ok"] and not mism and len(got) == len(ind), f"mismatches={mism[:5]}")

    # ---- load_prices / load_fundamentals / load_panel basic numeric consistency ----
    r = call_tool("load_prices", symbols="300325.SZ", start=W_A[0], end=W_A[1])
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o)
    ind = qdf("SELECT date::VARCHAR AS date, symbol, open, high, low, close, adj_close, adj_factor, volume, amount, tradable, is_st FROM prices WHERE symbol='300325.SZ' AND date BETWEEN ? AND ? ORDER BY symbol, date", list(W_A))
    ok = r["ok"] and len(got) == len(ind) == 13
    if ok:
        for i in range(len(ind)):
            for c in ["date", "close", "adj_close", "adj_factor", "volume", "amount", "tradable", "is_st"]:
                a, b = got.iloc[i][c], ind.iloc[i][c]
                if c in ("close", "adj_close", "adj_factor", "volume", "amount"):
                    if not approx_equal(fnum(a), fnum(b), 1e-12):
                        ok = False; break
                elif c == "date":
                    if str(a) != str(b): ok = False; break
                else:
                    if bool(a) != bool(b): ok = False; break
            if not ok: break
    check("load_prices: 300325.SZ 2021 window 13 rows + prices/tradable/is_st match independent SQL", ok, f"rows={len(got)}")
    r = call_tool("load_fundamentals", symbols="300325.SZ", start="2021-01-27", end="2021-02-03")
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o)
    ind = qdf("SELECT date::VARCHAR AS date, pe_ttm, pb_mrq, total_market_cap, circulating_a_market_cap, industry FROM fundamentals WHERE symbol='300325.SZ' AND date BETWEEN '2021-01-27' AND '2021-02-03' ORDER BY date")
    ok = r["ok"] and len(got) == len(ind) == 6
    if ok:
        for i in range(len(ind)):
            for c in ["pe_ttm", "pb_mrq", "total_market_cap"]:
                a, b = got.iloc[i][c], ind.iloc[i][c]
                if not approx_equal(fnum(a), fnum(b), 1e-12):
                    ok = False; break
            if not ok: break
        if ok and not (pd.isna(got.iloc[3]["pe_ttm"]) and pd.isna(got.iloc[3]["pb_mrq"])):
            ok = False
    check("load_fundamentals: 300325.SZ 6 rows; suspended 2021-02-01 PE/PB null; values match", ok,
          f"rows={len(got)} nulls_2021-02-01={got.iloc[3][['pe_ttm','pb_mrq']].to_dict() if len(got)>3 else None}")
    r = call_tool("load_panel", start=W_A[0], end=W_A[1], symbols="300325.SZ")
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o)
    ind = qdf("""
        SELECT p.date::VARCHAR AS date, p.symbol, f.industry, p.close, p.adj_close, p.volume, p.amount,
               p.tradable, p.is_st, f.total_market_cap, f.pe_ttm, f.pb_mrq
        FROM prices p LEFT JOIN fundamentals f ON f.symbol=p.symbol AND f.date=p.date
        WHERE p.symbol='300325.SZ' AND p.date BETWEEN ? AND ? ORDER BY p.date, p.symbol
    """, list(W_A))
    ok = r["ok"] and len(got) == len(ind) == 13
    if ok:
        for c in ["date", "close", "adj_close", "volume", "amount", "tradable", "is_st"]:
            for i in range(len(ind)):
                a, b = got.iloc[i][c], ind.iloc[i][c]
                if c in ("close", "adj_close", "volume", "amount"):
                    if not approx_equal(fnum(a), fnum(b), 1e-12):
                        ok = False; break
                elif c == "date":
                    if str(a) != str(b): ok = False; break
                else:
                    if bool(a) != bool(b): ok = False; break
            if not ok: break
        if ok:
            for c in ["total_market_cap", "pe_ttm", "pb_mrq"]:
                for i in range(len(ind)):
                    a, b = got.iloc[i][c], ind.iloc[i][c]
                    if not approx_equal(fnum(a), fnum(b), 1e-12):
                        ok = False; break
                if not ok: break
            if ok and got.iloc[0]["industry"] != ind.iloc[0]["industry"]:
                ok = False
    check("load_panel: 300325.SZ 2021 window 13 rows, joined fields match independent SQL", ok, f"rows={len(got)}")

    # ---- price_limits ----
    print("  [price_limits] verifying windows: 002310.SZ/600000.SH 2021 & 2024-04; 300325.SZ; 688496.SH; one-price cases; 600000 ex-dividend")
    limit_windows = [
        (["002310.SZ", "600000.SH"], W_P1[0], W_P1[1]),
        (["002310.SZ", "600000.SH"], W_P2[0], W_P2[1]),
        (["300325.SZ"], W_P1[0], W_P1[1]),
        (["688496.SH"], W_STAR[0], W_STAR[1]),
        (["000564.SZ", "002021.SZ"], W_ONEP[0], W_ONEP[1]),
        (["600000.SH"], W_B[0], W_B[1]),
    ]
    limit_cols = ["board", "is_st", "prev_date", "prev_close", "prev_factor", "factor", "prev_close_adj",
                  "limit_pct", "limit_up", "limit_down", "at_limit_up", "at_limit_down",
                  "one_price_limit_up", "one_price_limit_down"]
    r = call_tool("price_limits", symbols=["002310.SZ", "600000.SH"], start=W_P1[0], end=W_P1[1])
    r2 = call_tool("price_limits", symbols=["002310.SZ", "600000.SH"], start=W_P2[0], end=W_P2[1])
    r3 = call_tool("price_limits", symbols="300325.SZ", start=W_P1[0], end=W_P1[1])
    r4 = call_tool("price_limits", symbols="688496.SH", start=W_STAR[0], end=W_STAR[1])
    r5 = call_tool("price_limits", symbols=["000564.SZ", "002021.SZ"], start=W_ONEP[0], end=W_ONEP[1])
    r6 = call_tool("price_limits", symbols="600000.SH", start=W_B[0], end=W_B[1])
    all_limit_calls = [r, r2, r3, r4, r5, r6]
    all_limit_rows = []
    for rr in all_limit_calls:
        if not rr["ok"] or "error" in rr["obj"]:
            all_limit_rows = None
            break
        all_limit_rows.append(rows_df(rr["obj"]))
    mism = []
    if all_limit_rows is None:
        mism.append("a price_limits call failed")
    else:
        got_all = pd.concat(all_limit_rows, ignore_index=True)
        ind_all = pd.concat([indep_limits(s, a, b) for s, a, b in limit_windows], ignore_index=True)
        got_all = got_all.sort_values(["symbol", "date"]).reset_index(drop=True)
        ind_all = ind_all.sort_values(["symbol", "date"]).reset_index(drop=True)
        if len(got_all) != len(ind_all):
            mism.append(("row_count", len(got_all), len(ind_all)))
        else:
            for c in limit_cols:
                if c not in got_all.columns:
                    mism.append(("missing_col", c)); continue
                a, b = got_all[c], ind_all[c]
                for i in range(len(a)):
                    av, bv = a.iloc[i], b.iloc[i]
                    if c in ("is_st", "at_limit_up", "at_limit_down", "one_price_limit_up", "one_price_limit_down"):
                        eq = bool(av) == bool(bv)
                    elif c in ("board", "prev_date"):
                        eq = str(av) == str(bv)
                    elif c in ("prev_close", "prev_factor", "factor", "prev_close_adj", "limit_pct", "limit_up", "limit_down"):
                        eq = approx_equal(float(av) if av is not None else None, float(bv) if pd.notna(bv) else None, 1e-9)
                    else:
                        eq = str(av) == str(bv)
                    if not eq:
                        mism.append((c, got_all.iloc[i]["symbol"], got_all.iloc[i]["date"], av, bv)); break
                if mism and mism[-1][0] == c:
                    break
    check("price_limits: all rows match independent board/ST/adj_factor/limit/one-price SQL",
          not mism, f"mismatches={mism[:8]}")
    # specific rule examples
    if all_limit_rows:
        got_all = pd.concat(all_limit_rows, ignore_index=True).set_index(["symbol", "date"])
        def gv(sym, dt, col):
            try:
                return got_all.loc[(sym, dt), col]
            except Exception:
                return None
        examples = {
            ("300325.SZ", "2021-02-02"): {"board": "chinext", "limit_pct": 0.20, "limit_down": 1.48,
                                           "at_limit_down": True, "one_price_limit_down": False, "is_st": True},
            ("002310.SZ", "2024-04-30"): {"board": "main_sz", "limit_pct": 0.05, "limit_down": 0.85,
                                           "at_limit_down": True, "one_price_limit_down": True, "is_st": True},
            ("688496.SH", "2026-04-30"): {"board": "star", "limit_pct": 0.20, "at_limit_down": True, "is_st": True},
            ("000564.SZ", "2024-01-03"): {"limit_pct": 0.05, "limit_up": 1.50, "one_price_limit_up": True},
            ("002021.SZ", "2024-01-03"): {"limit_pct": 0.05, "limit_down": 2.40, "one_price_limit_down": True},
        }
        ex_mism = []
        for (sym, dt), conds in examples.items():
            for c, expv in conds.items():
                gv_ = gv(sym, dt, c)
                if isinstance(expv, bool):
                    ok = bool(gv_) == expv
                elif isinstance(expv, float):
                    ok = approx_equal(float(gv_) if gv_ is not None else None, expv, 1e-9)
                else:
                    ok = gv_ == expv
                if not ok:
                    ex_mism.append((sym, dt, c, gv_, expv))
        check("price_limits: 300325 ChiNext-ST 20% / 002310 main-ST 5% / 688496 STAR-ST 20% / one-price up+down examples",
              not ex_mism, f"mismatches={ex_mism}")
        # 600000 ex-dividend previous close adjustment
        ex = gv("600000.SH", "2024-07-18", "prev_close_adj")
        exp_ex = 9.04 * 0.893976 / 0.926782
        check("price_limits: 600000.SH 2024-07-18 ex-dividend prev_close_adj uses adj_factor",
              ex is not None and approx_equal(float(ex), exp_ex, 1e-9), f"got={ex} expected≈{exp_ex}")
    else:
        check("price_limits: specific ST/one-price examples", False, "price_limits call failed")

    # ---- build_benchmark ----
    print("  [build_benchmark] verifying equal/mcap for 2 symbols × 2 windows")
    bm_cases = [(["002310.SZ", "600000.SH"], W_A, "equal"), (["002310.SZ", "600000.SH"], W_A, "mcap"),
                (["002310.SZ", "600000.SH"], W_B, "equal"), (["002310.SZ", "600000.SH"], W_B, "mcap")]
    bm_mism = []
    for uni, (s, e), method in bm_cases:
        r = call_tool("build_benchmark", start=s, end=e, method=method, universe=uni)
        if not r["ok"] or "error" in r["obj"]:
            bm_mism.append(("call", uni, s, e, method, r.get("err"), r["obj"].get("error") if r["ok"] else None)); continue
        o = r["obj"]
        got = rows_df(o)
        ind, summ = indep_benchmark(uni, s, e, method)
        if len(got) != len(ind):
            bm_mism.append(("len", method, s, len(got), len(ind))); continue
        got = got.sort_values("date").reset_index(drop=True)
        for i in range(len(ind)):
            if got.iloc[i]["date"] != ind.iloc[i]["date"]:
                bm_mism.append(("date", method, i, got.iloc[i]["date"], ind.iloc[i]["date"])); break
            if int(got.iloc[i]["n_constituents"]) != int(ind.iloc[i]["n_constituents"]):
                bm_mism.append(("n", method, i, got.iloc[i]["n_constituents"], ind.iloc[i]["n_constituents"])); break
            a, b = got.iloc[i]["ret"], ind.iloc[i]["ret"]
            if not ((a is None and pd.isna(b)) or (a is not None and pd.notna(b) and approx_equal(float(a), float(b), 1e-12))):
                bm_mism.append(("ret", method, i, a, b)); break
            if not approx_equal(float(got.iloc[i]["index_level"]), float(ind.iloc[i]["index_level"]), 1e-12):
                bm_mism.append(("index", method, i, got.iloc[i]["index_level"], ind.iloc[i]["index_level"])); break
        osum = o.get("summary", {})
        for k in ("cum_return", "ann_vol", "max_drawdown"):
            if osum.get(k) is None and summ.get(k) is None:
                continue
            if not approx_equal(float(osum.get(k)), float(summ.get(k)), 1e-12):
                bm_mism.append(("summary." + k, method, s, osum.get(k), summ.get(k)))
        if int(osum.get("n_days", -1)) != int(summ["n_days"]):
            bm_mism.append(("summary.n_days", method, s, osum.get("n_days"), summ["n_days"]))
    check("build_benchmark: equal + mcap daily rows/index/summary match independent computation (2 symbols × 2 windows)",
          not bm_mism, f"mismatches={bm_mism[:8]}")
    # explicit weight check on a date: reconstruct mcap weighted return by hand from raw rows
    ind, _ = indep_benchmark(["002310.SZ", "600000.SH"], W_A[0], W_A[1], "mcap")
    r = call_tool("build_benchmark", start=W_A[0], end=W_A[1], method="mcap", universe=["002310.SZ", "600000.SH"])
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o).set_index("date")
    d0 = ind["date"].iloc[0]
    check("build_benchmark: mcap weights use t-1 total_market_cap (spot check first day)",
          r["ok"] and approx_equal(float(got.loc[d0, "ret"]), float(ind.loc[ind["date"] == d0, "ret"].iloc[0]), 1e-12),
          f"date={d0} tool={got.loc[d0,'ret'] if d0 in got.index else None}")

    # ---- asof_lookup ----
    r = call_tool("asof_lookup", symbols=["300325.SZ", "002310.SZ"], as_of="2021-02-02",
                  fields=["pe_ttm", "pb_mrq", "total_market_cap", "industry"])
    o = r["obj"] if r["ok"] else {}
    mism = []
    if r["ok"]:
        by_sym = {x["symbol"]: x for x in o.get("rows", [])}
        for sym in ["300325.SZ", "002310.SZ"]:
            exp = indep_asof(sym, "fundamentals", ["pe_ttm", "pb_mrq", "total_market_cap", "industry"], "2021-02-02", True)
            got = by_sym.get(sym)
            if got is None:
                mism.append((sym, "missing")); continue
            for f in ["pe_ttm", "pb_mrq", "total_market_cap"]:
                a, b = got["values"].get(f), exp["values"].get(f)
                if not ((a is None and b is None) or (a is not None and b is not None and approx_equal(float(a), float(b), 1e-9))):
                    mism.append((sym, f, a, b))
            if got["values"].get("industry") != exp["values"].get("industry"):
                mism.append((sym, "industry", got["values"].get("industry"), exp["values"].get("industry")))
            for f in ["pe_ttm", "pb_mrq", "total_market_cap", "industry"]:
                if got["source_dates"].get(f) != exp["source_dates"].get(f):
                    mism.append((sym, f, "src", got["source_dates"].get(f), exp["source_dates"].get(f)))
                if got["age_days"].get(f) != exp["age_days"].get(f):
                    mism.append((sym, f, "age", got["age_days"].get(f), exp["age_days"].get(f)))
    check("asof_lookup: strict_before=True latest non-null values/source dates/ages match independent SQL",
          r["ok"] and not mism, f"mismatches={mism[:8]}")
    r = call_tool("asof_lookup", symbols="300325.SZ", as_of="2021-02-02",
                  fields=["pe_ttm", "pb_mrq", "total_market_cap"], strict_before=False)
    o = r["obj"] if r["ok"] else {}
    got = o.get("rows", [{}])[0] if o.get("rows") else {}
    exp = indep_asof("300325.SZ", "fundamentals", ["pe_ttm", "pb_mrq", "total_market_cap"], "2021-02-02", False)
    ok = r["ok"] and all(
        (got.get("values", {}).get(f) is None and exp["values"][f] is None) or
        (got.get("values", {}).get(f) is not None and approx_equal(float(got["values"][f]), float(exp["values"][f]), 1e-9))
        for f in ["pe_ttm", "pb_mrq", "total_market_cap"])
    check("asof_lookup: strict_before=False includes as_of date (300325.SZ 2021-02-02)", ok,
          f"values={got.get('values')} expected={exp['values']}")
    r = call_tool("asof_lookup", symbols="300325.SZ", as_of="2021-02-02",
                  fields=["pe_ttm", "pb_mrq", "total_market_cap"], max_staleness_days=2)
    o = r["obj"] if r["ok"] else {}
    got = o.get("rows", [{}])[0] if o.get("rows") else {}
    exp = indep_asof("300325.SZ", "fundamentals", ["pe_ttm", "pb_mrq", "total_market_cap"], "2021-02-02", True, 2)
    check("asof_lookup: max_staleness_days=2 nulls stale PE/PB (4 days) and keeps mcap (1 day)",
          r["ok"] and got.get("values", {}).get("pe_ttm") is None and got.get("values", {}).get("pb_mrq") is None
          and got.get("values", {}).get("total_market_cap") is not None
          and set(got.get("stale_fields", [])) == {"pe_ttm", "pb_mrq"},
          f"values={got.get('values')} stale={got.get('stale_fields')}")
    # prices table asof
    r = call_tool("asof_lookup", symbols="300325.SZ", as_of="2021-02-02", table="prices",
                  fields=["adj_close", "tradable", "is_st"], max_rows=10)
    o = r["obj"] if r["ok"] else {}
    got = o.get("rows", [{}])[0] if o.get("rows") else {}
    exp = indep_asof("300325.SZ", "prices", ["adj_close", "tradable", "is_st"], "2021-02-02", True)
    ok = r["ok"] and all(
        (got.get("values", {}).get(f) is None and exp["values"][f] is None) or
        (got.get("values", {}).get(f) is not None and (
            (isinstance(exp["values"][f], bool) and bool(got["values"][f]) == exp["values"][f]) or
            (not isinstance(exp["values"][f], bool) and approx_equal(float(got["values"][f]), float(exp["values"][f]), 1e-12))))
        for f in ["adj_close", "tradable", "is_st"])
    check("asof_lookup: table='prices' latest adj_close/tradable/is_st matches independent SQL", ok,
          f"values={got.get('values')} expected={exp['values']}")

    # ---- get_event_features ----
    r = call_tool("get_event_features", events="e_analysis/data/events.csv", max_rows=1000)
    o = r["obj"] if r["ok"] else {}
    got = rows_df(o)
    matched = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    mt = matched[matched["is_treated"] == 1]
    merged = mt.merge(got, on="event_id", suffixes=("_m", "_t"), how="left")
    feat_cols = ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]
    mism = []
    for c in feat_cols:
        a = pd.to_numeric(merged[c + "_m"], errors="coerce")
        b = pd.to_numeric(merged[c + "_t"], errors="coerce")
        bad = merged.loc[(a - b).abs() > 1e-9, ["event_id", c + "_m", c + "_t"]]
        if len(bad):
            mism.append((c, bad.head(3).to_dict("records")))
    check("get_event_features: 511 events; 6 features match matched.csv 355 treated rows atol 1e-9",
          r["ok"] and len(got) == 511 and len(merged) == 355
          and not mism and merged["event_date_t"].notna().all(),
          f"rows={len(got)} merged={len(merged)} mismatches={mism}")
    check("get_event_features: all 511 events have prev_tradable=false (T-1 suspended)",
          r["ok"] and len(got) == 511 and got["prev_tradable"].map(lambda x: x is False).all(),
          f"values={got['prev_tradable'].value_counts(dropna=False).to_dict()}")
    # independent EV0002 features
    ind_f = indep_event_features("300325.SZ", "2021-02-02")
    row2 = rows_df(TYP["get_event_features"]["obj"])
    row2 = row2[row2["event_id"] == "EV0002"].iloc[0] if len(row2) and (row2["event_id"] == "EV0002").any() else None
    if row2 is None:
        r2 = call_tool("get_event_features", events=[{"event_id": "EV0002", "symbol": "300325.SZ", "event_date": "2021-02-02"}], max_rows=10)
        o2 = r2["obj"] if r2["ok"] else {}
        row2 = rows_df(o2).iloc[0] if len(rows_df(o2)) else None
    mism = []
    if row2 is not None:
        for c in feat_cols:
            a, b = row2.get(c), ind_f[c]
            if not ((a is None and b is None) or (a is not None and b is not None and approx_equal(float(a), float(b), 1e-9))):
                mism.append((c, a, b))
        if row2.get("turnover_valid_days") != ind_f["turnover_valid_days"]:
            mism.append(("turnover_valid_days", row2.get("turnover_valid_days"), ind_f["turnover_valid_days"]))
    else:
        mism.append("EV0002 row missing")
    check("get_event_features: EV0002 six features independently recomputed from raw DB (PIT, atol 1e-9)",
          row2 is not None and not mism, f"mismatches={mism}")

    # ---- get_forward_returns ----
    cases = [("300325.SZ", "2021-02-02", [1, 5, 20]), ("600000.SH", "2024-07-17", [1, 5, 20])]
    mism = []
    for sym, sig, hs in cases:
        r = call_tool("get_forward_returns", symbols=sym, signal_date=sig, horizons=hs)
        if not r["ok"] or "error" in r["obj"]:
            mism.append((sym, "call", r.get("err"), r["obj"].get("error") if r["ok"] else None)); continue
        got = rows_df(r["obj"]).sort_values("horizon").reset_index(drop=True)
        ind = indep_forward(sym, sig, hs).sort_values("horizon").reset_index(drop=True)
        if len(got) != len(ind):
            mism.append((sym, "len", len(got), len(ind))); continue
        for i in range(len(ind)):
            for c in ["entry_date", "exit_date", "entry_price", "exit_price", "fwd_return", "exit_tradable", "n_tradable_days", "valid"]:
                a, b = got.iloc[i][c], ind.iloc[i][c]
                if c in ("entry_price", "exit_price", "fwd_return"):
                    ok = (a is None and pd.isna(b)) or (a is not None and pd.notna(b) and approx_equal(float(a), float(b), 1e-12))
                elif c in ("n_tradable_days", "valid", "exit_tradable"):
                    ok = (a is None and b is None) or (a is not None and b is not None and a == b)
                else:
                    ok = a == b
                if not ok:
                    mism.append((sym, c, i, a, b)); break
    check("get_forward_returns: 300325.SZ 2021-02-02 + 600000.SH 2024-07-17 horizons [1,5,20] match independent row-step calc",
          not mism, f"mismatches={mism[:8]}")

    # ---- get_trading_calendar / search_symbols / query_sql / describe_universe ----
    o = TYP["get_trading_calendar"]["obj"]
    ind_dates = [r[0].isoformat() for r in CON.execute("SELECT DISTINCT date FROM prices WHERE date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY 1").fetchall()]
    check("get_trading_calendar: 2024 dates = 242 and list exactly matches independent SQL",
          o.get("dates") == ind_dates and o.get("n_dates") == 242, f"n={o.get('n_dates')} first={o.get('dates', [None])[0]} last={o.get('dates', [None])[-1]}")
    r = call_tool("get_trading_calendar")
    o = r["obj"] if r["ok"] else {}
    check("get_trading_calendar: no args returns full 1683 dates from 2020-01-02 to 2026-12-11",
          r["ok"] and o.get("n_dates") == 1683 and o.get("dates", [None])[0] == "2020-01-02" and o.get("dates", [None])[-1] == "2026-12-11",
          f"n={o.get('n_dates')}")

    o = TYP["search_symbols"]["obj"]
    m = o.get("matches", [{}])[0] if o.get("matches") else {}
    check("search_symbols: keyword 300325 -> 1 match with correct stock_name/exchange/board/row count/ST ever",
          o.get("n_matches") == 1 and m.get("symbol") == "300325.SZ" and m.get("stock_name") == "德威退"
          and m.get("exchange") == "SZ"
          and m.get("board") == "chinext" and m.get("n_rows") == 600 and m.get("is_st_ever") is True
          and m.get("first_date") == "2020-01-02" and m.get("last_date") == "2022-06-27",
          f"match={m} n_total={o.get('n_matches_total')}")
    for kw, ex, lim in [("600", None, 50), ("600", "SH", 200)]:
        r = call_tool("search_symbols", keyword=kw, exchange=ex, limit=lim)
        oo = r["obj"] if r["ok"] else {}
        sql = "SELECT COUNT(DISTINCT symbol) FROM prices WHERE symbol LIKE '%'||?||'%'"
        params = [kw]
        if ex:
            sql += " AND symbol LIKE ?"; params.append(f"%.{ex}")
        total = q1(sql, params)
        sql2 = "SELECT DISTINCT symbol FROM prices WHERE symbol LIKE '%'||?||'%'" + (" AND symbol LIKE ?" if ex else "") + " ORDER BY symbol LIMIT ?"
        params2 = [kw] + ([f"%.{ex}"] if ex else []) + [lim]
        exp_syms = [x[0] for x in CON.execute(sql2, params2).fetchall()]
        got_syms = [x["symbol"] for x in oo.get("matches", [])]
        check(f"search_symbols: keyword={kw} exchange={ex} limit={lim} total={total} + ordered matches + stock_name on all",
              r["ok"] and oo.get("n_matches_total") == total and oo.get("n_matches") == len(got_syms) and got_syms == exp_syms
              and oo.get("truncated") == (total > lim)
              and all(isinstance(x.get("stock_name"), str) and x["stock_name"] for x in oo.get("matches", [])),
              f"total_tool={oo.get('n_matches_total')} total_ind={total} n={oo.get('n_matches')} first={got_syms[:3]}")
    r = call_tool("search_symbols", keyword="茅台")
    oo = r["obj"] if r["ok"] else {}
    mm = oo.get("matches", [{}])[0] if oo.get("matches") else {}
    check("search_symbols: Chinese stock-name '茅台' -> exactly 600519.SH 贵州茅台 with stock_name field",
          r["ok"] and oo.get("n_matches") == 1 and oo.get("n_matches_total") == 1
          and mm.get("symbol") == "600519.SH" and mm.get("stock_name") == "贵州茅台"
          and mm.get("exchange") == "SH" and mm.get("board") == "main_sh",
          f"match={mm} n={oo.get('n_matches')} total={oo.get('n_matches_total')}")
    o = TYP["query_sql"]["obj"]
    n_st = q1("SELECT COUNT(*) FROM prices WHERE is_st IS TRUE")
    check("query_sql: COUNT(*) WHERE is_st IS TRUE = 280,058 matches independent SQL",
          o.get("rows", [{}])[0].get("n") == n_st == 280058,
          f"tool={o.get('rows', [{}])[0].get('n')} indep={n_st}")
    o = TYP["describe_universe"]["obj"]
    uni = qdf("""
        SELECT p.symbol, p.tradable, p.is_st, f.industry, f.total_market_cap
        FROM prices p LEFT JOIN fundamentals f ON f.symbol=p.symbol AND f.date=p.date
        WHERE p.date = DATE '2024-04-30'
    """)
    n_u = len(uni); n_tr = int(uni["tradable"].sum()); n_st_u = int(uni["is_st"].sum())
    n_miss_ind = int(uni["industry"].isna().sum())
    def board_of(sym):
        p = sym[:3]
        if sym.endswith(".SH"):
            if p in ("688", "689"): return "star"
            if p in ("600", "601", "603", "605"): return "main_sh"
        elif sym.endswith(".SZ"):
            if p in ("300", "301", "302"): return "chinext"
            if p in ("000", "001", "002", "003"): return "main_sz"
        elif sym.endswith(".BJ"):
            return "bse"
        return "unknown"
    board_counts = {}
    for s in uni["symbol"].tolist():
        b = board_of(s); board_counts[b] = board_counts.get(b, 0) + 1
    board_dist = {d["board"]: d["n"] for d in o.get("board_distribution", [])}
    check("describe_universe: 2024-04-30 n_symbols/tradable/suspended/st/missing_industry/board distribution match independent SQL",
          o.get("n_symbols") == n_u and o.get("n_tradable") == n_tr and o.get("n_suspended") == n_u - n_tr
          and o.get("n_st") == n_st_u and o.get("missing_industry", {}).get("n_symbols") == n_miss_ind
          and board_dist == board_counts,
          f"tool n={o.get('n_symbols')} tr={o.get('n_tradable')} st={o.get('n_st')} ind={o.get('missing_industry')} boards={board_dist}; indep n={n_u} tr={n_tr} st={n_st_u} ind={n_miss_ind} boards={board_counts}")

    # ---- data_quality_report (full typical + small scope all checks) ----
    o = TYP["data_quality_report"]["obj"]
    checks = o.get("checks", {})
    scope = o.get("scope", {})
    fm_full = CON.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE pe_ttm IS NULL), COUNT(*) FILTER (WHERE pb_mrq IS NULL), "
        "COUNT(*) FILTER (WHERE ps_ttm IS NULL), COUNT(*) FILTER (WHERE pcf_ncf_ttm IS NULL), "
        "COUNT(*) FILTER (WHERE total_market_cap IS NULL), COUNT(*) FILTER (WHERE circulating_a_market_cap IS NULL), "
        "COUNT(*) FILTER (WHERE industry IS NULL) FROM fundamentals"
    ).fetchone()
    # independent full-market simple checks
    dup = q1("SELECT COUNT(*) FROM (SELECT date, symbol FROM prices GROUP BY 1,2 HAVING COUNT(*) > 1)")
    dup_f = q1("SELECT COUNT(*) FROM (SELECT date, symbol FROM fundamentals GROUP BY 1,2 HAVING COUNT(*) > 1)")
    highlow = q1("SELECT COUNT(*) FROM prices WHERE high < low")
    nonpos = q1("SELECT COUNT(*) FROM prices WHERE LEAST(open,high,low,close,adj_open,adj_high,adj_low,adj_close) <= 0")
    zv = CON.execute("SELECT COUNT(*) FILTER (WHERE volume=0), COUNT(*) FILTER (WHERE volume=0 AND tradable IS FALSE) FROM prices").fetchone()
    adj = CON.execute("SELECT COUNT(*) FILTER (WHERE ABS(adj_close-close*adj_factor)>1e-6 OR ABS(adj_open-open*adj_factor)>1e-6 OR ABS(adj_high-high*adj_factor)>1e-6 OR ABS(adj_low-low*adj_factor)>1e-6), COALESCE(MAX(ABS(adj_close-close*adj_factor)),0) FROM prices").fetchone()
    mism = []
    if scope.get("n_price_rows") != q1("SELECT COUNT(*) FROM prices"): mism.append(("scope.price_rows", scope.get("n_price_rows")))
    if scope.get("n_fundamental_rows") != q1("SELECT COUNT(*) FROM fundamentals"): mism.append(("scope.fund_rows", scope.get("n_fundamental_rows")))
    if scope.get("n_symbols") != q1("SELECT COUNT(DISTINCT symbol) FROM prices"): mism.append(("scope.n_symbols", scope.get("n_symbols")))
    if checks.get("duplicate_keys", {}).get("prices") != dup or checks.get("duplicate_keys", {}).get("fundamentals") != dup_f:
        mism.append(("duplicate_keys", checks.get("duplicate_keys"), dup, dup_f))
    if checks.get("high_lt_low", {}).get("n") != highlow: mism.append(("high_lt_low", checks.get("high_lt_low", {}).get("n"), highlow))
    if checks.get("nonpositive_prices", {}).get("n") != nonpos: mism.append(("nonpositive", checks.get("nonpositive_prices", {}).get("n"), nonpos))
    if checks.get("zero_volume", {}).get("n") != zv[0] or checks.get("zero_volume", {}).get("n_untradable") != zv[1]:
        mism.append(("zero_volume", checks.get("zero_volume", {}), zv))
    if checks.get("adj_factor_consistency", {}).get("n_mismatch") != adj[0]:
        mism.append(("adj_factor", checks.get("adj_factor_consistency", {}).get("n_mismatch"), adj[0]))
    fm_exp = {
        "pe_ttm": fm_full[1], "pb_mrq": fm_full[2], "ps_ttm": fm_full[3], "pcf_ncf_ttm": fm_full[4],
        "total_market_cap": fm_full[5], "circulating_a_market_cap": fm_full[6], "industry": fm_full[7],
    }
    for k, v in fm_exp.items():
        if checks.get("fundamental_missing", {}).get(k, {}).get("n_null") != v:
            mism.append(("fundamental_missing." + k, checks.get("fundamental_missing", {}).get(k, {}).get("n_null"), v))
    # full-market extreme_returns, calendar_gaps, suspension_runs
    ext_full = q1("""
        WITH x AS (SELECT symbol, date, adj_close, tradable,
                          LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) AS p FROM prices)
        SELECT COUNT(*) FROM x WHERE tradable IS TRUE AND p IS NOT NULL AND p > 0
          AND adj_close IS NOT NULL AND adj_close > 0 AND ABS(adj_close / p - 1) >= 0.2
    """)
    gaps_full = qdf("""
        WITH d AS (SELECT DISTINCT date FROM prices),
        f AS (SELECT symbol, MIN(date) mn, MAX(date) mx, COUNT(*) n FROM prices GROUP BY symbol),
        c AS (SELECT f.symbol, (SELECT COUNT(*) FROM d WHERE d.date BETWEEN f.mn AND f.mx) expected, f.n FROM f)
        SELECT COALESCE(SUM(expected - n), 0) AS missing, COUNT(*) FILTER (WHERE expected <> n) AS affected FROM c
    """).iloc[0]
    runs_full = qdf("""
        WITH x AS (SELECT symbol, date, tradable, LAG(tradable) OVER (PARTITION BY symbol ORDER BY date) p FROM prices),
        y AS (SELECT *, CASE WHEN NOT tradable AND (p IS NULL OR p IS TRUE) THEN 1 ELSE 0 END run_start FROM x),
        z AS (SELECT symbol, date, tradable, run_start,
                     SUM(run_start) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) grp FROM y),
        r AS (SELECT symbol, grp, MIN(date) d0, MAX(date) d1, COUNT(*) len FROM z WHERE NOT tradable AND grp > 0 GROUP BY 1, 2)
        SELECT COUNT(*) n, COALESCE(MAX(len), 0) mx FROM r
    """).iloc[0]
    if checks.get("extreme_returns", {}).get("n") != int(ext_full):
        mism.append(("extreme_returns", checks.get("extreme_returns", {}).get("n"), int(ext_full)))
    if checks.get("calendar_gaps", {}).get("n_missing_symbol_dates") != int(gaps_full["missing"]) or \
            checks.get("calendar_gaps", {}).get("n_symbols_affected") != int(gaps_full["affected"]):
        mism.append(("calendar_gaps", checks.get("calendar_gaps"), gaps_full.to_dict()))
    if checks.get("suspension_runs", {}).get("n_runs") != int(runs_full["n"]) or \
            checks.get("suspension_runs", {}).get("max_length") != int(runs_full["mx"]):
        mism.append(("suspension_runs", checks.get("suspension_runs"), runs_full.to_dict()))
    check("data_quality_report (full market): all 9 checks match independent SQL",
          not mism, f"mismatches={mism}")

    r = call_tool("data_quality_report", symbols=["002310.SZ", "600000.SH", "300325.SZ"],
                  start="2021-01-01", end="2024-12-31", max_examples=3)
    o = r["obj"] if r["ok"] else {}
    checks = o.get("checks", {})
    # independent small-scope checks
    SY = "('002310.SZ','600000.SH','300325.SZ')"
    s_scope = qdf(f"SELECT COUNT(*) n, COUNT(DISTINCT symbol) ns FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'").iloc[0]
    s_fund = q1(f"SELECT COUNT(*) FROM fundamentals WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'")
    s_dup = q1(f"SELECT COUNT(*) FROM (SELECT date,symbol FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31' GROUP BY 1,2 HAVING COUNT(*)>1)")
    s_gaps = qdf(f"""
        WITH d AS (SELECT DISTINCT date FROM prices WHERE date BETWEEN '2021-01-01' AND '2024-12-31'),
        f AS (SELECT symbol, MIN(date) mn, MAX(date) mx, COUNT(*) n FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31' GROUP BY symbol),
        c AS (SELECT f.symbol, (SELECT COUNT(*) FROM d WHERE d.date BETWEEN f.mn AND f.mx) expected, f.n FROM f)
        SELECT COALESCE(SUM(expected-n),0) missing, COUNT(*) FILTER (WHERE expected<>n) affected FROM c
    """).iloc[0]
    s_hl, s_np = qdf(f"SELECT COUNT(*) FILTER (WHERE high<low) h, COUNT(*) FILTER (WHERE LEAST(open,high,low,close,adj_open,adj_high,adj_low,adj_close)<=0) np FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'").iloc[0]
    s_zv = CON.execute(f"SELECT COUNT(*) FILTER (WHERE volume=0), COUNT(*) FILTER (WHERE volume=0 AND tradable IS FALSE), COUNT(*) FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'").fetchone()
    s_adj = CON.execute(f"SELECT COUNT(*) FILTER (WHERE ABS(adj_close-close*adj_factor)>1e-6 OR ABS(adj_open-open*adj_factor)>1e-6 OR ABS(adj_high-high*adj_factor)>1e-6 OR ABS(adj_low-low*adj_factor)>1e-6), COALESCE(MAX(ABS(adj_close-close*adj_factor)),0) FROM prices WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'").fetchone()
    s_ext = q1(f"""
        WITH x AS (SELECT symbol,date,adj_close,tradable,LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) p FROM prices WHERE symbol IN {SY}),
        y AS (SELECT * FROM x WHERE date BETWEEN '2021-01-01' AND '2024-12-31' AND tradable IS TRUE AND p IS NOT NULL AND p>0 AND adj_close IS NOT NULL AND adj_close>0 AND ABS(adj_close/p-1)>=0.2)
        SELECT COUNT(*) FROM y
    """)
    s_runs = qdf(f"""
        WITH x AS (SELECT symbol,date,tradable,LAG(tradable) OVER (PARTITION BY symbol ORDER BY date) p FROM prices WHERE symbol IN {SY}),
        y AS (SELECT *, CASE WHEN NOT tradable AND (p IS NULL OR p IS TRUE) THEN 1 ELSE 0 END run_start FROM x),
        z AS (SELECT symbol,date,tradable,run_start,SUM(run_start) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) grp FROM y),
        rr AS (SELECT symbol,grp,MIN(date) d0,MAX(date) d1,COUNT(*) len FROM z WHERE NOT tradable AND grp>0 GROUP BY 1,2)
        SELECT symbol,d0,d1,len FROM rr WHERE d1 >= DATE '2021-01-01' AND d0 <= DATE '2024-12-31' ORDER BY len DESC, symbol
    """)
    s_miss = CON.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE pe_ttm IS NULL), COUNT(*) FILTER (WHERE pb_mrq IS NULL), COUNT(*) FILTER (WHERE ps_ttm IS NULL), COUNT(*) FILTER (WHERE pcf_ncf_ttm IS NULL), COUNT(*) FILTER (WHERE total_market_cap IS NULL), COUNT(*) FILTER (WHERE circulating_a_market_cap IS NULL), COUNT(*) FILTER (WHERE industry IS NULL) FROM fundamentals WHERE symbol IN {SY} AND date BETWEEN '2021-01-01' AND '2024-12-31'").fetchone()
    mism = []
    def add_m(key, cond, got_, exp_):
        if not cond: mism.append((key, got_, exp_))
    if not r["ok"] or "error" in o:
        mism.append(("call", r.get("err"), o.get("error")))
    else:
        add_m("scope", o.get("scope", {}).get("n_price_rows") == int(s_scope["n"]) and o.get("scope", {}).get("n_fundamental_rows") == s_fund and o.get("scope", {}).get("n_symbols") == int(s_scope["ns"]),
              o.get("scope"), (int(s_scope["n"]), s_fund, int(s_scope["ns"])))
        add_m("duplicate_keys", checks.get("duplicate_keys", {}).get("prices") == s_dup, checks.get("duplicate_keys"), s_dup)
        add_m("calendar_gaps", checks.get("calendar_gaps", {}).get("n_missing_symbol_dates") == int(s_gaps["missing"]) and checks.get("calendar_gaps", {}).get("n_symbols_affected") == int(s_gaps["affected"]),
              checks.get("calendar_gaps"), s_gaps.to_dict())
        add_m("high_lt_low", checks.get("high_lt_low", {}).get("n") == int(s_hl), checks.get("high_lt_low"), int(s_hl))
        add_m("nonpositive", checks.get("nonpositive_prices", {}).get("n") == int(s_np), checks.get("nonpositive_prices"), int(s_np))
        add_m("zero_volume", checks.get("zero_volume", {}).get("n") == s_zv[0] and checks.get("zero_volume", {}).get("n_untradable") == s_zv[1],
              checks.get("zero_volume"), (s_zv[0], s_zv[1]) if False else s_zv)
        add_m("extreme_returns", checks.get("extreme_returns", {}).get("n") == s_ext, checks.get("extreme_returns", {}).get("n"), s_ext)
        add_m("suspension_runs", checks.get("suspension_runs", {}).get("n_runs") == len(s_runs) and checks.get("suspension_runs", {}).get("max_length") == int(s_runs["len"].max()) if len(s_runs) else False,
              checks.get("suspension_runs"), (len(s_runs), int(s_runs["len"].max()) if len(s_runs) else 0))
        add_m("adj_factor", checks.get("adj_factor_consistency", {}).get("n_mismatch") == s_adj[0] and approx_equal(float(checks.get("adj_factor_consistency", {}).get("max_abs_diff", -1)), float(s_adj[1]), 1e-9),
              checks.get("adj_factor_consistency"), s_adj)
        fm = checks.get("fundamental_missing", {})
        exp_null = {"pe_ttm": s_miss[1], "pb_mrq": s_miss[2], "ps_ttm": s_miss[3], "pcf_ncf_ttm": s_miss[4],
                    "total_market_cap": s_miss[5], "circulating_a_market_cap": s_miss[6], "industry": s_miss[7]}
        add_m("fundamental_missing", all(fm.get(k, {}).get("n_null") == v for k, v in exp_null.items()), fm,
              exp_null)
    check("data_quality_report (3-symbol scope, 2021-2024): all 9 checks match independent SQL", not mism,
          f"mismatches={mism}")
    # overall_ok / warnings sanity
    check("data_quality_report: overall_ok=true for full market (hard errors 0) and no false warnings on hard checks",
          TYP["data_quality_report"]["obj"].get("overall_ok") is True, f"overall_ok={TYP['data_quality_report']['obj'].get('overall_ok')}")


# ---------------------------------------------------------------------------
# 6. Static checks: no network, no e_analysis import, read-only connections
# ---------------------------------------------------------------------------
def section_static() -> None:
    print("\n" + "=" * 76 + "\n6. STATIC: offline / no e_analysis import / read-only connections\n" + "=" * 76)
    files = {
        "data_agent.py": (AGENTS_DIR / "data_agent.py").read_text(encoding="utf-8"),
        "tool_runtime.py": (AGENTS_DIR / "tool_runtime.py").read_text(encoding="utf-8"),
        "selfcheck_data_tools.py": SELFCHECK.read_text(encoding="utf-8"),
    }
    net_pat = re.compile(r"\b(requests|urllib|urllib3|httpx|aiohttp|socket|baostock|akshare|tushare|yfinance|websocket)\b|https?://", re.I)
    net_hits = {name: sorted(set(net_pat.findall(src))) for name, src in files.items() if net_pat.search(src)}
    check("static: no network modules/URLs in data_agent.py / tool_runtime.py / selfcheck", not net_hits, f"hits={net_hits}")
    # AST imports
    banned = {"requests", "urllib", "urllib3", "httpx", "aiohttp", "socket", "baostock", "akshare", "tushare", "yfinance"}
    imp_hits = {}
    for name, src in files.items():
        try:
            tree = ast.parse(src)
        except Exception:
            continue
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                if n.module:
                    mods.add(n.module.split(".")[0])
        hit = sorted(mods & banned)
        if hit:
            imp_hits[name] = hit
    check("static: AST imports contain no forbidden network packages", not imp_hits, f"hits={imp_hits}")
    src = files["data_agent.py"]
    e_import_hits = []
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            e_import_hits += [a.name for a in n.names if "e_analysis" in a.name]
        elif isinstance(n, ast.ImportFrom) and n.module and "e_analysis" in n.module:
            e_import_hits.append(n.module)
    e_mentions = sorted(set(re.findall(r"e_analysis", src)))
    # mentions are allowed only in note strings; report them
    check("static: data_agent.py does not import e_analysis scripts/modules", not e_import_hits,
          f"import_hits={e_import_hits}; source mentions of 'e_analysis'={len(re.findall(r'e_analysis', src))} (notes only)")
    # any direct duckdb write connections?
    connect_lines = [ln.strip() for ln in src.splitlines() if "duckdb.connect" in ln or "get_connection(" in ln]
    to_write = [ln.strip() for ln in src.splitlines() if re.search(r"to_csv\(|write_text\(|write_bytes\(|open\([^)]*['\"]w", ln)]
    check("static: data_agent.py has no direct writable DuckDB connect and no direct file writes (uses read-only connection_scope/save_cache)",
          not to_write and not any("duckdb.connect" in ln for ln in connect_lines),
          f"write_lines={to_write}; connect_lines={connect_lines[:3]}")
    rtsrc = files["tool_runtime.py"]
    check("static: tool_runtime opens DB with read_only=True",
          "duckdb.connect(str(path), read_only=True)" in rtsrc, "pattern present" if "duckdb.connect(str(path), read_only=True)" in rtsrc else "not found")
    # save_cache only writes under CACHE_DIR
    check("static: save_cache writes under agents/cache only", "CACHE_DIR.mkdir" in rtsrc and "CACHE_DIR / filename" in rtsrc,
          "CACHE_DIR.mkdir + CACHE_DIR / filename present")


# ---------------------------------------------------------------------------
# 7. Read-only, idempotency, selfcheck twice
# ---------------------------------------------------------------------------
def _normalize_selfcheck(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        s = re.sub(r"\(\d+\.\d+s\)", "(Xs)", ln)
        s = re.sub(r"total \d+\.\d+s", "total Xs", s)
        out.append(s)
    return out


def run_selfcheck() -> tuple[int, str, float]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, str(SELFCHECK)], cwd=str(PROJECT_ROOT),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env, timeout=600)
    return p.returncode, (p.stdout or "") + (p.stderr or ""), time.perf_counter() - t0


def section_readonly_idempotent() -> None:
    print("\n" + "=" * 76 + "\n7. READ-ONLY, IDEMPOTENCY, SELFCHECK TWICE\n" + "=" * 76)
    # DB / agents / e_analysis unchanged (compared to snapshot)
    db_now = (DB_PATH.stat().st_mtime_ns, DB_PATH.stat().st_size, sha256_file(DB_PATH))
    check("read-only: market.duckdb mtime/size/sha256 unchanged", db_now == DB_BEFORE,
          f"before={DB_BEFORE[2][:16]}... size={db_now[1]} mtime_same={db_now[0] == DB_BEFORE[0]} sha_same={db_now[2] == DB_BEFORE[2]}")
    agent_hash_now = {p.name: sha256_file(p) for p in AGENT_FILES}
    agent_mtime_now = {p.name: p.stat().st_mtime_ns for p in AGENT_FILES}
    check("no t6/t7 file modified: agents/data_agent.py, tool_runtime.py, selfcheck, __init__.py, TOOLS.md hashes+mtimes unchanged",
          agent_hash_now == AGENT_HASH_BEFORE and agent_mtime_now == AGENT_MTIME_BEFORE, "unchanged")
    e_hash_now = {p.name: sha256_file(p) for p in E_FILES}
    e_mtime_now = {p.name: p.stat().st_mtime_ns for p in E_FILES}
    check("no e_analysis result modified: key CSVs/JSON hashes+mtimes unchanged",
          e_hash_now == E_HASH_BEFORE and e_mtime_now == E_MTIME_BEFORE, "unchanged")

    # repeated calls deterministic (ignore elapsed_ms / volatile fields)
    specs = [
        ("get_data_status", {}),
        ("get_trading_calendar", {"start": "2024-01-01", "end": "2024-12-31"}),
        ("load_returns", {"symbols": "600000.SH", "start": W_B[0], "end": W_B[1]}),
        ("price_limits", {"symbols": "002310.SZ", "start": W_P2[0], "end": W_P2[1]}),
        ("asof_lookup", {"symbols": "300325.SZ", "as_of": "2021-02-02", "fields": ["pe_ttm", "pb_mrq", "total_market_cap"]}),
        ("detect_events", {"types": ["st_enter"], "start": "2024-01-01", "end": "2024-12-31", "max_rows": 1000}),
        ("build_st_events", {}),
        ("get_event_features", {"events": [{"event_id": "EV0002", "symbol": "300325.SZ", "event_date": "2021-02-02"}], "max_rows": 10}),
        ("query_sql", {"sql": "SELECT COUNT(*) AS n FROM prices WHERE is_st IS TRUE"}),
    ]
    diffs = []
    for name, kw in specs:
        a = call_tool(name, **kw); b = call_tool(name, **kw)
        if not a["ok"] or not b["ok"]:
            diffs.append((name, "call_failed", a.get("err"), b.get("err"))); continue
        oa, ob = dict(a["obj"]), dict(b["obj"])
        oa.pop("elapsed_ms", None); ob.pop("elapsed_ms", None)
        if oa != ob:
            diffs.append((name, "diff"))
    check("idempotency: 9 tools called twice return identical JSON (elapsed_ms removed)", not diffs, f"diffs={diffs}")

    # selfcheck twice
    rc1, out1, dt1 = run_selfcheck()
    print(f"  selfcheck run1: exit={rc1} dt={dt1:.2f}s")
    for ln in out1.splitlines():
        if ln.startswith("[PASS]") or ln.startswith("[FAIL]") or ln.startswith("SUMMARY"):
            print("    " + ln)
    rc2, out2, dt2 = run_selfcheck()
    print(f"  selfcheck run2: exit={rc2} dt={dt2:.2f}s")
    for ln in out2.splitlines():
        if ln.startswith("[PASS]") or ln.startswith("[FAIL]") or ln.startswith("SUMMARY"):
            print("    " + ln)
    check("selfcheck: both runs exit 0 and report 0 FAIL",
          rc1 == 0 and rc2 == 0 and "0 FAIL" in out1 and "0 FAIL" in out2,
          f"rc1={rc1} rc2={rc2} total1={dt1:.2f}s total2={dt2:.2f}s")
    n1 = _normalize_selfcheck(out1); n2 = _normalize_selfcheck(out2)
    diff_lines = [(a, b) for a, b in zip(n1, n2) if a != b]
    check("selfcheck: two runs produce identical PASS/FAIL and detail lines after stripping timing",
          n1 == n2 and not diff_lines, f"diff_lines={diff_lines[:3]} total_lines={len(n1)}/{len(n2)}")

    # final read-only check AFTER the two subprocess selfcheck runs as well
    db_final = (DB_PATH.stat().st_mtime_ns, DB_PATH.stat().st_size, sha256_file(DB_PATH))
    check("read-only (after selfcheck x2): market.duckdb mtime/size/sha256 still unchanged",
          db_final == DB_BEFORE, f"sha_same={db_final[2] == DB_BEFORE[2]} mtime_same={db_final[0] == DB_BEFORE[0]}")
    check("no t6/t7 file modified (after selfcheck x2): hashes+mtimes unchanged",
          {p.name: sha256_file(p) for p in AGENT_FILES} == AGENT_HASH_BEFORE
          and {p.name: p.stat().st_mtime_ns for p in AGENT_FILES} == AGENT_MTIME_BEFORE, "unchanged")
    check("no e_analysis result modified (after selfcheck x2): hashes+mtimes unchanged",
          {p.name: sha256_file(p) for p in E_FILES} == E_HASH_BEFORE
          and {p.name: p.stat().st_mtime_ns for p in E_FILES} == E_MTIME_BEFORE, "unchanged")


# ---------------------------------------------------------------------------
# 8. Summary, cache cleanup
# ---------------------------------------------------------------------------
def cleanup_cache() -> list[str]:
    removed = []
    if CACHE_DIR.exists():
        for p in CACHE_DIR.glob("*"):
            if p.is_file() and p.name not in CACHE_BEFORE:
                try:
                    p.unlink()
                    removed.append(p.name)
                except Exception:
                    pass
    return removed


def main() -> int:
    global CACHE_BEFORE
    try:
        print("=" * 76)
        print("Independent acceptance verification: Final_Project/agents/data_agent.py (t8)")
        print("DB:", DB_PATH)
        print("=" * 76)
        section_contract()
        section_typical()
        section_errors()
        section_numerics()
        section_static()
        section_readonly_idempotent()
    except Exception:
        traceback.print_exc()
        RESULTS.append(("verification script completed without unexpected exception", False, traceback.format_exc()[:500]))
    finally:
        # cleanup generated cache files and close connection
        removed = cleanup_cache()
        try:
            CON.close()
        except Exception:
            pass
        print("\n" + "=" * 76)
        passed = sum(1 for _, ok, _ in RESULTS if ok)
        failed = len(RESULTS) - passed
        print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
        print("Timings (typical calls, seconds):")
        for name, dt in TIMINGS.items():
            print(f"  {name:22s} {dt:7.3f}")
        if EXTRA_TIMINGS:
            print("Extra timings:")
            for name, dt in EXTRA_TIMINGS.items():
                print(f"  {name:30s} {dt:7.3f}")
        if FINDINGS:
            print("FINDINGS:")
            for sev, title, detail in FINDINGS:
                print(f"  [{sev}] {title}: {detail}")
        print(f"Cache files created during this run and removed: {removed}")
        if failed:
            print("FAILED CHECKS:")
            for name, ok, detail in RESULTS:
                if not ok:
                    print(f"  - {name}: {detail[:500]}")
        print("=" * 76)
    return 0 if not any(not ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
