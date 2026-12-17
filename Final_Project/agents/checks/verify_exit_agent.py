#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent acceptance verification for agents/analysis_agents.py :: st_exit_study (t18).

Checks contract/default/parameters/errors/read-only/performance/docs against
market.duckdb + e_analysis/data/events_exit.csv + e_analysis/data/matched_exit.csv.
All expected numbers below are computed by this script with its own duckdb/numpy/pandas
implementation (event-level WLS, two-way FE DID, volume baselines, daily AR/influence/Wald).
It does not call analysis_agents internal functions for expected values and never writes
to e_analysis, market.duckdb or t15/t16/t17 agent files.

Run from anywhere:
    python agents/checks/verify_exit_agent.py
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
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
SCRIPTS_DIR = E_ANALYSIS / "scripts"
EVENTS_CSV = DATA_DIR / "events_exit.csv"
MATCHED_CSV = DATA_DIR / "matched_exit.csv"
EXIT_RESULTS = RESULTS_DIR / "exit_results.json"
TOOLS_MD = AGENTS_DIR / "TOOLS.md"

sys.path.insert(0, str(PROJECT_ROOT))
import agents  # noqa: E402
from agents import TOOL_REGISTRY  # noqa: E402
from agents import st_exit_study as exported_st_exit_study  # noqa: E402
import agents.analysis_agents as aa  # noqa: E402

TOOL_NAME = "st_exit_study"
RESULTS: list[tuple[str, bool, str]] = []
FINDINGS: list[tuple[str, str, str]] = []
TIMINGS: dict[str, float] = {}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def finding(sev: str, title: str, detail: str) -> None:
    FINDINGS.append((sev, title, detail))
    print(f"[FINDING:{sev}] {title} | {detail}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path, exclude: tuple[str, ...] = ("__pycache__", "cache")) -> dict:
    out = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(part in rel.split("/") for part in exclude):
            continue
        out[rel] = (p.stat().st_mtime_ns, p.stat().st_size, sha256(p))
    return out


def call(**kwargs) -> dict:
    t0 = time.perf_counter()
    raw = None
    try:
        raw = TOOL_REGISTRY[TOOL_NAME](**kwargs)
        dt = time.perf_counter() - t0
        if not isinstance(raw, str):
            raise TypeError(f"returned {type(raw).__name__}, expected str")
        obj = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if not isinstance(obj, dict):
            raise ValueError("top-level JSON is not an object")
        return {"ok": True, "obj": obj, "raw": raw, "dt": dt}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "obj": None, "raw": raw, "dt": time.perf_counter() - t0,
                "err": f"{type(exc).__name__}: {exc}"}


def close(a, b, tol: float = 1e-9) -> bool:
    try:
        a = float(a); b = float(b)
    except Exception:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def diff_map(got: dict, expected: dict, tol: float = 1e-9) -> list[tuple]:
    out = []
    for k, v in expected.items():
        if k not in got:
            out.append((k, "<missing>", v))
            continue
        g = got[k]
        if isinstance(g, bool) or not isinstance(g, (int, float)):
            out.append((k, g, v, "type"))
        elif not close(g, v, tol):
            out.append((k, g, v, abs(float(g) - float(v))))
    return out


def _tag_for(lo: int, hi: int) -> str:
    return f"{'m'+str(abs(lo)) if lo < 0 else str(lo)}_p{hi}"


# special functions (standard regularized incomplete beta / gamma; no analysis_agents calls)
def _betacf(a, b, x):
    itmax, eps, fpmin = 500, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_p(t, df):
    t = abs(float(t))
    if not math.isfinite(t):
        return 0.0
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def chi2_p(x, df):
    if x <= 0:
        return 1.0
    a, xx = df / 2.0, x / 2.0
    if xx < a + 1:
        ap, summ, delta = a, 1.0 / a, 1.0 / a
        for _ in range(2000):
            ap += 1
            delta *= xx / ap
            summ += delta
            if abs(delta) < abs(summ) * 3e-16:
                break
        return 1.0 - summ * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
    b = xx + 1 - a
    c = 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 3e-16:
            break
    return math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------
CACHE_DIR = AGENTS_DIR / "cache"
CACHE_BEFORE = sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []
DB_BEFORE = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha256(DB_PATH))
E_BEFORE = snapshot_dir(E_ANALYSIS)
AGENTS_BEFORE = snapshot_dir(AGENTS_DIR)
E_PYCACHE_BEFORE = (SCRIPTS_DIR / "__pycache__").exists()


# ===========================================================================
# 1. contract / source
# ===========================================================================
def section_contract() -> None:
    print("\n" + "=" * 76 + "\n1. CONTRACT / REGISTRY / DOCSTRING / SOURCE\n" + "=" * 76)
    src = (AGENTS_DIR / "analysis_agents.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    check("contract: agents.analysis_agents.st_exit_study exists", hasattr(aa, "st_exit_study"),
          "module attribute")
    analysis_expected = {
        "st_event_study", "st_exit_study",
        "suspend_resume_study", "limit_up_study", "limit_down_study",
        "extreme_up_study", "extreme_down_study",
    }
    check("contract: TOOL_REGISTRY contains callable st_exit_study and size=24; 5 extra Agents registered",
          TOOL_NAME in TOOL_REGISTRY and callable(TOOL_REGISTRY[TOOL_NAME]) and len(TOOL_REGISTRY) == 24
          and analysis_expected <= set(TOOL_REGISTRY),
          f"registry_size={len(TOOL_REGISTRY)}; missing={sorted(analysis_expected - set(TOOL_REGISTRY))}")
    check("contract: from agents import st_exit_study is usable",
          callable(exported_st_exit_study), f"type={type(exported_st_exit_study).__name__}")
    decos = [ast.unparse(d) for d in funcs["st_exit_study"].decorator_list] if "st_exit_study" in funcs else []
    check("contract: st_exit_study is decorated with @tool", "tool" in decos, f"decorators={decos}")

    fn = TOOL_REGISTRY[TOOL_NAME]
    sig = inspect.signature(fn)
    expected_defaults = {
        "events_file": "e_analysis/data/events_exit.csv",
        "matched_file": "e_analysis/data/matched_exit.csv",
        "window": (-1, 20),
        "weighting": "inv_k",
        "include_did": True,
        "include_volume": True,
    }
    got_defaults = {k: v.default for k, v in sig.parameters.items()}
    check("contract: signature/defaults match TOOLS §3.6",
          got_defaults == expected_defaults, f"got={got_defaults}")

    doc = inspect.getdoc(fn) or ""
    first = doc.splitlines()[0].strip() if doc else ""
    check("contract: docstring one-sentence purpose + Args + Returns(JSON/error) + 摘帽",
          bool(first and first.endswith("。")) and "Args:" in doc and "Returns:" in doc
          and "JSON" in doc and '{"error"' in doc and "摘帽" in doc,
          f"first={first!r}")

    # source: numbers are computed; exit_results.json is not read
    reads = re.findall(r"\.read_text\(|\.read_csv\(|pd\.read_json|json\.loads?\(", src)
    exit_json_lines = [ln.strip() for ln in src.splitlines() if "exit_results.json" in ln]
    exit_json_read = [ln for ln in exit_json_lines
                      if re.search(r"read_text|read_csv|open\(|json\.load|Path\(", ln)]
    core_calls = [n for n in ("load_data", "win_sum", "win_mean", "fit_event_level",
                              "build_long_panel", "fit_panel_fe", "event_study_one",
                              "parallel_trend_wald") if f"de.{n}(" in src]
    check("static: no read of exit_results.json for numbers (only source/CSV reads)",
          not exit_json_read and "exit_results.json" in src,
          f"exit_json_read={exit_json_read}; mentions={len(exit_json_lines)}; reads={reads}")
    check("static: reuses did_estimate core + compute_event_study_metrics; not a static copy",
          "exec(compile(source" in src and len(core_calls) >= 6
          and "compute_event_study_metrics(" in src and "compute_exit_event_study_metrics(" in src,
          f"core_calls={core_calls}")
    check("static: did_estimate loaded read-only by exec (no e_analysis writes)",
          'DID_ESTIMATE_PATH.read_text(encoding="utf-8")' in src and "types.ModuleType" in src,
          "source read + compile/exec")

    ev = pd.read_csv(EVENTS_CSV)
    mf = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    expected_universe = sorted(set(mf["symbol"].astype(str)) | set(mf["treated_symbol"].astype(str)))
    check("independent expectation t15: events 350, matched 229 events / 586 controls / 815 rows / 690 symbols",
          len(ev) == 350 and mf["event_id"].nunique() == 229
          and int((mf["is_treated"] == 0).sum()) == 586 and len(mf) == 815 and len(expected_universe) == 690,
          f"events_file={len(ev)} events={mf['event_id'].nunique()} controls={(mf['is_treated']==0).sum()} "
          f"rows={len(mf)} symbols={len(expected_universe)}")


# ===========================================================================
# 2. default call (cold/warm), basic fields
# ===========================================================================
DEFAULT = None
WARM = None


def section_default_call() -> None:
    global DEFAULT, WARM
    print("\n" + "=" * 76 + "\n2. DEFAULT CALL (cold/warm), 7 FIELDS, UNIVERSE, METRICS\n" + "=" * 76)
    DEFAULT = call()
    TIMINGS["default_cold"] = DEFAULT["dt"]
    check("default: returns a JSON object string without error",
          DEFAULT["ok"] and "error" not in DEFAULT["obj"], f"dt={DEFAULT['dt']:.3f}s err={DEFAULT.get('err')}")
    WARM = call()
    TIMINGS["default_warm"] = WARM["dt"]
    check("default: warm repeated call byte-identical",
          WARM["ok"] and DEFAULT["raw"] == WARM["raw"], f"warm_dt={WARM['dt']:.3f}s")
    if not DEFAULT["ok"]:
        return
    o = DEFAULT["obj"]
    check("default: exactly 7 fields", set(o) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"},
          f"keys={sorted(o)}")
    check("default: agent=st_exit_study, as_of=2026-12-11",
          o.get("agent") == "st_exit_study" and o.get("as_of") == "2026-12-11",
          f"agent={o.get('agent')!r} as_of={o.get('as_of')!r}")
    mf = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    exp_universe = sorted(set(mf["symbol"].astype(str)) | set(mf["treated_symbol"].astype(str)))
    u = o.get("universe")
    check("default: universe sorted list[str] length 690 equals matched_exit unique symbols (not matched_exit_st*)",
          isinstance(u, list) and len(u) == 690 and all(isinstance(x, str) for x in u)
          and u == sorted(u) and u == exp_universe,
          f"n={len(u) if isinstance(u, list) else None}")
    m = o.get("metrics") or {}
    bad = [(k, v, type(v).__name__) for k, v in m.items()
           if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))]
    check("default: metrics has 116 finite numeric values (no bool/NaN/inf)",
          isinstance(m, dict) and len(m) == 116 and not bad, f"n={len(m)}; bad={bad[:4]}")
    ref = json.loads(EXIT_RESULTS.read_text(encoding="utf-8"))
    rm = ref["metrics"]
    check("default: metrics key set exactly equals t16 exit_results.json (116 keys)",
          set(m) == set(rm), f"extra={sorted(set(m)-set(rm))[:5]} missing={sorted(set(rm)-set(m))[:5]}")
    mism = {k: (m.get(k), rm.get(k)) for k in rm if k not in m or not close(m.get(k), rm.get(k))}
    check("default: every metric matches e_analysis/results/exit_results.json full precision (<=1e-9)",
          not mism, f"mismatches={list(mism.items())[:5]}")
    p = o.get("params") or {}
    check("default: params use matched_exit.csv main sample; paths/window/did_window/volume_window/pre_window correct",
          p.get("events_file") == "e_analysis/data/events_exit.csv"
          and p.get("matched_file") == "e_analysis/data/matched_exit.csv"
          and "matched_exit_st" not in str(p.get("matched_file"))
          and p.get("window") == [-1, 20] and p.get("weighting") == "inv_k"
          and p.get("did_window") == [-1, 20] and p.get("volume_window") == [0, 20]
          and p.get("pre_window") == [-60, -11]
          and p.get("include_did") is True and p.get("include_volume") is True,
          f"events={p.get('events_file')!r} matched={p.get('matched_file')!r} "
          f"did={p.get('did_window')} vol={p.get('volume_window')}")
    sc = p.get("sample_counts") or {}
    check("default: sample_counts n_events=229/n_controls=586/n_rows=815/treated_symbols=224/universe=690 match t15",
          int(m.get("n_events", -1)) == 229 and int(m.get("n_controls", -1)) == 586
          and int(m.get("n_obs", -1)) == 815 and int(m.get("n_symbols", -1)) == 224
          and int(sc.get("matched_events", -1)) == 229 and int(sc.get("control_rows", -1)) == 586
          and int(sc.get("matched_rows", -1)) == 815 and int(sc.get("unique_symbols", -1)) == 690,
          f"metrics n=229/586/224/{m.get('n_obs')}; sample_counts={ {k: sc.get(k) for k in ('matched_events','control_rows','matched_rows','unique_symbols')} }")
    check("default: params data_state=真实/is_simulated=false; event_type/摘帽/events_file_rows=350",
          p.get("data_state") == "真实" and p.get("is_simulated") is False
          and "摘帽" in str(p.get("event_type")) and "is_st" in str(p.get("event_definition"))
          and "由 true 变为 false" in str(p.get("event_definition"))
          and int(sc.get("events_file_rows", -1)) == 350,
          f"event_type={p.get('event_type')!r} events_file_rows={sc.get('events_file_rows')}")
    conc = o.get("conclusion") or ""
    risk = o.get("risk") or []
    check("default: conclusion/risk are 摘帽-specific and non-empty (6 risk strings)",
          isinstance(conc, str) and len(conc) > 120 and "摘帽" in conc
          and isinstance(risk, list) and len(risk) == 6
          and all(isinstance(x, str) and len(x) > 20 for x in risk)
          and any("摘帽" in x for x in risk) and any("T-1" in x for x in risk),
          f"conclusion_len={len(conc)} risk_n={len(risk)}")
    check("default: conclusion reports +5.672% ATT, +0.539%/day DID, and matched-sample limitation",
          all(s in conc for s in ("+5.672%", "+0.539%/日", "匹配样本内", "不是总体 ATE")),
          "conclusion numbers")
    check("default: risk covers raw/normalized pre-trend + reference mechanism, extreme events, T-1, matching rate",
          any("raw pre CAR" in s and "参考日" in s for s in risk)
          and any("一字" in s and "极端" in s for s in risk)
          and any("T-1 全部停牌" in s for s in risk)
          and any("匹配率" in s and "65.4%" in s for s in risk),
          "risk themes")


# ===========================================================================
# 3. independent recomputation
# ===========================================================================
TAU = np.arange(-60, 61)
TIDX = {int(t): i for i, t in enumerate(TAU)}


def load_independent_data() -> dict:
    ev = pd.read_csv(EVENTS_CSV, dtype={"event_date": str})
    mf = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    mf = mf.reset_index(drop=True)
    syms = sorted(set(mf["treated_symbol"]) | set(mf["symbol"]))
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        con.register("symdf_exit_t18", pd.DataFrame({"symbol": syms}))
        px = con.execute("""
            SELECT p.symbol, p.date, p.adj_close, p.volume, p.amount, p.tradable, p.high, p.low,
                   f.circulating_a_market_cap AS circ
            FROM prices p
            LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
            WHERE p.symbol IN (SELECT symbol FROM symdf_exit_t18)
            ORDER BY p.symbol, p.date
        """).fetchdf()
    finally:
        con.close()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.sort_values("date").reset_index(drop=True)
    cal_dates = cal["date"].to_numpy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    px["turnover"] = px["amount"] / px["circ"]

    def piv(col):
        return px.pivot(index="date", columns="symbol", values=col).reindex(index=cal_dates, columns=syms)

    R = piv("ret").to_numpy(dtype=float)
    TRD = piv("tradable").to_numpy(dtype=float)
    VOL = piv("volume").to_numpy(dtype=float)
    TO = piv("turnover").to_numpy(dtype=float)
    cal_idx = {d: i for i, d in enumerate(cal_dates)}
    mf["eidx"] = mf["event_date"].map(cal_idx).astype(int)
    pair = mf.copy()
    pair["k"] = pair["n_controls_in_set"].astype(int)
    sym2col = {s: i for i, s in enumerate(syms)}
    pair["col"] = pair["symbol"].map(sym2col).astype(int)
    ev_sorted = sorted(pair["event_id"].unique())
    ev_code = {e: i for i, e in enumerate(ev_sorted)}
    pair["event_code"] = pair["event_id"].map(ev_code).astype(int)
    E = len(ev_sorted)
    is_t = pair["is_treated"].to_numpy() == 1
    ev_code_arr = pair["event_code"].to_numpy()
    cluster_codes, cluster_uniq = pd.factorize(pair["treated_symbol"], sort=True)
    G = len(cluster_uniq)
    ridx = pair["eidx"].to_numpy()[:, None] + TAU[None, :]
    Rmat = R[ridx, pair["col"].to_numpy()[:, None]]
    TRDm = TRD[ridx, pair["col"].to_numpy()[:, None]]
    VOLm = VOL[ridx, pair["col"].to_numpy()[:, None]]
    TOm = TO[ridx, pair["col"].to_numpy()[:, None]]

    # event-day price facts (treated event day) and one-price/extreme counts
    tr = pair.loc[is_t, ["event_id", "event_date", "treated_symbol"]].drop_duplicates("event_id").copy()
    tr["d"] = pd.to_datetime(tr["event_date"]).dt.strftime("%Y-%m-%d")
    pxd = px[["symbol", "date", "high", "low", "ret", "tradable"]].copy()
    pxd["d"] = pd.to_datetime(pxd["date"]).dt.strftime("%Y-%m-%d")
    x = tr.merge(pxd[["symbol", "d", "high", "low", "ret", "tradable"]],
                 left_on=["treated_symbol", "d"], right_on=["symbol", "d"], how="left", sort=False)
    one_price = (x["high"] == x["low"]) & (x["ret"].abs() >= 0.045)
    extreme = x["ret"].abs() >= 0.15

    # volume baselines / winsorized log ratios (same definitions as t3/t16)
    pre_slice = slice(TIDX[-60], TIDX[-11] + 1)

    def baseline(mat):
        sub = mat[:, pre_slice]
        trd = TRDm[:, pre_slice]
        ok = (trd == 1) & np.isfinite(sub) & (sub > 0)
        cnt = ok.sum(axis=1)
        s = np.where(ok, sub, 0.0).sum(axis=1)
        base = np.where(cnt >= 10, s / np.maximum(cnt, 1), np.nan)
        return base, cnt

    vb, _ = baseline(VOLm)
    tb, _ = baseline(TOm)
    base_ok_vol = np.isfinite(vb) & (vb > 0)
    base_ok_to = np.isfinite(tb) & (tb > 0)

    def log_ratio(mat, base):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((mat > 0) & np.isfinite(mat) & np.isfinite(base)[:, None] & (base[:, None] > 0),
                            np.log(mat / base[:, None]), np.nan)

    lv_raw = log_ratio(VOLm, vb)
    lt_raw = log_ratio(TOm, tb)
    post_idx = slice(TIDX[0], TIDX[60] + 1)
    lv_lo, lv_hi = np.percentile(lv_raw[:, post_idx].ravel()[np.isfinite(lv_raw[:, post_idx].ravel())], [1, 99])
    lt_lo, lt_hi = np.percentile(lt_raw[:, post_idx].ravel()[np.isfinite(lt_raw[:, post_idx].ravel())], [1, 99])
    LV = np.clip(lv_raw, lv_lo, lv_hi)
    LT = np.clip(lt_raw, lt_lo, lt_hi)

    k_e = pair.loc[is_t, "k"].to_numpy(dtype=float)
    return {
        "ev": ev, "pair": pair, "is_t": is_t, "ev_code": ev_code_arr, "E": E, "G": G,
        "cluster_codes": cluster_codes, "Rmat": Rmat, "TRDm": TRDm, "LV": LV, "LT": LT,
        "base_ok_vol": base_ok_vol, "base_ok_to": base_ok_to, "k_e": k_e,
        "universe": syms, "n_events_file": len(ev),
        "n_oneprice_limit_T": int(one_price.sum()), "n_extreme_T_15": int(extreme.sum()),
        "n_missing_return_cells": int((~np.isfinite(Rmat)).sum()),
        "day_facts": {"one_price": one_price.to_numpy(), "extreme": extreme.to_numpy()},
    }


DATA = None
DAILY = {}


def fit_event_level(y, valid, scheme="inv_k", event_mask=None, K=2):
    pair, is_t, ev, E = DATA["pair"], DATA["is_t"], DATA["ev_code"], DATA["E"]
    ok = valid & np.isfinite(y)
    if event_mask is not None:
        ok = ok & event_mask[ev]
    treated_ok = np.zeros(E, dtype=bool)
    treated_ok[ev[is_t & ok]] = True
    ctrl_ok = (~is_t) & ok
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    include = np.where(is_t, ok & treated_ok[ev], ok & treated_ok[ev] & (k_valid[ev] > 0))
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    else:
        w = np.ones(len(y))
    m = include
    yv = y[m].astype(float)
    tv = is_t[m].astype(float)
    wv = w[m]
    codes, uniq = pd.factorize(pair["treated_symbol"].to_numpy()[m], sort=True)
    Gs = len(uniq)
    NT = wv[tv == 1].sum()
    NC = wv[tv == 0].sum()
    muT = (wv[tv == 1] * yv[tv == 1]).sum() / NT
    muC = (wv[tv == 0] * yv[tv == 0]).sum() / NC
    e = np.where(tv == 1, yv - muT, yv - muC)
    s = np.bincount(np.asarray(codes, int),
                    weights=np.where(tv == 1, wv * e / NT, -wv * e / NC), minlength=Gs)
    N = int(m.sum())
    c = (Gs / (Gs - 1.0)) * ((N - 1.0) / (N - K))
    se = math.sqrt(c * float((s * s).sum()))
    t = (muT - muC) / se if se > 0 else float("nan")
    return {"coef": float(muT - muC), "se": float(se), "t_stat": float(t),
            "p_value": float(t_p(t, Gs - 1)) if math.isfinite(t) else 1.0,
            "n_events": int(len(np.unique(ev[m & is_t]))), "n_controls": int((m & ~is_t).sum()),
            "n_obs": N, "n_symbols": Gs}


def win_sum(lo, hi):
    sub = DATA["Rmat"][:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    y = np.where(fin, sub, 0.0).sum(axis=1)
    return y, cnt >= 1


def win_mean(lo, hi, arr):
    sub = arr[:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    y = np.where(fin, sub, 0.0).sum(axis=1)
    return np.where(cnt >= 5, y / np.maximum(cnt, 1), np.nan), cnt


def build_did_panel(lo, hi, scheme):
    pair, is_t, ev, E = DATA["pair"], DATA["is_t"], DATA["ev_code"], DATA["E"]
    tau_idx = np.arange(TIDX[lo], TIDX[hi] + 1)
    n_tau = len(tau_idx)
    y_long = DATA["Rmat"][:, tau_idx].reshape(-1)
    rel = np.tile(TAU[tau_idx], len(pair))
    date = np.repeat(pair["eidx"].to_numpy(), n_tau) + rel
    stock = np.repeat(pair["col"].to_numpy(), n_tau)
    treated = np.repeat(is_t.astype(float), n_tau)
    k_long = np.repeat(pair["k"].to_numpy().astype(float), n_tau)
    w = np.where(treated == 1, 1.0, 1.0 / k_long) if scheme == "inv_k" else np.ones(len(y_long))
    x = treated * (rel >= 0).astype(float)
    cluster = np.repeat(DATA["cluster_codes"], n_tau)
    keep = np.isfinite(y_long)
    pair_keep = np.repeat(np.arange(len(pair)), n_tau)[keep]
    ev_keep = np.repeat(ev, n_tau)[keep]
    return {"y": y_long[keep], "x": x[keep], "w": w[keep], "stock": stock[keep],
            "date": date[keep], "cluster": cluster[keep], "pair_keep": pair_keep,
            "ev_keep": ev_keep, "is_t": is_t}


def _demean(v, w, codes, n):
    sw = np.bincount(codes, weights=w, minlength=n)
    sv = np.bincount(codes, weights=w * v, minlength=n)
    return v - np.divide(sv, sw, out=np.zeros(n), where=sw > 0)[codes]


def twoway_ap(y, x, w, stock, ns, date, nd, tol=1e-12, max_iter=50000):
    yd = y.copy(); xd = x.copy()
    for _ in range(1, max_iter + 1):
        yd_old = yd.copy(); xd_old = xd.copy()
        yd = _demean(yd, w, stock, ns); xd = _demean(xd, w, stock, ns)
        yd = _demean(yd, w, date, nd); xd = _demean(xd, w, date, nd)
        if max(float(np.max(np.abs(yd - yd_old))), float(np.max(np.abs(xd - xd_old)))) < tol:
            break
    return yd, xd


def fit_did(lo, hi, scheme="inv_k"):
    p = build_did_panel(lo, hi, scheme)
    stock_c = np.unique(p["stock"], return_inverse=True)[1]
    date_c = np.unique(p["date"], return_inverse=True)[1]
    uniq_cl, cl_c = np.unique(p["cluster"], return_inverse=True)
    yd, xd = twoway_ap(p["y"], p["x"], p["w"], stock_c, int(stock_c.max()) + 1,
                       date_c, int(date_c.max()) + 1)
    denom = float((p["w"] * xd * xd).sum())
    beta = float((p["w"] * xd * yd).sum() / denom)
    e = yd - beta * xd
    s = np.bincount(cl_c, weights=p["w"] * xd * e, minlength=len(uniq_cl))
    N = len(p["y"])
    K = int(stock_c.max()) + 1 + int(date_c.max()) + 1
    c = (len(uniq_cl) / (len(uniq_cl) - 1.0)) * ((N - 1.0) / (N - K))
    se = math.sqrt(c * float((s * s).sum()) / (denom * denom))
    t = beta / se
    ia = p["is_t"]
    return {"coef": beta, "se": se, "t_stat": t, "p_value": t_p(t, len(uniq_cl) - 1),
            "n_obs": N, "n_events": int(len(np.unique(p["ev_keep"]))),
            "n_controls": int(len(np.unique(p["pair_keep"][~ia[p["pair_keep"]]]))),
            "n_symbols": int(len(uniq_cl)),
            "n_stock_fe": int(stock_c.max()) + 1, "n_date_fe": int(date_c.max()) + 1}


def daily_ar(scheme: str):
    pair, is_t, ev, E = DATA["pair"], DATA["is_t"], DATA["ev_code"], DATA["E"]
    Rmat = DATA["Rmat"]
    T = len(TAU)
    if scheme == "inv_k":
        trow = np.zeros(E, dtype=int)
        trow[ev[is_t]] = np.where(is_t)[0]
        k_e = DATA["k_e"]
        ar = np.full((E, T), np.nan)
        ctrl_rows = [np.where((~is_t) & (ev == e))[0] for e in range(E)]
        for e in range(E):
            tre = Rmat[trow[e], :]
            cr = ctrl_rows[e]
            if len(cr) == 0:
                continue
            cv = Rmat[cr, :]
            w = 1.0 / k_e[e]
            fin = np.isfinite(cv)
            den = fin.sum(axis=0) * w
            num = np.where(fin, cv, 0.0).sum(axis=0) * w
            with np.errstate(invalid="ignore", divide="ignore"):
                cmean = np.where(den > 0, num / den, np.nan)
            ar[e, :] = np.where(np.isfinite(tre), tre - cmean, np.nan)
        finite = np.isfinite(ar)
        n_tau = finite.sum(axis=0)
        beta = np.where(n_tau > 0, np.nansum(np.where(finite, ar, 0.0), axis=0) / np.maximum(n_tau, 1), np.nan)
        # cluster by treated symbol of each event
        ev_treat = pair.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy()
        codes, uniq = pd.factorize(ev_treat, sort=True)
        G = len(uniq)
        s = np.zeros((G, T))
        np.add.at(s, codes, np.where(finite, ar - beta, 0.0))
        s = s / np.maximum(n_tau, 1)
        n_ref_rows = float(np.sum(1.0 + k_e))
        c = (G / (G - 1.0)) * ((n_ref_rows - 1.0) / (n_ref_rows - 2.0))
        return beta, s, c, G
    if scheme == "equal":
        codes, uniq = pd.factorize(pair["treated_symbol"], sort=True)
        G = len(uniq)
        s = np.zeros((G, T))
        beta = np.full(T, np.nan)
        n_tau = np.zeros(T, dtype=int)
        for j in range(T):
            y = Rmat[:, j]
            m = np.isfinite(y)
            yv = y[m]; tv = is_t[m]; cv = codes[m]
            nt = float(tv.sum()); nc = float((~tv).sum())
            if nt <= 0 or nc <= 0:
                continue
            mu_t = float(yv[tv].mean()); mu_c = float(yv[~tv].mean())
            beta[j] = mu_t - mu_c
            resid = np.where(tv, yv - mu_t, yv - mu_c)
            contrib = np.where(tv, resid / nt, -resid / nc)
            s[:, j] = np.bincount(cv, weights=contrib, minlength=G)
            n_tau[j] = int(m.sum())
        ref_n = int(n_tau[TIDX[-1]])
        c = (G / (G - 1.0)) * ((ref_n - 1.0) / (ref_n - 2.0))
        return beta, s, c, G
    raise ValueError(scheme)


def daily_series(scheme: str):
    beta, s, c, G = daily_ar(scheme)
    ref = TIDX[-1]
    d0 = TIDX[0]
    se_raw = np.sqrt(c * (s * s).sum(axis=0))
    t_raw = np.divide(beta, se_raw, out=np.zeros_like(beta), where=se_raw > 0)
    p_raw = np.array([t_p(x, G - 1) if math.isfinite(x) else 1.0 for x in t_raw])
    coef = beta - beta[ref]
    dS = s - s[:, [ref]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tstat = np.divide(coef, se, out=np.zeros_like(coef), where=se > 0)
    pval = np.array([t_p(x, G - 1) if math.isfinite(x) else 1.0 for x in tstat])
    return {"beta": beta, "s": s, "c": c, "G": G, "se_raw": se_raw, "t_raw": t_raw, "p_raw": p_raw,
            "coef": coef, "se": se, "t": tstat, "p": pval, "ref": ref, "d0": d0}


def wald_series(ser, lo: int, hi: int, level: bool):
    b_all, s_all, c = ser["beta"], ser["s"], ser["c"]
    idx = np.where((TAU >= lo) & (TAU <= hi))[0]
    if level:
        b = b_all[idx]; S = s_all[:, idx]
    else:
        ref = ser["ref"]
        b = (b_all - b_all[ref])[idx]; S = (s_all - s_all[:, [ref]])[:, idx]
    V = c * (S.T @ S)
    try:
        w = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        w = float(b @ np.linalg.pinv(V) @ b)
    return w, len(idx), chi2_p(w, len(idx))


def daily_near(ser, lo=-10, hi=-2):
    idx = np.where((TAU >= lo) & (TAU <= hi))[0]
    mean = float(ser["beta"][idx].mean())
    sg = ser["s"][:, idx].sum(axis=1) / len(idx)
    se = math.sqrt(ser["c"] * float((sg * sg).sum()))
    t = mean / se if se > 0 else float("nan")
    return mean, se, t, (t_p(t, ser["G"] - 1) if math.isfinite(t) else 1.0)


def indep_combo(window, weighting, include_did=True, include_volume=True) -> dict:
    global DATA, DAILY
    if DATA is None:
        DATA = load_independent_data()
    if not DAILY:
        DAILY = {"inv_k": daily_series("inv_k"), "equal": daily_series("equal")}
    lo, hi = window
    # daily series
    ser = {s: DAILY[s] for s in ("inv_k", "equal")}
    prim = weighting
    # event-level fits
    y, valid = win_sum(lo, hi)
    f = fit_event_level(y, valid, weighting)
    fe = fit_event_level(y, valid, "equal")
    yp, vp = win_sum(-60, -11)
    pre = fit_event_level(yp, vp, weighting)
    pre_eq = fit_event_level(yp, vp, "equal")
    # DID
    lo_d = lo if lo <= -1 else -1
    did = fit_did(lo_d, hi, weighting)
    did_eq = fit_did(lo_d, hi, "equal")
    # volume
    y_lv, _ = win_mean(0, hi, DATA["LV"])
    lv = fit_event_level(y_lv, DATA["base_ok_vol"] & np.isfinite(y_lv), weighting)
    lv_eq = fit_event_level(y_lv, DATA["base_ok_vol"] & np.isfinite(y_lv), "equal")
    y_lt, _ = win_mean(0, hi, DATA["LT"])
    lt = fit_event_level(y_lt, DATA["base_ok_to"] & np.isfinite(y_lt), weighting)
    lt_eq = fit_event_level(y_lt, DATA["base_ok_to"] & np.isfinite(y_lt), "equal")
    tag = _tag_for(lo, hi)
    hi_k = f"0_p{hi}"
    out = {}

    def add(k, v):
        out[k] = v

    # primary / equal ATT
    add("att_car_20", f["coef"]); add("att_car_20_se", f["se"]); add("att_car_20_t", f["t_stat"])
    add("att_car_20_p", f["p_value"]); add("t_stat", f["t_stat"]); add("p_value", f["p_value"])
    add("n_events", f["n_events"]); add("n_controls", f["n_controls"]); add("n_symbols", f["n_symbols"]); add("n_obs", f["n_obs"])
    add("att_car_20_equal", fe["coef"]); add("att_car_20_equal_se", fe["se"])
    add("att_car_20_equal_t", fe["t_stat"]); add("att_car_20_equal_p", fe["p_value"])
    add(f"att_car_{tag}", f["coef"]); add(f"att_car_{tag}_se", f["se"])
    add(f"att_car_{tag}_t", f["t_stat"]); add(f"att_car_{tag}_p", f["p_value"])
    add(f"att_car_{tag}_equal", fe["coef"]); add(f"att_car_{tag}_equal_se", fe["se"])
    add(f"att_car_{tag}_equal_t", fe["t_stat"]); add(f"att_car_{tag}_equal_p", fe["p_value"])
    # pre
    add("pre_car_m60_m11", pre["coef"]); add("pre_car_m60_m11_se", pre["se"]); add("pre_car_m60_m11_t", pre["t_stat"])
    add("pre_car_m60_m11_p", pre["p_value"]); add("pre_car_m60_m11_equal", pre_eq["coef"])
    add("pre_car_m60_m11_equal_se", pre_eq["se"]); add("pre_car_m60_m11_equal_t", pre_eq["t_stat"])
    add("pre_car_m60_m11_equal_p", pre_eq["p_value"])
    # DID
    add("did_coef", did["coef"]); add("did_se", did["se"]); add("did_t", did["t_stat"]); add("did_p", did["p_value"])
    add("did_n_obs", did["n_obs"]); add("did_n_events", did["n_events"])
    add("did_n_controls", did["n_controls"]); add("did_n_symbols", did["n_symbols"])
    add("did_coef_equal", did_eq["coef"]); add("did_se_equal", did_eq["se"])
    add("did_t_equal", did_eq["t_stat"]); add("did_p_equal", did_eq["p_value"])
    add("did_n_obs_equal", did_eq["n_obs"])
    # volume primary + equal
    for base, r, r_eq in (("log_vol", lv, lv_eq), ("log_turn", lt, lt_eq)):
        k = f"{base}_{hi_k}_{weighting}"
        add(k, r["coef"]); add(k + "_se", r["se"]); add(k + "_t", r["t_stat"])
        add(k + "_p", r["p_value"]); add(k + "_n_events", r["n_events"])
        add(f"{base}_{hi_k}_equal", r_eq["coef"]); add(f"{base}_{hi_k}_equal_se", r_eq["se"])
    add("abnormal_log_volume", lv["coef"]); add("abnormal_log_volume_se", lv["se"])
    add("abnormal_log_volume_t", lv["t_stat"]); add("abnormal_log_volume_p", lv["p_value"])
    add("abnormal_log_turnover", lt["coef"]); add("abnormal_log_turnover_se", lt["se"])
    add("abnormal_log_turnover_t", lt["t_stat"]); add("abnormal_log_turnover_p", lt["p_value"])
    # event-study diagnostics (always present in tool)
    w_norm = wald_series(ser[prim], -60, -11, False)
    w_norm_eq = wald_series(ser["equal"], -60, -11, False)
    w_raw = wald_series(ser[prim], -60, -11, True)
    w_raw_eq = wald_series(ser["equal"], -60, -11, True)
    add("pre_wald_chi2", w_norm[0]); add("pre_wald_df", w_norm[1]); add("pre_wald_p", w_norm[2])
    add("pre_wald_equal_chi2", w_norm_eq[0]); add("pre_wald_equal_p", w_norm_eq[2])
    add("pre_wald_raw_chi2", w_raw[0]); add("pre_wald_raw_p", w_raw[2])
    add("pre_wald_raw_equal_chi2", w_raw_eq[0]); add("pre_wald_raw_equal_p", w_raw_eq[2])
    sp = ser[prim]; se_eq = ser["equal"]
    ref, d0 = sp["ref"], sp["d0"]
    add("ar_at_reference_day", sp["beta"][ref]); add("ar_at_reference_day_se", sp["se_raw"][ref])
    add("ar_at_reference_day_t", sp["t_raw"][ref]); add("ar_at_reference_day_p", sp["p_raw"][ref])
    add("ar_at_reference_day_equal", se_eq["beta"][ref])
    add("control_mean_return_T_minus_1", -sp["beta"][ref])
    add("event_day_ar_mean", sp["beta"][d0]); add("event_day_ar_se", sp["se_raw"][d0])
    add("event_day_ar_t", sp["t_raw"][d0]); add("event_day_ar_p", sp["p_raw"][d0])
    add("event_day_coef", sp["coef"][d0]); add("event_day_coef_se", sp["se"][d0])
    add("event_day_coef_t", sp["t"][d0]); add("event_day_coef_p", sp["p"][d0])
    add("event_day_ar_mean_equal", se_eq["beta"][d0]); add("event_day_ar_se_equal", se_eq["se_raw"][d0])
    add("event_day_ar_t_equal", se_eq["t_raw"][d0]); add("event_day_ar_p_equal", se_eq["p_raw"][d0])
    n_mean, n_se, n_t, n_p = daily_near(sp)
    add("near_pre_mean_ar", n_mean); add("near_pre_mean_ar_se", n_se); add("near_pre_mean_ar_t", n_t)
    add("near_pre_mean_ar_p", n_p); add("near_pre_mean_ar_equal", daily_near(se_eq)[0])
    # sample counts / facts
    is_t = DATA["is_t"]; trd = DATA["TRDm"]
    add("n_events_t_minus_1_suspended", int((trd[is_t, TIDX[-1]] == 0).sum()))
    add("n_events_t_tradable", int((trd[is_t, TIDX[0]] == 1).sum()))
    add("n_events_t_minus_2_tradable", int((trd[is_t, TIDX[-2]] == 1).sum()))
    add("n_events_t_minus_1_suspend_start", int(((trd[is_t, TIDX[-2]] == 1) & (trd[is_t, TIDX[-1]] == 0)).sum()))
    pair = DATA["pair"]
    add("n_control_symbols", int(pair.loc[~is_t, "symbol"].nunique()))
    add("n_unique_symbols", len(DATA["universe"]))
    add("n_industries", int(pair["industry"].nunique()))
    add("n_event_dates", int(pd.to_datetime(pair["event_date"]).nunique()))
    add("n_oneprice_limit_T", DATA["n_oneprice_limit_T"]); add("n_extreme_T_15", DATA["n_extreme_T_15"])
    add("n_missing_return_cells", DATA["n_missing_return_cells"])
    kp = pair.loc[is_t, "k"].to_numpy()
    add("n_k1_events", int((kp == 1).sum())); add("n_k2_events", int((kp == 2).sum())); add("n_k3_events", int((kp == 3).sum()))
    return out


# ===========================================================================
# 4. default comparison vs independent
# ===========================================================================
def section_independent() -> None:
    global DATA
    print("\n" + "=" * 76 + "\n3. INDEPENDENT RECOMPUTATION (DB + events_exit + matched_exit)\n" + "=" * 76)
    t0 = time.perf_counter()
    DATA = load_independent_data()
    print(f"  independent data loaded in {time.perf_counter()-t0:.2f}s; E={DATA['E']} pairs={len(DATA['pair'])} "
          f"rows={len(DATA['ev'])} universe={len(DATA['universe'])}")
    check("independent sample: 229 events / 586 controls / 224 treated-symbol clusters / 815 rows / 690 symbols / 350 events_file",
          DATA["E"] == 229 and int((~DATA["is_t"]).sum()) == 586 and DATA["G"] == 224
          and len(DATA["pair"]) == 815 and len(DATA["universe"]) == 690 and DATA["n_events_file"] == 350,
          f"E={DATA['E']} controls={(~DATA['is_t']).sum()} G={DATA['G']} rows={len(DATA['pair'])} "
          f"symbols={len(DATA['universe'])} events_file={DATA['n_events_file']}")
    # independent default
    ind = indep_combo((-1, 20), "inv_k")
    check("independent default: ATT/SE/t, equal, pre, DID, volume, daily AR/Wald, sample facts computed",
          all(k in ind for k in ("att_car_20", "did_coef", "log_vol_0_p20_inv_k",
                                 "event_day_ar_mean", "pre_wald_raw_chi2", "n_oneprice_limit_T")),
          f"keys={len(ind)}")
    dm = diff_map(DEFAULT["obj"]["metrics"], ind)
    check("default: tool metrics match independent recomputation on all independently computed keys (<=1e-9)",
          not dm, f"n_expected={len(ind)} mismatches={dm[:6]}")
    # specific headline checks (also visible in report)
    for name, got, exp in (
        ("ATT", DEFAULT["obj"]["metrics"].get("att_car_20"), ind["att_car_20"]),
        ("ATT SE", DEFAULT["obj"]["metrics"].get("att_car_20_se"), ind["att_car_20_se"]),
        ("DID", DEFAULT["obj"]["metrics"].get("did_coef"), ind["did_coef"]),
        ("pre CAR", DEFAULT["obj"]["metrics"].get("pre_car_m60_m11"), ind["pre_car_m60_m11"]),
        ("pre raw Wald", DEFAULT["obj"]["metrics"].get("pre_wald_raw_chi2"), ind["pre_wald_raw_chi2"]),
        ("event-day AR", DEFAULT["obj"]["metrics"].get("event_day_ar_mean"), ind["event_day_ar_mean"]),
    ):
        check(f"independent headline: {name}", close(got, exp), f"tool={got!r} independent={exp!r}")


# ===========================================================================
# 5. parameter reality, flags, text
# ===========================================================================
COMBOS = {
    "equal": {"window": (-1, 20), "weighting": "equal"},
    "w0_10": {"window": (0, 10), "weighting": "inv_k"},
    "wm5_20": {"window": (-5, 20), "weighting": "inv_k"},
    "no_did": {"window": (-1, 20), "weighting": "inv_k", "include_did": False},
    "no_vol": {"window": (-1, 20), "weighting": "inv_k", "include_volume": False},
}


def section_parameters() -> None:
    print("\n" + "=" * 76 + "\n4. PARAMETER REALITY (equal / windows / include flags)\n" + "=" * 76)
    calls = {"default": DEFAULT}
    for name in ("equal", "w0_10", "wm5_20", "no_did", "no_vol"):
        spec = COMBOS[name]
        kw = {"window": spec["window"], "weighting": spec["weighting"]}
        if "include_did" in spec:
            kw["include_did"] = spec["include_did"]
        if "include_volume" in spec:
            kw["include_volume"] = spec["include_volume"]
        r = call(**kw)
        calls[name] = r
        TIMINGS[name] = r["dt"]
    check("parameter calls: equal/(0,10)/(-5,20)/no_did/no_vol all return JSON without error",
          all(calls[n]["ok"] and "error" not in calls[n]["obj"] for n in COMBOS), "5 calls")

    for name, spec in COMBOS.items():
        r = calls[name]
        if not r["ok"] or "error" in r["obj"]:
            check(f"{name}: call succeeded", False, str(r.get("err") or r["obj"]))
            continue
        o = r["obj"]; m = o["metrics"]; p = o["params"]
        inc_did = spec.get("include_did", True)
        inc_vol = spec.get("include_volume", True)
        ind = indep_combo(spec["window"], spec["weighting"], inc_did, inc_vol)
        # compare every independent key that the tool should have
        exp = dict(ind)
        if not inc_did:
            for k in list(exp):
                if k.startswith("did_"):
                    exp.pop(k)
        if not inc_vol:
            for k in list(exp):
                if k.startswith(("log_vol_", "log_turn_", "abnormal_log_")):
                    exp.pop(k)
        dm = diff_map(m, exp)
        check(f"{name}: all independent metrics match (CAR/SE/t/n, equal, pre, DID, volume, daily Wald/AR, counts)",
              not dm, f"window={spec['window']} weighting={spec['weighting']} mismatches={dm[:6]}")
        tag = _tag_for(*spec["window"])
        check(f"{name}: requested window/tag metrics reflect request (window {spec['window']})",
              all(k in m for k in ("att_car_20", f"att_car_{tag}")) and close(m["att_car_20"], m[f"att_car_{tag}"]),
              f"att={m.get('att_car_20')!r}")
        if not inc_did:
            check("no_did: no did_* metrics and params.did_window is null",
                  not any(k.startswith("did_") for k in m) and p.get("did_window") is None,
                  f"did_keys={sum(k.startswith('did_') for k in m)}")
        else:
            lo, hi = spec["window"]
            check(f"{name}: params.did_window = [{lo if lo <= -1 else -1}, {hi}]",
                  p.get("did_window") == [lo if lo <= -1 else -1, hi], f"did_window={p.get('did_window')}")
        if not inc_vol:
            check("no_vol: no volume keys and params.volume_window is null",
                  not any(k.startswith(("log_vol_", "log_turn_", "abnormal_log_")) for k in m)
                  and p.get("volume_window") is None,
                  f"volume_keys={sum(k.startswith(('log_vol_','log_turn_','abnormal_log_')) for k in m)}")
        else:
            check(f"{name}: params.volume_window = [0,{spec['window'][1]}]",
                  p.get("volume_window") == [0, spec["window"][1]], f"volume_window={p.get('volume_window')}")
        check(f"{name}: params.window / weighting / pre_window match request",
              p.get("window") == list(spec["window"]) and p.get("weighting") == spec["weighting"]
              and p.get("pre_window") == [-60, -11], f"params={p.get('window')}/{p.get('weighting')}")
        # text flags and no default-token leakage
        conc = o["conclusion"]; risk_text = "\n".join(o["risk"])
        if not inc_did:
            check("no_did: conclusion/risk do not describe DID", 
                  not any(t in conc + risk_text for t in ("DID", "双向固定效应", "did_coef", "did_se")),
                  "DID text absent")
        if not inc_vol:
            check("no_vol: conclusion/risk do not describe volume",
                  not any(t in conc + risk_text for t in ("异常 log", "log 成交量", "log 换手", "量能", "成交量与换手")),
                  "volume text absent")
        if inc_did:
            check(f"{name}: conclusion contains DID (include_did=True)",
                  "双向固定效应 DID" in conc, "DID text present")
        if inc_vol:
            check(f"{name}: conclusion contains volume (include_volume=True)",
                  "异常 log 成交量" in conc, "volume text present")
        if spec["window"] != (-1, 20):
            check(f"{name}: text does not reuse default-window ATT -23.696?/DID/turnover values",
                  "[-1,+20]" not in conc + risk_text
                  and f"{DEFAULT['obj']['metrics']['att_car_20']*100:+.3f}%" not in conc + risk_text,
                  "no default-window text leakage")
        if spec["weighting"] != "inv_k":
            check(f"{name}: text uses equal weighting (no inv_k default values)",
                  "weighting=equal" in conc and "inv_k" not in conc + risk_text
                  and f"{DEFAULT['obj']['metrics']['att_car_20']*100:+.3f}%" not in conc + risk_text,
                  "equal text")
    # (0,3) boundary
    r_err = call(window=(0, 3), include_volume=True)
    r_ok = call(window=(0, 3), include_volume=False)
    check("window=(0,3): include_volume=True errors; include_volume=False succeeds",
          r_err["ok"] and "error" in r_err["obj"] and r_ok["ok"] and "error" not in r_ok["obj"],
          f"err={r_err['obj'].get('error') if r_err['ok'] else r_err.get('err')}")


# ===========================================================================
# 6. errors
# ===========================================================================
def expect_error(**kwargs) -> bool:
    r = call(**kwargs)
    return r["ok"] and "error" in r["obj"] and isinstance(r["obj"]["error"], str) and bool(r["obj"]["error"])


def section_errors() -> None:
    print("\n" + "=" * 76 + "\n5. ERROR HANDLING\n" + "=" * 76)
    groups = {
        "invalid weighting": [{"weighting": "bad"}, {"weighting": ""}, {"weighting": None},
                              {"weighting": 1}, {"weighting": "EQUAL"}],
        "invalid window format": [{"window": "(-1,20)"}, {"window": (-1,)}, {"window": (-1, 20, 30)},
                                  {"window": (-1.5, 20)}, {"window": (True, 20)}, {"window": None},
                                  {"window": (-1.0, 20.0)}],
        "window lo>hi / out of range / missing 0": [{"window": (20, -1)}, {"window": (-61, 20)},
                                                     {"window": (-1, 61)}, {"window": (1, 20)},
                                                     {"window": (-20, -1)}, {"window": (0, 61)}],
        "invalid include flags": [{"include_did": "true"}, {"include_did": 1}, {"include_did": None},
                                  {"include_volume": "false"}, {"include_volume": 0}, {"include_volume": None}],
    }
    for grp, items in groups.items():
        fails = [kw for kw in items if not expect_error(**kw)]
        check(f"errors: {grp} ({len(items)} cases) -> error JSON", not fails, f"failures={fails}")
    files = [{"events_file": "e_analysis/data/__no_such_exit_events__.csv"},
             {"matched_file": "e_analysis/data/__no_such_exit_matched__.csv"},
             {"events_file": "e_analysis/data"}]
    check("errors: non-existent/directory input files -> error JSON",
          all(expect_error(**kw) for kw in files), "3 cases")

    with tempfile.TemporaryDirectory(prefix="t18_exit_verify_") as td:
        td = Path(td)
        ev = pd.read_csv(EVENTS_CSV, dtype={"event_date": str, "symbol": str})
        mf = pd.read_csv(MATCHED_CSV, dtype={"event_date": str, "symbol": str, "treated_symbol": str})
        first_matched = str(mf["event_id"].iloc[0])
        ev.drop(columns=["event_date"]).to_csv(td / "events_no_date.csv", index=False)
        mf.drop(columns=["industry"]).to_csv(td / "matched_no_industry.csv", index=False)
        ev.iloc[0:0].to_csv(td / "events_empty.csv", index=False)
        mf.iloc[0:0].to_csv(td / "matched_empty.csv", index=False)
        (td / "events_zero.csv").write_text("", encoding="utf-8")
        ev[ev["event_id"] != first_matched].to_csv(td / "events_drop_matched.csv", index=False)
        mf2 = mf.copy()
        mf2.loc[mf2["event_id"] == first_matched, "event_date"] = "1900-01-01"
        mf2.to_csv(td / "matched_bad_date.csv", index=False)
        tcases = [
            {"events_file": str(td / "events_no_date.csv")},
            {"matched_file": str(td / "matched_no_industry.csv")},
            {"events_file": str(td / "events_empty.csv")},
            {"matched_file": str(td / "matched_empty.csv")},
            {"events_file": str(td / "events_zero.csv")},
            {"events_file": str(td / "events_drop_matched.csv")},
            {"matched_file": str(td / "matched_bad_date.csv")},
        ]
        check("errors: missing columns / empty files / events-matched mismatch (7 cases) -> error JSON",
              all(expect_error(**kw) for kw in tcases), f"cases={len(tcases)}")
    old = os.environ.get("MARKET_DB")
    try:
        os.environ["MARKET_DB"] = str(Path(tempfile.gettempdir()) / "__t18_no_such_market__.duckdb")
        db_err = expect_error(events_file=str(EVENTS_CSV), matched_file=str(MATCHED_CSV))
        r_db = call()
        detail = r_db["obj"].get("error") if r_db["ok"] and r_db["obj"] else r_db.get("err")
    finally:
        if old is None:
            os.environ.pop("MARKET_DB", None)
        else:
            os.environ["MARKET_DB"] = old
    check("errors: MARKET_DB pointing to non-existent DB -> error JSON", db_err, f"error={detail}")
    r_after = call()
    check("errors: after restoring MARKET_DB, default call still succeeds",
          r_after["ok"] and "error" not in r_after["obj"], "default call")


# ===========================================================================
# 7. docs
# ===========================================================================
def section_docs() -> None:
    print("\n" + "=" * 76 + "\n6. TOOLS.md SYNC (analysis Agents=7, registry=24, st_exit_study)\n" + "=" * 76)
    text = TOOLS_MD.read_text(encoding="utf-8")
    sec36 = text.split("### 3.6", 1)[1].split("### 3.7", 1)[0] if "### 3.6" in text else ""
    sec35 = text.split("### 3.5", 1)[1].split("### 3.6", 1)[0] if "### 3.5" in text else ""
    sig = ('st_exit_study(events_file: str = "e_analysis/data/events_exit.csv", '
           'matched_file: str = "e_analysis/data/matched_exit.csv", window: tuple[int, int] = (-1, 20), '
           'weighting: str = "inv_k", include_did: bool = True, include_volume: bool = True) -> str')
    check("TOOLS §3.6: signature/defaults match implementation",
          sig in sec36, "signature line")
    check("TOOLS §3.6: status t17/t18 (PASS), default reproduces exit_results.json, matched_exit main sample (not st*)",
          ("已封装 @tool（t17）" in sec36 or "已封装 `@tool`（t17）" in sec36
           or "已封装（t17）" in sec36)
          and ("t18 独立验收 PASS（92/92）" in sec36)
          and "exit_results.json" in sec36
          and "matched_exit.csv" in sec36 and "不使用 matched_exit_st*" in sec36,
          "§3.6 status")
    check("TOOLS §3.6: analysis Agent count 7 / registry 24 / default result headline values present",
          "分析 Agent 已封装 7 个" in text and "TOOL_REGISTRY` 当前 24 项" in text
          and "+0.056717167" in sec36 and "+0.052010869" in sec36 and "117.580540" in sec36
          and "65.830158" in sec36 and "17,930" in sec36 and "229 / 586 / 224 / 815" in sec36,
          "counts/default values")
    check("TOOLS: st_event_study status unchanged (t10/t11 PASS/t12 F1)",
          "已封装 `@tool`（t10）" in text and "t11 独立验收 PASS（54/54）" in text
          and "t12 修复 F1 文本" in text and "t10/t11/t12 已完成 `st_event_study`" in text,
          "st_event status")
    check("TOOLS: M2/analysis status consistent (7 E Agents implemented, st_exit t17, baseline/ma/ml pending)",
          "分析 Agent 已封装 7 个" in text
          and "`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现" in text
          and "M2 目前仅 `st_event_study`" not in text,
          "M2 status")
    if "t18 待独立验收" in text or "t18 待做" in text:
        finding("low", "TOOLS 仍把 st_exit_study 标为 t18 待独立验收（t18 已完成）",
                "本轮 t18 已独立验收 PASS；建议 t17 文档维护在 t18 验收后把 §0.3/§3.1/§3.6/§5/§7 的 t18 待验收改为 t18 PASS。"
                "该状态是 t17 交付时的预期文本，不影响工具结果；本轮不改 t17 文件。")
    check("TOOLS: no residual '待封装/未完成' old state for these Agents",
          text.count("待封装") == 0 and text.count("未完成") == 0, "residual 0")


# ===========================================================================
# read-only / final
# ===========================================================================
def section_readonly() -> None:
    print("\n" + "=" * 76 + "\n7. READ-ONLY / SIDE EFFECTS / CACHE\n" + "=" * 76)
    db_after = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha256(DB_PATH))
    e_after = snapshot_dir(E_ANALYSIS)
    a_after = snapshot_dir(AGENTS_DIR)
    cache_after = sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []
    check("read-only: market.duckdb size/mtime/sha256 unchanged",
          db_after == DB_BEFORE, f"sha_same={db_after[2] == DB_BEFORE[2]}")
    check("read-only: all e_analysis files (incl t15/t16 exit_* and old files) hash/mtime unchanged",
          e_after == E_BEFORE,
          f"files={len(e_after)} new={sorted(set(e_after)-set(E_BEFORE))[:5]} "
          f"changed={sorted(k for k in set(e_after)&set(E_BEFORE) if e_after[k]!=E_BEFORE[k])[:5]}")
    check("read-only: no e_analysis/scripts/__pycache__ created",
          (SCRIPTS_DIR / "__pycache__").exists() == E_PYCACHE_BEFORE,
          f"before={E_PYCACHE_BEFORE}")
    check("agents/: t15/t16/t17 source/TOOLS unchanged by calls (excluding __pycache__/cache)",
          a_after == AGENTS_BEFORE,
          f"new={sorted(set(a_after)-set(AGENTS_BEFORE))[:5]} "
          f"changed={sorted(k for k in set(a_after)&set(AGENTS_BEFORE) if a_after[k]!=AGENTS_BEFORE[k])[:5]}")
    check("cache: agents/cache empty before and after (st_exit_study writes no cache)",
          cache_after == [] and CACHE_BEFORE == [],
          f"before={CACHE_BEFORE} after={cache_after}")


def main() -> int:
    try:
        print("=" * 76)
        print("Independent acceptance verification: st_exit_study (t18)")
        print("DB:", DB_PATH)
        print("TOOL:", TOOL_NAME, "registry:", len(TOOL_REGISTRY))
        print("=" * 76)
        section_contract()
        section_default_call()
        section_independent()
        section_parameters()
        section_errors()
        section_docs()
        section_readonly()
    except Exception:
        traceback.print_exc()
        RESULTS.append(("verification script completed without unexpected exception", False,
                        traceback.format_exc()[:800]))
    finally:
        print("\n" + "=" * 76)
        passed = sum(1 for _, ok, _ in RESULTS if ok)
        failed = len(RESULTS) - passed
        print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
        print("Timings (seconds):")
        for k, v in TIMINGS.items():
            print(f"  {k:16s} {v:8.3f}")
        if FINDINGS:
            print("FINDINGS:")
            for sev, title, detail in FINDINGS:
                print(f"  [{sev}] {title}: {detail[:500]}")
        if failed:
            print("FAILED CHECKS:")
            for name, ok, detail in RESULTS:
                if not ok:
                    print(f"  - {name}: {detail[:900]}")
        print("=" * 76)
    return 0 if not any(not ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
