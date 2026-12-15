#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent acceptance verification for agents/analysis_agents.py :: st_event_study (t11).

Run from anywhere:
    python agents/checks/verify_event_agent.py
    python agents/checks/verify_event_agent.py --regression   # also run the two (slow) t7/t8 scripts

It verifies:
  1. contract / registration / docstring / signature / path resolution / no static did_results numbers
  2. default output: 7-field JSON, universe, finite metrics, default numbers vs e_analysis/results/did_results.json
  3. real parameter behavior: equal, window=(0,10) and (-5,20) recomputed independently from
     market.duckdb + e_analysis/data/matched.csv (own numpy/pandas estimator, NOT analysis_agents internals)
  4. error paths: all return JSON {"error": ...} strings and never raise
  5. read-only / no side effects (DB + e_analysis hashes unchanged, cache cleanup)
  6. performance of the default call
  7. TOOLS.md section 3.5 / 7.3 sync (and a check for stale status lines elsewhere)
  8. regression: t7 selfcheck_data_tools.py and t8 verify_data_tools.py still PASS

Only reads the database / e_analysis; writes nothing except Python's normal __pycache__.
Temporary cache files created by the t7/t8 regression scripts are removed at the end.
"""
from __future__ import annotations

import argparse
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
EVENTS_CSV = DATA_DIR / "events.csv"
MATCHED_CSV = DATA_DIR / "matched.csv"
DID_RESULTS = RESULTS_DIR / "did_results.json"
TOOLS_MD = AGENTS_DIR / "TOOLS.md"
SELFCHECK_DATA = HERE / "selfcheck_data_tools.py"
VERIFY_DATA = HERE / "verify_data_tools.py"

sys.path.insert(0, str(PROJECT_ROOT))
import agents  # noqa: E402
from agents import TOOL_REGISTRY  # noqa: E402
from agents import st_event_study as exported_st_event_study  # noqa: E402
import agents.analysis_agents as aa  # noqa: E402

TOOL_NAME = "st_event_study"
RESULTS: list[tuple[str, bool, str]] = []
FINDINGS: list[tuple[str, str, str]] = []
TIMINGS: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _reject_constant(x):
    raise ValueError(f"non-standard JSON numeric constant: {x}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_snapshot(root: Path, *, exclude: tuple[str, ...] = ("__pycache__", "cache")) -> dict:
    out = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(part in rel.split("/") for part in exclude):
            continue
        out[rel] = (p.stat().st_mtime_ns, p.stat().st_size, _sha256(p))
    return out


def call_study(**kwargs) -> dict:
    """Call the registered tool, catching exceptions and validating str/JSON."""
    t0 = time.perf_counter()
    raw = None
    try:
        raw = TOOL_REGISTRY[TOOL_NAME](**kwargs)
        dt = time.perf_counter() - t0
        if not isinstance(raw, str):
            raise TypeError(f"returned {type(raw).__name__}, expected str")
        obj = json.loads(raw, parse_constant=_reject_constant)
        if not isinstance(obj, dict):
            raise ValueError("top-level JSON is not an object")
        return {"ok": True, "obj": obj, "raw": raw, "dt": dt}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "obj": None, "raw": raw, "dt": time.perf_counter() - t0,
                "err": f"{type(exc).__name__}: {exc}"}


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def finding(severity: str, title: str, detail: str) -> None:
    FINDINGS.append((severity, title, detail))
    print(f"[FINDING:{severity}] {title} | {detail}")


def close(a, b, tol: float = 1e-9) -> bool:
    try:
        a = float(a); b = float(b)
    except Exception:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def diff_map(got: dict, expected: dict, tol: float = 1e-9) -> list[tuple]:
    """Compare expected {metric_key: value} with got metrics; return mismatches."""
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
    def part(x: int) -> str:
        return f"m{abs(x)}" if x < 0 else str(x)
    return f"{part(lo)}_p{part(hi)}"


# ---------------------------------------------------------------------------
# Snapshot before doing anything with the agent
# ---------------------------------------------------------------------------
CACHE_DIR = AGENTS_DIR / "cache"
CACHE_BEFORE = {p.name for p in CACHE_DIR.glob("*") if p.is_file()} if CACHE_DIR.exists() else set()
DB_BEFORE = (DB_PATH.stat().st_mtime_ns, DB_PATH.stat().st_size, _sha256(DB_PATH))
E_BEFORE = _dir_snapshot(E_ANALYSIS)
AGENTS_BEFORE = _dir_snapshot(AGENTS_DIR)
E_PYCACHE_BEFORE = (SCRIPTS_DIR / "__pycache__").exists()


# ===========================================================================
# 1. Contract / static checks (no tool call yet, so timing is cold)
# ===========================================================================
def section_contract() -> None:
    print("\n" + "=" * 76 + "\n1. CONTRACT / REGISTRATION / DOCSTRING / SIGNATURE / SOURCE\n" + "=" * 76)
    src = (AGENTS_DIR / "analysis_agents.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    check("contract: agents.analysis_agents.st_event_study exists", hasattr(aa, "st_event_study"), "module attribute")
    check("contract: TOOL_REGISTRY contains callable st_event_study",
          TOOL_NAME in TOOL_REGISTRY and callable(TOOL_REGISTRY[TOOL_NAME]),
          f"registry_size={len(TOOL_REGISTRY)}")
    check("contract: from agents import st_event_study is usable",
          callable(exported_st_event_study) and exported_st_event_study is not None,
          f"type={type(exported_st_event_study).__name__}")
    decos = [ast.unparse(d) for d in funcs["st_event_study"].decorator_list] if "st_event_study" in funcs else []
    check("contract: st_event_study is decorated with @tool", "tool" in decos, f"decorators={decos}")

    fn = TOOL_REGISTRY[TOOL_NAME]
    sig = inspect.signature(fn)
    expected_defaults = {
        "events_file": "e_analysis/data/events.csv",
        "matched_file": "e_analysis/data/matched.csv",
        "window": (-1, 20),
        "weighting": "inv_k",
        "include_did": True,
        "include_volume": True,
    }
    got_defaults = {k: v.default for k, v in sig.parameters.items()}
    check("contract: signature parameter names/defaults match TOOLS.md §3.5",
          got_defaults == expected_defaults, f"got={got_defaults}")

    doc = inspect.getdoc(fn) or ""
    first = doc.splitlines()[0].strip() if doc else ""
    check("contract: docstring has one-sentence purpose + Args + Returns(JSON, error)",
          bool(first and (first.endswith("。") or first.endswith(".")))
          and "Args:" in doc and "Returns:" in doc and "JSON" in doc and '{"error"' in doc,
          f"first={first!r}; has_args={'Args:' in doc}; has_returns={'Returns:' in doc}")

    # source-level: how it obtains the numbers
    reads = re.findall(r"\.read_text\(|\.read_csv\(|pd\.read_json|json\.loads?\(", src)
    did_json_lines = [ln.strip() for ln in src.splitlines() if "did_results.json" in ln]
    did_json_read = [ln for ln in did_json_lines
                     if re.search(r"read_text|read_csv|open\(|json\.load|Path\(", ln)]
    core_calls = [name for name in (
        "load_data", "win_sum", "win_mean", "fit_event_level", "build_long_panel",
        "fit_panel_fe", "event_study_one", "parallel_trend_wald",
    ) if f"de.{name}(" in src]
    check("static: no read of did_results.json for numbers (only source/CSV reads)",
          not did_json_read and ("did_results.json" in src),
          f"did_json_read={did_json_read}; mentions={len(did_json_lines)} (agent_note only); "
          f"read_calls={reads}")
    check("static: reuses did_estimate.py core computation (not a static JSON copy)",
          "exec(compile(source" in src and len(core_calls) >= 6,
          f"exec_did_estimate={'exec(compile(source' in src}; core_calls={core_calls}")
    check("static: loading did_estimate.py is read-only exec (no import side effects / no e_analysis writes)",
          "DID_ESTIMATE_PATH.read_text(encoding=\"utf-8\")" in src
          and "types.ModuleType" in src,
          "source read + compile/exec into fresh module")

    # 7-field & universe inferred from matched.csv (independent)
    matched = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    expected_universe = sorted(set(matched["symbol"].astype(str)) | set(matched["treated_symbol"].astype(str)))
    check("independent expectation: matched.csv has 355 events/923 controls/1039 symbols",
          matched["event_id"].nunique() == 355 and int((matched["is_treated"] == 0).sum()) == 923
          and len(expected_universe) == 1039,
          f"events={matched['event_id'].nunique()} controls={(matched['is_treated']==0).sum()} symbols={len(expected_universe)}")


# ===========================================================================
# 2. Default call: cold timing, warm timing, 7 fields, basic checks
# ===========================================================================
DEFAULT = None
WARM = None


def section_default_call() -> None:
    global DEFAULT, WARM
    print("\n" + "=" * 76 + "\n2. DEFAULT CALL (cold + warm), 7-FIELD, UNIVERSE, FINITENESS\n" + "=" * 76)
    DEFAULT = call_study()
    TIMINGS["default_cold"] = DEFAULT["dt"]
    check("default: returns a JSON object string without error",
          DEFAULT["ok"] and "error" not in DEFAULT["obj"],
          f"dt={DEFAULT['dt']:.3f}s err={DEFAULT.get('err')}")
    WARM = call_study()
    TIMINGS["default_warm"] = WARM["dt"]
    check("default: warm repeated call identical (byte-for-byte)",
          WARM["ok"] and DEFAULT["raw"] == WARM["raw"],
          f"warm_dt={WARM['dt']:.3f}s identical={DEFAULT['raw'] == WARM['raw']}")

    if not DEFAULT["ok"]:
        return
    obj = DEFAULT["obj"]
    expected_keys = {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}
    check("default: exactly the 7 top-level fields",
          set(obj.keys()) == expected_keys, f"keys={sorted(obj.keys())}")
    check("default: agent=st_event_study, as_of=2026-12-11 (today's data end)",
          obj.get("agent") == "st_event_study" and obj.get("as_of") == "2026-12-11",
          f"agent={obj.get('agent')!r} as_of={obj.get('as_of')!r}")
    universe = obj.get("universe")
    matched = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    exp_universe = sorted(set(matched["symbol"].astype(str)) | set(matched["treated_symbol"].astype(str)))
    check("default: universe is sorted list[str] of length 1,039 and equals matched.csv unique symbols",
          isinstance(universe, list) and len(universe) == 1039
          and all(isinstance(x, str) for x in universe) and universe == sorted(universe)
          and universe == exp_universe,
          f"type={type(universe).__name__} n={len(universe) if isinstance(universe,list) else None}")

    metrics = obj.get("metrics")
    bad_nums = []
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                bad_nums.append((k, v, type(v).__name__))
    check("default: metrics is a finite numeric dict (no bool/NaN/inf)",
          isinstance(metrics, dict) and len(metrics) >= 60 and not bad_nums,
          f"n_metrics={len(metrics) if isinstance(metrics,dict) else None}; bad={bad_nums[:5]}")
    conc = obj.get("conclusion")
    risk = obj.get("risk")
    check("default: conclusion/risk non-empty; risk is a list of non-empty strings",
          isinstance(conc, str) and len(conc) > 50 and isinstance(risk, list) and len(risk) >= 6
          and all(isinstance(x, str) and len(x) > 20 for x in risk),
          f"conclusion_len={len(conc) if isinstance(conc,str) else None} risk_n={len(risk) if isinstance(risk,list) else None}")
    check("default: conclusion states matched-sample ATT / not population ATE / no unconditional causality",
          isinstance(conc, str) and "匹配样本内" in conc and "不是总体 ATE" in conc and "不主张无条件因果" in conc,
          "phrases present")
    check("default: conclusion reports default ATT -23.696% and SE/t matching metrics",
          isinstance(conc, str) and "ATT = -23.696%" in conc and "t=-13.81" in conc,
          "conclusion numeric text")
    # narrative risk text still contains a few static default/robustness numbers (not the metrics)
    risk_static_tokens = ["+1.96%", "t=1.65", "6 个缺失", "46 个", "130 个交易日", "EV0306"]
    hard_risk = [s for s in (risk or []) if any(t in s for t in risk_static_tokens)]
    if hard_risk:
        finding("low", "risk 文本硬编码了默认/稳健性上下文数字（不是 metrics）",
                "risk 中仍有静态字面量（如 +1.96%、t=1.65、6 个缺失、46 个、约 130 个交易日、EV0306）；"
                "核心 metrics 均由 did_estimate 重算、随 window/weighting 变化，独立复核通过。"
                "建议改为动态计算/明确标注“默认样本上下文”，避免自定义参数下被误读为当前窗口结果。")
    params = obj.get("params") or {}
    check("default: params input paths resolved relative to Final_Project",
          params.get("events_file") == "e_analysis/data/events.csv"
          and params.get("matched_file") == "e_analysis/data/matched.csv",
          f"events_file={params.get('events_file')!r} matched_file={params.get('matched_file')!r}")
    check("default: params window [-1,20], weighting inv_k, did_window [-1,20], volume_window [0,20], pre [-60,-11]",
          params.get("window") == [-1, 20] and params.get("weighting") == "inv_k"
          and params.get("did_window") == [-1, 20] and params.get("volume_window") == [0, 20]
          and params.get("pre_window") == [-60, -11]
          and params.get("include_did") is True and params.get("include_volume") is True,
          f"window={params.get('window')} did={params.get('did_window')} vol={params.get('volume_window')}")
    check("default: params data_state=真实, is_simulated=false, as_of=2026-12-11",
          params.get("data_state") == "真实" and params.get("is_simulated") is False
          and params.get("as_of") == "2026-12-11",
          "data status fields")


# ===========================================================================
# 3. Independent recomputation (own numpy/pandas estimator, no analysis_agents internals)
# ===========================================================================
TAU = np.arange(-60, 61)
TIDX = {int(t): i for i, t in enumerate(TAU)}


def load_independent_data() -> dict:
    mf = pd.read_csv(MATCHED_CSV, dtype={"symbol": str, "treated_symbol": str})
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    mf = mf.reset_index(drop=True)
    syms = sorted(set(mf["treated_symbol"]) | set(mf["symbol"]))
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        syms_df = pd.DataFrame({"symbol": syms})
        con.register("symdf_t11", syms_df)
        px = con.execute("""
            SELECT p.symbol, p.date, p.adj_close, p.volume, p.amount, p.tradable,
                   f.circulating_a_market_cap AS circ
            FROM prices p
            LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
            WHERE p.symbol IN (SELECT symbol FROM symdf_t11)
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
    VOL = piv("volume").to_numpy(dtype=float)
    TO = piv("turnover").to_numpy(dtype=float)
    TRD = piv("tradable").to_numpy(dtype=float)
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
    ev = pair["event_code"].to_numpy()
    cluster_codes, _ = pd.factorize(pair["treated_symbol"], sort=True)
    ridx = pair["eidx"].to_numpy()[:, None] + TAU[None, :]
    Rmat = R[ridx, pair["col"].to_numpy()[:, None]]
    TRDmat = TRD[ridx, pair["col"].to_numpy()[:, None]]
    VOLmat = VOL[ridx, pair["col"].to_numpy()[:, None]]
    TOmat = TO[ridx, pair["col"].to_numpy()[:, None]]

    # volume/turnover baseline and winsorization exactly per t3 definitions
    pre_slice = slice(TIDX[-60], TIDX[-11] + 1)

    def baseline(mat):
        sub = mat[:, pre_slice]
        tr = TRDmat[:, pre_slice]
        ok = (tr == 1) & np.isfinite(sub) & (sub > 0)
        cnt = ok.sum(axis=1)
        s = np.where(ok, sub, 0.0).sum(axis=1)
        base = np.where(cnt >= 10, s / np.maximum(cnt, 1), np.nan)
        return base, cnt

    vb, _ = baseline(VOLmat)
    tb, _ = baseline(TOmat)
    base_ok_vol = np.isfinite(vb) & (vb > 0)
    base_ok_to = np.isfinite(tb) & (tb > 0)

    def log_ratio(mat, base):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((mat > 0) & np.isfinite(mat) & np.isfinite(base)[:, None] & (base[:, None] > 0),
                            np.log(mat / base[:, None]), np.nan)

    lv_raw = log_ratio(VOLmat, vb)
    lt_raw = log_ratio(TOmat, tb)
    post_idx = slice(TIDX[0], TIDX[60] + 1)
    lv_pool = lv_raw[:, post_idx].ravel()
    lt_pool = lt_raw[:, post_idx].ravel()
    lv_lo, lv_hi = np.percentile(lv_pool[np.isfinite(lv_pool)], [1, 99])
    lt_lo, lt_hi = np.percentile(lt_pool[np.isfinite(lt_pool)], [1, 99])
    LV = np.clip(lv_raw, lv_lo, lv_hi)
    LT = np.clip(lt_raw, lt_lo, lt_hi)
    return {"pair": pair, "is_t": is_t, "ev": ev, "E": E, "Rmat": Rmat,
            "base_ok_vol": base_ok_vol, "base_ok_to": base_ok_to, "LV": LV, "LT": LT,
            "cluster": cluster_codes}


DATA = None


def fit_event_level(y, valid, scheme="inv_k", event_mask=None, K=2):
    pair, is_t, ev, E = DATA["pair"], DATA["is_t"], DATA["ev"], DATA["E"]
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
    s = np.bincount(np.asarray(codes, int), weights=np.where(tv == 1, wv * e / NT, -wv * e / NC), minlength=Gs)
    N = int(m.sum())
    c = (Gs / (Gs - 1.0)) * ((N - 1.0) / (N - K))
    se = math.sqrt(c * float((s * s).sum()))
    return {"coef": float(muT - muC), "se": float(se), "t_stat": float((muT - muC) / se),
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
    pair, is_t, ev, E = DATA["pair"], DATA["is_t"], DATA["ev"], DATA["E"]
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
    cluster = np.repeat(DATA["cluster"], n_tau)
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
    yd = y.copy()
    xd = x.copy()
    for _ in range(1, max_iter + 1):
        yd_old = yd.copy()
        xd_old = xd.copy()
        yd = _demean(yd, w, stock, ns)
        xd = _demean(xd, w, stock, ns)
        yd = _demean(yd, w, date, nd)
        xd = _demean(xd, w, date, nd)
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
    pair = DATA["pair"]
    is_t = p["is_t"]
    n_control_units = int(len(np.unique(p["pair_keep"][~is_t[p["pair_keep"]]])))
    return {"coef": beta, "se": se, "t_stat": beta / se, "n_obs": N,
            "n_events": int(len(np.unique(p["ev_keep"]))), "n_controls": n_control_units,
            "n_symbols": int(len(uniq_cl)), "n_stock_fe": int(stock_c.max()) + 1,
            "n_date_fe": int(date_c.max()) + 1}


def near_raw(scheme: str) -> float:
    vals = []
    for tau in range(-10, -1):  # -10..-2
        y = DATA["Rmat"][:, TIDX[tau]].astype(float)
        f = fit_event_level(y, np.isfinite(y), scheme)
        vals.append(f["coef"])
    return float(np.mean(vals))


def indep_combo(window, weighting: str) -> dict:
    lo, hi = window
    y, valid = win_sum(lo, hi)
    f = fit_event_level(y, valid, weighting)
    fe = fit_event_level(y, valid, "equal")
    yp, validp = win_sum(-60, -11)
    pre = fit_event_level(yp, validp, weighting)
    pre_eq = fit_event_level(yp, validp, "equal")
    lo_d = lo if lo <= -1 else -1
    did = fit_did(lo_d, hi, weighting)
    y_lv, _ = win_mean(0, hi, DATA["LV"])
    valid_lv = DATA["base_ok_vol"] & np.isfinite(y_lv)
    lv = fit_event_level(y_lv, valid_lv, weighting)
    y_lt, _ = win_mean(0, hi, DATA["LT"])
    valid_lt = DATA["base_ok_to"] & np.isfinite(y_lt)
    lt = fit_event_level(y_lt, valid_lt, weighting)
    tag = _tag_for(lo, hi)
    hi_tag = f"0_p{hi}" if hi >= 0 else f"0_m{abs(hi)}"
    out = {
        "att_car_20": f["coef"], "att_car_20_se": f["se"], "att_car_20_t": f["t_stat"],
        "n_events": f["n_events"], "n_controls": f["n_controls"],
        "n_symbols": f["n_symbols"], "n_obs": f["n_obs"],
        "att_car_20_equal": fe["coef"], "att_car_20_equal_se": fe["se"], "att_car_20_equal_t": fe["t_stat"],
        "pre_car_m60_m11": pre["coef"], "pre_car_m60_m11_se": pre["se"],
        "pre_car_m60_m11_t": pre["t_stat"],
        "pre_car_m60_m11_equal": pre_eq["coef"], "pre_car_m60_m11_equal_se": pre_eq["se"],
        "pre_car_m60_m11_equal_t": pre_eq["t_stat"],
        "did_coef": did["coef"], "did_se": did["se"], "did_t": did["t_stat"],
        "did_n_obs": did["n_obs"], "did_n_events": did["n_events"],
        "did_n_controls": did["n_controls"], "did_n_symbols": did["n_symbols"],
        "did_n_stock_fe": did["n_stock_fe"], "did_n_date_fe": did["n_date_fe"],
        "near_pre_mean_ar": near_raw(weighting),
    }
    out[f"att_car_{tag}"] = f["coef"]
    out[f"att_car_{tag}_se"] = f["se"]
    out[f"att_car_{tag}_t"] = f["t_stat"]
    out[f"att_car_{tag}_equal"] = fe["coef"]
    out[f"att_car_{tag}_equal_se"] = fe["se"]
    out[f"att_car_{tag}_equal_t"] = fe["t_stat"]
    for base, obj in (("log_vol", lv), ("log_turn", lt)):
        k = f"{base}_{hi_tag}_{weighting}"
        out[k] = obj["coef"]
        out[k + "_se"] = obj["se"]
        out[k + "_t"] = obj["t_stat"]
        out[k + "_n_events"] = obj["n_events"]
        out[k + "_n_controls"] = obj["n_controls"]
        out[k + "_n_obs"] = obj["n_obs"]
    out["abnormal_log_volume"] = lv["coef"]
    out["abnormal_log_volume_se"] = lv["se"]
    out["abnormal_log_volume_t"] = lv["t_stat"]
    out["abnormal_log_turnover"] = lt["coef"]
    out["abnormal_log_turnover_se"] = lt["se"]
    out["abnormal_log_turnover_t"] = lt["t_stat"]
    return out


COMBOS = {
    "default": {"window": (-1, 20), "weighting": "inv_k"},
    "equal": {"window": (-1, 20), "weighting": "equal"},
    "w0_10": {"window": (0, 10), "weighting": "inv_k"},
    "wm5_20": {"window": (-5, 20), "weighting": "inv_k"},
}
INDEP = {}
CALLS = {}


def section_independent_and_parameters() -> None:
    global DATA, INDEP, CALLS
    print("\n" + "=" * 76 + "\n3. INDEPENDENT RECOMPUTATION (DB + matched.csv) & PARAMETER REALITY\n" + "=" * 76)
    t0 = time.perf_counter()
    DATA = load_independent_data()
    print(f"  independent data loaded in {time.perf_counter()-t0:.2f}s; "
          f"E={DATA['E']} pairs={len(DATA['pair'])}")
    check("independent sample: 355 events / 923 controls / 341 treated-symbol clusters",
          DATA["E"] == 355 and int((~DATA["is_t"]).sum()) == 923
          and len(np.unique(DATA["pair"]["treated_symbol"])) == 341,
          f"E={DATA['E']} controls={(~DATA['is_t']).sum()} clusters={len(np.unique(DATA['pair']['treated_symbol']))}")

    for name, spec in COMBOS.items():
        INDEP[name] = indep_combo(spec["window"], spec["weighting"])
    # Calls (default is already warm; other calls measured for info)
    CALLS["default"] = DEFAULT
    for name in ("equal", "w0_10", "wm5_20"):
        spec = COMBOS[name]
        r = call_study(window=spec["window"], weighting=spec["weighting"])
        CALLS[name] = r
        TIMINGS[name] = r["dt"]
    check("calls: equal / (0,10) / (-5,20) all return JSON without error",
          all(CALLS[n]["ok"] and "error" not in CALLS[n]["obj"] for n in ("equal", "w0_10", "wm5_20")),
          "equal, w0_10, wm5_20")

    # Compare each combo against independent values; default/equal additionally vs did_results
    default_expected = {
        "att_car_20": INDEP["default"]["att_car_20"],
        "att_car_20_se": INDEP["default"]["att_car_20_se"],
        "att_car_20_t": INDEP["default"]["att_car_20_t"],
        "n_events": 355, "n_controls": 923, "n_symbols": 341, "n_obs": 1278,
        "att_car_20_equal": INDEP["default"]["att_car_20_equal"],
        "pre_car_m60_m11": INDEP["default"]["pre_car_m60_m11"],
        "pre_car_m60_m11_se": INDEP["default"]["pre_car_m60_m11_se"],
        "pre_car_m60_m11_t": INDEP["default"]["pre_car_m60_m11_t"],
        "did_coef": INDEP["default"]["did_coef"],
        "did_se": INDEP["default"]["did_se"],
        "did_t": INDEP["default"]["did_t"],
        "did_n_obs": 28110,
        "log_vol_0_p20_inv_k": INDEP["default"]["log_vol_0_p20_inv_k"],
        "log_turn_0_p20_inv_k": INDEP["default"]["log_turn_0_p20_inv_k"],
        "abnormal_log_volume": INDEP["default"]["abnormal_log_volume"],
        "abnormal_log_turnover": INDEP["default"]["abnormal_log_turnover"],
        "near_pre_mean_ar": INDEP["default"]["near_pre_mean_ar"],
    }
    if CALLS["default"]["ok"]:
        dm = diff_map(CALLS["default"]["obj"]["metrics"], default_expected)
        check("default metrics match independent recomputation (att/se/t/n, equal ATT, pre CAR, DID, volume, near drift)",
              not dm, f"mismatches={dm[:6]}")
        check("default n_events=355, n_controls=923, n_symbols=341, n_obs=1278, did_n_obs=28110",
              all(close(CALLS["default"]["obj"]["metrics"].get(k), v, 0)
                  for k, v in {"n_events": 355, "n_controls": 923, "n_symbols": 341,
                               "n_obs": 1278, "did_n_obs": 28110}.items()),
              "sample counts")

    # Compare default/equal with e_analysis/results/did_results.json (full precision)
    did = json.loads(DID_RESULTS.read_text(encoding="utf-8"))
    dm = did["metrics"]

    def ref_map(weighting: str) -> dict:
        if weighting == "inv_k":
            car = dm["car_windows"]["car_m60_m11_pre"]
            didk = dm["did_fe"]["ret_m1_p20_inv_k"]
            volk = dm["volume_turnover"]["log_vol_0_p20_inv_k"]
            turnk = dm["volume_turnover"]["log_turn_0_p20_inv_k"]
            wald = dm["event_study"]["parallel_trend_joint_wald"]
            return {
                "att_car_20": dm["att_car_20"], "att_car_20_se": dm["att_car_20_se"],
                "t_stat": dm["t_stat"], "p_value": dm["p_value"],
                "n_events": dm["n_events"], "n_controls": dm["n_controls"],
                "n_symbols": dm["n_symbols"], "n_obs": dm["n_obs_matched_rows"],
                "att_car_20_equal": dm["att_car_20_equal_weight"]["coef"],
                "att_car_20_equal_se": dm["att_car_20_equal_weight"]["se"],
                "att_car_20_equal_t": dm["att_car_20_equal_weight"]["t_stat"],
                "pre_car_m60_m11": car["coef"], "pre_car_m60_m11_se": car["se"],
                "pre_car_m60_m11_t": car["t_stat"], "pre_car_m60_m11_p": car["p_value"],
                "pre_car_m60_m11_equal": dm["car_windows"]["car_m60_m11_pre_equal"]["coef"],
                "did_coef": didk["coef"], "did_se": didk["se"], "did_t": didk["t_stat"],
                "did_n_obs": didk["n_obs"], "did_n_events": didk["n_events"],
                "did_n_controls": didk["n_controls"], "did_n_symbols": didk["n_symbols"],
                "log_vol_0_p20_inv_k": volk["coef"], "log_vol_0_p20_inv_k_se": volk["se"],
                "log_vol_0_p20_inv_k_t": volk["t_stat"],
                "log_turn_0_p20_inv_k": turnk["coef"], "log_turn_0_p20_inv_k_se": turnk["se"],
                "log_turn_0_p20_inv_k_t": turnk["t_stat"],
                "pre_wald_chi2": wald["wald_chi2"], "pre_wald_df": wald["df"], "pre_wald_p": wald["p_value"],
            }
        else:
            car = dm["car_windows"]["car_m60_m11_pre_equal"]
            didk = dm["did_fe"]["ret_m1_p20_equal"]
            volk = dm["volume_turnover"]["log_vol_0_p20_equal"]
            turnk = dm["volume_turnover"]["log_turn_0_p20_equal"]
            wald = dm["event_study"]["parallel_trend_joint_wald_equal"]
            return {
                "att_car_20": dm["att_car_20_equal_weight"]["coef"],
                "att_car_20_se": dm["att_car_20_equal_weight"]["se"],
                "t_stat": dm["att_car_20_equal_weight"]["t_stat"],
                "p_value": dm["att_car_20_equal_weight"]["p_value"],
                "n_events": dm["n_events"], "n_controls": dm["n_controls"],
                "n_symbols": dm["n_symbols"], "n_obs": dm["n_obs_matched_rows"],
                "att_car_20_equal": dm["att_car_20_equal_weight"]["coef"],
                "att_car_20_equal_se": dm["att_car_20_equal_weight"]["se"],
                "att_car_20_equal_t": dm["att_car_20_equal_weight"]["t_stat"],
                "pre_car_m60_m11": car["coef"], "pre_car_m60_m11_se": car["se"],
                "pre_car_m60_m11_t": car["t_stat"], "pre_car_m60_m11_p": car["p_value"],
                "pre_car_m60_m11_equal": car["coef"],
                "did_coef": didk["coef"], "did_se": didk["se"], "did_t": didk["t_stat"],
                "did_n_obs": didk["n_obs"], "did_n_events": didk["n_events"],
                "did_n_controls": didk["n_controls"], "did_n_symbols": didk["n_symbols"],
                "log_vol_0_p20_equal": volk["coef"], "log_vol_0_p20_equal_se": volk["se"],
                "log_vol_0_p20_equal_t": volk["t_stat"],
                "log_turn_0_p20_equal": turnk["coef"], "log_turn_0_p20_equal_se": turnk["se"],
                "log_turn_0_p20_equal_t": turnk["t_stat"],
                "pre_wald_chi2": wald["wald_chi2"], "pre_wald_df": wald["df"], "pre_wald_p": wald["p_value"],
            }

    if CALLS["default"]["ok"]:
        rmap = ref_map("inv_k")
        dm_ref = diff_map(CALLS["default"]["obj"]["metrics"], rmap)
        check("default metrics match e_analysis/results/did_results.json within 1e-9 (incl. p, pre_wald, volume)",
              not dm_ref, f"mismatches={dm_ref[:6]}")
    if CALLS["equal"]["ok"]:
        rmap_eq = ref_map("equal")
        dm_ref_eq = diff_map(CALLS["equal"]["obj"]["metrics"], rmap_eq)
        check("equal metrics match e_analysis/results/did_results.json equal-weight values within 1e-9",
              not dm_ref_eq, f"mismatches={dm_ref_eq[:6]}")

    # Custom window comparisons (independent)
    def check_combo(name: str, extra: dict | None = None):
        r = CALLS[name]
        if not r["ok"] or "error" in r["obj"]:
            check(f"{name}: call succeeded", False, str(r.get("err") or r["obj"]))
            return
        metrics = r["obj"]["metrics"]
        spec = COMBOS[name]
        lo, hi = spec["window"]
        tag = _tag_for(lo, hi)
        expected = {
            "att_car_20": INDEP[name]["att_car_20"],
            "att_car_20_se": INDEP[name]["att_car_20_se"],
            "att_car_20_t": INDEP[name]["att_car_20_t"],
            "n_events": 355, "n_controls": 923, "n_symbols": 341, "n_obs": 1278,
            "att_car_20_equal": INDEP[name]["att_car_20_equal"],
            "att_car_20_equal_se": INDEP[name]["att_car_20_equal_se"],
            "att_car_20_equal_t": INDEP[name]["att_car_20_equal_t"],
            f"att_car_{tag}": INDEP[name][f"att_car_{tag}"],
            f"att_car_{tag}_se": INDEP[name][f"att_car_{tag}_se"],
            f"att_car_{tag}_t": INDEP[name][f"att_car_{tag}_t"],
            "pre_car_m60_m11": INDEP[name]["pre_car_m60_m11"],
            "pre_car_m60_m11_se": INDEP[name]["pre_car_m60_m11_se"],
            "pre_car_m60_m11_t": INDEP[name]["pre_car_m60_m11_t"],
            "pre_car_m60_m11_equal": INDEP[name]["pre_car_m60_m11_equal"],
            "did_coef": INDEP[name]["did_coef"], "did_se": INDEP[name]["did_se"],
            "did_t": INDEP[name]["did_t"], "did_n_obs": INDEP[name]["did_n_obs"],
            "did_n_events": INDEP[name]["did_n_events"],
            "did_n_controls": INDEP[name]["did_n_controls"],
            "did_n_symbols": INDEP[name]["did_n_symbols"],
            "did_n_stock_fe": INDEP[name]["did_n_stock_fe"],
            "did_n_date_fe": INDEP[name]["did_n_date_fe"],
            "near_pre_mean_ar": INDEP[name]["near_pre_mean_ar"],
            "abnormal_log_volume": INDEP[name]["abnormal_log_volume"],
            "abnormal_log_turnover": INDEP[name]["abnormal_log_turnover"],
        }
        for k, v in INDEP[name].items():
            if k.startswith("log_vol_") or k.startswith("log_turn_"):
                expected[k] = v
        if extra:
            expected.update(extra)
        dm = diff_map(metrics, expected)
        check(f"{name}: requested window/weighting metrics match independent recomputation (incl. DID/volume/pre)",
              not dm, f"window={spec['window']} weighting={spec['weighting']} mismatches={dm[:8]}")

    check_combo("equal")
    # pre-trend joint Wald is fixed by weighting (full [-60,+60] event study); it must not change with window
    wald_ref = dm["event_study"]["parallel_trend_joint_wald"]
    wald_extra = {"pre_wald_chi2": wald_ref["wald_chi2"], "pre_wald_df": wald_ref["df"],
                  "pre_wald_p": wald_ref["p_value"]}
    check_combo("w0_10", extra=wald_extra)
    check_combo("wm5_20", extra=wald_extra)

    # params window not swapped; referential integrity
    for name in ("equal", "w0_10", "wm5_20"):
        r = CALLS[name]
        if not r["ok"]:
            continue
        p = r["obj"]["params"]
        spec = COMBOS[name]
        lo, hi = spec["window"]
        expected_did = [lo if lo <= -1 else -1, hi]
        check(f"{name}: params.window / did_window / volume_window reflect the requested window",
              p.get("window") == [lo, hi] and p.get("weighting") == spec["weighting"]
              and p.get("did_window") == expected_did and p.get("volume_window") == [0, hi]
              and p.get("pre_window") == [-60, -11],
              f"window={p.get('window')} did={p.get('did_window')} vol={p.get('volume_window')}")

    # include flags
    r_no_did = call_study(include_did=False)
    r_no_vol = call_study(include_volume=False)
    CALLS["no_did"] = r_no_did
    CALLS["no_vol"] = r_no_vol
    check("include_did=False: succeeds and returns NO did_* metrics; params.did_window is null",
          r_no_did["ok"] and "error" not in r_no_did["obj"]
          and not any(k.startswith("did_") for k in r_no_did["obj"].get("metrics", {}))
          and r_no_did["obj"].get("params", {}).get("did_window") is None,
          f"n_did_keys={sum(k.startswith('did_') for k in r_no_did['obj'].get('metrics', {}))}")
    check("include_volume=False: succeeds and returns NO log_vol/log_turn/abnormal_log metrics; params.volume_window is null",
          r_no_vol["ok"] and "error" not in r_no_vol["obj"]
          and not any(k.startswith(("log_vol_", "log_turn_", "abnormal_log_")) for k in r_no_vol["obj"].get("metrics", {}))
          and r_no_vol["obj"].get("params", {}).get("volume_window") is None,
          f"n_vol_keys={sum(k.startswith(('log_vol_','log_turn_','abnormal_log_')) for k in r_no_vol['obj'].get('metrics', {}))}")
    # hi=3 boundary: volume requires 5 days; include_volume=False should succeed
    r_short_err = call_study(window=(0, 3), include_volume=True)
    r_short_ok = call_study(window=(0, 3), include_volume=False)
    check("window=(0,3): include_volume=True errors; include_volume=False succeeds",
          r_short_err["ok"] and "error" in r_short_err["obj"]
          and r_short_ok["ok"] and "error" not in r_short_ok["obj"],
          f"err={r_short_err['obj'].get('error') if r_short_err['ok'] else r_short_err.get('err')}")

    # absolute paths still work (input resolution)
    r_abs = call_study(events_file=str(EVENTS_CSV.resolve()), matched_file=str(MATCHED_CSV.resolve()))
    check("absolute events_file/matched_file paths accepted and produce the same metrics",
          r_abs["ok"] and "error" not in r_abs["obj"]
          and r_abs["obj"]["metrics"] == CALLS["default"]["obj"]["metrics"],
          f"params paths={r_abs['obj'].get('params', {}).get('events_file')!r}/"
          f"{r_abs['obj'].get('params', {}).get('matched_file')!r}")


# ===========================================================================
# 4. Error handling
# ===========================================================================
def expect_error(label: str, **kwargs) -> bool:
    r = call_study(**kwargs)
    if not r["ok"]:
        return False
    o = r["obj"]
    return "error" in o and isinstance(o["error"], str) and len(o["error"]) > 0


def section_errors() -> None:
    print("\n" + "=" * 76 + "\n4. ERROR HANDLING (must return JSON {'error': ...}, never raise)\n" + "=" * 76)
    cases = {
        "invalid weighting": [
            {"weighting": "bad"}, {"weighting": ""}, {"weighting": None},
            {"weighting": 1}, {"weighting": "EQUAL"},
        ],
        "invalid window format": [
            {"window": "(-1,20)"}, {"window": (-1,)}, {"window": (-1, 20, 30)},
            {"window": (-1.5, 20)}, {"window": (True, 20)}, {"window": None},
            {"window": (-1.0, 20.0)},
        ],
        "window lo>hi / out of range / missing 0": [
            {"window": (20, -1)}, {"window": (-61, 20)}, {"window": (-1, 61)},
            {"window": (1, 20)}, {"window": (-20, -1)}, {"window": (0, 61)},
        ],
        "invalid include flags": [
            {"include_did": "true"}, {"include_did": 1}, {"include_did": None},
            {"include_volume": "false"}, {"include_volume": 0}, {"include_volume": None},
        ],
    }
    for group, items in cases.items():
        failures = []
        for kw in items:
            if not expect_error("", **kw):
                r = call_study(**kw)
                failures.append((kw, r.get("err"), r["obj"].get("error") if r["ok"] else None,
                                 list(r["obj"].keys()) if r["ok"] and r["obj"] else None))
        check(f"errors: {group} ({len(items)} cases) -> error JSON", not failures, f"failures={failures}")

    failures = []
    for kw in [
        {"events_file": "e_analysis/data/__no_such_events__.csv"},
        {"matched_file": "e_analysis/data/__no_such_matched__.csv"},
        {"events_file": "e_analysis/data"},
    ]:
        if not expect_error("", **kw):
            failures.append(kw)
    check("errors: non-existent / directory input files -> error JSON", not failures, f"failures={failures}")

    # temp CSV based cases
    with tempfile.TemporaryDirectory(prefix="t11_event_verify_") as td:
        td = Path(td)
        ev = pd.read_csv(EVENTS_CSV, dtype={"event_date": str, "symbol": str})
        mf = pd.read_csv(MATCHED_CSV, dtype={"event_date": str, "symbol": str, "treated_symbol": str})
        # missing columns
        ev.drop(columns=["event_date"]).to_csv(td / "events_no_date.csv", index=False)
        mf.drop(columns=["industry"]).to_csv(td / "matched_no_industry.csv", index=False)
        # zero-row / zero-byte files
        ev.iloc[0:0].to_csv(td / "events_empty_rows.csv", index=False)
        mf.iloc[0:0].to_csv(td / "matched_empty_rows.csv", index=False)
        (td / "events_zero_bytes.csv").write_text("", encoding="utf-8")
        # mismatch: drop an event that matched.csv needs (EV0002)
        ev[ev["event_id"] != "EV0002"].to_csv(td / "events_missing_ev0002.csv", index=False)
        # mismatch: alter one matched event_date
        mf2 = mf.copy()
        mf2.loc[mf2["event_id"] == "EV0002", "event_date"] = "1900-01-01"
        mf2.to_csv(td / "matched_bad_date.csv", index=False)

        temp_cases = [
            ("events missing event_date", {"events_file": str(td / "events_no_date.csv")}),
            ("matched missing industry", {"matched_file": str(td / "matched_no_industry.csv")}),
            ("empty events (header only)", {"events_file": str(td / "events_empty_rows.csv")}),
            ("empty matched (header only)", {"matched_file": str(td / "matched_empty_rows.csv")}),
            ("empty events (0 bytes)", {"events_file": str(td / "events_zero_bytes.csv")}),
            ("events/matched mismatch: event missing from events", {"events_file": str(td / "events_missing_ev0002.csv")}),
            ("events/matched mismatch: event_date differs", {"matched_file": str(td / "matched_bad_date.csv")}),
        ]
        failures = []
        for label, kw in temp_cases:
            if not expect_error("", **kw):
                failures.append((label, kw))
        check(f"errors: missing columns / empty files / events-matched mismatch ({len(temp_cases)} cases) -> error JSON",
              not failures, f"failures={failures}")

    # DB not found through MARKET_DB (restore environment afterwards)
    old_env = os.environ.get("MARKET_DB")
    try:
        os.environ["MARKET_DB"] = str(Path(tempfile.gettempdir()) / "__t11_no_such_market__.duckdb")
        ok_db_err = expect_error("", events_file=str(EVENTS_CSV), matched_file=str(MATCHED_CSV))
        r_db = call_study()
        detail = r_db["obj"].get("error") if r_db["ok"] and r_db["obj"] else r_db.get("err")
    finally:
        if old_env is None:
            os.environ.pop("MARKET_DB", None)
        else:
            os.environ["MARKET_DB"] = old_env
    check("errors: MARKET_DB pointing to a non-existent DB -> error JSON (no exception)",
          ok_db_err, f"error={detail}")
    # after restoring env, the real DB still works (sanity)
    r_after = call_study()
    check("errors: after restoring MARKET_DB, default call still succeeds", r_after["ok"] and "error" not in r_after["obj"],
          "default call after env restore")


# ===========================================================================
# 5. TOOLS.md sync, read-only, regression
# ===========================================================================
def section_docs() -> None:
    print("\n" + "=" * 76 + "\n7. TOOLS.md §3.5 / §7.3 SYNC\n" + "=" * 76)
    text = TOOLS_MD.read_text(encoding="utf-8")
    sec35 = text.split("### 3.5", 1)[1].split("### 3.6", 1)[0] if "### 3.5" in text else ""
    sec73 = text.split("### 7.3", 1)[1].split("### 7.4", 1)[0] if "### 7.3" in text else ""
    check("TOOLS §3.5: signature and defaults match implementation",
          'st_event_study(events_file: str = "e_analysis/data/events.csv", matched_file: str = "e_analysis/data/matched.csv", '
          'window: tuple[int, int] = (-1, 20), weighting: str = "inv_k", include_did: bool = True, '
          'include_volume: bool = True) -> str' in sec35,
          "signature line")
    check("TOOLS §3.5: status marked implemented/@tool (t10) and self-check 9/9 (t12) mentioned",
          "已封装 @tool（t10）" in sec35 and "selfcheck_e_agent.py" in sec35
          and ("9/9 PASS" in sec35 or "8/8 PASS" in sec35),
          "status text")
    check("TOOLS §7.3: st_event_study marked done (t10), references analysis_agents/export/7 fields",
          "st_event_study" in sec73 and "已完成（t10）" in sec73 and "analysis_agents.py" in sec73
          and "TOOL_REGISTRY" in sec73 and "7 字段" in sec73,
          "§7.3 status")

    # stale status lines elsewhere in TOOLS (documentation consistency, not implementation)
    stale = []
    for ln in text.splitlines():
        if ("st_event_study" in ln and ("待封装" in ln or "均未完成" in ln or "还没有任何一个分析 Agent" in ln
                                        or "没有任何一个分析 Agent" in ln or "目前只有" in ln)):
            stale.append(ln.strip())
    # broader lines that assert no analysis agent is packaged
    for ln in text.splitlines():
        if ("还没有任何一个分析 Agent" in ln or "均未完成" in ln) and ln.strip() not in stale:
            stale.append(ln.strip())
    print(f"  stale status lines found: {len(stale)}")
    for s in stale[:8]:
        print("    - " + s[:220])
    if stale:
        finding("low", "TOOLS.md 其他章节仍写 st_event_study/@tool 未完成（与 §3.5/§7.3 已封装状态不一致）",
                f"共 {len(stale)} 行过时状态。建议 t6/t10 文档维护同步更新（如 §0.3、§3 开头、§3.1 表、§5 验收表）。"
                "§3.5/§7.3 本身已同步，t11 要求的两个章节通过。")


def section_readonly_finalize(regression_ok: bool | None = None) -> None:
    print("\n" + "=" * 76 + "\n5/6/8. QC: read-only, side effects, regression\n" + "=" * 76)
    # regression
    if regression_ok is not None:
        check("regression: t7 selfcheck and t8 verify_data_tools script both still PASS", regression_ok,
              "see regression section above/output")
    # DB and e_analysis
    db_after = (DB_PATH.stat().st_mtime_ns, DB_PATH.stat().st_size, _sha256(DB_PATH))
    check("read-only: market.duckdb size/mtime/sha256 unchanged",
          db_after == DB_BEFORE,
          f"sha_same={db_after[2] == DB_BEFORE[2]} mtime_same={db_after[0] == DB_BEFORE[0]}")
    e_after = _dir_snapshot(E_ANALYSIS)
    check("read-only: every e_analysis file hash/mtime unchanged (no modifications, no new files)",
          e_after == E_BEFORE,
          f"files={len(e_after)} new={sorted(set(e_after)-set(E_BEFORE))[:5]} "
          f"changed={sorted(k for k in set(e_after)&set(E_BEFORE) if e_after[k]!=E_BEFORE[k])[:5]}")
    e_pycache_after = (SCRIPTS_DIR / "__pycache__").exists()
    check("read-only: no e_analysis/scripts/__pycache__ created by exec-loading did_estimate.py",
          e_pycache_after == E_PYCACHE_BEFORE, f"before={E_PYCACHE_BEFORE} after={e_pycache_after}")
    agents_after = _dir_snapshot(AGENTS_DIR)
    check("agents/: no source/TOOLS/t10 files created or changed by tool calls (excluding __pycache__/cache)",
          agents_after == AGENTS_BEFORE,
          f"new={sorted(set(agents_after)-set(AGENTS_BEFORE))[:5]} "
          f"changed={sorted(k for k in set(agents_after)&set(AGENTS_BEFORE) if agents_after[k]!=AGENTS_BEFORE[k])[:5]}")
    # cache cleanup (files created by regressions/tool; tool itself writes none)
    cleanup_cache()
    cache_after = {p.name for p in CACHE_DIR.glob("*") if p.is_file()} if CACHE_DIR.exists() else set()
    check("agents/cache is empty after verification (no leftover cache files)", not cache_after,
          f"cache_files={sorted(cache_after)[:10]}")


def run_regression() -> bool:
    print("\n" + "=" * 76 + "\n8. REGRESSION: t7 selfcheck + t8 verify script\n" + "=" * 76)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    results = {}
    for name, script in (("verify_data_tools.py (t8)", VERIFY_DATA), ("selfcheck_data_tools.py (t7)", SELFCHECK_DATA)):
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, str(script)], cwd=str(PROJECT_ROOT),
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=1200)
        out = (p.stdout or "") + (p.stderr or "")
        # The t8 verify script runs selfcheck as a subprocess and prints its 25-check summary
        # first; the script's own final summary (84 checks) is the LAST SUMMARY line.
        matches = re.findall(r"SUMMARY:\s*(\d+)\s*PASS\s*/\s*(\d+)\s*FAIL\s*/\s*(\d+)\s*checks", out)
        m = matches[-1] if matches else None
        pass_n = int(m[0]) if m else None
        fail_n = int(m[1]) if m else None
        print(f"  {name}: exit={p.returncode} dt={time.perf_counter()-t0:.1f}s "
              f"summary={'SUMMARY: %s PASS / %s FAIL / %s checks' % m if m else 'NOT FOUND'}")
        if p.returncode != 0 or fail_n != 0:
            for ln in out.splitlines():
                if "FAIL" in ln or "Traceback" in ln or "Error" in ln:
                    print("    " + ln[:240])
        results[name] = (p.returncode, pass_n, fail_n)
    ok = all(rc == 0 and f == 0 for (rc, _, f) in results.values())
    return ok


# ===========================================================================
# 9. Main
# ===========================================================================
CACHE_REMOVED: list[str] = []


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
    CACHE_REMOVED.extend(removed)
    return removed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regression", action="store_true",
                        help="also run selfcheck_data_tools.py and verify_data_tools.py (slow, ~3-5 min)")
    args = parser.parse_args()
    try:
        print("=" * 76)
        print("Independent acceptance verification: agents.analysis_agents.st_event_study (t11)")
        print("DB:", DB_PATH)
        print("CWD:", Path.cwd())
        print("=" * 76)
        section_contract()
        section_default_call()
        section_independent_and_parameters()
        section_errors()
        section_docs()
        reg_ok = None
        if args.regression:
            reg_ok = run_regression()
        section_readonly_finalize(reg_ok)
    except Exception:
        traceback.print_exc()
        RESULTS.append(("verification script completed without unexpected exception", False,
                        traceback.format_exc()[:800]))
    finally:
        removed = cleanup_cache()
        print("\n" + "=" * 76)
        passed = sum(1 for _, ok, _ in RESULTS if ok)
        failed = len(RESULTS) - passed
        print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
        print("Timings (seconds):")
        for k, v in TIMINGS.items():
            print(f"  {k:22s} {v:8.3f}")
        if FINDINGS:
            print("FINDINGS:")
            for sev, title, detail in FINDINGS:
                print(f"  [{sev}] {title}: {detail[:500]}")
        print(f"Cache files created during this run and removed: {CACHE_REMOVED}")
        if failed:
            print("FAILED CHECKS:")
            for name, ok, detail in RESULTS:
                if not ok:
                    print(f"  - {name}: {detail[:800]}")
        print("=" * 76)
    return 0 if not any(not ok for _, ok, _ in RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
