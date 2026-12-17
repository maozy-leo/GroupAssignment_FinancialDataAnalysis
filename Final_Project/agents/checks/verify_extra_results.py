#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t33 independent review: t31/t32 supplementary event results and report.

Independent recomputation uses market.duckdb + extra_events_*.csv +
extra_matched_*.csv with a local event-level estimator (no import/call of
extra_estimate.py, extra_common.py, or did_estimate.py).  It checks the JSON
contract, counts/coverage/seed, report disclosures, file references and
read-only state.

Run from the latest Final_Project (or anywhere):
    $env:MARKET_DB='C:\\...\\market.duckdb'
    python agents/checks/verify_extra_results.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DB = Path(os.environ.get("MARKET_DB", str(WORKSPACE_ROOT / "market.duckdb")))
E = PROJECT_ROOT / "e_analysis"
DATA = E / "data"
RESULTS_DIR = E / "results"
REPORTS = E / "reports"
SCRIPTS = E / "scripts"
FIGURES = E / "figures"
TOOLS = PROJECT_ROOT / "agents" / "TOOLS.md"
RESULTS = RESULTS_DIR / "extra_results.json"
TABLE = RESULTS_DIR / "extra_table.csv"
CAR = RESULTS_DIR / "extra_car_by_event.csv"
COEFS = RESULTS_DIR / "extra_event_study_coefs.csv"
ROBUST = RESULTS_DIR / "extra_robustness.csv"
REPORT = REPORTS / "E_报告_补充事件.md"
README = E / "README.md"
EVENTS_SUMMARY = DATA / "extra_events_summary.json"
EXTRA_SUMMARY = DATA / "extra_summary.json"
DATA_VERIFY = REPORTS / "extra_verification.md"
SEED_SRC = SCRIPTS / "extra_common.py"

GROUPS = ["suspend_resume", "limit_up", "limit_down", "extreme_move_pos", "extreme_move_neg"]
LABEL = {"suspend_resume": "停牌复牌", "limit_up": "涨停", "limit_down": "跌停",
         "extreme_move_pos": "极端上涨", "extreme_move_neg": "极端下跌"}
# key independent estimates: group -> list of (label, window, expected metric prefix)
KEY_RET = {
    "suspend_resume": [("[0,+5]", (0, 5), "att_car_0_p5"), ("[0,+20]", (0, 20), "att_car_0_p20")],
    "limit_up": [("[0,+5]", (0, 5), "att_car_0_p5"), ("[0,+20]", (0, 20), "att_car_0_p20")],
    "limit_down": [("[0,+5]", (0, 5), "att_car_0_p5"), ("[0,+20]", (0, 20), "att_car_0_p20")],
    "extreme_move_pos": [("[1,+20]", (1, 20), "att_car_1_p20"), ("[0,+5]", (0, 5), "att_car_0_p5")],
    "extreme_move_neg": [("[0,+20]", (0, 20), "att_car_0_p20"), ("[0,+5]", (0, 5), "att_car_0_p5")],
}
KEY_VOL = ["log_vol_0_p20", "log_turn_0_p20"]
TAU = np.arange(-60, 61, dtype=int)
TIDX = {int(t): i for i, t in enumerate(TAU)}
MIN_BASE_DAYS = 10
MIN_LEVEL_DAYS = 5
WINSOR_Q = (0.01, 0.99)

CHECKS: list[tuple[str, bool, str]] = []
FINDINGS: list[tuple[str, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    CHECKS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def finding(sev: str, title: str, detail: str) -> None:
    FINDINGS.append((sev, title, detail))
    print(f"[FINDING:{sev}] {title} | {detail}")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def snap(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size, sha(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def extract_extra_refs(text: str) -> list[str]:
    """Extract concrete extra_* file paths / wildcard references (not bare group names)."""
    out = set()
    for m in re.finditer(r"[A-Za-z0-9_./*-]*extra_[A-Za-z0-9_./*-]+", text):
        s = m.group(0)
        if "/" not in s and "*" not in s and not re.search(r"\.(py|csv|json|md|png)$", s):
            continue
        out.add(s)
    return sorted(out)


def extra_ref_exists(ref: str) -> bool:
    """Resolve a README/TOOLS extra_* reference by new layout / basename / wildcard."""
    if ref.startswith("e_analysis/"):
        p = PROJECT_ROOT / ref
        if "*" in ref:
            return bool(list(E.rglob(Path(ref).name)))
        return p.exists()
    if ref.startswith("agents/"):
        return (PROJECT_ROOT / ref).exists()
    if ref.split("/")[0] in ("scripts", "data", "results", "reports", "figures"):
        p = E / ref
        if "*" in ref:
            return bool(list(p.parent.glob(p.name)))
        return p.exists()
    # bare filename or bare wildcard: resolve anywhere under e_analysis
    if "*" in ref:
        return bool(list(E.rglob(ref)))
    return any(E.rglob(ref))


def finite_numbers(obj, path=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += finite_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += finite_numbers(v, f"{path}[{i}]")
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            bad.append((path, obj))
    return bad


def check_contract() -> dict:
    print("\n" + "=" * 76 + "\n1. CONTRACT / FILES / README\n" + "=" * 76)
    d = json.loads(RESULTS.read_text(encoding="utf-8"))
    check("extra_results.json has exactly 7 fields",
          set(d) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"},
          f"keys={sorted(d)}")
    check("agent=extra_event_study; as_of=2026-12-11; universe=list[str] of 5232 sorted symbols",
          d.get("agent") == "extra_event_study" and d.get("as_of") == "2026-12-11"
          and isinstance(d.get("universe"), list) and len(d["universe"]) == 5232
          and all(isinstance(x, str) for x in d["universe"])
          and d["universe"] == sorted(d["universe"]),
          f"agent={d.get('agent')} as_of={d.get('as_of')} n={len(d.get('universe', []))}")
    badnum = finite_numbers(d.get("metrics", {}))
    check("all metrics numeric values are finite (no NaN/inf; bool excluded)", not badnum,
          f"bad={badnum[:5]}")
    check("metrics has all 5 event groups with [0,+5] and [0,+20] main windows",
          set(d["metrics"]) == set(GROUPS)
          and all(all(k in d["metrics"][g] for k in
                      ("att_car_0_p5", "att_car_0_p5_se", "att_car_0_p5_t", "att_car_0_p5_p",
                       "att_car_0_p20", "att_car_0_p20_se", "att_car_0_p20_t", "att_car_0_p20_p"))
                  for g in GROUPS),
          "5 groups; main windows")
    check("deliverables exist: table(105), car(18175), coefs(605), robustness(80), report, figures, data/events/matched",
          TABLE.exists() and len(pd.read_csv(TABLE)) == 105
          and CAR.exists() and len(pd.read_csv(CAR)) == 18175
          and COEFS.exists() and len(pd.read_csv(COEFS)) == 605
          and ROBUST.exists() and len(pd.read_csv(ROBUST)) == 80
          and REPORT.exists() and REPORT.stat().st_size > 10000
          and (FIGURES / "extra_att_windows.png").exists()
          and (FIGURES / "extra_event_study.png").exists()
          and all((DATA / f"extra_events_{g}.csv").exists() for g in GROUPS)
          and all((DATA / f"extra_matched_{g}.csv").exists() for g in GROUPS),
          f"table={len(pd.read_csv(TABLE)) if TABLE.exists() else 0} car={len(pd.read_csv(CAR)) if CAR.exists() else 0} "
          f"coefs={len(pd.read_csv(COEFS)) if COEFS.exists() else 0} rob={len(pd.read_csv(ROBUST)) if ROBUST.exists() else 0}")
    # t34 README/TOOLS indexing: counts + every extra_* path reference must resolve.
    readme = README.read_text(encoding="utf-8") if README.exists() else ""
    tools = TOOLS.read_text(encoding="utf-8") if TOOLS.exists() else ""
    actual_counts = {d: len([p for p in (E / d).iterdir() if p.is_file()])
                     for d in ("scripts", "data", "results", "reports", "figures")}
    expected_counts = {"scripts": 29, "data": 40, "results": 27, "reports": 11, "figures": 7}
    count_terms = ("29 个 .py", "40 个文件", "27 个文件", "11 个 .md", "7 个 PNG")
    check("README counts match actual: scripts 29/data 40/results 27/reports 11/figures 7",
          actual_counts == expected_counts and all(t in readme for t in count_terms),
          f"actual={actual_counts} terms={[t for t in count_terms if t not in readme]}")
    readme_refs = extract_extra_refs(readme)
    bad_readme = [r for r in readme_refs if not extra_ref_exists(r)]
    check("README: every extra_* path/file/wildcard reference resolves to an existing file (no zero-ref requirement)",
          bool(readme_refs) and not bad_readme,
          f"refs={len(readme_refs)} unresolved={bad_readme}")
    if bad_readme:
        finding("low", "README 的 extra_* 路径引用存在无法解析项",
                f"unresolved={bad_readme}; 需 owner 修正 README 路径。")
    tools_sec = tools.split("#### 3.6.2", 1)[1].split("### 3.7", 1)[0] if "#### 3.6.2" in tools else ""
    check("TOOLS §3.6.2 + README state supplementary 5 are registered @tool, registry 24, E analysis Agents 7; no old '仅 ST 两类事件'",
          "5 个已注册 @tool" in tools_sec
          and "5 个均为注册 `@tool`" in tools_sec
          and "TOOL_REGISTRY` 当前 **24 项**" in tools_sec
          and "7 分析 Agent" in tools_sec
          and "E 分析 Agent 共 7 个" in tools_sec
          and "TOOL_REGISTRY=24" in readme and "7 分析 Agent" in readme
          and "5 个已注册 @tool" in readme
          and "仅 ST 两类事件" not in tools and "仅 ST 两类事件" not in readme,
          "3.6.2/README positioning")
    tools_refs = extract_extra_refs(tools)
    bad_tools = [r for r in tools_refs if not extra_ref_exists(r)]
    check("TOOLS: every extra_* path/file/wildcard reference resolves to an existing file",
          bool(tools_refs) and not bad_tools, f"refs={len(tools_refs)} unresolved={bad_tools}")
    if bad_tools:
        finding("low", "TOOLS 的 extra_* 路径引用存在无法解析项",
                f"unresolved={bad_tools}; 需 owner 修正 TOOLS 路径。")
    legacy = sorted(set(r for r in readme_refs + tools_refs if r == "e_analysis/extra_*"))
    if legacy:
        finding("low", "README/TOOLS 仍有泛称 `e_analysis/extra_*`（按递归 wildcard 可解析；非具体旧文件路径）",
                "README/TOOLS 各出现 1 次；t34 的“无旧扁平 e_analysis/extra_*”若指具体文件则成立，但字面 glob 不在 e_analysis 根。"
                "建议后续改为 `e_analysis/{scripts,data,results,reports,figures}/extra_*` 或具体清单；不影响索引与结果。")
    # Report structure and required disclosures.
    rep = REPORT.read_text(encoding="utf-8")
    headings = ["## 1 摘要", "## 2 数据与事件定义", "## 3 方法", "## 4 主结果",
                "## 5 方向/异质性与稳健性", "## 6 识别与局限", "## 7 与 ST 主研究的关系", "## 8 可复算"]
    disclosure_terms = [
        "T 日机械效应", "机械截断", "内生", "不能", "因果", "[1,+20]", "预趋势",
        "安慰剂", "严格 k=3", "剔除 T 日", "SMD", "10.80%", "25.33%", "5000",
        "覆盖",
    ]
    missing = [h for h in headings if h not in rep]
    missing_terms = [t for t in disclosure_terms if t not in rep]
    check("E_报告_补充事件.md has all 8 sections and required caveats (mechanical, endogeneity/non-causal, [1,+20], pre-trend, placebo, strict k=3, exclusion, SMD, coverage 10.80%/25.33%, 5000 subsample)",
          not missing and not missing_terms, f"missing_sections={missing} missing_terms={missing_terms}")
    # conclusion / risk consistency and non-causal language.
    concl = d.get("conclusion", "")
    risk = d.get("risk", [])
    concl_has = all(s in concl for s in ("+6.445%", "+10.852%", "-8.891%", "+11.704%", "-8.494%"))
    check("conclusion matches the five main [0,+5] point estimates and 5-group structure",
          isinstance(concl, str) and len(concl) > 200 and concl_has, "conclusion numbers")
    check("risk list (>=5) explicitly treats events as endogenous/technical and matching/SMD/coverage limits",
          isinstance(risk, list) and len(risk) >= 5
          and any("内生" in x or "技术性" in x for x in risk)
          and any("SMD" in x for x in risk) and any("覆盖" in x for x in risk),
          f"risk_n={len(risk)}")
    check("no causal overclaim in report: explicit non-causal/identification stance plus '不能' caveats",
          "不能" in rep and ("非因果" in rep or "不能写成无条件因果" in rep or "识别立场" in rep),
          "non-causal language")
    return d


def load_group(group: str, calendar: list[pd.Timestamp], d2i: dict) -> dict:
    mf = pd.read_csv(DATA / f"extra_matched_{group}.csv")
    ev = pd.read_csv(DATA / f"extra_events_{group}.csv")
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    mf["treated_symbol"] = mf["treated_symbol"].astype(str)
    mf["symbol"] = mf["symbol"].astype(str)
    ev["event_id"] = ev["event_id"].astype(str)
    symbols = sorted(set(mf["treated_symbol"]) | set(mf["symbol"]))
    symdf = pd.DataFrame({"symbol": symbols})
    con = duckdb.connect(str(DB), read_only=True)
    try:
        con.register("symdf", symdf)
        px = con.execute(
            """
            SELECT p.symbol, p.date, p.adj_close, p.volume, p.amount, p.tradable,
                   f.circulating_a_market_cap AS circ
            FROM prices p
            LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
            WHERE p.symbol IN (SELECT symbol FROM symdf)
            ORDER BY p.symbol, p.date
            """
        ).fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    susp = px["tradable"].to_numpy() == False  # noqa: E712
    px.loc[susp, "ret"] = 0.0
    px["turnover"] = px["amount"] / px["circ"]
    pivot = lambda col: px.pivot(index="date", columns="symbol", values=col).reindex(index=calendar, columns=symbols)
    R = pivot("ret").to_numpy(dtype=float)
    VOL = pivot("volume").to_numpy(dtype=float)
    TO = pivot("turnover").to_numpy(dtype=float)
    TRD = pivot("tradable").to_numpy(dtype=float)
    sym2col = {s: i for i, s in enumerate(symbols)}
    mf["eidx"] = mf["event_date"].map(d2i)
    if mf["eidx"].isna().any():
        raise ValueError(f"{group}: event_date not in calendar")
    mf["eidx"] = mf["eidx"].astype(int)
    pair = mf.reset_index(drop=True).copy()
    pair["k"] = pair["n_controls_in_set"].astype(int)
    pair["col"] = pair["symbol"].map(sym2col).astype(int)
    ids = sorted(pair["event_id"].unique())
    ev_code = {e: i for i, e in enumerate(ids)}
    pair["event_code"] = pair["event_id"].map(ev_code).astype(int)
    is_t = pair["is_treated"].to_numpy() == 1
    row_idx = pair["eidx"].to_numpy()[:, None] + TAU[None, :]
    col_idx = pair["col"].to_numpy()[:, None]
    if row_idx.min() < 0 or row_idx.max() >= len(calendar):
        raise ValueError(f"{group}: event window out of data range")
    R = R[row_idx, col_idx]
    VOL = VOL[row_idx, col_idx]
    TO = TO[row_idx, col_idx]
    TRD = TRD[row_idx, col_idx]
    pre = slice(0, TIDX[-11] + 1)

    def baseline(mat, require_positive):
        sub = mat[:, pre]
        tr = TRD[:, pre]
        ok = (tr == 1) & np.isfinite(sub)
        if require_positive:
            ok &= sub > 0
        cnt = ok.sum(axis=1)
        s = np.where(ok, sub, 0.0).sum(axis=1)
        base = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        base = np.where(cnt >= MIN_BASE_DAYS, base, np.nan)
        return base, cnt

    vol_base, _ = baseline(VOL, True)
    to_base, _ = baseline(TO, True)
    base_ok_vol = np.isfinite(vol_base) & (vol_base > 0)
    base_ok_to = np.isfinite(to_base) & (to_base > 0)
    LV = np.where((VOL > 0) & np.isfinite(VOL) & np.isfinite(vol_base)[:, None] & (vol_base[:, None] > 0),
                  np.log(VOL / vol_base[:, None]), np.nan)
    LT = np.where((TO > 0) & np.isfinite(TO) & np.isfinite(to_base)[:, None] & (to_base[:, None] > 0),
                  np.log(TO / to_base[:, None]), np.nan)
    post_idx = slice(TIDX[0], TIDX[60] + 1)
    lv_pool = LV[:, post_idx].ravel()
    lt_pool = LT[:, post_idx].ravel()
    lv_lo, lv_hi = np.nanpercentile(lv_pool, np.array(WINSOR_Q) * 100)
    lt_lo, lt_hi = np.nanpercentile(lt_pool, np.array(WINSOR_Q) * 100)
    LVw = np.clip(LV, lv_lo, lv_hi)
    LTw = np.clip(LT, lt_lo, lt_hi)
    return {"pair": pair, "is_t": is_t, "R": R, "LVw": LVw, "LTw": LTw,
            "base_ok_vol": base_ok_vol, "base_ok_to": base_ok_to,
            "E": len(ids), "ev": ev}


def win_sum(arr, lo, hi):
    sub = arr[:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    return np.where(fin, sub, 0.0).sum(axis=1), fin.sum(axis=1)


def win_mean(arr, lo, hi):
    sub = arr[:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    s = np.where(fin, sub, 0.0).sum(axis=1)
    return np.where(cnt >= MIN_LEVEL_DAYS, s / np.maximum(cnt, 1), np.nan), cnt


def fit_event(pair, y, valid):
    ev = pair["event_code"].to_numpy()
    is_t = pair["is_treated"].to_numpy() == 1
    E = int(ev.max()) + 1
    ok = valid & np.isfinite(y)
    treated_ok = np.zeros(E, dtype=bool)
    treated_ok[ev[is_t & ok]] = True
    ctrl_ok = (~is_t) & ok
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    include = np.where(is_t, ok & treated_ok[ev], ok & treated_ok[ev] & (k_valid[ev] > 0))
    w = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    m = include
    yv = y[m].astype(float)
    tv = is_t[m].astype(float)
    wv = w[m]
    codes, uniques = pd.factorize(pair["treated_symbol"].to_numpy()[m], sort=True)
    cv = np.asarray(codes, dtype=int)
    G = int(len(uniques))
    t = tv.astype(bool)
    NT = float(wv[t].sum())
    NC = float(wv[~t].sum())
    muT = float((wv[t] * yv[t]).sum() / NT)
    muC = float((wv[~t] * yv[~t]).sum() / NC)
    e = np.where(t, yv - muT, yv - muC)
    contrib = np.where(t, wv * e / NT, -wv * e / NC)
    s = np.bincount(cv, weights=contrib, minlength=G)
    N = int(m.sum())
    se = math.sqrt((G / (G - 1.0)) * ((N - 1.0) / (N - 2.0)) * float((s * s).sum()))
    beta = muT - muC
    return {"coef": beta, "se": se, "t": beta / se if se > 0 else float("nan"),
            "n_events": int(len(np.unique(ev[m & is_t]))),
            "n_controls": int((m & ~is_t).sum()), "n_obs": N, "n_symbols": G}


def compare_estimate(label: str, got: dict, exp: dict, prefix: str) -> None:
    check(f"independent {label}: {prefix} coef/SE/t and n",
          abs(got["coef"] - exp[f"{prefix}"]) <= 1e-9
          and abs(got["se"] - exp[f"{prefix}_se"]) <= 1e-9
          and abs(got["t"] - exp[f"{prefix}_t"]) <= 1e-8
          and got["n_events"] == int(exp.get("n_events", got["n_events"])),
          f"got coef={got['coef']:.12f} se={got['se']:.12f} t={got['t']:.6f} n={got['n_events']}; "
          f"expected coef={exp[f'{prefix}']:.12f} se={exp[f'{prefix}_se']:.12f}")


def independent(d) -> dict:
    print("\n" + "=" * 76 + "\n2. INDEPENDENT RECOMPUTATION (own estimator; no extra_estimate functions)\n" + "=" * 76)
    con = duckdb.connect(str(DB), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
    finally:
        con.close()
    cal["date"] = pd.to_datetime(cal["date"])
    calendar = list(cal["date"])
    d2i = {dt: i for i, dt in enumerate(calendar)}
    out = {}
    for g in GROUPS:
        mf = pd.read_csv(DATA / f"extra_matched_{g}.csv")
        ev = pd.read_csv(DATA / f"extra_events_{g}.csv")
        got = load_group(g, calendar, d2i)
        exp = d["metrics"][g]
        pair = got["pair"]
        is_t = got["is_t"]
        # return windows
        fits = {}
        for label, (lo, hi), prefix in KEY_RET[g]:
            y, cnt = win_sum(got["R"], lo, hi)
            fits[label] = fit_event(pair, y, cnt >= 1)
            compare_estimate(f"{g} {label}", fits[label], exp, prefix)
        # one primary [0,+20] and one [1,+20] value for the table
        y20, c20 = win_sum(got["R"], 0, 20)
        fit20 = fit_event(pair, y20, c20 >= 1)
        if g not in ("suspend_resume", "limit_up", "limit_down", "extreme_move_neg"):
            compare_estimate(f"{g} [0,+20]", fit20, exp, "att_car_0_p20")
        y1, c1 = win_sum(got["R"], 1, 20)
        fit1 = fit_event(pair, y1, c1 >= 1)
        # volume [0,+20]
        vfits = {}
        for name, arr, bok in (("log_vol", got["LVw"], got["base_ok_vol"]),
                               ("log_turn", got["LTw"], got["base_ok_to"])):
            yv, cv = win_mean(arr, 0, 20)
            vf = fit_event(pair, yv, bok & np.isfinite(yv))
            vfits[name] = vf
            check(f"independent {g} {name}[0,+20]: coef/SE/t and n",
                  abs(vf["coef"] - exp[f"{name}_0_p20"]) <= 1e-9
                  and abs(vf["se"] - exp[f"{name}_0_p20_se"]) <= 1e-9
                  and abs(vf["t"] - exp[f"{name}_0_p20_t"]) <= 1e-8
                  and vf["n_events"] == int(exp[f"{name}_0_p20_n_events"]),
                  f"got coef={vf['coef']:.12f} se={vf['se']:.12f} t={vf['t']:.6f} n={vf['n_events']}; "
                  f"expected coef={exp[f'{name}_0_p20']:.12f} se={exp[f'{name}_0_p20_se']:.12f}")
        out[g] = {"fits": fits, "fit20": fit20, "fit1": fit1, "vol": vfits,
                  "n_matched_events": int(pair.loc[is_t, "event_id"].nunique()),
                  "n_rows": len(pair), "n_controls": int((~is_t).sum()),
                  "n_events_file": len(ev), "k": pair.groupby("event_id")["k"].first().to_dict()}
        # event counts vs metrics/params
        check(f"{g}: matched events/total rows/symbols/controls match metrics",
              out[g]["n_matched_events"] == exp["n_events"]
              and out[g]["n_rows"] == exp["n_obs"]
              and out[g]["n_events_file"] == exp["n_events_full_final"],
              f"events={out[g]['n_matched_events']} rows={out[g]['n_rows']} file={out[g]['n_events_file']}")
        print(f"  {g}: key fits: " + "; ".join(
            f"{lab}={f['coef']:.8f} (se={f['se']:.8f}, n={f['n_events']})" for lab, f in fits.items()))
    return out


def main() -> int:
    e_before = snap(E)
    db_before = (DB.stat().st_size, DB.stat().st_mtime_ns, sha(DB))
    print("=" * 76)
    print("t33 verify extra supplementary events (t31/t32)")
    print(f"DB={DB}")
    print("=" * 76)
    if not DB.exists():
        print(f"DB missing: {DB}; set MARKET_DB")
        return 2
    d = check_contract()
    ind = independent(d)
    # extra counts/coverage/seed
    print("\n" + "=" * 76 + "\n3. COUNTS / COVERAGE / SEED\n" + "=" * 76)
    es = json.loads(EVENTS_SUMMARY.read_text(encoding="utf-8"))
    ac = json.loads(EXTRA_SUMMARY.read_text(encoding="utf-8"))
    params = d["params"]
    seed_src = SEED_SRC.read_text(encoding="utf-8")
    build_extra_src = (SCRIPTS / "build_extra_events.py").read_text(encoding="utf-8")
    check("fixed seed documented: extra_common MATCH_SEED=20261217 / MATCH_SAMPLE_MAX=5000; summary meta match_seed=20261217 & seed+1 rule; builder uses args.seed+offset (limit_up 0 / limit_down 1)",
          "MATCH_SEED = 20261217" in seed_src and "MATCH_SAMPLE_MAX = 5000" in seed_src
          and es.get("meta", {}).get("match_seed") == 20261217
          and "seed+1" in es.get("meta", {}).get("match_seed_rule", "")
          and "args.seed + seed_offset" in build_extra_src
          and "(\"down\", \"at_limit_down\", \"limit_down\", 1)" in build_extra_src,
          f"meta_seed={es.get('meta', {}).get('match_seed')} rule={es.get('meta', {}).get('match_seed_rule')}")
    for g in GROUPS:
        sc = params.get("sample_counts", {}).get(g, {})
        exp = d["metrics"][g]
        full = ind[g]["n_events_file"]
        matched = ind[g]["n_matched_events"]
        check(f"{g}: coverage = matched/full = {matched}/{full} and sample_counts/coverage match JSON",
              sc.get("full_final_events") == full and sc.get("matched_events") == matched
              and abs(sc.get("coverage_of_full_final", -1) - matched / full) < 1e-6
              and sc.get("matching_sample_events") == es.get("event_blocks", {}).get(g, {}).get("matching_sample_events"),
              f"sc_full={sc.get('full_final_events')} sc_matched={sc.get('matched_events')} cov={sc.get('coverage_of_full_final')} sample={sc.get('matching_sample_events')}")
    # table cross-check: key cells equal JSON
    print("\n" + "=" * 76 + "\n4. TABLE / CAR / ROBUSTNESS CROSS-CHECKS\n" + "=" * 76)
    tab = pd.read_csv(TABLE)
    badtab = []
    for g in GROUPS:
        for win in ("[+0,+5]", "[+0,+20]", "[+1,+20]"):
            row = tab[(tab["group"] == g) & (tab["window"] == win)
                      & (tab["section"] == "att_window") & (tab["weighting"] == "inv_k")]
            if len(row) != 1:
                badtab.append((g, win, "missing"))
            else:
                key = {"[+0,+5]": "att_car_0_p5", "[+0,+20]": "att_car_0_p20",
                       "[+1,+20]": "att_car_1_p20"}[win]
                if abs(row["coef"].iloc[0] - d["metrics"][g][key]) > 1e-9:
                    badtab.append((g, win, row["coef"].iloc[0], d["metrics"][g][key]))
    check("extra_table key [0,+5]/[0,+20]/[1,+20] inv_k cells match extra_results.json", not badtab, f"bad={badtab[:4]}")
    car = pd.read_csv(CAR)
    car_means = car.groupby("group")[["car_0_p5", "car_0_p20", "car_1_p20"]].mean()
    badcar = []
    for g in GROUPS:
        for col, key in (("car_0_p5", "att_car_0_p5"), ("car_0_p20", "att_car_0_p20"),
                         ("car_1_p20", "att_car_1_p20")):
            if abs(float(car_means.loc[g, col]) - d["metrics"][g][key]) > 1e-9:
                badcar.append((g, col, car_means.loc[g, col], d["metrics"][g][key]))
    check("extra_car_by_event: 18175 rows; group mean event CAR[0,+5]/[0,+20]/[1,+20] equals extra_results ATT",
          len(car) == 18175 and not badcar, f"rows={len(car)} bad={badcar[:4]}")
    check("extra_robustness.csv: 80 rows; strict k=3 / placebo / exclude-T / pre-trend rows present",
          len(pd.read_csv(ROBUST)) == 80 and set(pd.read_csv(ROBUST)["robustness"]) >=
          {"strict_k3", "placebo_t40", "exclude_t_extreme", "pre_trend"},
          f"robustness_types={sorted(set(pd.read_csv(ROBUST)['robustness']))}")
    # static source checks
    est_src = (SCRIPTS / "extra_estimate.py").read_text(encoding="utf-8")
    check("extra_estimate.py: DB via MARKET_DB/default relative path; no C:\\ absolute path or raw result constants",
          "MARKET_DB" in est_src and "C:\\" not in est_src
          and not re.search(r"\b0\.064445\b|\b0\.108515\b|\b-0\.088915\b", est_src),
          "env/relative DB and no hardcoded key results")
    # report README/paths: report references new paths, no old e_analysis/events.csv style
    rep = REPORT.read_text(encoding="utf-8")
    old_hits = [p for p in ("e_analysis/events.csv", "e_analysis/matched.csv", "e_analysis/events_exit.csv",
                            "e_analysis/matched_exit.csv") if p in rep]
    check("extra report references new extra_* paths and no old flat e_analysis/events.csv style paths", not old_hits, f"old={old_hits}")
    # read-only
    print("\n" + "=" * 76 + "\n5. READ-ONLY / CACHE\n" + "=" * 76)
    db_after = (DB.stat().st_size, DB.stat().st_mtime_ns, sha(DB))
    e_after = snap(E)
    check("read-only: DB size/mtime/sha256 unchanged during t33", db_after == db_before,
          f"sha_same={db_after[2] == db_before[2]}")
    check("read-only: every e_analysis file (old + extra) hash/mtime unchanged, no new files",
          e_after == e_before,
          f"files={len(e_after)} new={sorted(set(e_after) - set(e_before))[:5]} "
          f"changed={sorted(k for k in set(e_after) & set(e_before) if e_after[k] != e_before[k])[:5]}")
    cache = PROJECT_ROOT / "agents" / "cache"
    check("cache: agents/cache empty", not any(cache.glob("*")) if cache.exists() else True,
          f"files={[p.name for p in cache.glob('*') if p.is_file()] if cache.exists() else []}")
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = len(CHECKS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(CHECKS)} checks")
    for sev, title, detail in FINDINGS:
        print(f"[FINDING:{sev}] {title}: {detail}")
    if failed:
        print("FAILED:")
        for n, ok, det in CHECKS:
            if not ok:
                print(f"  - {n}: {det[:900]}")
    print("=" * 76)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
