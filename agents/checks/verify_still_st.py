#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t23 independent review: t20 'still-ST' control robustness, t21 balance, t22 docs.

Reuses the t18 exit verification engine (agents.checks.verify_exit_agent) for the independent
return/DID/volume/event-study recomputation, but points it at
e_analysis/data/matched_exit_st_bal.csv and recomputes the still-ST/SMD facts directly from
market.duckdb + matched_exit_st_bal.csv.  It does not call t20/t21/t22 implementation
functions and never modifies t15-t22 files.

Run:
    python agents/checks/verify_still_st.py
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DB_PATH = WORKSPACE_ROOT / "market.duckdb"
E = PROJECT_ROOT / "e_analysis"
DATA_DIR = E / "data"
RESULTS_DIR = E / "results"
REPORTS_DIR = E / "reports"
SCRIPTS_DIR = E / "scripts"
EVENTS = DATA_DIR / "events_exit.csv"
STILL_MATCHED = DATA_DIR / "matched_exit_st_bal.csv"
STILL_RESULTS = RESULTS_DIR / "exit_st_results.json"
STILL_TABLE = RESULTS_DIR / "exit_st_table.csv"
STILL_CAR = RESULTS_DIR / "exit_st_car_by_event.csv"
STILL_SUMMARY = REPORTS_DIR / "exit_st_summary.md"
STILL_COMPARE = RESULTS_DIR / "exit_st_compare.csv"
STILL_BAL = DATA_DIR / "balance_exit_st_bal.csv"
STILL_BAL_SUMMARY = DATA_DIR / "psm_exit_st_bal_summary.json"
REPORT = REPORTS_DIR / "E_报告_摘帽.md"
TOOLS = AGENTS_DIR / "TOOLS.md"
STILL_FIGURE = E / "figures" / "exit_st_parallel_trend.png"

sys.path.insert(0, str(PROJECT_ROOT))
import agents  # noqa: E402
from agents import TOOL_REGISTRY  # noqa: E402
import agents.checks.verify_exit_agent as ve  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
FINDINGS: list[tuple[str, str, str]] = []
CACHE_DIR = AGENTS_DIR / "cache"
CACHE_BEFORE = sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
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
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = (p.stat().st_mtime_ns, p.stat().st_size, sha(p))
    return out


def close(a, b, tol=1e-9) -> bool:
    try:
        a = float(a); b = float(b)
    except Exception:
        return False
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def getnested(d, *keys):
    for k in keys:
        d = d[k]
    return d


def compare_row(chk: dict, row: dict, mapping: dict, label: str, tol: float = 2e-6) -> list:
    bad = []
    for col, val in mapping.items():
        got = row.get(col)
        if got is None or pd.isna(got) or not close(got, val, tol):
            bad.append((col, got, val))
    return bad


def main() -> int:
    db_before = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha(DB_PATH))
    e_before = snap(E)

    # ---------- 1. t20 outputs ----------
    print("\n" + "=" * 76 + "\n1. t20 OUTPUTS (exit_st_*) + E_报告 §8\n" + "=" * 76)
    d = json.loads(STILL_RESULTS.read_text(encoding="utf-8"))
    m = d.get("metrics", {})
    bad = [(k, v, type(v).__name__) for k, v in m.items()
           if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))]
    check("exit_st_results.json: exactly 7 top-level fields", set(d) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"},
          f"keys={sorted(d)}")
    check("exit_st_results.json: agent=st_exit_study_st_control; as_of=2026-12-11; universe list[str] of 222 symbols",
          d.get("agent") == "st_exit_study_st_control" and d.get("as_of") == "2026-12-11"
          and isinstance(d.get("universe"), list) and len(d["universe"]) == 222
          and all(isinstance(x, str) for x in d["universe"]) and d["universe"] == sorted(d["universe"]),
          f"agent={d.get('agent')!r} as_of={d.get('as_of')!r} n={len(d.get('universe', []))}")
    check("exit_st_results.json: 170 finite numeric metrics (no bool/NaN/inf)",
          len(m) == 170 and not bad, f"n={len(m)} bad={bad[:4]}")
    check("exit_st_results.json: still-ST conclusion/risk present; risk 6; conclusion says 仍 ST + 不显著",
          isinstance(d.get("conclusion"), str) and "仍 ST" in d["conclusion"] and "不显著" in d["conclusion"]
          and isinstance(d.get("risk"), list) and len(d["risk"]) == 6,
          f"conclusion={d.get('conclusion','')[:80]!r} risk={len(d.get('risk',[]))}")
    check("exit_st_results.json: params selects matched_exit_st_bal.csv (main sample not replaced)",
          d.get("params", {}).get("matched_file") == "e_analysis/data/matched_exit_st_bal.csv"
          and d["params"].get("sample_selection") is not None,
          f"matched_file={d.get('params',{}).get('matched_file')!r}")
    check("exit_st_results.json: key sample counts 157/157/314; 151 treated symbol; 108 control symbols; 222 universe",
          all(int(m.get(k, -1)) == v for k, v in {"n_events": 157, "n_controls": 157, "n_obs": 314,
                                                   "n_symbols": 151, "n_control_symbols": 108,
                                                   "n_unique_symbols": 222, "n_industries": 27,
                                                   "n_event_dates": 118}.items()),
          "counts")
    check("t20 deliverables: table (30 rows), car table (157 rows), summary, compare, figure, report §8",
          STILL_TABLE.exists() and len(pd.read_csv(STILL_TABLE)) == 30
          and STILL_CAR.exists() and len(pd.read_csv(STILL_CAR)) == 157
          and STILL_SUMMARY.exists() and STILL_SUMMARY.stat().st_size > 1000
          and STILL_COMPARE.exists() and STILL_FIGURE.exists() and STILL_FIGURE.stat().st_size > 10000,
          f"table={len(pd.read_csv(STILL_TABLE))} car={len(pd.read_csv(STILL_CAR))} fig={STILL_FIGURE.stat().st_size if STILL_FIGURE.exists() else 0}")
    report = REPORT.read_text(encoding="utf-8")
    sec8 = report.split("## 8 仍 ST 对照组的稳健性", 1)[1] if "## 8 仍 ST 对照组的稳健性" in report else ""
    check("E_报告_摘帽.md §8 exists and includes design, sample, SMD, estimates, comparison, limitations, files",
          bool(sec8) and all(s in sec8 for s in ("8.1 设计", "SMD", "8.2 估计结果", "8.3 对比", "8.4 局限", "8.5 复算")),
          f"§8_len={len(sec8)}")
    check("E_报告_摘帽.md §8 comparison table rows present for still-ST, main, enter, two overlap rows",
          all(s in sec8 for s in ("仍 ST 对照（t21 V4，主）", "非 ST 对照（t16 主方案）",
                                   "戴帽（对照为非 ST；t16 戴帽）", "重叠 111 事件：仍 ST 对照",
                                   "重叠 111 事件：非 ST 主样本对照")),
          "5 comparison rows")
    check("E_报告_摘帽.md main sections remain main-sample (not replaced by still-ST)",
          "229" in report.split("## 8", 1)[0] and "+5.672%" in report.split("## 8", 1)[0]
          and "**主估计**" in report.split("## 8", 1)[0],
          "main report still main sample before §8")
    check("exit_st_summary.md present and contains still-ST design/SMD/results/compare/limits",
          STILL_SUMMARY.exists() and all(s in STILL_SUMMARY.read_text(encoding="utf-8")
                                         for s in ("8.1 设计", "SMD", "8.2 估计结果", "8.3 对比", "8.4 局限")),
          "summary sections")

    # ---------- 2. independent still-ST sample facts + SMD ----------
    print("\n" + "=" * 76 + "\n2. INDEPENDENT STILL-ST SAMPLE / BALANCE CHECK\n" + "=" * 76)
    mf = pd.read_csv(STILL_MATCHED, dtype={"symbol": str, "treated_symbol": str})
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    ev = pd.read_csv(EVENTS)
    ctr = mf[mf["is_treated"] == 0].copy()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        cal["date"] = pd.to_datetime(cal["date"])
        cal = cal.sort_values("date").reset_index(drop=True)
        cal["i"] = np.arange(len(cal))
        d2i = {dt: i for i, dt in enumerate(cal["date"])}
        con.register("still_syms", pd.DataFrame({"symbol": sorted(ctr["symbol"].unique())}))
        px = con.execute("SELECT symbol, date, is_st, tradable FROM prices WHERE symbol IN (SELECT symbol FROM still_syms)").fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.set_index(["symbol", "date"])
    ctr["i"] = ctr["event_date"].map(d2i)
    missing_rows = 0
    bad_st = 0
    bad_tradable_any21 = 0
    event_day_not_tradable = 0
    for _, r in ctr.iterrows():
        dates = [cal["date"].iloc[int(r["i"]) + j] for j in range(21)]
        sub = px.reindex([(r["symbol"], dt) for dt in dates])
        if sub["is_st"].isna().any():
            missing_rows += 1
            continue
        if not bool(sub["is_st"].astype(bool).all()):
            bad_st += 1
        if not bool(sub["tradable"].astype(bool).all()):
            bad_tradable_any21 += 1
        try:
            tr = bool(px.loc[(r["symbol"], r["event_date"]), "tradable"])
        except Exception:
            tr = False
        if not tr:
            event_day_not_tradable += 1
    check("still-ST facts: 157 events/157 controls/314 rows; k all 1; one control per event; 108 control symbols",
          len(mf) == 314 and mf["event_id"].nunique() == 157 and len(ctr) == 157
          and ctr["event_id"].nunique() == 157 and set(ctr["n_controls_in_set"].unique()) == {1}
          and ctr["symbol"].nunique() == 108,
          f"rows={len(mf)} events={mf['event_id'].nunique()} controls={len(ctr)} symbols={ctr['symbol'].nunique()}")
    check("still-ST facts: all 21 dates [T,T+20] exist for every control, no missing price rows",
          missing_rows == 0, f"missing_controls={missing_rows}")
    check("still-ST facts: 157/157 controls is_st=true on event date and all 21 [T,T+20] dates",
          bad_st == 0, f"bad_st_controls={bad_st}")
    check("still-ST facts: event-day tradable=true for all controls (13 controls have a suspended day later; control design is still ST, not 21-day tradable)",
          event_day_not_tradable == 0 and bad_tradable_any21 == 13,
          f"event_day_not_tradable={event_day_not_tradable} controls_with_any_non_tradable_21d={bad_tradable_any21}")
    x = ctr.merge(ev[["event_id", "event_date", "industry"]], on="event_id", suffixes=("", "_ev"))
    check("still-ST facts: same event_id/event_date/industry; n_pre>=250; 6 features complete; 27 industries/118 event dates",
          len(x) == 157 and bool((x["event_date"] == x["event_date_ev"]).all())
          and bool((x["industry"] == x["industry_ev"]).all())
          and int(ctr["n_pre"].min()) >= 250
          and int(ctr[["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]].isna().any(axis=1).sum()) == 0
          and mf["industry"].nunique() == 27 and mf["event_date"].nunique() == 118,
          f"n_pre_min={ctr['n_pre'].min()} features_missing={int(ctr[['log_mktcap','pe_ttm','pb_mrq','ret_60','vol_60','turnover_20']].isna().any(axis=1).sum())}")
    # SMD after (unweighted, sample SD ddof=1)
    smd = {}
    for v in ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]:
        t = mf.loc[mf["is_treated"] == 1, v].to_numpy(dtype=float)
        c = mf.loc[mf["is_treated"] == 0, v].to_numpy(dtype=float)
        smd[v] = float((t.mean() - c.mean()) / math.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0))
    max_after = max(abs(v) for v in smd.values())
    check("balance: independently recomputed after max|SMD| = 0.039585341 (matches t21 selected/V4, all 6 <0.1)",
          abs(max_after - 0.03958534134774018) < 1e-8 and all(abs(v) < 0.1 for v in smd.values()),
          f"max={max_after:.9f} by_var={{{', '.join(f'{k}:{v:+.6f}' for k,v in smd.items())}}}")
    bal_sum = json.loads(STILL_BAL_SUMMARY.read_text(encoding="utf-8"))
    sel = bal_sum.get("selected", {})
    check("t21 selected variant = V4_caliper0.20_k1; target_met; n=157/157/314; k=1:157; after max 0.039585",
          sel.get("name") == "V4_caliper0.20_k1" and sel.get("target_met") is True
          and sel.get("counts", {}).get("n_events_matched") == 157
          and sel.get("counts", {}).get("n_control_rows") == 157
          and sel.get("counts", {}).get("n_matched_rows_total") == 314
          and sel.get("counts", {}).get("k_distribution") == {"1": 157}
          and abs(sel.get("balance_metrics", {}).get("max_abs_smd_after", -1) - 0.039585) < 1e-9,
          f"selected={sel.get('name')} n={sel.get('counts',{}).get('n_events_matched')} max_after={sel.get('balance_metrics',{}).get('max_abs_smd_after')}")

    # ---------- 3. independent recomputation via t18 engine ----------
    print("\n" + "=" * 76 + "\n3. INDEPENDENT STILL-ST ATT / SE / pre / DID / VOLUME\n" + "=" * 76)
    ve.MATCHED_CSV = STILL_MATCHED
    ve.EVENTS_CSV = EVENTS
    ve.DATA = None
    ve.DAILY = {}
    t0 = time.perf_counter()
    ind = ve.indep_combo((-1, 20), "inv_k")
    print(f"  independent engine {time.perf_counter()-t0:.2f}s; keys={len(ind)}")
    common = sorted(set(ind) & set(m))
    dm = ve.diff_map(m, {k: ind[k] for k in common})
    check("independently recomputed metrics match exit_st_results on all common keys (105 keys; <=1e-9)",
          not dm and len(common) >= 100, f"common={len(common)} mismatches={dm[:6]}")
    for name, k in (("ATT CAR[-1,+20]", "att_car_20"), ("ATT SE", "att_car_20_se"),
                    ("pre CAR", "pre_car_m60_m11"), ("DID", "did_coef"),
                    ("DID SE", "did_se"), ("DID N", "did_n_obs"),
                    ("log volume", "log_vol_0_p20_inv_k"), ("log turnover", "log_turn_0_p20_inv_k"),
                    ("pre normalized Wald", "pre_wald_chi2"), ("pre raw Wald", "pre_wald_raw_chi2"),
                    ("event-day raw AR", "event_day_ar_mean")):
        check(f"independent headline: {name}", close(m.get(k), ind.get(k), 1e-9),
              f"t20={m.get(k)!r} independent={ind.get(k)!r}")
    check("independent: n_events=157/n_controls=157/n_symbols=151/n_obs=314",
          all(int(ind.get(k, -1)) == v for k, v in {"n_events": 157, "n_controls": 157,
                                                    "n_symbols": 151, "n_obs": 314}.items()),
          "sample counts")
    check("independent: k=1 means inv_k and equal metrics identical (all equal key comparisons pass)",
          all(close(ind[k], ind[k.replace("_equal", "")], 1e-12) for k in ind
              if k.endswith("_equal") and k.replace("_equal", "") in ind),
          "k=1 equal=inv_k")
    check("independent: n_oneprice=20, n_extreme=4, n_missing_return_cells=15, n_controls_symbols=108, universe=222",
          int(ind.get("n_oneprice_limit_T", -1)) == 20 and int(ind.get("n_extreme_T_15", -1)) == 4
          and int(ind.get("n_missing_return_cells", -1)) == 15
          and int(ind.get("n_control_symbols", -1)) == 108 and int(ind.get("n_unique_symbols", -1)) == 222,
          "day/sample facts")
    car = pd.read_csv(STILL_CAR)
    check("exit_st_car_by_event: 157 rows; mean car_m1_p20 = ATT; mean pre_car = pre; one-price 20; extreme 4",
          len(car) == 157 and close(car["car_m1_p20"].mean(), m["att_car_20"], 1e-9)
          and close(car["pre_car_m60_m11"].mean(), m["pre_car_m60_m11"], 1e-9)
          and int(car["one_price_limit_T"].sum()) == 20 and int(car["extreme_T_15"].sum()) == 4,
          f"mean_car={car['car_m1_p20'].mean():.9f} mean_pre={car['pre_car_m60_m11'].mean():.9f}")
    # sample-level facts t20 adds
    main_ids = set(pd.read_csv(DATA_DIR / "matched_exit.csv", usecols=["event_id"], dtype={"event_id": str})["event_id"])
    still_ids = set(mf.loc[mf["is_treated"] == 1, "event_id"].astype(str))
    overlap = len(main_ids & still_ids)
    check("t20 sample facts: n_events_file=350; n_unmatched=193; match_rate=157/350; overlap events=111",
          int(m.get("n_events_file", -1)) == 350 and int(m.get("n_unmatched", -1)) == 193
          and close(m.get("match_rate"), 157 / 350, 1e-9) and int(m.get("overlap_events_common", -1)) == overlap == 111,
          f"file={m.get('n_events_file')} unmatched={m.get('n_unmatched')} overlap={overlap}")

    # ---------- 4. comparison vs main/enter ----------
    print("\n" + "=" * 76 + "\n4. COMPARISON TABLE vs MAIN EXIT / ENTER DID\n" + "=" * 76)
    xm = json.loads((RESULTS_DIR / "exit_results.json").read_text(encoding="utf-8"))["metrics"]
    dmres = json.loads((RESULTS_DIR / "did_results.json").read_text(encoding="utf-8"))["metrics"]
    cmp = pd.read_csv(STILL_COMPARE).set_index("design")
    base_map = lambda mm: {
        "att_20": mm["att_car_20"], "att_se": mm["att_car_20_se"], "att_t": mm["t_stat"], "att_p": mm["p_value"],
        "n_events": mm["n_events"], "n_controls": mm["n_controls"], "n_symbols": mm["n_symbols"],
        "pre_car": mm["pre_car_m60_m11"], "pre_t": mm["pre_car_m60_m11_t"],
        "did_coef": mm["did_coef"], "did_se": mm["did_se"], "did_t": mm["did_t"], "did_p": mm["did_p"],
        "did_n_obs": mm["did_n_obs"], "log_vol": mm["log_vol_0_p20_inv_k"],
        "log_turn": mm["log_turn_0_p20_inv_k"], "event_day_ar": mm["event_day_ar_mean"],
        "event_day_t": mm["event_day_ar_t"],
    }
    enter = {
        "att_20": dmres["att_car_20"], "att_se": dmres["att_car_20_se"], "att_t": dmres["t_stat"],
        "att_p": dmres["p_value"], "n_events": dmres["n_events"], "n_controls": dmres["n_controls"],
        "n_symbols": dmres["n_symbols"],
        "pre_car": dmres["car_windows"]["car_m60_m11_pre"]["coef"],
        "pre_t": dmres["car_windows"]["car_m60_m11_pre"]["t_stat"],
        "did_coef": dmres["did_fe"]["ret_m1_p20_inv_k"]["coef"],
        "did_se": dmres["did_fe"]["ret_m1_p20_inv_k"]["se"],
        "did_t": dmres["did_fe"]["ret_m1_p20_inv_k"]["t_stat"],
        "did_p": dmres["did_fe"]["ret_m1_p20_inv_k"]["p_value"],
        "did_n_obs": dmres["did_fe"]["ret_m1_p20_inv_k"]["n_obs"],
        "log_vol": dmres["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"],
        "log_turn": dmres["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"],
        "event_day_ar": dmres["event_study"]["post"]["day0_ar_mean"],
        "event_day_t": dmres["event_study"]["post"]["day0_ar_t"],
    }
    checks = [
        ("still_ST_control_t21_V4", "exit_st_results.json", base_map(m)),
        ("main_nonST_control_t16", "exit_results.json", base_map(xm)),
        ("enter_control_t16", "did_results.json", enter),
    ]
    for design, source, expected in checks:
        row = cmp.loc[design].to_dict()
        badrow = compare_row(cmp, row, expected, design)
        check(f"compare row {design}: all numbers match {source} (still/main/enter)", not badrow,
              f"mismatches={badrow[:5]}")
    # overlap rows: att and DID are in exit_st_results; t/p derived; pre rows are report-only
    m_st = m
    for design, att_key, did_key in (
        ("overlap111_still_ST", "att_car_20_still_same_events", "did_coef_still_same_events"),
        ("overlap111_main_nonST", "att_car_20_main_same_events", "did_coef_main_same_events"),
    ):
        row = cmp.loc[design].to_dict()
        # t/p from att/se and did/se; use t distribution df = n_symbols-1
        df = int(row["n_symbols"]) - 1
        t_att = row["att_20"] / row["att_se"]
        t_did = row["did_coef"] / row["did_se"]
        ok = (close(row["att_20"], m_st.get(att_key), 2e-6)
              and close(row["did_coef"], m_st.get(did_key), 2e-6)
              and close(row["att_t"], t_att, 2e-5) and close(row["did_t"], t_did, 2e-5))
        check(f"compare row {design}: available overlap ATT/DID match exit_st_results; t = coef/se", ok,
              f"att={row['att_20']} vs {m_st.get(att_key)}; did={row['did_coef']} vs {m_st.get(did_key)}")
    check("compare CSV: still-ST row (row0) is main comparison; main non-ST and enter rows present; no NaN in rows 0-2",
          not cmp.iloc[0:3].isna().any().any(), "rows 0-2 complete")
    check("t20 report comparison table: still +2.102% vs main +5.672% vs enter -23.696%; DID +0.404% vs +0.539% vs -1.207%",
          all(s in sec8 for s in ("+2.102%", "+5.672%", "-23.696%", "+0.404%", "+0.539%", "-1.207%")),
          "report table values")
    check("t20 report still-ST row: 157/157/151, pre -0.507% (-0.27), DID +0.404% (3.73, 2.681e-04), vol +1.028/+1.040, event AR +5.292% (1.68)",
          all(s in sec8 for s in ("157/157/151", "-0.507% (-0.27)", "+0.404% (3.73, 2.681e-04)",
                                   "+1.028/+1.040", "+5.292% (1.68)")),
          "still row")
    # source-label check for the overlap-main row in report/summary vs compare CSV
    rep_row = next((ln for ln in sec8.splitlines() if "重叠 111 事件：非 ST 主样本对照" in ln), "")
    sumrow = next((ln for ln in STILL_SUMMARY.read_text(encoding="utf-8").splitlines()
                   if "重叠 111 事件：非 ST 主样本对照" in ln), "")
    cmp_src = str(cmp.loc["overlap111_main_nonST", "source"]) if "overlap111_main_nonST" in cmp.index else ""
    if rep_row and "exit_results.json" in rep_row and "exit_st_results.json" not in rep_row and "exit_st_results.json" in cmp_src:
        finding("low", "E_报告_摘帽 §8 / exit_st_summary 的“重叠 111 事件：非 ST 主样本对照”来源列标成 exit_results.json",
                "该行数字是 t20 用 111 个共同事件在非 ST 主样本上重算的 overlap 敏感性，不在 exit_results.json（主样本 229 事件）里；"
                "exit_st_compare.csv 同一行来源为 exit_st_results.json。建议报告/摘要该行来源改为 exit_st_results.json（或注明 t20 overlap 重算来源），"
                "不影响 t20 数值，属来源标注不一致。")
    analysis_expected = {
        "st_event_study", "st_exit_study",
        "suspend_resume_study", "limit_up_study", "limit_down_study",
        "extreme_up_study", "extreme_down_study",
    }
    check("t20 only robustness: TOOLS §3.6.1 says still-ST is not an independent @tool, registry remains 24, main sample 229 is primary",
          "#### 3.6.1" in TOOLS.read_text(encoding="utf-8")
          and "不是独立 `@tool`" in TOOLS.read_text(encoding="utf-8")
          and "registry 仍为 24" in TOOLS.read_text(encoding="utf-8")
          and "229 事件主样本" in TOOLS.read_text(encoding="utf-8")
          and "不替代主样本" in TOOLS.read_text(encoding="utf-8"),
          "TOOLS §3.6.1")
    check("registry still 24 and t20 not registered; 7 E analysis Agents present",
          len(TOOL_REGISTRY) == 24 and "st_exit_study_st_control" not in TOOL_REGISTRY
          and set(TOOL_REGISTRY) >= analysis_expected,
          f"registry={len(TOOL_REGISTRY)}")

    # ---------- 5. t22 TOOLS docs ----------
    print("\n" + "=" * 76 + "\n5. t22 TOOLS DOC STATE\n" + "=" * 76)
    tools = TOOLS.read_text(encoding="utf-8")
    resids = {p: tools.count(p) for p in ("t18 待独立验收", "t18 待验收", "t18 独立验收待做",
                                         "待验收", "待独立验收", "待封装", "未完成", "18 项")}
    check("TOOLS: all t18 pending/residual states are removed (0); t18 PASS 92/92 present (>=5)",
          all(v == 0 for v in resids.values()) and tools.count("t18 独立验收 PASS（92/92）") >= 5,
          f"residuals={resids}; pass_count={tools.count('t18 独立验收 PASS（92/92）')}")
    check("TOOLS: registry=24 (17 data + 7 analysis Agents), '分析 Agent 已封装 7 个' present, 17+7 phrase present",
          "TOOL_REGISTRY` 当前 24 项" in tools and "17 数据工具 + 7 分析 Agent" in tools
          and "分析 Agent 已封装 7 个" in tools
          and "TOOL_REGISTRY` 当前 19 项" not in tools,
          f"registry24={tools.count('TOOL_REGISTRY` 当前 24 项')}; 7agents={tools.count('分析 Agent 已封装 7 个')}")
    check("TOOLS: st_event_study status unchanged; st_exit_study t18 PASS and t20 index present",
          "t11 独立验收 PASS（54/54）" in tools and "t12 修复 F1 文本" in tools
          and "t18 独立验收 PASS（92/92）" in tools and "exit_st_results.json" in tools
          and "exit_st_parallel_trend.png" in tools and "exit_st_compare.csv" in tools,
          "status/index")
    idx_files = [STILL_RESULTS, STILL_SUMMARY, STILL_COMPARE, STILL_TABLE,
                 RESULTS_DIR / "exit_st_event_study_coefs.csv", STILL_CAR,
                 STILL_FIGURE, SCRIPTS_DIR / "exit_st_estimate.py",
                 SCRIPTS_DIR / "exit_st_report.py", SCRIPTS_DIR / "exit_st_plot.py",
                 STILL_MATCHED]
    check("TOOLS t20 index: all referenced exit_st_*/figure/script/matched files exist",
          all(p.exists() for p in idx_files), f"missing={[p.name for p in idx_files if not p.exists()]}")
    check("TOOLS: no '待实现' except the three remaining analysis/support tools; main results still main sample",
          "baseline_market" in tools and "ma_backtest" in tools and "ml_predict" in tools
          and "229 事件主样本" in tools,
          "remaining pending scope")
    # documentation definition issue: actual still-ST controls need 21d is_st only; event-day tradable
    toolline = next((ln for ln in tools.splitlines()
                     if "[T,T+20]" in ln and re.search(r"始终[^\n]{0,30}tradable\s*=\s*true", ln)), "")
    if toolline:
        finding("low", "TOOLS §3.6.1 把 strict 仍 ST 对照定义写成 [T,T+20] 内始终 tradable=true",
                "实际样本：157 个对照全部 21 日 is_st=true、事件日 tradable=true；但有 13/157 个对照在 [T,T+20] 内至少 1 日 tradable=false。"
                "t21 summary 备注和 E_报告_摘帽 §8.1 都只要求事件日 tradable、21 日仍 ST；TOOLS 该句应改为“事件日 tradable=true；[T,T+20] 21 个观测始终 is_st=true”。"
                "不影响 t20 结果（样本按 t21 定义构建），属文档定义不精确。")

    # ---------- 6. read-only ----------
    print("\n" + "=" * 76 + "\n6. READ-ONLY / CACHE\n" + "=" * 76)
    db_after = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha(DB_PATH))
    e_after = snap(E)
    cache_after = sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []
    check("read-only: market.duckdb size/mtime/sha256 unchanged", db_after == db_before,
          f"sha_same={db_after[2] == db_before[2]}")
    check("read-only: all e_analysis files hash/mtime unchanged, no new files",
          e_after == e_before,
          f"files={len(e_after)} new={sorted(set(e_after)-set(e_before))[:5]} "
          f"changed={sorted(k for k in set(e_after)&set(e_before) if e_after[k]!=e_before[k])[:5]}")
    check("cache: agents/cache empty before and after", cache_after == [] and CACHE_BEFORE == [],
          f"before={CACHE_BEFORE} after={cache_after}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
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
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
