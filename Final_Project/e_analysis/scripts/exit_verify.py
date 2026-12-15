#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t16 独立复核：不调用 exit_estimate.py / analysis_agents.py 的估计函数，
用独立长表 + 独立事件层 WLS + 独立双向 FE（Schur 补）+ 独立 AR 影响函数，
复核 exit_results.json、exit_key_numbers.csv、exit_robustness.csv、
exit_heterogeneity.csv、exit_compare_enter_exit.csv 与报告关键数字。

运行：python e_analysis/scripts/exit_verify.py
输出：控制台 PASS/FAIL；exit_verification.md；非零退出码表示有失败。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
REPORTS_DIR = E_ROOT / "reports"
FIGURES_DIR = E_ROOT / "figures"
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
TAU_LO, TAU_HI = -140, 60
TAU = np.arange(-60, 61, dtype=int)
WINSOR_Q = (0.01, 0.99)
MIN_BASE_DAYS = 10
MIN_LEVEL_DAYS = 5

CHECKS = []


def chk(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:600]})
    print(("[PASS] " if ok else "[FAIL] ") + name + (f" | {detail}" if detail else ""))
    return ok


def close(name, got, exp, atol=1e-8, rtol=1e-8, detail=""):
    got = float(got); exp = float(exp)
    ok = abs(got - exp) <= atol + rtol * abs(exp)
    return chk(name, ok, f"got={got:.12g} exp={exp:.12g} diff={got-exp:.3g}" + (f" {detail}" if detail else ""))


# ---- special functions (independent copy) ----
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
    # upper regularized gamma Q(df/2, x/2)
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


# ---- independent data loading ----
def load_long(db_path: Path, mf: pd.DataFrame, tau_lo=TAU_LO, tau_hi=TAU_HI):
    pairs = mf.copy().reset_index(drop=True)
    pairs["pair_row"] = np.arange(len(pairs))
    pairs["event_date"] = pd.to_datetime(pairs["event_date"])
    pairs["k"] = pairs["n_controls_in_set"].astype(int)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        cal["date"] = pd.to_datetime(cal["date"])
        cal = cal.sort_values("date", kind="mergesort").reset_index(drop=True)
        cal["eidx"] = np.arange(len(cal), dtype=int)
        cal_dates = cal["date"].to_numpy()
        cal_idx = dict(zip(cal["date"], cal["eidx"]))
        pairs["eidx"] = pairs["event_date"].map(cal_idx).astype(int)
        syms = sorted(set(pairs["treated_symbol"]) | set(pairs["symbol"]))
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            """
            SELECT p.symbol, p.date, p.adj_close, p.volume, p.amount, p.tradable,
                   f.circulating_a_market_cap AS circ
            FROM prices p LEFT JOIN fundamentals f ON f.symbol=p.symbol AND f.date=p.date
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
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    px["turnover"] = px["amount"] / px["circ"]
    base = pairs[["pair_row", "event_id", "event_date", "year", "industry", "treated_symbol",
                  "symbol", "is_treated", "k", "eidx"]].copy()
    tdf = pd.DataFrame({"tau": np.arange(tau_lo, tau_hi + 1, dtype=int)})
    md = base.merge(tdf, how="cross")
    md["date"] = cal_dates[(md["eidx"] + md["tau"]).to_numpy()]
    md = md.merge(px[["symbol", "date", "ret", "volume", "turnover", "tradable"]],
                  on=["symbol", "date"], how="left", sort=False)
    md = md.sort_values(["pair_row", "tau"], kind="mergesort").reset_index(drop=True)
    pm = pairs.set_index("pair_row")[
        ["event_id", "event_date", "year", "industry", "treated_symbol", "symbol", "is_treated", "k"]
    ].copy()
    # treated log_mktcap for size split
    pm["log_mktcap"] = pairs.set_index("pair_row")["log_mktcap"].astype(float)
    return md, pm, cal, px


def pair_window(md, lo, hi):
    sub = md[(md["tau"] >= lo) & (md["tau"] <= hi)]
    g = sub.groupby("pair_row")["ret"]
    cnt = g.count()
    s = sub.assign(v=sub["ret"].fillna(0.0)).groupby("pair_row")["v"].sum()
    return s.where(cnt >= 1), cnt >= 1


def est_event(pm, y, valid, scheme, keep_events=None):
    d = pm.copy()
    d["y"] = y.reindex(d.index).to_numpy(dtype=float)
    d["valid"] = valid.reindex(d.index).fillna(False).to_numpy(dtype=bool)
    if keep_events is not None:
        d = d[d["event_id"].isin(keep_events)]
    d = d.sort_index()
    ev, uniq = pd.factorize(d["event_id"], sort=True)
    d["ev"] = ev
    E = len(uniq)
    is_t = d["is_treated"].to_numpy() == 1
    ok = d["valid"].to_numpy() & np.isfinite(d["y"].to_numpy())
    yv = d["y"].to_numpy(dtype=float)
    treated_ok = np.zeros(E, dtype=bool)
    treated_ok[ev[is_t & ok]] = True
    ctrl_ok = (~is_t) & ok
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    include = np.where(is_t, ok & treated_ok[ev], ok & treated_ok[ev] & (k_valid[ev] > 0))
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    else:
        w = np.ones(len(d))
    m = include
    y_ = yv[m]
    t_ = is_t[m].astype(float)
    w_ = w[m]
    cl = d["treated_symbol"].to_numpy()[m]
    codes, uniques = pd.factorize(cl, sort=True)
    G = len(uniques)
    NT = float(w_[t_ == 1].sum())
    NC = float(w_[t_ == 0].sum())
    muT = float((w_[t_ == 1] * y_[t_ == 1]).sum() / NT)
    muC = float((w_[t_ == 0] * y_[t_ == 0]).sum() / NC)
    beta = muT - muC
    e = np.where(t_ == 1, y_ - muT, y_ - muC)
    contrib = np.where(t_ == 1, w_ * e / NT, -w_ * e / NC)
    s = np.bincount(codes, weights=contrib, minlength=G)
    N = int(m.sum())
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - 2.0))
    se = math.sqrt(c * float((s * s).sum()))
    tt = beta / se if se > 0 else float("nan")
    return {"coef": beta, "se": se, "t_stat": tt, "p_value": t_p(tt, G - 1),
            "n_obs": N, "n_events": int(len(np.unique(ev[m & is_t]))),
            "n_controls": int((m & ~is_t).sum()), "n_symbols": G}


def ar_matrix(md, taus):
    tr = md[md["is_treated"] == 1].set_index(["event_id", "tau"])["ret"].sort_index()
    ctrl = md[md["is_treated"] == 0].copy()
    ctrl["w"] = 1.0 / ctrl["k"]
    ctrl["wr"] = ctrl["w"] * ctrl["ret"]
    ctrl["w_valid"] = np.where(ctrl["ret"].notna(), ctrl["w"], np.nan)
    g = ctrl.groupby(["event_id", "tau"])
    num = g["wr"].sum(min_count=1)
    den = g["w_valid"].sum()
    cmean = num / den
    ar = (tr - cmean.reindex(tr.index)).rename("ar").reset_index()
    piv = ar.pivot(index="event_id", columns="tau", values="ar").reindex(columns=taus)
    return piv


def ar_stats(piv, event_meta):
    cl = event_meta.loc[piv.index, "treated_symbol"].to_numpy()
    codes, u = pd.factorize(cl, sort=True)
    G = len(u)
    arr = piv.to_numpy(dtype=float)
    finite = np.isfinite(arr)
    Ntau = finite.sum(axis=0)
    beta = np.where(Ntau > 0, np.nansum(np.where(finite, arr, 0.0), axis=0) / np.maximum(Ntau, 1), np.nan)
    centered = np.where(finite, arr - beta, 0.0)
    s = np.zeros((G, arr.shape[1]))
    np.add.at(s, codes, centered)
    s = s / np.maximum(Ntau, 1)
    n_ref_rows = int(np.sum(1 + event_meta.loc[piv.index, "k"].to_numpy(dtype=float)))
    c = (G / (G - 1.0)) * ((n_ref_rows - 1.0) / (n_ref_rows - 2.0))
    return beta, s, c, G


def wald_series(beta, s, c, taus, ref_tau, lo, hi, level=False):
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    if level:
        b = beta[idx]
        S = s[:, idx]
    else:
        ref = int(np.where(taus == ref_tau)[0][0])
        b = (beta - beta[ref])[idx]
        S = (s - s[:, [ref]])[:, idx]
    V = c * (S.T @ S)
    w = float(b @ np.linalg.solve(V, b))
    return w, len(idx), float(chi2_p(w, len(idx)))


# ---- independent two-way FE ----
def proj_fe(V, w, stock, date):
    s_codes, s_u = pd.factorize(stock, sort=True)
    d_codes, d_u = pd.factorize(date, sort=True)
    nS, nD = len(s_u), len(d_u)
    p = V.shape[1]
    sw_s = np.bincount(s_codes, weights=w, minlength=nS)
    sw_d = np.bincount(d_codes, weights=w, minlength=nD)
    M = np.zeros((nS, nD))
    np.add.at(M, (s_codes, d_codes), w)
    B_s = np.column_stack([np.bincount(s_codes, weights=w * V[:, j], minlength=nS) for j in range(p)])
    B_d = np.column_stack([np.bincount(d_codes, weights=w * V[:, j], minlength=nD) for j in range(p)])
    V_s = V - (B_s / sw_s[:, None])[s_codes]
    RHS = B_d - M.T @ (B_s / sw_s[:, None])
    A = np.diag(sw_d) - M.T @ (M / sw_s[:, None])
    Gamma = np.linalg.solve(A, RHS)
    Vt = V_s - Gamma[d_codes] + ((M @ Gamma) / sw_s[:, None])[s_codes]
    return Vt, nS, nD


def fe_reg(y, X, w, stock, date, cluster):
    V = np.column_stack([y, X])
    Vt, nS, nD = proj_fe(V, w, stock, date)
    yt, Xt = Vt[:, 0], Vt[:, 1:]
    p = Xt.shape[1]
    XtWX = Xt.T @ (Xt * w[:, None])
    beta = np.linalg.solve(XtWX, Xt.T @ (w * yt))
    e = yt - Xt @ beta
    codes, u = pd.factorize(cluster, sort=True)
    G = len(u)
    agg = np.zeros((G, p))
    np.add.at(agg, codes, Xt * (w * e)[:, None])
    meat = agg.T @ agg
    N = len(y)
    K = nS + nD  # did_estimate.fit_panel_fe: K = n_stock + n_date (p=1 here)
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    inv = np.linalg.inv(XtWX)
    Vb = c * inv @ meat @ inv
    se = np.sqrt(np.diag(Vb))
    tt = beta / se
    return {"coef": float(beta[0]), "se": float(se[0]), "t_stat": float(tt[0]),
            "p_value": float(t_p(float(tt[0]), G - 1)), "n_obs": int(N), "G": G, "K": K,
            "nS": nS, "nD": nD}


def did_est(md, lo, hi, scheme, keep_events=None):
    d = md[(md["tau"] >= lo) & (md["tau"] <= hi)].copy()
    if keep_events is not None:
        d = d[d["event_id"].isin(keep_events)]
    d = d[np.isfinite(d["ret"])].copy()
    is_t = d["is_treated"].to_numpy() == 1
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / d["k"].to_numpy(dtype=float))
    else:
        w = np.ones(len(d))
    x_post = (is_t & (d["tau"].to_numpy() >= 0)).astype(float)
    return fe_reg(d["ret"].to_numpy(dtype=float), x_post, w,
                  d["symbol"].to_numpy(), d["date"].to_numpy(), d["treated_symbol"].to_numpy())


def event_day_flags(db_path, mf):
    tr = mf[mf["is_treated"] == 1][["event_id", "event_date", "treated_symbol"]].copy()
    tr["event_date"] = pd.to_datetime(tr["event_date"])
    tr["d"] = tr["event_date"].dt.strftime("%Y-%m-%d")
    syms = sorted(tr["treated_symbol"].unique())
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            "SELECT symbol, date, high, low, close, adj_close, tradable FROM prices WHERE symbol IN (SELECT symbol FROM symdf) ORDER BY symbol, date"
        ).fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    px["d"] = px["date"].dt.strftime("%Y-%m-%d")
    x = tr.merge(px[["symbol", "d", "high", "low", "ret", "tradable"]],
                 left_on=["treated_symbol", "d"], right_on=["symbol", "d"], how="left", sort=False)
    x["one_price"] = (x["high"] == x["low"]) & (x["ret"].abs() >= 0.045)
    x["extreme"] = x["ret"].abs() >= 0.15
    return x


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    t0 = time.perf_counter()
    db = DEFAULT_DB
    db_stat0 = db.stat()
    o = json.load(open(RESULTS_DIR / "exit_results.json", encoding="utf-8"))
    m = o["metrics"]
    key = pd.read_csv(RESULTS_DIR / "exit_key_numbers.csv")
    rob = pd.read_csv(RESULTS_DIR / "exit_robustness.csv")
    het = pd.read_csv(RESULTS_DIR / "exit_heterogeneity.csv")
    cmp = pd.read_csv(RESULTS_DIR / "exit_compare_enter_exit.csv")
    es = pd.read_csv(RESULTS_DIR / "exit_event_study_coefs.csv")
    mf = pd.read_csv(DATA_DIR / "matched_exit.csv")
    ev = pd.read_csv(DATA_DIR / "events_exit.csv")
    enter = json.load(open(RESULTS_DIR / "did_results.json", encoding="utf-8"))

    # ---------- structure ----------
    chk("exit_results.json: 7 top-level fields", set(o.keys()) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}, str(list(o.keys())))
    chk("agent=st_exit_study; as_of=2026-12-11", o["agent"] == "st_exit_study" and o["as_of"] == "2026-12-11")
    uni_expected = sorted(set(mf["symbol"].astype(str)) | set(mf["treated_symbol"].astype(str)))
    chk("universe: sorted list[str] of matched_exit unique symbols",
        isinstance(o["universe"], list) and all(isinstance(x, str) for x in o["universe"])
        and o["universe"] == uni_expected, f"n={len(o['universe'])} expected={len(uni_expected)}")
    bad = [(k, v) for k, v in m.items() if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v))]
    chk("metrics: finite numeric only", not bad, str(bad[:5]))
    chk("risk: non-empty list, >=4 strings with required topics",
        isinstance(o["risk"], list) and len(o["risk"]) >= 4 and all(isinstance(x, str) and len(x) > 20 for x in o["risk"])
        and all(any(tok in s for s in o["risk"]) for tok in ["摘帽", "非随机", "T-1", "停牌", "对照", "退市", "平行趋势"]),
        f"n={len(o['risk'])}")
    chk("conclusion: matched-sample + not population ATE + no absolute causality",
        all(tok in o["conclusion"] for tok in ["匹配样本内", "不是总体 ATE", "不主张绝对/无条件因果"]))
    chk("params: data_state=真实, is_simulated=false, event=摘帽, window/weighting",
        o["params"].get("data_state") == "真实" and o["params"].get("is_simulated") is False
        and "摘帽" in str(o["params"].get("event_type", "")) and o["params"].get("window") == [-1, 20]
        and o["params"].get("weighting") == "inv_k")
    files = [
        ("exit_results.json", RESULTS_DIR), ("exit_key_numbers.csv", RESULTS_DIR),
        ("exit_robustness.csv", RESULTS_DIR), ("exit_robustness.md", REPORTS_DIR),
        ("exit_heterogeneity.csv", RESULTS_DIR), ("exit_compare_enter_exit.csv", RESULTS_DIR),
        ("exit_event_study_coefs.csv", RESULTS_DIR), ("exit_car_by_event.csv", RESULTS_DIR),
        ("exit_parallel_trend_summary.csv", RESULTS_DIR), ("exit_placebo_series.csv", RESULTS_DIR),
        ("E_报告_摘帽.md", REPORTS_DIR), ("exit_parallel_trend.png", FIGURES_DIR),
        ("exit_compare_enter_exit.png", FIGURES_DIR),
    ]
    missing = [f for f, d in files if not (d / f).exists()]
    chk("all required output files exist", not missing, str(missing))
    for f in ["exit_key_numbers.csv", "exit_robustness.csv", "exit_heterogeneity.csv", "exit_compare_enter_exit.csv",
              "exit_event_study_coefs.csv", "exit_car_by_event.csv", "exit_placebo_series.csv"]:
        df = pd.read_csv(RESULTS_DIR / f)
        chk(f"{f}: no infinite numeric values",
            not any(pd.api.types.is_numeric_dtype(df[t]) and np.isinf(df[t]).any() for t in df.columns))
        if f == "exit_key_numbers.csv":
            core = ["coef", "se", "t_stat", "p_value"]
            chk("exit_key_numbers.csv: core estimates finite in main sections",
                not df[core].isna().any().any())
        if f == "exit_robustness.csv":
            chk("exit_robustness.csv: coef present in every row", not df["coef"].isna().any())

    # ---------- independent long table ----------
    md, pm, cal, px = load_long(db, mf)
    taus_ext = np.arange(TAU_LO, TAU_HI + 1, dtype=int)
    taus = TAU
    chk("sample: events=229, controls=586, rows=815, treated_symbols=224, universe=690",
        len(pm) == 815 and int((pm["is_treated"] == 1).sum()) == 229
        and int((pm["is_treated"] == 0).sum()) == 586
        and pm.loc[pm["is_treated"] == 1, "treated_symbol"].nunique() == 224
        and len(uni_expected) == 690,
        f"rows={len(pm)} treated={int((pm['is_treated']==1).sum())}")
    # T-1 suspension / T tradable / T-2
    tr_md = md[(md["is_treated"] == 1) & (md["tau"].isin([-2, -1, 0]))]
    for tau_i, name, exp in [(-1, "T-1 tradable=false", 0), (0, "T tradable=true", 1), (-2, "T-2 tradable", None)]:
        sub = tr_md[tr_md["tau"] == tau_i]
        if name == "T-1 tradable=false":
            chk("T-1: all 229 treated suspended", int((sub["tradable"] == 0).sum()) == 229, f"n={int((sub['tradable']==0).sum())}")
        elif name == "T tradable=true":
            chk("T: all 229 treated tradable", int((sub["tradable"] == 1).sum()) == 229, f"n={int((sub['tradable']==1).sum())}")
        else:
            chk("T-2: treated tradable count matches metrics", int((sub["tradable"] == 1).sum()) == m["n_events_t_minus_2_tradable"],
                f"got={int((sub['tradable']==1).sum())} exp={m['n_events_t_minus_2_tradable']}")

    # ---------- default estimates ----------
    def key_row(lo, hi, w):
        lab = f"[{lo:+d},{hi:+d}]"
        return key[(key["section"] == "att_window") & (key["window"] == lab) & (key["weighting"] == w)].iloc[0]

    for scheme in ("inv_k", "equal"):
        y, v = pair_window(md, -1, 20)
        r = est_event(pm, y, v, scheme)
        exp = est_event(pm, y, v, scheme)
        if scheme == "inv_k":
            close("default ATT inv_k coef", r["coef"], m["att_car_20"])
            close("default ATT inv_k se", r["se"], m["att_car_20_se"])
            close("default ATT inv_k t", r["t_stat"], m["t_stat"])
            close("default ATT inv_k p", r["p_value"], m["p_value"], atol=1e-12, rtol=1e-6)
            chk("default ATT inv_k counts (n_events/n_controls/n_symbols/n_obs)",
                (r["n_events"], r["n_controls"], r["n_symbols"], r["n_obs"]) ==
                (m["n_events"], m["n_controls"], m["n_symbols"], m["n_obs"]),
                f"{r['n_events']}/{r['n_controls']}/{r['n_symbols']}/{r['n_obs']}")
        else:
            close("default ATT equal coef", r["coef"], m["att_car_20_equal"])
            close("default ATT equal se", r["se"], m["att_car_20_equal_se"])
            close("default ATT equal p", r["p_value"], m["att_car_20_equal_p"], atol=1e-12, rtol=1e-6)
        # key numbers default row
        kr = key_row(-1, 20, scheme)
        close(f"key_numbers default [{scheme}] coef", kr["coef"], r["coef"])
        close(f"key_numbers default [{scheme}] se", kr["se"], r["se"])
    # pre CAR
    for scheme in ("inv_k", "equal"):
        y, v = pair_window(md, -60, -11)
        r = est_event(pm, y, v, scheme)
        if scheme == "inv_k":
            close("pre CAR inv_k", r["coef"], m["pre_car_m60_m11"])
            close("pre CAR inv_k se", r["se"], m["pre_car_m60_m11_se"])
            close("pre CAR inv_k p", r["p_value"], m["pre_car_m60_m11_p"], atol=1e-12, rtol=1e-6)
        else:
            close("pre CAR equal", r["coef"], m["pre_car_m60_m11_equal"])
    # alt windows
    for lo, hi in [(-1, 10), (-5, 20), (-1, 30), (0, 10), (0, 20), (0, 60), (-10, 20), (-60, 60)]:
        for scheme in ("inv_k", "equal"):
            y, v = pair_window(md, lo, hi)
            r = est_event(pm, y, v, scheme)
            kr = key_row(lo, hi, scheme)
            close(f"key_numbers window [{lo:+d},{hi:+d}] {scheme} coef", kr["coef"], r["coef"])
            close(f"key_numbers window [{lo:+d},{hi:+d}] {scheme} p", kr["p_value"], r["p_value"], atol=1e-12, rtol=1e-5)

    # ---------- DID ----------
    for scheme in ("inv_k", "equal"):
        r = did_est(md, -1, 20, scheme)
        if scheme == "inv_k":
            close("DID inv_k coef", r["coef"], m["did_coef"])
            close("DID inv_k se", r["se"], m["did_se"])
            close("DID inv_k t", r["t_stat"], m["did_t"])
            close("DID inv_k p", r["p_value"], m["did_p"], atol=1e-15, rtol=1e-4)
            chk("DID inv_k n_obs=17930, nS=690, nD=960", r["n_obs"] == m["did_n_obs"] and r["nS"] == 690 and r["nD"] == 960,
                f"N={r['n_obs']} nS={r['nS']} nD={r['nD']}")
        else:
            close("DID equal coef", r["coef"], m["did_coef_equal"])
            close("DID equal se", r["se"], m["did_se_equal"])
            close("DID equal p", r["p_value"], m["did_p_equal"], atol=1e-15, rtol=1e-4)

    # ---------- event-study AR: independent AR matrix ----------
    piv = ar_matrix(md, taus)
    ev_meta = pm[pm["is_treated"] == 1].set_index("event_id")[["treated_symbol", "k"]]
    beta, s, c, G = ar_stats(piv, ev_meta)
    ref = int(np.where(taus == -1)[0][0])
    dcoef = beta - beta[ref]
    dS = s - s[:, [ref]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tt = dcoef / se
    pv = np.array([t_p(x, G - 1) for x in tt])
    se_raw = np.sqrt(c * (s * s).sum(axis=0))
    tr_raw = beta / se_raw
    pv_raw = np.array([t_p(x, G - 1) for x in tr_raw])
    esi = es[es["spec"] == "ar_inv_k"].sort_values("rel_day").reset_index(drop=True)
    chk("event-study AR series: rel_day matches -60..+60", esi["rel_day"].tolist() == taus.tolist())
    close("event-study max|coef diff| vs exit_event_study_coefs.csv", float(np.max(np.abs(esi["coef"].to_numpy() - dcoef))), 0.0, atol=1e-8, rtol=0)
    close("event-study max|se diff|", float(np.max(np.abs(esi["se"].to_numpy() - se))), 0.0, atol=1e-7, rtol=0)
    close("event-study max|ar_mean diff|", float(np.max(np.abs(esi["ar_mean"].to_numpy() - beta))), 0.0, atol=1e-10, rtol=0)
    close("event-day raw AR", beta[int(np.where(taus == 0)[0][0])], m["event_day_ar_mean"])
    close("event-day coef (rel -1)", dcoef[int(np.where(taus == 0)[0][0])], m["event_day_coef"])
    close("reference-day AR", beta[ref], m["ar_at_reference_day"])
    # raw & normalized Wald
    w_raw, df, p_raw = wald_series(beta, s, c, taus, -1, -60, -11, level=True)
    w_norm, _, p_norm = wald_series(beta, s, c, taus, -1, -60, -11, level=False)
    close("pre raw-level Wald chi2", w_raw, m["pre_wald_raw_chi2"], rtol=1e-7)
    close("pre raw-level Wald p", p_raw, m["pre_wald_raw_p"], atol=1e-9, rtol=1e-5)
    close("pre normalized Wald chi2", w_norm, m["pre_wald_chi2"], rtol=1e-7)
    close("pre normalized Wald p", p_norm, m["pre_wald_p"], atol=1e-14, rtol=1e-5)
    # near pre mean raw AR
    idxn = np.where((taus >= -10) & (taus <= -2))[0]
    near = float(beta[idxn].mean())
    sgn = s[:, idxn].sum(axis=1) / len(idxn)
    near_se = math.sqrt(c * float((sgn * sgn).sum()))
    close("near pre mean raw AR", near, m["near_pre_mean_ar"])
    close("near pre mean raw AR se", near_se, m["near_pre_mean_ar_se"], rtol=1e-6)
    # pre coef p<0.05 count
    chk("pre normalized coefs all p<0.05 (reference-day offset evidence)",
        int((pv[(taus >= -60) & (taus <= -11)] < 0.05).sum()) == 50,
        f"n={int((pv[(taus >= -60) & (taus <= -11)] < 0.05).sum())}")

    # ---------- volume / turnover ----------
    def volume_metrics(scheme):
        # pivot volume & turnover by pair_row x tau
        vp = md.pivot(index="pair_row", columns="tau", values="volume")
        tp = md.pivot(index="pair_row", columns="tau", values="turnover")
        trp = md.pivot(index="pair_row", columns="tau", values="tradable")
        pre = [t for t in range(-60, -10)]
        post = [t for t in range(0, 21)]
        post60 = [t for t in range(0, 61)]

        def prep(mat):
            base_vals = mat[pre].to_numpy(dtype=float)
            tr_vals = trp[pre].to_numpy(dtype=float)
            ok = (tr_vals == 1) & np.isfinite(base_vals) & (base_vals > 0)
            cnt = ok.sum(axis=1)
            s_ = np.where(ok, base_vals, 0.0).sum(axis=1)
            base = np.where(cnt >= MIN_BASE_DAYS, s_ / np.maximum(cnt, 1), np.nan)
            arr = mat.to_numpy(dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                lr = np.log(np.where((arr > 0) & np.isfinite(arr)
                                     & np.isfinite(base)[:, None] & (base[:, None] > 0),
                                     arr / base[:, None], np.nan))
            lv = lr
            post60_idx = [mat.columns.get_loc(t) for t in post60]
            pool = lv[:, post60_idx].ravel()
            lo, hi = np.percentile(pool[np.isfinite(pool)], np.array(WINSOR_Q) * 100)
            lw = np.clip(lv, lo, hi)
            post_idx = [mat.columns.get_loc(t) for t in post]
            sub = lw[:, post_idx]
            fin = np.isfinite(sub)
            cntp = fin.sum(axis=1)
            y = np.where(cntp >= MIN_LEVEL_DAYS, np.where(fin, sub, 0.0).sum(axis=1) / np.maximum(cntp, 1), np.nan)
            valid = np.isfinite(base) & (base > 0) & np.isfinite(y)
            return y, valid

        yv, valv = prep(vp)
        yt, valt = prep(tp)
        return (est_event(pm, pd.Series(yv, index=pm.index), pd.Series(valv, index=pm.index), scheme),
                est_event(pm, pd.Series(yt, index=pm.index), pd.Series(valt, index=pm.index), scheme))

    for scheme in ("inv_k", "equal"):
        rv, rt = volume_metrics(scheme)
        if scheme == "inv_k":
            close("log volume inv_k coef", rv["coef"], m["log_vol_0_p20_inv_k"])
            close("log volume inv_k se", rv["se"], m["log_vol_0_p20_inv_k_se"])
            close("log turnover inv_k coef", rt["coef"], m["log_turn_0_p20_inv_k"])
            close("log turnover inv_k se", rt["se"], m["log_turn_0_p20_inv_k_se"])
            chk("volume counts: log vol n=227/580/807, log turn n=225/576/801",
                (rv["n_events"], rv["n_controls"], rv["n_obs"]) == (227, 580, 807)
                and (rt["n_events"], rt["n_controls"], rt["n_obs"]) == (225, 576, 801),
                f"v={rv['n_events']}/{rv['n_controls']}/{rv['n_obs']} t={rt['n_events']}/{rt['n_controls']}/{rt['n_obs']}")
        else:
            close("log volume equal coef", rv["coef"], m["log_vol_0_p20_equal"])
            close("log turnover equal coef", rt["coef"], m["log_turn_0_p20_equal"])

    # ---------- one-price / extreme flags (independent) ----------
    xflags = event_day_flags(db, mf)
    onep_ids = set(xflags.loc[xflags["one_price"], "event_id"].astype(str))
    ext_ids = set(xflags.loc[xflags["extreme"], "event_id"].astype(str))
    chk("one-price/limit-like T events = 32", len(onep_ids) == m["n_oneprice_limit_T"] == 32, f"got={len(onep_ids)}")
    chk("extreme T events |ret|>=15% = 5", len(ext_ids) == m["n_extreme_T_15"] == 5, f"got={len(ext_ids)}")
    chk("one-price events: high==low & |ret|>=4.5%; extremes subset/overlap as expected",
        onep_ids <= set(xflags["event_id"]) and len(onep_ids | ext_ids) == 36, f"union={len(onep_ids | ext_ids)}")

    # ---------- placebo T-60 (independent) ----------
    for s_ in (60, 80):
        y, v = pair_window(md, -s_ - 1, -s_ + 20)
        r = est_event(pm, y, v, "inv_k")
        rr = rob[(rob["section"] == "placebo") & (rob["weighting"] == "inv_k") & (rob["sample"] == f"shift={s_}")].iloc[0]
        close(f"placebo shift={s_} inv_k coef", rr["coef"], r["coef"])
        close(f"placebo shift={s_} inv_k p", rr["p_value"], r["p_value"], atol=1e-12, rtol=1e-5)
    y, v = pair_window(md, -61, -40)
    r = est_event(pm, y, v, "equal")
    rr = rob[(rob["section"] == "placebo") & (rob["weighting"] == "equal") & (rob["sample"] == "shift=60")].iloc[0]
    close("placebo shift=60 equal coef", rr["coef"], r["coef"])

    # ---------- strict 1:3 ----------
    strict_ids = set(pm.loc[(pm["is_treated"] == 1) & (pm["k"] == 3), "event_id"])
    y, v = pair_window(md, -1, 20)
    rs = est_event(pm, y, v, "inv_k", keep_events=strict_ids)
    rr = rob[(rob["section"] == "strict_1to3") & (rob["outcome"] == "car_matched") & (rob["weighting"] == "inv_k")].iloc[0]
    close("strict 1:3 ATT inv_k", rr["coef"], rs["coef"])
    close("strict 1:3 n_events", rr["n_events"], rs["n_events"])
    rd = did_est(md, -1, 20, "inv_k", keep_events=strict_ids)
    rr = rob[(rob["section"] == "strict_1to3") & (rob["outcome"] == "ret") & (rob["weighting"] == "inv_k")].iloc[0]
    close("strict 1:3 DID inv_k", rr["coef"], rd["coef"])
    close("strict 1:3 DID n_obs", rr["n_obs"], rd["n_obs"])

    # ---------- exclusions ----------
    # flags derived independently
    trd = md.pivot(index="pair_row", columns="tau", values="tradable")
    event_pair = pm.reset_index()
    def ev_flag(pair_mask, who):
        s_ = set()
        if who in ("treated", "any"):
            s_ |= set(event_pair.loc[pair_mask & (event_pair["is_treated"] == 1), "event_id"])
        if who in ("control", "any"):
            s_ |= set(event_pair.loc[pair_mask & (event_pair["is_treated"] == 0), "event_id"])
        return s_
    def pair_any_zero(lo, hi):
        sub = trd[[t for t in range(lo, hi + 1)]]
        return (sub == 0).any(axis=1).to_numpy()
    susp_post = ev_flag(pair_any_zero(0, 20), "any")
    ctl_susp = ev_flag(pair_any_zero(-1, 20), "control")
    union_susp = susp_post | ctl_susp
    cases = {
        "extreme_T_15": ext_ids,
        "oneprice_T": onep_ids,
        "extreme_or_oneprice_T": ext_ids | onep_ids,
        "any_susp_post": susp_post,
        "ctl_susp_window": ctl_susp,
        "extreme_or_oneprice_or_susp": ext_ids | onep_ids | union_susp,
    }
    all_ids = set(pm.loc[pm["is_treated"] == 1, "event_id"])
    for name, fl in cases.items():
        keep = all_ids - fl
        y, v = pair_window(md, -1, 20)
        r = est_event(pm, y, v, "inv_k", keep_events=keep)
        rr = rob[(rob["section"] == "exclusion") & (rob["outcome"] == "car_matched") & (rob["sample"] == f"excl_{name}")].iloc[0]
        close(f"exclusion {name} ATT", rr["coef"], r["coef"])
        close(f"exclusion {name} p", rr["p_value"], r["p_value"], atol=1e-12, rtol=1e-5)
    # DID for extreme_or_oneprice and any_susp_post
    for name in ("extreme_or_oneprice_T", "any_susp_post"):
        keep = all_ids - cases[name]
        rd = did_est(md, -1, 20, "inv_k", keep_events=keep)
        rr = rob[(rob["section"] == "exclusion") & (rob["outcome"] == "ret") & (rob["sample"] == f"excl_{name}")].iloc[0]
        close(f"exclusion {name} DID", rr["coef"], rd["coef"])
        close(f"exclusion {name} DID p", rr["p_value"], rd["p_value"], atol=1e-12, rtol=1e-4)
    # event-study AR excluding extreme_or_oneprice day0
    sub_ids = all_ids - (ext_ids | onep_ids)
    md_sub = md[md["event_id"].isin(sub_ids)]
    piv2 = ar_matrix(md_sub, taus)
    beta2, s2, c2, G2 = ar_stats(piv2, ev_meta)
    esi2 = es[es["spec"] == "ar_inv_k_excl_extreme_or_oneprice"].set_index("rel_day")
    close("excl ext_or_one event-study day0 AR", esi2.loc[0, "ar_mean"], beta2[int(np.where(taus == 0)[0][0])])

    # ---------- heterogeneity (year & size) ----------
    for yy in sorted(pm.loc[pm["is_treated"] == 1, "year"].unique()):
        keep = set(pm.loc[(pm["is_treated"] == 1) & (pm["year"] == yy), "event_id"])
        y, v = pair_window(md, -1, 20)
        r = est_event(pm, y, v, "inv_k", keep_events=keep)
        hh = het[(het["dimension"] == "year") & (het["group"] == str(int(yy)))].iloc[0]
        close(f"heterogeneity year {int(yy)} ATT", hh["att_coef"], r["coef"])
        close(f"heterogeneity year {int(yy)} p", hh["att_p"], r["p_value"], atol=1e-12, rtol=1e-4)
    trpm = pm[pm["is_treated"] == 1]
    med = float(np.nanmedian(trpm["log_mktcap"]))
    for lab, cond in [("small (<=median)", trpm["log_mktcap"] <= med), ("large (>median)", trpm["log_mktcap"] > med)]:
        keep = set(trpm.loc[cond, "event_id"])
        y, v = pair_window(md, -1, 20)
        r = est_event(pm, y, v, "inv_k", keep_events=keep)
        hh = het[(het["dimension"] == "size") & (het["group"] == lab)].iloc[0]
        close(f"heterogeneity size {lab} ATT", hh["att_coef"], r["coef"])

    # ---------- comparison with enter ----------
    em = enter["metrics"]
    checks_cmp = [
        ("att_car_m1_p20", em["att_car_20"]), ("att_car_m1_p20_se", em["att_car_20_se"]),
        ("t_stat", em["t_stat"]), ("p_value", em["p_value"]),
        ("did_coef", em["did_fe"]["ret_m1_p20_inv_k"]["coef"]),
        ("did_se", em["did_fe"]["ret_m1_p20_inv_k"]["se"]),
        ("did_t", em["did_fe"]["ret_m1_p20_inv_k"]["t_stat"]),
        ("did_n_obs", em["did_fe"]["ret_m1_p20_inv_k"]["n_obs"]),
        ("pre_car_m60_m11", em["car_windows"]["car_m60_m11_pre"]["coef"]),
        ("log_vol", em["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"]),
        ("log_turn", em["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"]),
    ]
    for metric, expv in checks_cmp:
        row = cmp[cmp["metric"] == metric].iloc[0]
        close(f"compare enter_value {metric} == did_results.json", row["enter_value"], float(expv))
    for metric, expv in [("att_car_m1_p20", m["att_car_20"]), ("att_car_m1_p20_se", m["att_car_20_se"]),
                         ("did_coef", m["did_coef"]), ("did_se", m["did_se"]), ("pre_car_m60_m11", m["pre_car_m60_m11"]),
                         ("log_vol", m["log_vol_0_p20_inv_k"])]:
        row = cmp[cmp["metric"] == metric].iloc[0]
        close(f"compare exit_value {metric} == exit_results.json", row["exit_value"], float(expv))

    # ---------- report text ----------
    rep = (REPORTS_DIR / "E_报告_摘帽.md").read_text(encoding="utf-8")
    for sec in ["## 摘要", "## 1 事件与识别策略", "## 2 数据与样本", "## 3 主结果", "## 4 稳健性", "## 5 局限", "## 6 与戴帽对比", "## 7 可复算"]:
        chk(f"report contains section {sec}", sec in rep)
    for tok in [f"{m['att_car_20']*100:+.3f}%", f"{m['did_coef']*100:+.3f}%", "摘帽", "T-1", "停牌", "350", "229", "586", "815", "did_results.json"]:
        chk(f"report mentions {tok}", tok in rep)
    chk("report mentions T definition & T-1 suspension & control design",
        all(t in rep for t in ["is_st", "不是摘帽公告日", "同事件日、同行业", "1:3", "卡尺"]))
    robmd = (REPORTS_DIR / "exit_robustness.md").read_text(encoding="utf-8")
    chk("exit_robustness.md mentions pre-trend/placebo/strict/exclusion & not-done list",
        all(t in robmd for t in ["平行趋势", "安慰剂", "严格 1:3", "剔除", "没做"]))
    # verify no static numbers from default enter report in exit risk (e.g. -23.696% in conclusion/risk not expected)
    chk("exit risk/conclusion do not use enter default numbers", all(tok not in " ".join(o["risk"]) + o["conclusion"] for tok in ["-23.696%", "1.96%", "t=1.65", "EV0306"]))
    # DB unchanged by verification
    db_stat1 = db.stat()
    chk("market.duckdb not modified by verification (size/mtime)",
        (db_stat0.st_size, db_stat0.st_mtime_ns) == (db_stat1.st_size, db_stat1.st_mtime_ns),
        f"size={db_stat1.st_size}")

    npass = sum(1 for x in CHECKS if x["passed"])
    nfail = len(CHECKS) - npass
    print("\n" + "=" * 78)
    print(f"SUMMARY: {npass} PASS / {nfail} FAIL / {len(CHECKS)} checks; elapsed {time.perf_counter()-t0:.1f}s")
    print("=" * 78)
    # write exit_verification.md
    lines = ["# ST 摘帽（exit）独立复核摘要（exit_verification.md）", "",
             f"- 复核时间由运行日志记录；共 {len(CHECKS)} 项：**{npass} PASS / {nfail} FAIL**；"
             f"耗时 {time.perf_counter()-t0:.1f}s（写入本行仅为复核摘要，非估计结果）。",
             "- 独立实现：不调用 `exit_estimate.py` 的估计函数；从 `market.duckdb` + `matched_exit.csv` 重建长表（τ∈[-140,+60]），"
             "独立事件层 WLS（CR1）、独立双向 FE（Schur 补）、独立 AR 影响函数、独立量能基准/缩尾；"
             "对照 `exit_results.json`、`exit_key_numbers.csv`、`exit_robustness.csv`、`exit_heterogeneity.csv`、`exit_compare_enter_exit.csv`、报告。",
             "", "## 失败项", ""]
    if nfail:
        lines += [f"- {x['name']}：{x['detail']}" for x in CHECKS if not x["passed"]]
    else:
        lines.append("- 无")
    lines += ["", "## 全部检查（名称 / 结果 / 说明）", ""]
    for x in CHECKS:
        lines.append(f"- {'PASS' if x['passed'] else 'FAIL'} | {x['name']} | {x['detail']}")
    (REPORTS_DIR / "exit_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("[verify] wrote exit_verification.md")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
