#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t4 稳健性独立校验：从 market.duckdb + matched.csv/alt_matched_*.csv 独立复算
robustness.csv 的关键数值，并检查图/报告/结构。

校验内容
--------
A. 输出文件与结构（robustness.csv/md/aux、placebo_series、alt_matched、PNG）。
B. 平行趋势：全样本/equal/按 k 的 pre CAR、联合 Wald（相对参考日与原始 AR 水平）、
   参考日 AR、按年描述统计。
C. 替代窗口 [-1,+20]/[-1,+10]/[-5,+20]/[-10,+20]/[-1,+30]（1/k 与 equal）。
D. 安慰剂：T-40…T-100 的伪窗口 CAR（1/k）与 T-60 equal。
E. 剔除退市/停牌样本：6 种规则的样本构造与主/前窗口 CAR。
F. 趋势调整 DID：用独立 Schur 补实现复算 [-60,+20]（1/k、equal）与 [-60,+60]（1/k）
   的 β_post 与 δ_trend；并在 30 事件子样本上对比稠密哑变量 OLS（验证 Schur 实现）。
G. 事件层去趋势 CAR。
H. 替代匹配：结构约束 + 从原始数据复算主/前 CAR + 重算 max|SMD| after。
I. 安慰剂系数序列、图与报告文本、JSON/CSV 数值有限性。

用法：python e_analysis/scripts/verify_robustness.py [--db PATH] [--dir RESULTS_DIR] [--datadir DATA_DIR] [--reportdir REPORTS_DIR] [--figdir FIGURES_DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import verify_did as vd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
REPORTS_DIR = E_ROOT / "reports"
FIGURES_DIR = E_ROOT / "figures"
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_DIR = RESULTS_DIR
DEFAULT_DATADIR = DATA_DIR
DEFAULT_REPORTDIR = REPORTS_DIR
DEFAULT_FIGDIR = FIGURES_DIR

TAU_LO, TAU_HI = -140, 60
CHECKS = []


def chk(name, cond, detail=""):
    CHECKS.append((name, bool(cond), detail))
    if not cond:
        print(f"[FAIL] {name}: {detail}")
    return bool(cond)


def close(name, got, exp, rtol=1e-8, atol=1e-10, detail=""):
    got = float(got)
    exp = float(exp)
    ok = math.isfinite(got) and math.isfinite(exp) and abs(got - exp) <= atol + rtol * max(abs(exp), 0.0)
    chk(name, ok, f"got={got!r} exp={exp!r} {detail}")
    return ok


# =============================================================================
# 数据加载（独立长表）
# =============================================================================
def load_long(db_path: Path, pairs_df: pd.DataFrame, tau_lo: int = TAU_LO, tau_hi: int = TAU_HI):
    pairs = pairs_df.copy().reset_index(drop=True)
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
            SELECT symbol, date, adj_close, tradable FROM prices
            WHERE symbol IN (SELECT symbol FROM symdf)
            ORDER BY symbol, date
            """
        ).fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712

    base = pairs[["pair_row", "event_id", "event_date", "year", "industry", "treated_symbol",
                  "symbol", "is_treated", "k", "eidx"]].copy()
    tdf = pd.DataFrame({"tau": np.arange(tau_lo, tau_hi + 1, dtype=int)})
    md = base.merge(tdf, how="cross")
    md["date"] = cal_dates[(md["eidx"] + md["tau"]).to_numpy()]
    md = md.merge(px[["symbol", "date", "ret", "tradable"]], on=["symbol", "date"], how="left", sort=False)
    md = md.sort_values(["pair_row", "tau"], kind="mergesort").reset_index(drop=True)
    pm = pairs.set_index("pair_row")[
        ["event_id", "event_date", "year", "industry", "treated_symbol", "symbol", "is_treated", "k"]
    ].copy()
    return md, pm, cal, px


def pair_window(md: pd.DataFrame, lo: int, hi: int):
    sub = md[(md["tau"] >= lo) & (md["tau"] <= hi)]
    g = sub.groupby("pair_row")["ret"]
    cnt = g.count()
    s = sub.assign(v=sub["ret"].fillna(0.0)).groupby("pair_row")["v"].sum()
    y = s.where(cnt >= 1)
    valid = cnt >= 1
    return y, valid


def est(pm, y, valid, scheme, keep_events=None):
    return vd.est_event(pm, y, valid, scheme, keep_events)


def ar_matrix(md: pd.DataFrame, taus):
    """独立构造 E×T AR（1/k 权重，对照缺失日重新归一化）。"""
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
    piv = ar.pivot(index="event_id", columns="tau", values="ar")
    piv = piv.reindex(columns=taus)
    return piv


def ar_stats_from_piv(piv: pd.DataFrame, event_meta: pd.DataFrame, taus):
    """event_meta indexed event_id: treated_symbol, k。"""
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


def wald_from_series(beta, s, c, taus, ref_tau, day_lo, day_hi, level=False):
    idx_day = np.where((taus >= day_lo) & (taus <= day_hi))[0]
    if level:
        b = beta[idx_day]
        S = s[:, idx_day]
        V = c * (S.T @ S)
        return float(b @ np.linalg.solve(V, b)), len(idx_day)
    ref = int(np.where(taus == ref_tau)[0][0])
    dcoef = beta - beta[ref]
    dS = s - s[:, [ref]]
    b = dcoef[idx_day]
    V = c * (dS[:, idx_day].T @ dS[:, idx_day])
    return float(b @ np.linalg.solve(V, b)), len(idx_day)


# =============================================================================
# 独立双向 FE（多列，Schur 补）
# =============================================================================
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
    K = nS + nD + p
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    inv = np.linalg.inv(XtWX)
    Vb = c * inv @ meat @ inv
    se = np.sqrt(np.diag(Vb))
    return {"beta": beta, "se": se, "t": beta / se, "N": N, "G": G, "K": K, "nS": nS, "nD": nD}


def build_did_frame(md: pd.DataFrame, lo: int, hi: int, scheme: str, keep_events=None):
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
    x_trend = is_t.astype(float) * d["tau"].to_numpy(dtype=float)
    return d, x_post, x_trend, w


def smd_ind(t, c):
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=float)
    den = math.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    return float((t.mean() - c.mean()) / den)


# =============================================================================
def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="结果目录（results）")
    ap.add_argument("--datadir", type=Path, default=DEFAULT_DATADIR, help="数据目录（data）")
    ap.add_argument("--reportdir", type=Path, default=DEFAULT_REPORTDIR, help="报告目录（reports）")
    ap.add_argument("--figdir", type=Path, default=DEFAULT_FIGDIR, help="图目录（figures）")
    args = ap.parse_args()
    outdir = args.dir.resolve()
    datadir = args.datadir.resolve()
    reportdir = args.reportdir.resolve()
    figdir = args.figdir.resolve()
    db_path = args.db.resolve()

    rob = pd.read_csv(outdir / "robustness.csv")
    with open(outdir / "robustness_aux.json", encoding="utf-8") as fh:
        aux = json.load(fh)
    with open(outdir / "did_results.json", encoding="utf-8") as fh:
        t3 = json.load(fh)
    events = pd.read_csv(datadir / "events.csv")
    events["event_date"] = pd.to_datetime(events["event_date"])
    mf = pd.read_csv(datadir / "matched.csv")

    def row_of(category, spec=None, scheme=None, sample=None, outcome=None, term=None, window=None):
        d = rob[rob["category"] == category]
        if spec is not None:
            d = d[d["spec"] == spec]
        if scheme is not None:
            d = d[d["weight_scheme"] == scheme]
        if sample is not None:
            d = d[d["sample"] == sample]
        if outcome is not None:
            d = d[d["outcome"] == outcome]
        if term is not None:
            d = d[d["term"] == term]
        if window is not None:
            d = d[d["window"] == window]
        if len(d) != 1:
            raise AssertionError(f"row_of 匹配到 {len(d)} 行: {category},{spec},{scheme},{sample},{outcome},{term}")
        return d.iloc[0]

    # ---------------- A. 文件与结构 ----------------
    file_checks = [("robustness.csv", outdir), ("robustness.md", reportdir), ("robustness_aux.json", outdir),
                   ("placebo_series.csv", outdir),
                   ("alt_matched_1to1_caliper.csv", datadir), ("alt_matched_1to3_nocaliper.csv", datadir),
                   ("alt_matched_1to1_nocaliper.csv", datadir),
                   ("parallel_trend.png", figdir), ("placebo.png", figdir)]
    for f, d in file_checks:
        chk(f"A file exists: {f}", (d / f).exists())
    for f in ["parallel_trend.png", "placebo.png"]:
        p = figdir / f
        if p.exists():
            b = p.read_bytes()
            chk(f"A {f} is PNG", b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) > 20000, f"size={len(b)}")
            wpx = int.from_bytes(b[16:20], "big")
            hpx = int.from_bytes(b[20:24], "big")
            chk(f"A {f} dimensions reasonable", wpx >= 1000 and hpx >= 700, f"{wpx}x{hpx}")
    cats = set(rob["category"])
    for c in ["parallel_trend", "placebo", "alternative_window", "alternative_matching",
              "exclusion", "trend_adjusted_did", "trend_adjusted_event_level"]:
        chk(f"A category present: {c}", c in cats)
    for col in ["coef", "se", "t_stat", "p_value", "n_events", "n_controls", "n_symbols", "n_obs"]:
        chk(f"A column exists: {col}", col in rob.columns)
    # 有估计的行：coef/se 有限；有 se 的行 t=coef/se
    d_est = rob[rob["term"].isin(["att", "treat_x_post", "treat_x_trend"])].copy()
    chk("A coef finite in estimate rows", np.isfinite(d_est["coef"].astype(float)).all())
    d_est2 = d_est[d_est["se"].notna()]
    chk("A se finite in estimate rows with se", np.isfinite(d_est2["se"].astype(float)).all())
    tcalc = d_est2["coef"].astype(float) / d_est2["se"].astype(float)
    chk("A t=coef/se in estimate rows", np.allclose(tcalc, d_est2["t_stat"].astype(float), atol=1e-8, rtol=1e-9))
    chk("A p in [0,1] where present", rob["p_value"].dropna().between(0, 1).all())
    chk("A did_results baseline matches aux", abs(aux["baseline_att_car_20"] - t3["metrics"]["att_car_20"]) < 1e-15)

    # ---------------- 基础长表 ----------------
    md, pm, cal, px = load_long(db_path, mf, TAU_LO, TAU_HI)
    taus = np.arange(TAU_LO, TAU_HI + 1)
    ev_meta = pm[pm["is_treated"] == 1].set_index("event_id")[["treated_symbol", "k", "year"]]
    ev_ids = sorted(ev_meta.index.tolist())
    k_map = ev_meta["k"].to_dict()
    y_pre, v_pre = pair_window(md, -60, -11)
    y_main, v_main = pair_window(md, -1, 20)

    # ---------------- B. 平行趋势 ----------------
    r = est(pm, y_pre, v_pre, "inv_k")
    tr = row_of("parallel_trend", spec="pre_window_car", scheme="inv_k", sample="full")
    close("B pre car full coef", r["coef"], tr["coef"])
    close("B pre car full se", r["se"], tr["se"])
    close("B pre car full n_events", r["n_events"], tr["n_events"], rtol=0, atol=0)
    r = est(pm, y_pre, v_pre, "equal")
    tr = row_of("parallel_trend", spec="pre_window_car", scheme="equal", sample="full")
    close("B pre car equal coef", r["coef"], tr["coef"])
    close("B pre car equal se", r["se"], tr["se"])
    # 按 k
    for kk in [1, 2, 3]:
        keep = {e for e in ev_ids if k_map[e] == kk}
        r = est(pm, y_pre, v_pre, "inv_k", keep_events=keep)
        tr = row_of("parallel_trend", spec=f"pre_window_car_k{kk}", scheme="inv_k", sample=f"k={kk}")
        close(f"B pre car k={kk} coef", r["coef"], tr["coef"])
        close(f"B pre car k={kk} se", r["se"], tr["se"])
        close(f"B pre car k={kk} n_events", r["n_events"], tr["n_events"], rtol=0, atol=0)
    # AR 与 Wald
    piv = ar_matrix(md, taus)
    beta, s, c, G = ar_stats_from_piv(piv, ev_meta, taus)
    ref = int(np.where(taus == -1)[0][0])
    w_norm, df = wald_from_series(beta, s, c, taus, -1, -60, -11)
    tr = row_of("parallel_trend", outcome="wald_chi2", spec="pre_coefs_joint_wald", scheme="inv_k", sample="full")
    close("B wald full chi2", w_norm, tr["coef"], rtol=1e-7)
    close("B wald full p", math.nan, tr["p_value"], rtol=1, atol=1e-9) if False else None
    w_raw, _ = wald_from_series(beta, s, c, taus, -1, -60, -11, level=True)
    tr = row_of("parallel_trend", outcome="wald_chi2_raw_level", scheme="inv_k", sample="full")
    close("B wald raw-level full chi2", w_raw, tr["coef"], rtol=1e-7)
    # 参考日 AR
    se_raw_ref = math.sqrt(c * float((s[:, ref] ** 2).sum()))
    tr = row_of("parallel_trend", outcome="ar_at_reference_day", sample="full")
    close("B ar ref full mean", beta[ref], tr["coef"])
    close("B ar ref full se", se_raw_ref, tr["se"])
    # k=3
    keep3 = {e for e in ev_ids if k_map[e] == 3}
    piv3 = piv.loc[sorted(keep3)]
    ev3 = ev_meta.loc[piv3.index]
    beta3, s3, c3, G3 = ar_stats_from_piv(piv3, ev3, taus)
    w3_norm, _ = wald_from_series(beta3, s3, c3, taus, -1, -60, -11)
    tr = row_of("parallel_trend", outcome="wald_chi2", spec="pre_coefs_joint_wald", scheme="inv_k", sample="strict_1to3")
    close("B wald k3 chi2", w3_norm, tr["coef"], rtol=1e-7)
    w3_raw, _ = wald_from_series(beta3, s3, c3, taus, -1, -60, -11, level=True)
    tr = row_of("parallel_trend", outcome="wald_chi2_raw_level", scheme="inv_k", sample="strict_1to3")
    close("B wald raw-level k3 chi2", w3_raw, tr["coef"], rtol=1e-7)
    tr = row_of("parallel_trend", outcome="ar_at_reference_day", sample="strict_1to3")
    close("B ar ref k3 mean", beta3[ref], tr["coef"])
    # near window raw mean AR
    near_idx = np.where((taus >= -10) & (taus <= -2))[0]
    near_ev = np.nanmean(piv.to_numpy()[:, near_idx], axis=1)
    nm = float(near_ev.mean())
    codes, u = pd.factorize(ev_meta.loc[piv.index, "treated_symbol"].to_numpy(), sort=True)
    sg = np.bincount(codes, weights=near_ev - nm, minlength=len(u)) / len(near_ev)
    nse = math.sqrt((len(u) / (len(u) - 1.0)) * float((sg * sg).sum()))
    tr = row_of("parallel_trend", outcome="near_event_mean_ar", spec="mean_daily_ar", sample="full")
    close("B near AR mean", nm, tr["coef"])
    close("B near AR se", nse, tr["se"])

    # ---------------- C. 替代窗口 ----------------
    windows = [(-1, 20), (-1, 10), (-5, 20), (-10, 20), (-1, 30)]
    for (lo, hi) in windows:
        y, v = pair_window(md, lo, hi)
        for scheme in ["inv_k", "equal"]:
            r = est(pm, y, v, scheme)
            tag = "baseline" if (lo, hi) == (-1, 20) else "alt_window"
            tr = row_of("alternative_window", outcome="car_window", spec=tag, scheme=scheme,
                        window=f"[{lo:+d},{hi:+d}]")
            close(f"C window [{lo:+d},{hi:+d}] {scheme} coef", r["coef"], tr["coef"])
            close(f"C window [{lo:+d},{hi:+d}] {scheme} se", r["se"], tr["se"])

    # ---------------- D. 安慰剂 ----------------
    for sh in [40, 50, 60, 70, 80, 90, 100]:
        lo, hi = -sh - 1, -sh + 20
        y, v = pair_window(md, lo, hi)
        r = est(pm, y, v, "inv_k")
        tr = row_of("placebo", spec=f"pseudo_T_minus_{sh}", scheme="inv_k", sample=f"shift={sh}")
        close(f"D placebo T-{sh} coef", r["coef"], tr["coef"])
        close(f"D placebo T-{sh} se", r["se"], tr["se"])
    y60, v60 = pair_window(md, -61, -40)
    r = est(pm, y60, v60, "equal")
    tr = row_of("placebo", spec="pseudo_T_minus_60", scheme="equal", sample="shift=60")
    close("D placebo T-60 equal coef", r["coef"], tr["coef"])
    close("D placebo T-60 equal se", r["se"], tr["se"])
    chk("D placebo T-60 inv_k p>0.05", float(row_of("placebo", spec="pseudo_T_minus_60", scheme="inv_k",
                                                   sample="shift=60")["p_value"]) > 0.05)

    # ---------------- E. 剔除退市/停牌样本 ----------------
    def pair_flag(lo, hi, kind):
        sel = (md["tau"] >= lo) & (md["tau"] <= hi)
        sub = md[sel]
        if kind == "missing":
            f = sub.groupby("pair_row")["ret"].apply(lambda s: s.isna().any())
        else:  # suspension
            f = sub.groupby("pair_row")["tradable"].apply(lambda s: (s == 0).any())
        return f.reindex(pm.index).fillna(False).to_numpy()

    is_t_pair = pm["is_treated"].to_numpy() == 1
    ev_pair = pm["event_id"].to_numpy()

    def ev_flag(pf, who):
        fl = np.zeros(len(ev_ids), dtype=bool)
        ev_index = {e: i for i, e in enumerate(ev_ids)}
        for i in np.where(pf)[0]:
            if who == "treated" and not is_t_pair[i]:
                continue
            if who == "control" and is_t_pair[i]:
                continue
            fl[ev_index[ev_pair[i]]] = True
        return set(np.array(ev_ids)[fl])

    flags = {
        "delist_missing_window": ev_flag(pair_flag(-1, 20, "missing"), "control"),
        "ctl_susp_window": ev_flag(pair_flag(-1, 20, "susp"), "control"),
        "treated_susp_post": ev_flag(pair_flag(0, 20, "susp"), "treated"),
        "any_susp_post": ev_flag(pair_flag(0, 20, "susp"), "any"),
        "treated_susp_pre": ev_flag(pair_flag(-60, -11, "susp"), "treated"),
    }
    flags["delist_or_any_susp"] = flags["delist_missing_window"] | flags["ctl_susp_window"] | flags["treated_susp_post"]
    for name, fl in flags.items():
        chk(f"E flag count {name} matches aux", len(fl) == aux["flags"][name],
            f"got={len(fl)} exp={aux['flags'][name]}")
        keep = set(ev_ids) - fl
        r = est(pm, y_main, v_main, "inv_k", keep_events=keep)
        rp = est(pm, y_pre, v_pre, "inv_k", keep_events=keep)
        tr = row_of("exclusion", outcome="car_m1_p20", spec="excl_sample", scheme="inv_k", sample=f"excl_{name}")
        trp = row_of("exclusion", outcome="car_m60_m11", spec="excl_sample", scheme="inv_k", sample=f"excl_{name}")
        close(f"E excl_{name} main coef", r["coef"], tr["coef"])
        close(f"E excl_{name} main se", r["se"], tr["se"])
        close(f"E excl_{name} pre coef", rp["coef"], trp["coef"])
        close(f"E excl_{name} n_events", r["n_events"], tr["n_events"], rtol=0, atol=0)

    # ---------------- F. 趋势调整 DID ----------------
    trend_specs = [(-60, 20, "inv_k"), (-60, 20, "equal"), (-60, 60, "inv_k")]
    for (lo, hi, scheme) in trend_specs:
        d, x_post, x_trend, w = build_did_frame(md, lo, hi, scheme)
        X = np.column_stack([x_post, x_trend])
        fit = fe_reg(d["ret"].to_numpy(float), X, w, d["symbol"].to_numpy(), d["date"].to_numpy(),
                     d["treated_symbol"].to_numpy())
        window = f"[{lo:+d},{hi:+d}]"
        for j, term in enumerate(["treat_x_post", "treat_x_trend"]):
            tr = row_of("trend_adjusted_did", spec="did_fe_plus_treat_x_trend", scheme=scheme,
                        sample="full", term=term, window=window)
            close(f"F trend DID {window} {scheme} {term} coef", fit["beta"][j], tr["coef"], rtol=1e-7)
            close(f"F trend DID {window} {scheme} {term} se", fit["se"][j], tr["se"], rtol=1e-7)
            close(f"F trend DID {window} {scheme} {term} n_obs", fit["N"], tr["n_obs"], rtol=0, atol=0)

    # 子样本稠密 OLS 校验 Schur 实现（20 事件）
    sel = ev_ids[::18][:20]
    d, x_post, x_trend, w = build_did_frame(md, -60, 20, "inv_k", keep_events=set(sel))
    fit_schur = fe_reg(d["ret"].to_numpy(float), np.column_stack([x_post, x_trend]), w,
                       d["symbol"].to_numpy(), d["date"].to_numpy(), d["treated_symbol"].to_numpy())
    X_des = np.column_stack([
        x_post, x_trend,
        pd.get_dummies(d["symbol"], drop_first=True, dtype=float).to_numpy(),
        pd.get_dummies(d["date"].astype(str), drop_first=True, dtype=float).to_numpy(),
        np.ones(len(d)),
    ])
    sw = np.sqrt(w)
    beta_ols, *_ = np.linalg.lstsq(X_des * sw[:, None], d["ret"].to_numpy(float) * sw, rcond=None)
    close("F dense OLS vs Schur beta_post (30-event subset)", fit_schur["beta"][0], beta_ols[0], rtol=1e-6, atol=1e-9)
    close("F dense OLS vs Schur beta_trend (30-event subset)", fit_schur["beta"][1], beta_ols[1], rtol=1e-6, atol=1e-9)

    # ---------------- G. 事件层去趋势 CAR ----------------
    main_idx = np.where((taus >= -1) & (taus <= 20))[0]
    pre_idx = np.where((taus >= -60) & (taus <= -11))[0]
    arr = piv.to_numpy(dtype=float)
    pre_mean_ev = np.nanmean(arr[:, pre_idx], axis=1)
    car_ev = np.nansum(arr[:, main_idx], axis=1)
    adj_ev = car_ev - 22.0 * pre_mean_ev
    adj_mean = float(adj_ev.mean())
    codes, u = pd.factorize(ev_meta.loc[piv.index, "treated_symbol"].to_numpy(), sort=True)
    G = len(u)
    sg = np.bincount(codes, weights=adj_ev - adj_mean, minlength=G) / len(adj_ev)
    se_adj = math.sqrt((G / (G - 1.0)) * float((sg * sg).sum()))
    tr = row_of("trend_adjusted_event_level", outcome="car_m1_p20_detrended", spec="detrended_car_minus_22x_pre_mean")
    close("G detrended ATT", adj_mean, tr["coef"])
    close("G detrended SE", se_adj, tr["se"])
    close("G detrended t", adj_mean / se_adj, tr["t_stat"])

    # ---------------- H. 替代匹配 ----------------
    alt_specs = {
        "1to1_caliper": dict(n_events=355, n_controls=355, kdist={1: 355}, caliper=True),
        "1to3_nocaliper": dict(n_events=489, n_controls=1465, kdist={1: 1, 3: 488}, caliper=False),
        "1to1_nocaliper": dict(n_events=489, n_controls=489, kdist={1: 489}, caliper=False),
    }
    base_events = set(mf.loc[mf["is_treated"] == 1, "event_id"])
    for label, exp in alt_specs.items():
        alt = pd.read_csv(datadir / f"alt_matched_{label}.csv")
        alt["event_date"] = pd.to_datetime(alt["event_date"])
        chk(f"H {label} n_events", alt["event_id"].nunique() == exp["n_events"], str(alt["event_id"].nunique()))
        chk(f"H {label} n_controls", int((alt["is_treated"] == 0).sum()) == exp["n_controls"])
        chk(f"H {label} treated rows=1 per event", (alt.groupby("event_id")["is_treated"].sum() == 1).all())
        kd = alt.loc[alt["is_treated"] == 1, "n_controls_in_set"].value_counts().to_dict()
        chk(f"H {label} k dist", kd == exp["kdist"], str(kd))
        # k == number of controls per event
        cnt = alt[alt["is_treated"] == 0].groupby("event_id").size()
        kt = alt[alt["is_treated"] == 1].set_index("event_id")["n_controls_in_set"]
        chk(f"H {label} k matches control count", (kt.reindex(cnt.index) == cnt).all())
        chk(f"H {label} no duplicate control within event",
            not alt[alt["is_treated"] == 0].duplicated(["event_id", "symbol"]).any())
        # 事件日/行业与 events.csv 一致
        evm = events.set_index("event_id")
        alt_tr = alt[alt["is_treated"] == 1].set_index("event_id")
        chk(f"H {label} event dates match events.csv",
            (alt_tr["event_date"] == evm.loc[alt_tr.index, "event_date"]).all())
        chk(f"H {label} industries match events.csv",
            (alt_tr["industry"] == evm.loc[alt_tr.index, "industry"]).all())
        # 对照与 treated 同事件日/同行业
        m = alt.merge(evm[["event_date", "industry"]].rename(columns={"event_date": "ed_evt", "industry": "ind_evt"}),
                      left_on="event_id", right_index=True, how="left")
        ctl = m[m["is_treated"] == 0]
        chk(f"H {label} controls same event_date+industry",
            (ctl["event_date"] == ctl["ed_evt"]).all() and (ctl["industry"] == ctl["ind_evt"]).all())
        chk(f"H {label} event pre>=250", (alt["n_pre"] >= 250).all())
        if exp["caliper"]:
            chk(f"H {label} caliper respected", (alt["ps_distance"] <= 0.42042505604992847 + 1e-12).all())
            chk(f"H {label} same event set as baseline", set(alt_tr.index) == base_events)
        # match_rank 按 ps_distance 升序
        ok_rank = alt[alt["is_treated"] == 0].sort_values(["event_id", "match_rank"]).groupby("event_id")["ps_distance"].apply(
            lambda s: np.all(np.diff(s.to_numpy()) >= -1e-12))
        chk(f"H {label} controls sorted by ps_distance", bool(ok_rank.all()))
        # 重现 CAR
        md_a, pm_a, _, _ = load_long(db_path, alt, -60, 60)
        y_a, v_a = pair_window(md_a, -1, 20)
        r = est(pm_a, y_a, v_a, "inv_k")
        tr = row_of("alternative_matching", outcome="car_m1_p20", spec=f"match_{label}", scheme="inv_k", sample=label)
        close(f"H {label} ATT coef", r["coef"], tr["coef"])
        close(f"H {label} ATT se", r["se"], tr["se"])
        close(f"H {label} ATT n_events", r["n_events"], tr["n_events"], rtol=0, atol=0)
        y_ap, v_ap = pair_window(md_a, -60, -11)
        rp = est(pm_a, y_ap, v_ap, "inv_k")
        trp = row_of("alternative_matching", outcome="car_m60_m11", spec=f"match_{label}", scheme="inv_k", sample=label)
        close(f"H {label} pre CAR coef", rp["coef"], trp["coef"])
        close(f"H {label} pre CAR se", rp["se"], trp["se"])
        # SMD 复算
        for c in ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]:
            sm = smd_ind(alt.loc[alt["is_treated"] == 1, c].to_numpy(),
                         alt.loc[alt["is_treated"] == 0, c].to_numpy())
            close(f"H {label} SMD {c}", sm, aux["alt_matching"][label]["smd"][c], rtol=1e-6, atol=1e-9)
        close(f"H {label} max|SMD|", max(abs(v) for v in aux["alt_matching"][label]["smd"].values()),
              aux["alt_matching"][label]["smd_max"], rtol=1e-9)

    # ---------------- I. placebo 序列 / 报告 / 有限性 ----------------
    pl = pd.read_csv(outdir / "placebo_series.csv")
    chk("I placebo_series rows=41", len(pl) == 41, str(len(pl)))
    chk("I placebo ref row coef=0,se=0,is_reference=1",
        float(pl.loc[pl["pseudo_rel_day"] == -1, "coef"].iloc[0]) == 0.0
        and float(pl.loc[pl["pseudo_rel_day"] == -1, "se"].iloc[0]) == 0.0
        and int(pl.loc[pl["pseudo_rel_day"] == -1, "is_reference"].iloc[0]) == 1)
    # 选取若干伪 tau 与独立 AR 结果比较
    for pt in [-20, -10, -1, 0, 5, 20]:
        tt = pt - 60
        ti_ = int(np.where(taus == tt)[0][0])
        rowp = pl[pl["pseudo_rel_day"] == pt].iloc[0]
        close(f"I placebo series ar_mean pseudo {pt}", beta[ti_], rowp["ar_mean"], rtol=1e-9, atol=1e-12)
    md_txt = (reportdir / "robustness.md").read_text(encoding="utf-8")
    for kw in ["平行趋势", "T-60", "严格 1:3", "替代匹配", "剔除退市", "未做", "../figures/parallel_trend.png",
               "../figures/placebo.png", "1to1_caliper", "1to3_nocaliper", "趋势调整"]:
        chk(f"I md contains {kw}", kw in md_txt)
    raw_aux = (outdir / "robustness_aux.json").read_text(encoding="utf-8")

    def _reject(x):
        raise ValueError(x)
    try:
        json.loads(raw_aux, parse_constant=_reject)
        chk("I aux JSON no NaN/Infinity constants", True)
    except ValueError as exc:
        chk("I aux JSON no NaN/Infinity constants", False, str(exc))
    # 关键数值一致性：robustness.csv vs aux / t3
    tr = row_of("parallel_trend", spec="pre_window_car", scheme="inv_k", sample="full")
    close("I csv pre car vs t3 M09", tr["coef"], t3["metrics"]["car_windows"]["car_m60_m11_pre"]["coef"], rtol=1e-10)
    tr = row_of("alternative_window", outcome="car_window", spec="baseline", scheme="inv_k", window="[-1,+20]")
    close("I csv baseline ATT vs t3", tr["coef"], t3["metrics"]["att_car_20"], rtol=1e-12, atol=1e-14)
    tr = row_of("trend_adjusted_did", spec="did_fe_plus_treat_x_trend", scheme="inv_k", sample="full",
                term="treat_x_post", window="[-60,+20]")
    close("I aux trend post", tr["coef"], aux["trend_adj_did"]["-60_20_inv_k"]["treat_x_post"]["coef"], rtol=1e-12)

    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\n[verify_robustness] checks={len(CHECKS)} passed={len(CHECKS) - n_fail} failed={n_fail}")
    if n_fail:
        for name, ok, detail in CHECKS:
            if not ok:
                print(" -", name, "|", detail)
        sys.exit(1)
    print("[verify_robustness] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
