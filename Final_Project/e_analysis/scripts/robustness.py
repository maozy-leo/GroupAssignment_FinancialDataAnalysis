#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t4 稳健性检验：平行趋势、安慰剂、替代窗口、替代匹配、剔除退市/停牌样本、趋势调整。

依赖 t1–t3 产出（同目录）：
  matched.csv, events.csv, did_results.json, did_results_table.csv,
  event_study_coefs.csv, balance.csv
数据库：工作区根目录 market.duckdb（只读）。

主要输出（同目录）：
  robustness.csv                     全部稳健性估计（长表）
  robustness.md                      稳健性结论
  placebo_series.csv                 T-60 安慰剂的事件研究系数序列（供作图）
  alt_matched_1to1_caliper.csv       替代匹配：1:1（卡尺内）
  alt_matched_1to3_nocaliper.csv     替代匹配：1:3（无卡尺）
  alt_matched_1to1_nocaliper.csv     替代匹配：1:1（无卡尺）
  ../figures/parallel_trend.png    平行趋势图（由 plot_robustness.py 生成）
  ../figures/placebo.png           安慰剂图（由 plot_robustness.py 生成）

口径与 t3 保持一致：事件 T 为停牌（T-1）后复牌且 is_st=true 首日；日收益用
adj_close，停牌日收益记 0；异常收益 = treated − 同事件匹配对照（1/k 权重；
equal = 每个 matched 观测等权）；聚类按 treated symbol（CR1）。

用法：
  python e_analysis/scripts/robustness.py [--db PATH] [--dir RESULTS_DIR] [--datadir DATA_DIR] [--reportdir REPORTS_DIR]
  # 作图（需要 Pillow；若当前 python 无 Pillow，可用内置 Python 运行）
  python e_analysis/scripts/plot_robustness.py [--dir RESULTS_DIR] [--figdir FIGURES_DIR]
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

import did_estimate as de
import psm_match as pm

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
PLACEBO_SHIFTS = [40, 50, 60, 70, 80, 90, 100]
WINDOWS_ALT = [(-1, 20), (-1, 10), (-5, 20), (-10, 20), (-1, 30)]
MIN_EVENTS = 5


def r6(x):
    return round(float(x), 6) if x is not None and np.isfinite(x) else x


# =============================================================================
# 数据加载：匹配样本 × 相对日（可扩展 tau 范围）
# =============================================================================
def load_panel(db_path: Path, pairs_df: pd.DataFrame, tau_lo: int = TAU_LO, tau_hi: int = TAU_HI):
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
        pairs["eidx"] = pairs["event_date"].map(cal_idx)
        if pairs["eidx"].isna().any():
            raise ValueError("event_date 不在交易日历中")
        pairs["eidx"] = pairs["eidx"].astype(int)
        syms = sorted(set(pairs["treated_symbol"]) | set(pairs["symbol"]))
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            """
            SELECT symbol, date, adj_close, tradable
            FROM prices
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

    dates = cal_dates
    Rmat = px.pivot(index="date", columns="symbol", values="ret").reindex(index=dates, columns=syms).to_numpy(dtype=float)
    Tmat = px.pivot(index="date", columns="symbol", values="tradable").reindex(index=dates, columns=syms).to_numpy(dtype=float)
    sym2col = {s: i for i, s in enumerate(syms)}
    col = pairs["symbol"].map(sym2col).to_numpy(dtype=int)
    taus = np.arange(tau_lo, tau_hi + 1, dtype=int)
    row_idx = pairs["eidx"].to_numpy()[:, None] + taus[None, :]
    if row_idx.min() < 0 or row_idx.max() > len(dates) - 1:
        raise ValueError(f"tau 窗口超出数据范围: {row_idx.min()}..{row_idx.max()}")
    R = Rmat[row_idx, col[:, None]]
    TRD = Tmat[row_idx, col[:, None]]
    ev_codes, ev_ids = pd.factorize(pairs["event_id"], sort=True)
    pairs["event_code"] = ev_codes
    return {
        "R": R, "TRD": TRD, "pairs": pairs, "taus": taus,
        "event_ids": ev_ids, "E": len(ev_ids),
    }


def ti(panel, tau):
    return int(tau - panel["taus"][0])


def pair_sum(panel, lo, hi):
    """pair 级窗口收益和（缺失日按 0；有效观测 >=1）。"""
    taus = panel["taus"]
    sel = (taus >= lo) & (taus <= hi)
    sub = panel["R"][:, sel]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    y = np.where(fin, sub, 0.0).sum(axis=1)
    return np.where(cnt >= 1, y, np.nan)


# =============================================================================
# 事件层 WLS 估计（与 t3 相同口径的独立实现）
# =============================================================================
def est_event(panel, y, scheme="inv_k", keep_events=None, cluster_col="treated_symbol"):
    pairs = panel["pairs"]
    cols = ["pair_row", "event_id", "treated_symbol", "symbol", "is_treated", "k"]
    if cluster_col not in cols:
        cols.append(cluster_col)
    d = pairs[cols].copy()
    d["y"] = np.asarray(y, dtype=float)
    if keep_events is not None:
        d = d[d["event_id"].isin(set(keep_events))]
    d = d.sort_values("pair_row", kind="mergesort").reset_index(drop=True)
    ev, uniq = pd.factorize(d["event_id"], sort=True)
    E = len(uniq)
    d["ev"] = ev
    is_t = d["is_treated"].to_numpy() == 1
    ok = np.isfinite(d["y"].to_numpy())
    yv = d["y"].to_numpy()
    treated_ok = np.zeros(E, dtype=bool)
    treated_ok[ev[is_t & ok]] = True
    ctrl_ok = (~is_t) & ok
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    inc = np.where(is_t, ok & treated_ok[ev], ok & treated_ok[ev] & (k_valid[ev] > 0))
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    elif scheme == "equal":
        w = np.ones(len(d))
    else:
        raise ValueError(scheme)
    m = inc
    y_ = yv[m]
    t_ = is_t[m].astype(float)
    w_ = w[m]
    cl = d[cluster_col].to_numpy()[m]
    codes, u = pd.factorize(cl, sort=True)
    G = len(u)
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
    tstat = beta / se if se > 0 else float("nan")
    pval = de.t_two_sided_p(tstat, G - 1)
    crit = de.t_crit_two_sided(0.05, G - 1)
    return {
        "coef": float(beta), "se": float(se), "t_stat": float(tstat), "p_value": float(pval),
        "ci95_low": float(beta - crit * se), "ci95_high": float(beta + crit * se),
        "n_events": int(len(np.unique(ev[m & is_t]))), "n_controls": int((m & ~is_t).sum()),
        "n_symbols": int(G), "n_obs": N,
    }


# =============================================================================
# 事件研究：逐日 AR 与聚类影响函数
# =============================================================================
def ar_matrix(panel):
    """E × T 的日均异常收益 AR_{i,tau}（1/k 权重，对照缺失日重新归一化）。"""
    R = panel["R"]
    pairs = panel["pairs"]
    E = panel["E"]
    T = R.shape[1]
    ev = pairs["event_code"].to_numpy()
    is_t = pairs["is_treated"].to_numpy() == 1
    k = pairs["k"].to_numpy().astype(float)
    t_row = np.zeros(E, dtype=int)
    t_row[ev[is_t]] = np.where(is_t)[0]
    ctrl = ~is_t
    evc = ev[ctrl]
    wc = 1.0 / k[ctrl]
    AR = np.full((E, T), np.nan)
    for j in range(T):
        rc = R[ctrl, j]
        fin = np.isfinite(rc)
        num = np.bincount(evc, weights=np.where(fin, wc * rc, 0.0), minlength=E)
        den = np.bincount(evc, weights=np.where(fin, wc, 0.0), minlength=E)
        with np.errstate(invalid="ignore", divide="ignore"):
            cmean = np.where(den > 0, num / den, np.nan)
        AR[:, j] = R[t_row, j] - cmean
    return AR


def ar_raw_stats(panel, AR, keep_mask=None):
    """逐日 AR 均值与按 treated symbol 聚类的中心化影响函数（未归一化）。"""
    pairs = panel["pairs"]
    E = panel["E"]
    is_t = pairs["is_treated"].to_numpy() == 1
    ev_treat = pairs.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy()
    k_ev = pairs.loc[is_t].set_index("event_code")["k"].reindex(range(E)).to_numpy()
    if keep_mask is None:
        keep_mask = np.ones(E, dtype=bool)
    ARs = AR[keep_mask]
    cl = ev_treat[keep_mask]
    codes, u = pd.factorize(cl, sort=True)
    G = len(u)
    T = ARs.shape[1]
    finite = np.isfinite(ARs)
    Ntau = finite.sum(axis=0)
    beta = np.where(Ntau > 0, np.nansum(np.where(finite, ARs, 0.0), axis=0) / np.maximum(Ntau, 1), np.nan)
    centered = np.where(finite, ARs - beta, 0.0)
    s = np.zeros((G, T))
    np.add.at(s, codes, centered)
    s = s / np.maximum(Ntau, 1)
    n_ref_rows = int(np.sum(1 + k_ev[keep_mask]))
    c = (G / (G - 1.0)) * ((n_ref_rows - 1.0) / (n_ref_rows - 2.0))
    return {"beta": beta, "s": s, "c": c, "G": G, "Ntau": Ntau, "n_ref_rows": n_ref_rows,
            "keep_mask": keep_mask}


def normalize_series(raw, ref_tau, taus):
    ref = int(np.where(taus == ref_tau)[0][0])
    dcoef = raw["beta"] - raw["beta"][ref]
    dS = raw["s"] - raw["s"][:, [ref]]
    se = np.sqrt(raw["c"] * (dS * dS).sum(axis=0))
    tstat = np.divide(dcoef, se, out=np.zeros_like(dcoef), where=se > 0)
    pval = np.array([de.t_two_sided_p(t, raw["G"] - 1) if se_i > 0 else 1.0 for t, se_i in zip(tstat, se)])
    crit = de.t_crit_two_sided(0.05, raw["G"] - 1)
    se_raw = np.sqrt(raw["c"] * (raw["s"] * raw["s"]).sum(axis=0))
    return {"dcoef": dcoef, "se": se, "t": tstat, "p": pval, "ci_low": dcoef - crit * se,
            "ci_high": dcoef + crit * se, "beta": raw["beta"], "se_raw": se_raw,
            "S": dS, "c": raw["c"], "G": raw["G"]}


def joint_wald(dcoef, dS, days_idx, c):
    b = dcoef[days_idx]
    S = dS[:, days_idx]
    V = c * (S.T @ S)
    try:
        Vinv_b = np.linalg.solve(V, b)
        wald = float(b @ Vinv_b)
    except np.linalg.LinAlgError:
        wald = float(b @ np.linalg.pinv(V) @ b)
    df = len(days_idx)
    p = de.chi2_sf(wald, df)
    return wald, p, df


def joint_wald_raw(raw, days_idx):
    """直接检验 pre 期逐日 AR 均值为 0（不依赖参考日）。"""
    b = raw["beta"][days_idx]
    S = raw["s"][:, days_idx]
    V = raw["c"] * (S.T @ S)
    try:
        wald = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        wald = float(b @ np.linalg.pinv(V) @ b)
    df = len(days_idx)
    return wald, de.chi2_sf(wald, df), df


# =============================================================================
# 双向 FE（股票 + 日历日期）多列回归：吸收股票 FE 后对日期 FE 的 Schur 补求解
# =============================================================================
def project_two_way(V, w, stock, date):
    """V: N×p；返回 V 在 [股票 FE, 日历日期 FE] 上的加权投影残差、nS、nD。"""
    s_codes, s_u = pd.factorize(stock, sort=True)
    d_codes, d_u = pd.factorize(date, sort=True)
    nS, nD = len(s_u), len(d_u)
    p = V.shape[1]
    sw_s = np.bincount(s_codes, weights=w, minlength=nS)
    sw_d = np.bincount(d_codes, weights=w, minlength=nD)
    M = np.zeros((nS, nD), dtype=float)
    np.add.at(M, (s_codes, d_codes), w)
    A = np.diag(sw_d) - M.T @ (M / sw_s[:, None])
    B_s = np.zeros((nS, p))
    B_d = np.zeros((nD, p))
    for j in range(p):
        B_s[:, j] = np.bincount(s_codes, weights=w * V[:, j], minlength=nS)
        B_d[:, j] = np.bincount(d_codes, weights=w * V[:, j], minlength=nD)
    V_s = V - (B_s / sw_s[:, None])[s_codes]
    RHS = B_d - M.T @ (B_s / sw_s[:, None])
    try:
        Gamma = np.linalg.solve(A, RHS)
        resid = float(np.max(np.abs(A @ Gamma - RHS)))
        if resid > 1e-6 * (1.0 + float(np.max(np.abs(RHS)))):
            Gamma = np.linalg.lstsq(A, RHS, rcond=1e-12)[0]
    except np.linalg.LinAlgError:
        Gamma = np.linalg.lstsq(A, RHS, rcond=1e-12)[0]
    Vt = V_s - Gamma[d_codes] + ((M @ Gamma) / sw_s[:, None])[s_codes]
    return Vt, nS, nD


def wls_fe_multi(y, X, w, stock, date, cluster):
    V = np.column_stack([y, X])
    Vt, nS, nD = project_two_way(V, w, stock, date)
    yt = Vt[:, 0]
    Xt = Vt[:, 1:]
    p = Xt.shape[1]
    XtWX = Xt.T @ (Xt * w[:, None])
    XtWy = Xt.T @ (w * yt)
    beta = np.linalg.solve(XtWX, XtWy)
    e = yt - Xt @ beta
    scores = Xt * (w * e)[:, None]
    codes, u = pd.factorize(cluster, sort=True)
    G = len(u)
    agg = np.zeros((G, p))
    np.add.at(agg, codes, scores)
    meat = agg.T @ agg
    N = len(y)
    K = nS + nD + p
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    XtWX_inv = np.linalg.inv(XtWX)
    Vb = c * XtWX_inv @ meat @ XtWX_inv
    se = np.sqrt(np.diag(Vb))
    tstat = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    pval = np.array([de.t_two_sided_p(t, G - 1) for t in tstat])
    crit = de.t_crit_two_sided(0.05, G - 1)
    return {"beta": beta, "se": se, "t": tstat, "p": pval,
            "ci_low": beta - crit * se, "ci_high": beta + crit * se,
            "n_obs": N, "n_symbols": G, "n_stock_fe": nS, "n_date_fe": nD, "K": K}


def build_did_panel(panel, lo, hi, scheme="inv_k"):
    taus = panel["taus"]
    sel = (taus >= lo) & (taus <= hi)
    tau_sel = taus[sel]
    pairs = panel["pairs"]
    n_pairs = len(pairs)
    n_tau = len(tau_sel)
    y = panel["R"][:, sel].reshape(-1)
    rel = np.tile(tau_sel, n_pairs)
    stock = np.repeat(pairs["symbol"].to_numpy(), n_tau)
    date = np.repeat(pairs["eidx"].to_numpy(), n_tau) + rel
    is_t = np.repeat(pairs["is_treated"].to_numpy() == 1, n_tau)
    kks = np.repeat(pairs["k"].to_numpy(), n_tau)
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / kks)
    else:
        w = np.ones(len(y))
    x_post = (is_t & (rel >= 0)).astype(float)
    x_trend = is_t.astype(float) * rel.astype(float)
    cluster = np.repeat(pairs["treated_symbol"].to_numpy(), n_tau)
    keep = np.isfinite(y)
    return {
        "y": y[keep], "x_post": x_post[keep], "x_trend": x_trend[keep], "w": w[keep],
        "stock": stock[keep], "date": date[keep], "cluster": cluster[keep],
        "rel": rel[keep],
    }


# =============================================================================
# PS 重建与替代匹配
# =============================================================================
def reconstruct_ps(db_path: Path, events_path: Path, matched_path: Path):
    events = pd.read_csv(events_path)
    events["event_date"] = pd.to_datetime(events["event_date"])
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register(
            "events_df",
            events[["event_id", "symbol", "event_date", "industry", "total_market_cap"]].copy(),
        )
        con.execute(pm.FEATURE_SQL)
        treated_all = con.execute(pm.TREATED_SQL).df()
        candidates_raw = con.execute(pm.CANDIDATE_SQL).df()
    finally:
        con.close()
    treated_all["event_date"] = pd.to_datetime(treated_all["event_date"])
    treated_all["year"] = treated_all["event_date"].dt.year.astype(int)
    candidates_raw["event_date"] = pd.to_datetime(candidates_raw["event_date"])
    candidates_raw["year"] = candidates_raw["event_date"].dt.year.astype(int)
    FEATURES = pm.FEATURES
    m6 = treated_all["eventday_mktcap"].isna()
    pre_missing = treated_all[FEATURES].isna()
    drop_m6 = m6
    drop_pre = (~m6) & pre_missing.any(axis=1)
    eligible = (
        treated_all[~drop_m6 & ~drop_pre]
        .sort_values("event_id", kind="mergesort")
        .reset_index(drop=True)
    )
    eligible_ids = set(eligible["event_id"])
    candidates_clean = candidates_raw.dropna(subset=FEATURES).reset_index(drop=True)
    candidates = candidates_clean[candidates_clean["event_id"].isin(eligible_ids)].reset_index(drop=True)

    tr_part = eligible[["event_id", "symbol", "event_date", "industry"] + FEATURES].copy()
    tr_part["is_treated"] = 1
    ct_part = (
        candidates[["event_id", "control_symbol", "event_date", "industry"] + FEATURES]
        .rename(columns={"control_symbol": "symbol"})
        .copy()
    )
    ct_part["is_treated"] = 0
    stack = pd.concat([tr_part, ct_part], ignore_index=True)
    for c in FEATURES:
        lo, hi = stack[c].quantile([0.01, 0.99]).tolist()
        stack[c + "_w"] = stack[c].clip(lo, hi)
    wcols = [c + "_w" for c in FEATURES]
    z_mean = stack[wcols].mean()
    z_sd = stack[wcols].std(ddof=1)
    Z0 = ((stack[wcols] - z_mean) / z_sd).to_numpy(dtype=float)
    sq_parts = []
    for c in pm.SQ_TERMS:
        j = FEATURES.index(c)
        sq_parts.append(Z0[:, j] ** 2)
    X = np.column_stack([Z0] + sq_parts)
    y = stack["is_treated"].to_numpy(dtype=float)
    event_ids_sorted = eligible["event_id"].tolist()
    event_to_group = {eid: i for i, eid in enumerate(event_ids_sorted)}
    gid = stack["event_id"].map(event_to_group).to_numpy()
    groups = [np.where(gid == g)[0] for g in range(len(event_ids_sorted))]
    beta, bse, n_iter, converged = pm.fit_conditional_logit(X, groups, y)
    if not converged:
        raise RuntimeError("PS 条件 Logit 未收敛")
    ps_logit = X @ beta
    ps = 1.0 / (1.0 + np.exp(-np.clip(ps_logit, -35, 35)))
    sd_ps_logit = float(np.std(ps_logit, ddof=1))
    caliper = 0.2 * sd_ps_logit
    stack["ps"] = ps
    stack["ps_logit"] = ps_logit
    treated_scores = (
        stack.loc[stack["is_treated"] == 1, ["event_id", "ps", "ps_logit"]]
        .set_index("event_id").sort_index()
    )
    cand_scores = stack.loc[stack["is_treated"] == 0, ["ps", "ps_logit"]].reset_index(drop=True)
    candidates = candidates.copy()
    candidates["ps"] = cand_scores["ps"].to_numpy()
    candidates["ps_logit"] = cand_scores["ps_logit"].to_numpy()

    # 与 t2 matched.csv 核对 PS（应完全一致）
    mf = pd.read_csv(matched_path)
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    tr_m = mf[mf["is_treated"] == 1].set_index("event_id")
    d_ps_t = float((treated_scores.loc[tr_m.index, "ps"] - tr_m["ps"]).abs().max())
    d_eta_t = float((treated_scores.loc[tr_m.index, "ps_logit"] - tr_m["ps_logit"]).abs().max())
    cand_idx = candidates.set_index(["event_id", "control_symbol"])
    ct_m = mf[mf["is_treated"] == 0][["event_id", "control_symbol", "ps", "ps_logit"]].copy()
    ct_m["ps_r"] = [cand_idx.loc[(e, s), "ps"] for e, s in zip(ct_m["event_id"], ct_m["control_symbol"])]
    ct_m["eta_r"] = [cand_idx.loc[(e, s), "ps_logit"] for e, s in zip(ct_m["event_id"], ct_m["control_symbol"])]
    d_ps_c = float((ct_m["ps_r"] - ct_m["ps"]).abs().max())
    d_eta_c = float((ct_m["eta_r"] - ct_m["ps_logit"]).abs().max())
    return {
        "eligible": eligible, "candidates": candidates, "treated_scores": treated_scores,
        "caliper": caliper, "sd_ps_logit": sd_ps_logit, "beta": beta,
        "ps_check_max_diff": max(d_ps_t, d_eta_t, d_ps_c, d_eta_c),
        "n_eligible": len(eligible), "n_candidates": len(candidates),
    }


def build_alt_matching(psd, k_neighbors: int, use_caliper: bool, label: str):
    eligible = psd["eligible"].set_index("event_id").sort_index()
    candidates = psd["candidates"]
    tscore = psd["treated_scores"]
    caliper = psd["caliper"]
    FEATURES = pm.FEATURES
    cand_groups = {eid: g for eid, g in candidates.groupby("event_id", sort=False)}
    rows = []
    matched_count = 0
    for eid, t in eligible.iterrows():
        g = cand_groups.get(eid)
        if g is None or len(g) == 0:
            continue
        t_ps = float(tscore.loc[eid, "ps"])
        t_eta = float(tscore.loc[eid, "ps_logit"])
        absdist = np.abs(g["ps_logit"].to_numpy(dtype=float) - t_eta)
        g2 = g.assign(ps_distance=absdist)
        if use_caliper:
            g2 = g2[g2["ps_distance"] <= caliper + 1e-12]
        g2 = g2.sort_values(["ps_distance", "control_symbol"], kind="mergesort").head(k_neighbors)
        if len(g2) == 0:
            continue
        k = int(len(g2))
        matched_count += 1
        match_id = f"M{matched_count:04d}"
        base = {
            "event_id": eid, "match_id": match_id,
            "event_date": t["event_date"].strftime("%Y-%m-%d"),
            "year": int(t["year"]), "industry": t["industry"], "treated_symbol": t["symbol"],
        }
        rows.append({
            **base, "symbol": t["symbol"], "is_treated": 1, "match_rank": 0,
            "control_symbol": "", "ps": t_ps, "ps_logit": t_eta, "ps_distance": 0.0,
            **{c: t[c] for c in FEATURES},
            "turnover_valid_days": int(t["turnover_valid_days"]), "n_pre": int(t["n_pre"]),
            "n_controls_in_set": k,
        })
        for rank, (_, r) in enumerate(g2.iterrows(), start=1):
            rows.append({
                **base, "symbol": r["control_symbol"], "is_treated": 0, "match_rank": rank,
                "control_symbol": r["control_symbol"], "ps": float(r["ps"]),
                "ps_logit": float(r["ps_logit"]), "ps_distance": float(r["ps_distance"]),
                **{c: r[c] for c in FEATURES},
                "turnover_valid_days": int(r["turnover_valid_days"]), "n_pre": int(r["n_pre"]),
                "n_controls_in_set": k,
            })
    alt = pd.DataFrame(rows)
    alt = alt.sort_values(["event_id", "is_treated", "match_rank"], ascending=[True, False, True],
                          kind="mergesort").reset_index(drop=True)
    alt = alt[pm.MATCHED_COLUMNS]
    return alt, k


def max_abs_smd(matched: pd.DataFrame):
    vals = {}
    for c in pm.FEATURES:
        t = matched.loc[matched["is_treated"] == 1, c].to_numpy(dtype=float)
        ctl = matched.loc[matched["is_treated"] == 0, c].to_numpy(dtype=float)
        vals[c] = pm.smd(t, ctl)
    return vals, max(abs(v) for v in vals.values() if np.isfinite(v))


# =============================================================================
# 结果表构造
# =============================================================================
ROWS = []
ITEM_N = [0]


def add_row(**kw):
    ITEM_N[0] += 1
    base = {
        "item_id": f"R{ITEM_N[0]:03d}", "category": "", "outcome": "", "window": "",
        "spec": "", "weight_scheme": "", "sample": "", "term": "att", "coef": np.nan,
        "se": np.nan, "t_stat": np.nan, "p_value": np.nan, "ci95_low": np.nan,
        "ci95_high": np.nan, "n_events": np.nan, "n_controls": np.nan,
        "n_symbols": np.nan, "n_obs": np.nan, "aux": "", "notes": "",
    }
    base.update(kw)
    ROWS.append(base)


def add_est(category, outcome, window, spec, scheme, sample, est, term="att", aux="", notes=""):
    add_row(category=category, outcome=outcome, window=window, spec=spec, weight_scheme=scheme,
            sample=sample, term=term, coef=est["coef"], se=est["se"], t_stat=est["t_stat"],
            p_value=est["p_value"], ci95_low=est["ci95_low"], ci95_high=est["ci95_high"],
            n_events=est["n_events"], n_controls=est["n_controls"], n_symbols=est["n_symbols"],
            n_obs=est["n_obs"], aux=aux, notes=notes)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="t4 稳健性检验")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="结果目录（results）")
    ap.add_argument("--datadir", type=Path, default=DEFAULT_DATADIR, help="数据目录（data）")
    ap.add_argument("--reportdir", type=Path, default=DEFAULT_REPORTDIR, help="报告目录（reports）")
    ap.add_argument("--figdir", type=Path, default=DEFAULT_FIGDIR, help="图目录（figures）")
    ap.add_argument("--no-alt-matching", action="store_true", help="跳过替代匹配（PS 重建较慢）")
    args = ap.parse_args()
    db_path = args.db.resolve()
    outdir = args.dir.resolve()
    datadir = args.datadir.resolve()
    reportdir = args.reportdir.resolve()
    figdir = args.figdir.resolve()
    for _d in (outdir, datadir, reportdir, figdir):
        _d.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(datadir / "events.csv")
    mf = pd.read_csv(datadir / "matched.csv")
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    with open(outdir / "did_results.json", encoding="utf-8") as fh:
        t3 = json.load(fh)
    base_att = t3["metrics"]["att_car_20"]

    # ---------------- 基础面板（扩展 tau 到 -140） ----------------
    base = load_panel(db_path, mf, TAU_LO, TAU_HI)
    taus = base["taus"]
    pairs = base["pairs"]
    E = base["E"]
    ev_ids = base["event_ids"]
    is_t = pairs["is_treated"].to_numpy() == 1
    k_event = pairs.loc[is_t].set_index("event_code")["k"].reindex(range(E)).to_numpy()
    ev_year = pd.to_datetime(pairs.loc[is_t].set_index("event_code")["event_date"]).reindex(range(E)).dt.year.to_numpy()
    AR = ar_matrix(base)
    print(f"[load] base pairs={len(pairs)} events={E} symbols={pairs['symbol'].nunique()} AR={AR.shape}")

    # =====================================================================
    # 1. 平行趋势
    # =====================================================================
    pre_lo, pre_hi = -60, -11
    y_pre = pair_sum(base, pre_lo, pre_hi)
    est_pre = est_event(base, y_pre, "inv_k")
    est_pre_eq = est_event(base, y_pre, "equal")
    add_est("parallel_trend", "car_m60_m11", "[-60,-11]", "pre_window_car", "inv_k",
            "full", est_pre, notes="事件前 50 日累计超额收益；参考 t3 M09")
    add_est("parallel_trend", "car_m60_m11", "[-60,-11]", "pre_window_car", "equal",
            "full", est_pre_eq, notes="equal 权重")

    # 逐日 AR 统计（全样本）
    raw_all = ar_raw_stats(base, AR)
    norm_all = normalize_series(raw_all, -1, taus)
    idx_pre = np.where((taus >= pre_lo) & (taus <= pre_hi))[0]
    wald_full, wald_p_full, wald_df = joint_wald(norm_all["dcoef"], norm_all["S"], idx_pre, norm_all["c"])
    wald_raw_full, wald_raw_p_full, _ = joint_wald_raw(raw_all, idx_pre)
    add_row(category="parallel_trend", outcome="wald_chi2", window="[-60,-11]", spec="pre_coefs_joint_wald",
            weight_scheme="inv_k", sample="full", term="wald_chi2", coef=wald_full, p_value=wald_p_full,
            n_obs=wald_df, notes="H0: pre [-60,-11] 逐日系数（相对 tau=-1）联合为 0；卡方检验")
    add_row(category="parallel_trend", outcome="wald_chi2_raw_level", window="[-60,-11]",
            spec="pre_ar_zero_joint_wald", weight_scheme="inv_k", sample="full", term="wald_chi2",
            coef=wald_raw_full, p_value=wald_raw_p_full, n_obs=wald_df,
            notes="H0: pre [-60,-11] 逐日异常收益 AR 均值=0（不依赖参考日）")
    # 参考日 tau=-1 的平均异常收益（treated 当日停牌收益=0，AR=-对照均值）
    ref_idx = int(np.where(taus == -1)[0][0])
    ar_ref_full = float(raw_all["beta"][ref_idx])
    se_ref_full = float(np.sqrt(raw_all["c"] * (raw_all["s"][:, ref_idx] ** 2).sum()))
    t_ref_full = ar_ref_full / se_ref_full
    crit_ref = de.t_crit_two_sided(0.05, raw_all["G"] - 1)
    add_row(category="parallel_trend", outcome="ar_at_reference_day", window="[-1]", spec="mean_ar_at_ref",
            weight_scheme="inv_k", sample="full", term="mean_ar", coef=ar_ref_full, se=se_ref_full,
            t_stat=t_ref_full, p_value=de.t_two_sided_p(t_ref_full, raw_all["G"] - 1),
            ci95_low=ar_ref_full - crit_ref * se_ref_full, ci95_high=ar_ref_full + crit_ref * se_ref_full,
            n_events=E, n_symbols=raw_all["G"], n_obs=E,
            notes="参考日 tau=-1 的日均 AR（treated T-1 停牌收益记 0，AR=-对照均值）；事件研究系数相对该日归一化")
    # 逐日 pre 系数描述统计
    pre_coef = norm_all["dcoef"][idx_pre]
    pre_t = norm_all["t"][idx_pre]
    pre_p = norm_all["p"][idx_pre]
    add_row(category="parallel_trend", outcome="pre_coef_summary", window="[-60,-11]",
            spec="pre_coef_descriptive", weight_scheme="inv_k", sample="full", term="mean_abs_coef",
            coef=float(np.mean(np.abs(pre_coef))), n_obs=len(idx_pre),
            aux=f"max_abs_coef={float(np.max(np.abs(pre_coef))):.6f}; max_abs_t={float(np.max(np.abs(pre_t))):.2f}; n_p_lt_005={int((pre_p<0.05).sum())}; n_p_lt_010={int((pre_p<0.10).sum())}",
            notes="pre 逐日系数绝对值均值等描述统计")

    # 按 k 分层 / 严格 1:3 的 pre CAR
    by_k_pre = {}
    for kk in [1, 2, 3]:
        keep = set(ev_ids[k_event == kk])
        y = y_pre
        r = est_event(base, y, "inv_k", keep_events=keep)
        by_k_pre[kk] = r
        add_est("parallel_trend", "car_m60_m11", "[-60,-11]", f"pre_window_car_k{kk}", "inv_k",
                f"k={kk}", r, notes=f"k={kk} 事件层估计（{len(keep)} 事件）")

    # 严格 1:3 的 pre 联合 Wald 与逐日统计
    keep3 = k_event == 3
    raw_k3 = ar_raw_stats(base, AR, keep_mask=keep3)
    norm_k3 = normalize_series(raw_k3, -1, taus)
    wald_k3, wald_p_k3, _ = joint_wald(norm_k3["dcoef"], norm_k3["S"], idx_pre, norm_k3["c"])
    wald_raw_k3, wald_raw_p_k3, _ = joint_wald_raw(raw_k3, idx_pre)
    add_row(category="parallel_trend", outcome="wald_chi2", window="[-60,-11]", spec="pre_coefs_joint_wald",
            weight_scheme="inv_k", sample="strict_1to3", term="wald_chi2", coef=wald_k3, p_value=wald_p_k3,
            n_events=int(keep3.sum()), n_obs=wald_df,
            notes="严格 1:3 子样本（268 事件）pre 逐日系数联合 Wald（相对 tau=-1）")
    add_row(category="parallel_trend", outcome="wald_chi2_raw_level", window="[-60,-11]",
            spec="pre_ar_zero_joint_wald", weight_scheme="inv_k", sample="strict_1to3", term="wald_chi2",
            coef=wald_raw_k3, p_value=wald_raw_p_k3, n_events=int(keep3.sum()), n_obs=wald_df,
            notes="严格 1:3：H0 pre [-60,-11] 逐日 AR=0（不依赖参考日）")
    ar_ref_k3 = float(raw_k3["beta"][ref_idx])
    se_ref_k3 = float(np.sqrt(raw_k3["c"] * (raw_k3["s"][:, ref_idx] ** 2).sum()))
    t_ref_k3 = ar_ref_k3 / se_ref_k3
    crit_ref3 = de.t_crit_two_sided(0.05, raw_k3["G"] - 1)
    add_row(category="parallel_trend", outcome="ar_at_reference_day", window="[-1]", spec="mean_ar_at_ref",
            weight_scheme="inv_k", sample="strict_1to3", term="mean_ar", coef=ar_ref_k3, se=se_ref_k3,
            t_stat=t_ref_k3, p_value=de.t_two_sided_p(t_ref_k3, raw_k3["G"] - 1),
            ci95_low=ar_ref_k3 - crit_ref3 * se_ref_k3, ci95_high=ar_ref_k3 + crit_ref3 * se_ref_k3,
            n_events=int(keep3.sum()), n_symbols=raw_k3["G"], n_obs=int(keep3.sum()),
            notes="严格 1:3 参考日 tau=-1 的日均 AR")
    pre_coef3 = norm_k3["dcoef"][idx_pre]
    pre_t3 = norm_k3["t"][idx_pre]
    pre_p3 = norm_k3["p"][idx_pre]
    add_row(category="parallel_trend", outcome="pre_coef_summary", window="[-60,-11]",
            spec="pre_coef_descriptive", weight_scheme="inv_k", sample="strict_1to3",
            term="mean_abs_coef", coef=float(np.mean(np.abs(pre_coef3))),
            n_events=int(keep3.sum()), n_obs=len(idx_pre),
            aux=f"max_abs_coef={float(np.max(np.abs(pre_coef3))):.6f}; max_abs_t={float(np.max(np.abs(pre_t3))):.2f}; n_p_lt_005={int((pre_p3<0.05).sum())}; n_p_lt_010={int((pre_p3<0.10).sum())}",
            notes="严格 1:3 的 pre 逐日系数描述统计")

    # 邻近事件前 [-10,-2] 的日均异常收益（事件层平均）
    near_idx = np.where((taus >= -10) & (taus <= -2))[0]
    near_ev = np.nanmean(AR[:, near_idx], axis=1)
    near_mean = float(np.nanmean(near_ev))
    ev_treat_all = pairs.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy()
    codes, u = pd.factorize(ev_treat_all, sort=True)
    G = len(u)
    cent = near_ev - near_mean
    sg = np.bincount(codes, weights=cent, minlength=G) / E
    se_near = math.sqrt((G / (G - 1.0)) * float((sg * sg).sum()))
    t_near = near_mean / se_near
    add_row(category="parallel_trend", outcome="near_event_mean_ar", window="[-10,-2]",
            spec="mean_daily_ar", weight_scheme="inv_k", sample="full", term="mean_ar",
            coef=near_mean, se=se_near, t_stat=t_near, p_value=de.t_two_sided_p(t_near, G - 1),
            ci95_low=near_mean - de.t_crit_two_sided(0.05, G - 1) * se_near,
            ci95_high=near_mean + de.t_crit_two_sided(0.05, G - 1) * se_near,
            n_events=E, n_symbols=G, n_obs=E,
            notes="临近事件前 [-10,-2] 的日均异常收益（事件层平均，聚类 treated symbol，CR1 G/(G-1)）")

    # 按年份的 pre CAR 与主 CAR（描述性）
    pre_car_ev = np.nansum(AR[:, idx_pre], axis=1)
    main_idx = np.where((taus >= -1) & (taus <= 20))[0]
    main_car_ev = np.nansum(AR[:, main_idx], axis=1)
    for yy in sorted(set(ev_year.tolist())):
        m = ev_year == yy
        add_row(category="parallel_trend", outcome="pre_car_by_year", window="[-60,-11]",
                spec="year_mean", weight_scheme="inv_k", sample=f"year={yy}", term="mean",
                coef=float(pre_car_ev[m].mean()), n_events=int(m.sum()),
                aux=f"mean_car_m1_p20={float(main_car_ev[m].mean()):.6f}", notes="按事件年份的描述性均值（无 SE）")

    # =====================================================================
    # 2. 安慰剂：伪事件日 T-s（trading days）
    # =====================================================================
    placebo_est = {}
    for s in PLACEBO_SHIFTS:
        lo_p, hi_p = -s - 1, -s + 20
        y_p = pair_sum(base, lo_p, hi_p)
        r = est_event(base, y_p, "inv_k")
        placebo_est[s] = r
        add_est("placebo", "car_pseudo_m1_p20", f"pseudo[-1,+20] (true{lo_p:+d}..{hi_p:+d})",
                f"pseudo_T_minus_{s}", "inv_k", f"shift={s}", r,
                notes=f"伪事件日 = T-{s}；伪窗口 [-1,+20] 对应真实 tau [{lo_p},{hi_p}]")
        if s == 60:
            r_eq = est_event(base, y_p, "equal")
            add_est("placebo", "car_pseudo_m1_p20", f"pseudo[-1,+20] (true{lo_p:+d}..{hi_p:+d})",
                    f"pseudo_T_minus_{s}", "equal", f"shift={s}", r_eq,
                    notes="T-60 安慰剂的 equal 权重版本")
    # T-60 安慰剂事件研究序列（伪相对日 -20..+20，对应真实 tau -80..-40；参考伪 tau=-1）
    raw_pl = ar_raw_stats(base, AR)
    norm_pl = normalize_series(raw_pl, -61, taus)  # 伪事件 tau=-1 对应真实 -61
    ptau = np.arange(-20, 21)
    true_tau = ptau - 60
    cols = np.array([ti(base, int(t)) for t in true_tau])
    pl_df = pd.DataFrame({
        "pseudo_rel_day": ptau, "true_rel_day": true_tau,
        "ar_mean": raw_pl["beta"][cols], "ar_mean_se": np.sqrt(raw_pl["c"] * (raw_pl["s"][:, cols] ** 2).sum(axis=0)),
        "coef": norm_pl["dcoef"][cols], "se": norm_pl["se"][cols],
        "t_stat": norm_pl["t"][cols], "p_value": norm_pl["p"][cols],
        "ci95_low": norm_pl["ci_low"][cols], "ci95_high": norm_pl["ci_high"][cols],
        "is_reference": (ptau == -1).astype(int),
    })
    pl_df["period"] = np.select(
        [ptau <= -2, ptau == -1, ptau >= 0], ["pseudo_pre[-20,-2]", "reference[-1]", "pseudo_post[0,+20]"],
        default="other",
    )
    pl_df.to_csv(outdir / "placebo_series.csv", index=False, encoding="utf-8", lineterminator="\n")

    # =====================================================================
    # 3. 替代窗口
    # =====================================================================
    win_est = {}
    for (lo, hi) in WINDOWS_ALT:
        y_w = pair_sum(base, lo, hi)
        r_inv = est_event(base, y_w, "inv_k")
        r_eq = est_event(base, y_w, "equal")
        win_est[(lo, hi)] = (r_inv, r_eq)
        tag = "baseline" if (lo, hi) == (-1, 20) else "alt_window"
        add_est("alternative_window", "car_window", f"[{lo:+d},{hi:+d}]", tag, "inv_k", "full", r_inv)
        add_est("alternative_window", "car_window", f"[{lo:+d},{hi:+d}]", tag, "equal", "full", r_eq)

    # =====================================================================
    # 4. 替代匹配：1:1（卡尺内）、1:3（无卡尺）、1:1（无卡尺）
    # =====================================================================
    psd = None
    alt_summary = {}
    if not args.no_alt_matching:
        psd = reconstruct_ps(db_path, datadir / "events.csv", datadir / "matched.csv")
        print(f"[ps] eligible={psd['n_eligible']} candidates={psd['n_candidates']} caliper={psd['caliper']:.6f} "
              f"ps_check_max_diff={psd['ps_check_max_diff']:.2e}")
        alt_specs = [
            ("1to1_caliper", 1, True),
            ("1to3_nocaliper", 3, False),
            ("1to1_nocaliper", 1, False),
        ]
        for label, kn, use_cal in alt_specs:
            alt, _ = build_alt_matching(psd, kn, use_cal, label)
            alt.to_csv(datadir / f"alt_matched_{label}.csv", index=False, encoding="utf-8", lineterminator="\n")
            smd_vals, smd_max = max_abs_smd(alt)
            panel = load_panel(db_path, alt, -60, 60)
            y_main = pair_sum(panel, -1, 20)
            y_pre_a = pair_sum(panel, -60, -11)
            est_main = est_event(panel, y_main, "inv_k")
            est_pre_a = est_event(panel, y_pre_a, "inv_k")
            kdist = alt.loc[alt["is_treated"] == 1, "n_controls_in_set"].value_counts().sort_index().to_dict()
            aux = (f"max_abs_smd_after={smd_max:.4f}; caliper={'' if not use_cal else round(psd['caliper'], 6)}; "
                   f"k_dist={kdist}; n_events={panel['E']}; n_controls={int((alt['is_treated']==0).sum())}")
            add_est("alternative_matching", "car_m1_p20", "[-1,+20]", f"match_{label}", "inv_k",
                    label, est_main, aux=aux,
                    notes="PS 按 t2 口径重建（与 matched.csv PS 完全一致）；同事件日+同行业；1:1=最近邻1个；无卡尺=不限制 ps 距离")
            add_est("alternative_matching", "car_m60_m11", "[-60,-11]", f"match_{label}", "inv_k",
                    label, est_pre_a, aux=aux, notes="替代匹配样本的事件前 CAR")
            alt_summary[label] = {"main": est_main, "pre": est_pre_a, "smd_max": smd_max,
                                  "smd": smd_vals, "n_events": int(panel["E"]),
                                  "n_controls": int((alt["is_treated"] == 0).sum()), "kdist": kdist}
            print(f"[alt] {label}: events={panel['E']} controls={(alt['is_treated']==0).sum()} "
                  f"ATT={est_main['coef']:.4f} (t={est_main['t_stat']:.2f}) max|SMD|={smd_max:.4f}")

    # =====================================================================
    # 5. 剔除退市 / 停牌样本
    # =====================================================================
    def event_flags_from_pairs(pair_flag, who):
        flags = np.zeros(E, dtype=bool)
        evc = pairs["event_code"].to_numpy()
        if who in ("treated", "any"):
            flags[evc[is_t & pair_flag]] = True
        if who in ("control", "any"):
            flags[evc[(~is_t) & pair_flag]] = True
        return flags

    def any_trd_zero(lo, hi):
        sel = (taus >= lo) & (taus <= hi)
        return (base["TRD"][:, sel] == 0).any(axis=1)

    def any_missing(lo, hi):
        sel = (taus >= lo) & (taus <= hi)
        return (~np.isfinite(base["R"][:, sel])).any(axis=1)

    flags = {
        "delist_missing_window": event_flags_from_pairs(any_missing(-1, 20), "control"),
        "ctl_susp_window": event_flags_from_pairs(any_trd_zero(-1, 20), "control"),
        "treated_susp_post": event_flags_from_pairs(any_trd_zero(0, 20), "treated"),
        # 注意：T-1 对全部 treated 都是停牌，故“窗口内停牌”不含 T-1，只看 post [0,+20]
        "any_susp_post": event_flags_from_pairs(any_trd_zero(0, 20), "any"),
        "treated_susp_pre": event_flags_from_pairs(any_trd_zero(-60, -11), "treated"),
    }
    flags["delist_or_any_susp"] = flags["delist_missing_window"] | flags["ctl_susp_window"] | flags["treated_susp_post"]
    y_main = pair_sum(base, -1, 20)
    ex_rows = []
    # baseline reference
    add_est("exclusion", "car_m1_p20", "[-1,+20]", "excl_sample", "inv_k", "all", est_event(base, y_main, "inv_k"),
            notes="基准（t3 M01）；无剔除")
    add_est("exclusion", "car_m60_m11", "[-60,-11]", "excl_sample", "inv_k", "all", est_event(base, y_pre, "inv_k"),
            notes="基准事件前 CAR")
    add_row(category="exclusion", outcome="excl_count", window="", spec="excl_sample", weight_scheme="",
            sample="all", term="n_events_excluded", coef=0, n_events=E,
            aux=f"delist_missing={int(flags['delist_missing_window'].sum())}; ctl_susp={int(flags['ctl_susp_window'].sum())}; "
                f"treated_susp_post={int(flags['treated_susp_post'].sum())}; any_susp_post={int(flags['any_susp_post'].sum())}; "
                f"treated_susp_pre={int(flags['treated_susp_pre'].sum())}; union={int(flags['delist_or_any_susp'].sum())}",
            notes="各剔除规则命中事件数")
    for name, m in flags.items():
        keep = set(ev_ids[~m])
        r = est_event(base, y_main, "inv_k", keep_events=keep)
        rp = est_event(base, y_pre, "inv_k", keep_events=keep)
        add_est("exclusion", "car_m1_p20", "[-1,+20]", "excl_sample", "inv_k", f"excl_{name}", r,
                aux=f"n_events_excluded={int(m.sum())}", notes=f"剔除规则：{name}")
        add_est("exclusion", "car_m60_m11", "[-60,-11]", "excl_sample", "inv_k", f"excl_{name}", rp,
                aux=f"n_events_excluded={int(m.sum())}", notes=f"剔除规则：{name}")
        ex_rows.append({"name": name, "n_excluded": int(m.sum()), "n_events_kept": r["n_events"],
                        "att": r["coef"], "t": r["t_stat"], "p": r["p_value"]})
        print(f"[excl] {name}: excluded={int(m.sum())} n_events={r['n_events']} "
              f"ATT={r['coef']:.4f} (t={r['t_stat']:.2f})")

    # =====================================================================
    # 6. 趋势调整
    # =====================================================================
    trend_res = {}
    for (lo, hi) in [(-60, 20), (-60, 60)]:
        for scheme in ["inv_k", "equal"]:
            if scheme == "equal" and (lo, hi) != (-60, 20):
                continue
            dp = build_did_panel(base, lo, hi, scheme)
            X = np.column_stack([dp["x_post"], dp["x_trend"]])
            fit = wls_fe_multi(dp["y"], X, dp["w"], dp["stock"], dp["date"], dp["cluster"])
            tag = "inv_k" if scheme == "inv_k" else "equal"
            trend_res[(lo, hi, tag)] = fit
            aux = (f"n_obs={fit['n_obs']}; n_stock_fe={fit['n_stock_fe']}; n_date_fe={fit['n_date_fe']}; K={fit['K']}")
            add_row(category="trend_adjusted_did", outcome="ret", window=f"[{lo:+d},{hi:+d}]",
                    spec="did_fe_plus_treat_x_trend", weight_scheme=scheme, sample="full",
                    term="treat_x_post", coef=float(fit["beta"][0]), se=float(fit["se"][0]),
                    t_stat=float(fit["t"][0]), p_value=float(fit["p"][0]),
                    ci95_low=float(fit["ci_low"][0]), ci95_high=float(fit["ci_high"][0]),
                    n_events=E, n_controls=int((~is_t).sum()), n_symbols=fit["n_symbols"],
                    n_obs=fit["n_obs"], aux=aux,
                    notes="y = 股票FE + 日历日期FE + β·Treat×Post + δ·Treat×τ；β 为趋势调整后的日均处理效应")
            add_row(category="trend_adjusted_did", outcome="ret", window=f"[{lo:+d},{hi:+d}]",
                    spec="did_fe_plus_treat_x_trend", weight_scheme=scheme, sample="full",
                    term="treat_x_trend", coef=float(fit["beta"][1]), se=float(fit["se"][1]),
                    t_stat=float(fit["t"][1]), p_value=float(fit["p"][1]),
                    ci95_low=float(fit["ci_low"][1]), ci95_high=float(fit["ci_high"][1]),
                    n_events=E, n_controls=int((~is_t).sum()), n_symbols=fit["n_symbols"],
                    n_obs=fit["n_obs"], aux=aux, notes="Treat×τ 线性趋势项系数（每交易日）")

    # 事件层去趋势 CAR：CAR[-1,+20] - 22 × pre[-60,-11] 日均 AR
    pre_mean_ev = np.nanmean(AR[:, idx_pre], axis=1)
    car_ev = np.nansum(AR[:, main_idx], axis=1)
    adj_ev = car_ev - 22.0 * pre_mean_ev
    adj_mean = float(np.nanmean(adj_ev))
    cent = adj_ev - adj_mean
    sg = np.bincount(codes, weights=cent, minlength=G) / E
    se_adj = math.sqrt((G / (G - 1.0)) * float((sg * sg).sum()))
    t_adj = adj_mean / se_adj
    crit = de.t_crit_two_sided(0.05, G - 1)
    add_row(category="trend_adjusted_event_level", outcome="car_m1_p20_detrended",
            window="[-1,+20]", spec="detrended_car_minus_22x_pre_mean", weight_scheme="inv_k",
            sample="full", term="att", coef=adj_mean, se=se_adj, t_stat=t_adj,
            p_value=de.t_two_sided_p(t_adj, G - 1), ci95_low=adj_mean - crit * se_adj,
            ci95_high=adj_mean + crit * se_adj, n_events=E, n_symbols=G, n_obs=E,
            aux=f"mean_pre_daily_ar={float(np.nanmean(pre_mean_ev)):.6f}; raw_car_mean={float(np.nanmean(car_ev)):.6f}",
            notes="逐事件去趋势：CAR[-1,+20] − 22×pre[-60,-11]日均异常收益；聚类 treated symbol，CR1 G/(G-1)")

    # =====================================================================
    # 7. 输出 robustness.csv
    # =====================================================================
    rob = pd.DataFrame(ROWS)
    rob.to_csv(outdir / "robustness.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"[out] robustness.csv rows={len(rob)}")

    # 保存辅助 JSON 供绘图/md 使用（保持确定性）
    aux_json = {
        "baseline_att_car_20": base_att,
        "placebo_shift_60_inv_k": placebo_est[60],
        "placebo_shifts": {str(s): placebo_est[s] for s in PLACEBO_SHIFTS},
        "by_k_pre": {str(k): by_k_pre[k] for k in [1, 2, 3]},
        "wald_full": {"chi2": wald_full, "p": wald_p_full, "df": wald_df},
        "wald_k3": {"chi2": wald_k3, "p": wald_p_k3, "df": wald_df},
        "wald_raw_level_full": {"chi2": wald_raw_full, "p": wald_raw_p_full, "df": wald_df},
        "wald_raw_level_k3": {"chi2": wald_raw_k3, "p": wald_raw_p_k3, "df": wald_df},
        "ar_at_reference_day": {"full": {"mean": ar_ref_full, "se": se_ref_full, "t": t_ref_full},
                                "strict_1to3": {"mean": ar_ref_k3, "se": se_ref_k3, "t": t_ref_k3}},
        "trend_adj_did": {f"{k[0]}_{k[1]}_{k[2]}": {
            "treat_x_post": {"coef": float(v["beta"][0]), "se": float(v["se"][0]),
                             "t": float(v["t"][0]), "p": float(v["p"][0])},
            "treat_x_trend": {"coef": float(v["beta"][1]), "se": float(v["se"][1]),
                              "t": float(v["t"][1]), "p": float(v["p"][1])},
            "n_obs": int(v["n_obs"]), "n_symbols": int(v["n_symbols"]),
        } for k, v in trend_res.items()},
        "event_level_detrended": {"att": adj_mean, "se": se_adj, "t": t_adj,
                                  "p": de.t_two_sided_p(t_adj, G - 1),
                                  "mean_pre_daily_ar": float(np.nanmean(pre_mean_ev))},
        "exclusions": ex_rows,
        "alt_matching": {k: {"main": v["main"], "pre": v["pre"], "smd_max": v["smd_max"],
                             "smd": v["smd"], "n_events": v["n_events"],
                             "n_controls": v["n_controls"], "kdist": v["kdist"]}
                         for k, v in alt_summary.items()},
        "ps_reconstruction": None if psd is None else {
            "ps_check_max_diff": psd["ps_check_max_diff"], "caliper": psd["caliper"],
            "sd_ps_logit": psd["sd_ps_logit"], "n_eligible": psd["n_eligible"],
            "n_candidates": psd["n_candidates"],
        },
        "flags": {k: int(v.sum()) for k, v in flags.items()},
        "near_event_mean_ar": {"mean": near_mean, "se": se_near, "t": t_near},
        "pre_by_year": {str(int(yy)): {"n": int((ev_year == yy).sum()),
                                       "pre_car": float(pre_car_ev[ev_year == yy].mean()),
                                       "main_car": float(main_car_ev[ev_year == yy].mean())}
                        for yy in sorted(set(ev_year.tolist()))},
        "pre_summary_full": {"mean_abs_coef": float(np.mean(np.abs(pre_coef))),
                             "max_abs_coef": float(np.max(np.abs(pre_coef))),
                             "max_abs_t": float(np.max(np.abs(pre_t))),
                             "n_p_lt_005": int((pre_p < 0.05).sum()),
                             "n_p_lt_010": int((pre_p < 0.10).sum())},
        "pre_summary_k3": {"mean_abs_coef": float(np.mean(np.abs(pre_coef3))),
                           "max_abs_coef": float(np.max(np.abs(pre_coef3))),
                           "max_abs_t": float(np.max(np.abs(pre_t3))),
                           "n_p_lt_005": int((pre_p3 < 0.05).sum()),
                           "n_p_lt_010": int((pre_p3 < 0.10).sum())},
    }
    with open(outdir / "robustness_aux.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(aux_json, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # =====================================================================
    # 8. robustness.md
    # =====================================================================
    md = []
    md.append("# t4 稳健性检验\n")
    md.append(f"数据：`market.duckdb`（只读）+ t1 `events.csv` + t2 `matched.csv`（355 事件 / 923 对照 / 341 treated symbol 聚类）；"
              f"基准主结果来自 t3：ATT CAR[-1,+20] = {base_att*100:.3f}%（1/k，事件层等权，按 treated symbol 聚类）。"
              f"事件 T 为停牌（T-1）后复牌且 is_st=true 首日；日收益用 adj_close，停牌日收益记 0；异常收益 = treated − 同事件匹配对照。\n")
    md.append("**总体结论：ST 戴帽的负效应在各稳健性检验中方向一致且显著；T-60 安慰剂不显著，但严格 1:3 的 pre CAR 虽降至 +1.96%（5% 水平不显著）联合检验仍拒绝，事件前 [-60,-11] 全样本存在显著正向漂移（+3.61%），平行趋势仅部分成立，需保留该局限。**\n")

    md.append("\n## 1. 平行趋势检验（第一优先级）\n")
    md.append("### 1.1 全样本与严格 1:3\n")
    md.append("| 样本 | 事件前 CAR[-60,-11] | SE | t | p | n_events | 联合 Wald chi2(50) | p |")
    md.append("|---|---|---|---|---|---|---|---|")
    for label, r, wd in [
        ("全样本（1/k）", est_pre, wald_full, ),
        ("全样本（equal）", est_pre_eq, None),
        ("严格 1:3（k=3，268 事件）", by_k_pre[3], wald_k3),
    ]:
        wcell = f"{wd:.2f}" if wd is not None else "—"
        pcell = f"{wald_p_full:.4f}" if label.startswith("全样本（1/k") else (
            f"{wald_p_k3:.4f}" if wd is not None and label.startswith("严格") else "—")
        md.append(f"| {label} | {r['coef']*100:.3f}% | {r['se']*100:.3f}% | {r['t_stat']:.2f} | "
                  f"{r['p_value']:.4f} | {r['n_events']} | {wcell} | {pcell} |")
    md.append("")
    md.append("### 1.2 按匹配数 k 分层的 pre CAR（1/k 权重）\n")
    md.append("| k | n_events | n_controls | pre CAR[-60,-11] | SE | t | p | 主 CAR[-1,+20]（t3 参考） |")
    md.append("|---|---|---|---|---|---|---|---|")
    k_main = {1: -0.11337022908991212, 2: -0.14415697355333434, 3: -0.27340147864980835}
    for kk in [1, 2, 3]:
        r = by_k_pre[kk]
        md.append(f"| {kk} | {r['n_events']} | {r['n_controls']} | {r['coef']*100:.3f}% | {r['se']*100:.3f}% | "
                  f"{r['t_stat']:.2f} | {r['p_value']:.4f} | {k_main[kk]*100:.2f}% |")
    md.append("")
    ps_f = aux_json["pre_summary_full"]; ps_3 = aux_json["pre_summary_k3"]
    md.append(f"- 全样本 pre [-60,-11] 逐日系数（相对 tau=-1）：平均绝对值 {ps_f['mean_abs_coef']:.4f}，最大绝对值 {ps_f['max_abs_coef']:.4f}，"
              f"max|t|={ps_f['max_abs_t']:.2f}，{ps_f['n_p_lt_005']}/50 天在 5% 显著，{ps_f['n_p_lt_010']}/50 天在 10% 显著。"
              f"参考日 tau=-1 的日均 AR = {ar_ref_full*100:.3f}%（t={t_ref_full:.2f}；treated T-1 停牌收益记 0，AR=-对照均值）；"
              f"直接检验 pre 逐日 AR=0 的联合 Wald chi2(50)={wald_raw_full:.2f}（p={wald_raw_p_full:.4f}）。\n")
    md.append(f"- 严格 1:3 子样本：pre [-60,-11] 逐日系数平均绝对值 {ps_3['mean_abs_coef']:.4f}，最大绝对值 {ps_3['max_abs_coef']:.4f}，"
              f"max|t|={ps_3['max_abs_t']:.2f}，{ps_3['n_p_lt_005']}/50 天在 5% 显著；相对参考日联合 Wald chi2(50)={wald_k3:.2f}（p={wald_p_k3:.4g}）；"
              f"直接检验 pre 逐日 AR=0 的联合 Wald chi2(50)={wald_raw_k3:.2f}（p={wald_raw_p_k3:.4g}）；"
              f"其参考日 tau=-1 的日均 AR = {ar_ref_k3*100:.3f}%（t={t_ref_k3:.2f}），与全样本参考日差异明显，故以 T-1 为参考的归一化系数含有参考日偏移。\n")
    md.append(f"- 临近事件前 [-10,-2] 日均异常收益（未归一化，事件层平均）{near_mean*100:.3f}%（t={t_near:.2f}，p={de.t_two_sided_p(t_near, G-1):.4g}），提示信息可能提前泄露或事件前已开始下跌。\n")
    md.append("- 按年份的 pre CAR 与主 CAR（描述性，来自事件层 AR）：\n")
    md.append("| 年份 | n_events | pre CAR[-60,-11] | 主 CAR[-1,+20] |")
    md.append("|---|---|---|---|")
    for yy, v in aux_json["pre_by_year"].items():
        md.append(f"| {yy} | {v['n']} | {v['pre_car']*100:.2f}% | {v['main_car']*100:.2f}% |")
    md.append("")
    md.append(f"**解读**：全样本 pre CAR 为 +3.610%（t=3.22，p=0.0014），相对参考日联合 Wald 与直接检验 AR=0 的联合 Wald 均在 1% 水平拒绝。按 k 分层：k=1 pre CAR +9.26%（t=2.56）、k=2 +7.70%（t=1.99，仅 32 事件）、k=3 +1.96%（t=1.65，p=0.099）。低 k 事件的 pre 漂移明显更大、匹配质量（k=1/2 部分匹配）更差；严格 1:3 把 pre CAR 压低到 5% 水平不显著（10% 边缘），但联合检验仍拒绝零（相对参考日 Wald={wald_k3:.2f}，p={wald_p_k3:.3g}；直接 AR=0 Wald={wald_raw_k3:.2f}，p={wald_raw_p_k3:.3g}），且其参考日 AR（{ar_ref_k3*100:.3f}%）与全样本（{ar_ref_full*100:.3f}%）差异明显，说明以 T-1 为参考的归一化系数含参考日偏移。综合看：k=3 的 pre 趋势明显更接近 0 但未完全消失；主结果应同时报告“严格 1:3”一列（CAR[-1,+20] = -27.34%，t=-14.74；见 t3 M03）并说明低 k 事件匹配质量差；平行趋势仅部分成立，事件后负效应仍远大于 pre 漂移幅度（-23.65% vs +3.61%），但严格因果解释需保留。平行趋势图见 `../figures/parallel_trend.png`。\n")

    md.append("\n## 2. 安慰剂检验（伪事件日 = T-60 交易日）\n")
    p60 = placebo_est[60]
    md.append(f"- **主安慰剂（1/k 权重）**：伪窗口 CAR[-1,+20]（对应真实 tau [-61,-40]）= {p60['coef']*100:.3f}%，"
              f"SE={p60['se']*100:.3f}%，t={p60['t_stat']:.2f}，p={p60['p_value']:.4f}，n_events={p60['n_events']}，n_controls={p60['n_controls']}。\n")
    add_note = ""
    md.append("| 伪事件前移 s | 伪窗口（真实 tau） | CAR | SE | t | p |")
    md.append("|---|---|---|---|---|---|")
    for s in PLACEBO_SHIFTS:
        r = placebo_est[s]
        md.append(f"| T-{s} | [{ -s-1 },{ -s+20 }] | {r['coef']*100:.3f}% | {r['se']*100:.3f}% | {r['t_stat']:.2f} | {r['p_value']:.4f} |")
    md.append("")
    md.append("- 说明：主安慰剂 T-60 的伪窗口落在真实事件前窗口 [-61,-40] 内，1/k 与 equal 下均不显著（p=0.289/0.972），通过“假事件日效应不显著”的检验。额外前移日（40–100）中多个显著（T-40/T-50 为正，T-70 至 T-100 为负），说明事件前更早期也存在非零异常收益、pre 期并非平坦；这与平行趋势弱点一致，不能把 T-60 的不显著解读为平行趋势成立。\n")
    md.append("- 安慰剂事件研究系数序列见 `placebo_series.csv`（伪相对日 -20..+20，参考伪 tau=-1 即真实 tau=-61）；安慰剂图见 `../figures/placebo.png`。\n")

    md.append("\n## 3. 替代窗口\n")
    md.append("| 窗口 | 权重 | ATT（CAR） | SE | t | p | n_events |")
    md.append("|---|---|---|---|---|---|---|")
    for (lo, hi), (r_inv, r_eq) in win_est.items():
        for r, tag in [(r_inv, "1/k"), (r_eq, "equal")]:
            md.append(f"| [{lo:+d},{hi:+d}] | {tag} | {r['coef']*100:.3f}% | {r['se']*100:.3f}% | {r['t_stat']:.2f} | {r['p_value']:.4f} | {r['n_events']} |")
    md.append("\n- 结论：各窗口 ATT 均为负且高度显著；[-1,+10] 与 [-5,+20] 与主窗口量级一致。\n")

    md.append("\n## 4. 替代匹配\n")
    if alt_summary:
        md.append("PS 按 t2 口径重建（条件 Logit，事件层固定效应；重建 PS 与 matched.csv 完全一致，最大差异 "
                  f"{psd['ps_check_max_diff']:.2e}；卡尺 = {psd['caliper']:.6f}）。替代匹配同样满足同事件日+同行业+非 ST+可交易+事件前≥250 观测+6 特征完整。\n")
        md.append("| 匹配方案 | n_events | n_controls | k 分布 | max|SMD| after | 主 CAR[-1,+20] | SE | t | p | pre CAR[-60,-11] |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        md.append(f"| 基准 1:3 卡尺 0.2（t3） | 355 | 923 | {{1:55,2:32,3:268}} | 0.0833 | {base_att*100:.3f}% | — | — | — | 3.610% |")
        for label, v in alt_summary.items():
            r = v["main"]; rp = v["pre"]
            md.append(f"| {label} | {v['n_events']} | {v['n_controls']} | {v['kdist']} | {v['smd_max']:.4f} | "
                      f"{r['coef']*100:.3f}% | {r['se']*100:.3f}% | {r['t_stat']:.2f} | {r['p_value']:.4f} | {rp['coef']*100:.3f}% |")
        md.append("")
        md.append("- 结论：1:1 卡尺内匹配与基准 355 事件一致，负效应仍显著；无卡尺放松后样本扩大到 489 事件，负效应与基准方向一致、略小；"
                  "无卡尺匹配的 max|SMD| 变大说明放松卡尺牺牲了平衡性。\n")
        md.append("- 替代匹配样本保存在 `alt_matched_*.csv`。\n")
    else:
        md.append("- 本次运行跳过了替代匹配（--no-alt-matching）。\n")

    md.append("\n## 5. 剔除退市 / 停牌样本\n")
    md.append("| 剔除规则 | 剔除事件数 | 保留 n_events | 主 CAR[-1,+20] | SE | t | p | pre CAR[-60,-11] |")
    md.append("|---|---|---|---|---|---|---|---|")
    b0 = est_event(base, y_main, "inv_k"); b0p = est_event(base, y_pre, "inv_k")
    md.append(f"| 基准（不剔除） | 0 | {b0['n_events']} | {b0['coef']*100:.3f}% | {b0['se']*100:.3f}% | {b0['t_stat']:.2f} | {b0['p_value']:.4f} | {b0p['coef']*100:.3f}% |")
    for name, m in flags.items():
        keep = set(ev_ids[~m])
        r = est_event(base, y_main, "inv_k", keep_events=keep)
        rp = est_event(base, y_pre, "inv_k", keep_events=keep)
        md.append(f"| {name} | {int(m.sum())} | {r['n_events']} | {r['coef']*100:.3f}% | {r['se']*100:.3f}% | {r['t_stat']:.2f} | {r['p_value']:.4f} | {rp['coef']*100:.3f}% |")
    md.append("")
    md.append(f"- 说明：`delist_missing_window` 即 EV0306（对照 300630.SZ 退市，主窗口 6 个缺失对照单元-日）；"
              f"`ctl_susp_window` = 任一对照在 [-1,+20] 有停牌日；`treated_susp_post` = treated 在 [0,+20] 有停牌日；"
              f"`any_susp_post` = treated 或对照在 [0,+20] 有停牌日（不含 T-1：T-1 对全部 treated 停牌，若含 T-1 会剔除全部事件）；"
              f"`treated_susp_pre` = treated 在 [-60,-11] 有停牌日；"
              f"`delist_or_any_susp` = delist_missing_window ∪ ctl_susp_window ∪ treated_susp_post。各规则命中事件数见 `robustness.csv` 的 aux。\n")
    md.append("- 结论：剔除退市/停牌样本后 ATT 仍为负且显著，量级变化不大；停牌日收益记 0 的影响有限。\n")

    md.append("\n## 6. 趋势调整\n")
    md.append("### 6.1 面板 DID 加入 Treat×线性时间趋势（股票 FE + 日历日期 FE，聚类 treated symbol）\n")
    md.append("| 窗口 | 权重 | β(Treat×Post) 日均 | SE | t | p | δ(Treat×τ) | SE | p | n_obs |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for (lo, hi, tag), v in trend_res.items():
        md.append(f"| [{lo:+d},{hi:+d}] | {tag} | {v['beta'][0]*100:.3f}%/日 | {v['se'][0]*100:.3f}% | {v['t'][0]:.2f} | {v['p'][0]:.4f} | "
                  f"{v['beta'][1]*100:.4f}%/日 | {v['se'][1]*100:.4f}% | {v['p'][1]:.4f} | {v['n_obs']} |")
    md.append("")
    md.append("### 6.2 事件层去趋势 CAR\n")
    md.append(f"- 逐事件：CAR[-1,+20] − 22 × pre[-60,-11] 日均异常收益；ATT = {adj_mean*100:.3f}%，SE={se_adj*100:.3f}%，t={t_adj:.2f}，"
              f"p={de.t_two_sided_p(t_adj, G-1):.4f}（n_events={E}，n_symbols={G}，聚类 treated symbol，CR1 G/(G-1)）。\n")
    md.append("- 结论：控制线性差异趋势后负效应仍显著（且点估计与基准同号、量级相近或更负）；事件层去趋势后同样为负且显著。"
              "趋势调整缓解但不能完全替代平行趋势假设，仍需保留 pre-trend 局限。\n")

    md.append("\n## 7. 已做 / 未做\n")
    md.append("**已做**：全样本与严格 1:3 的平行趋势（pre CAR、逐日系数、联合 Wald、按 k/年份分解、临近窗口）；T-60 安慰剂（及其余 6 个前移 s 的对照）与安慰剂事件研究序列；替代窗口 [-1,+10]、[-5,+20]（另加 [-10,+20]、[-1,+30]）；替代匹配 1:1（卡尺内）、1:3（无卡尺）、1:1（无卡尺）；剔除退市/停牌样本 6 种规则；面板趋势调整 DID（[-60,+20]、[-60,+60]）与事件层去趋势 CAR。\n")
    md.append("**未做**：以 pre-CAR[-60,-11] 作为额外协变量重新估计 PS 并重新匹配（或按 pre-CAR 等权重加权）。原因：pre-CAR 依赖当前匹配对照，作为协变量进入 PS 需要重构候选池与匹配流程、改变样本构成，本次未纳入；建议作为后续方向（或改用行业均值 pre-CAR 作为事件层协变量）。此外未做无放回匹配、跨年放宽匹配、bootstrap 标准误与 Callaway–Sant'Anna 等异质性稳健估计。\n")
    md.append("\n## 8. 复算与文件\n")
    md.append("- `robustness.csv`：全部稳健性估计长表（item_id, category, outcome, window, spec, weight_scheme, sample, term, coef, se, t_stat, p_value, ci95_low, ci95_high, n_events, n_controls, n_symbols, n_obs, aux, notes）。\n")
    md.append("- `robustness_aux.json`：补充数值（Wald、按 k/年份、趋势调整、剔除计数、替代匹配 SMD 等）。\n")
    md.append("- `placebo_series.csv`：T-60 伪事件研究系数序列（作图用）。\n")
    md.append("- `../figures/parallel_trend.png`、`../figures/placebo.png`：由 `plot_robustness.py` 生成（需要 Pillow）。\n")
    md.append("- 复算（在 e_analysis 根目录）：`python scripts/robustness.py`（需要 duckdb/pandas/numpy；可选 `--no-alt-matching`）；作图：`python scripts/plot_robustness.py`。\n")
    with open(reportdir / "robustness.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"[out] robustness.md, robustness_aux.json, placebo_series.csv -> {outdir}")

    # 控制台摘要
    print("\n=== t4 摘要 ===")
    print(f"baseline ATT CAR[-1,+20] = {base_att*100:.3f}%")
    print(f"pre CAR full = {est_pre['coef']*100:.3f}% (t={est_pre['t_stat']:.2f}, p={est_pre['p_value']:.4f}); "
          f"k=3 pre = {by_k_pre[3]['coef']*100:.3f}% (t={by_k_pre[3]['t_stat']:.2f}, p={by_k_pre[3]['p_value']:.4f})")
    print(f"Wald full chi2={wald_full:.2f} p={wald_p_full:.4f}; Wald k=3 chi2={wald_k3:.2f} p={wald_p_k3:.4f}")
    print(f"placebo T-60: {p60['coef']*100:.3f}% (t={p60['t_stat']:.2f}, p={p60['p_value']:.4f})")
    print(f"alt windows: " + ", ".join(
        f"[{lo:+d},{hi:+d}]={win_est[(lo,hi)][0]['coef']*100:.2f}%" for (lo, hi) in WINDOWS_ALT))
    print(f"trend-adjusted DID [-60,+20] inv_k: beta_post={trend_res[(-60,20,'inv_k')]['beta'][0]*100:.3f}%/day "
          f"(t={trend_res[(-60,20,'inv_k')]['t'][0]:.2f}); trend={trend_res[(-60,20,'inv_k')]['beta'][1]*100:.4f}%/day "
          f"(p={trend_res[(-60,20,'inv_k')]['p'][1]:.4f})")
    print(f"event-level detrended ATT={adj_mean*100:.3f}% (t={t_adj:.2f}, p={de.t_two_sided_p(t_adj, G-1):.4f})")


if __name__ == "__main__":
    main()
