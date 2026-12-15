#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t3: ST 戴帽事件的 DID 与事件研究估计（基于 t2 的 PSM 匹配样本）。

设计要点
--------
事件时点 T：
  t1 事件定义为 is_st 由 false 变为 true 的首个交易日；全部 511 个事件的 T-1
  都是 tradable=false（停牌），T 是“复牌且 is_st=true”的首日。相对日 tau = 0
  对应 T，tau = -1 对应停牌日 T-1。

样本：
  t2 输出 matched.csv：355 个成功匹配事件（treated 355 + 对照 923 = 1278 行），
  同事件日、同行业、1:3 最近邻匹配。跨事件允许复用对照。

结果变量（日频，股票 × 交易日）：
  ret        = adj_close 日收益率；停牌日收益记 0（价格未变，浮点误差也归零）。
  log_vol    = ln(volume / 该股事件前 [-60,-11] 可交易日平均成交量)；窗口内 0 成交量/缺失为 NaN。
  log_turn   = ln(turnover / 该股事件前 [-60,-11] 可交易日平均换手率)，
               turnover = amount / circulating_a_market_cap；
               水平变量在匹配窗口内按 1%/99% 缩尾（pooled bound 见 JSON params）。

估计量：
  1) 匹配超额收益（matched abnormal return）
     AR_{i,tau} = ret_treated - 对照等权均值（1/k 权重或简单等权）。
     窗口 CAR[-1,+20] 为主 ATT：事件层等权平均，1/k 权重时每个事件对照总权重为 1。
     标准误按 treated symbol 聚类（同一符号多次戴帽合并到同一 cluster），CR1 校正。
  2) 事件研究系数：逐日 WLS 回归 y_i = alpha + beta * treated_i（权重同上），
     beta_tau = 事件层平均异常收益，再相对参考日 tau=-1 归一化，
     SE 由同一聚类的逐日影响函数差分得到（含协方差），
     供平行趋势图使用（pre [-60,-11]，post [0,+60]）。
  3) 双向固定效应 DID（事件窗口面板）：
     y_{i,s,d} = alpha_s + gamma_d + beta * (treated_i,s * post_tau) + e
     alpha_s = 股票（symbol）固定效应，gamma_d = 日历日期固定效应；
     权重：treated=1，对照=1/k（1/k 版本）或 1（简单等权版本）；
     标准误按 treated symbol 聚类（CR1，K 计入股票与日期固定效应）。
     窗口 [-1,+20] 为主，另报 [0,+10]、[0,+20]、[0,+60]。
     注意：0 收益的停牌日在面板中保留为 0；水平变量（log 量/换手）缺失单元格
     （停牌/缺失）从水平面板剔除。

输出（均写入本脚本目录）：
  did_results.json        7 字段 JSON: agent/as_of/universe/params/metrics/conclusion/risk
  did_results_table.csv   全部估计结果长表
  car_by_event.csv        事件层 CAR / 异常量能（可复算主 ATT）
  event_study_coefs.csv   事件研究系数序列（供平行趋势图）
  did_summary.md          方法与结果摘要（供报告撰写）

用法：
  python e_analysis/scripts/did_estimate.py [--db PATH] [--matched PATH] [--outdir RESULTS_DIR] [--reportdir REPORTS_DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_MATCHED = E_ROOT / "data" / "matched.csv"
DEFAULT_OUTDIR = E_ROOT / "results"
DEFAULT_REPORTDIR = E_ROOT / "reports"

W0, W1 = -60, 60
TAU = np.arange(W0, W1 + 1, dtype=int)
TIDX = {int(t): i for i, t in enumerate(TAU)}
REF_TAU = -1
MIN_BASE_DAYS = 10       # 前窗口 [-60,-11] 至少 10 个可交易日才计算量能基准
MIN_LEVEL_DAYS = 5       # 量能窗口至少 5 个有效日才保留该单元
WINSOR_Q = (0.01, 0.99)
PRIMARY_WINDOW = (-1, 20)
EXTREME_RET_THRESHOLD = 0.30  # 用于识别极端对照收益的稳健性剔除（事后识别，仅1个事件）

WINDOW_RET = {
    "car_m60_m11": (-60, -11),
    "car_m1_p20": (-1, 20),
    "car_0_p10": (0, 10),
    "car_0_p20": (0, 20),
    "car_0_p60": (0, 60),
}
WINDOW_LVL = {
    "lv_0_p20": (0, 20),
    "lv_0_p60": (0, 60),
    "lt_0_p20": (0, 20),
    "lt_0_p60": (0, 60),
}
WINDOW_LABEL = {
    "car_m60_m11": "[-60,-11]",
    "car_m1_p20": "[-1,+20]",
    "car_0_p10": "[0,+10]",
    "car_0_p20": "[0,+20]",
    "car_0_p60": "[0,+60]",
    "lv_0_p20": "[0,+20]",
    "lv_0_p60": "[0,+60]",
    "lt_0_p20": "[0,+20]",
    "lt_0_p60": "[0,+60]",
}


# =============================================================================
# 分布函数（不依赖 scipy）
# =============================================================================
def _betacf(a: float, b: float, x: float) -> float:
    """连分式（Numerical Recipes betacf）。"""
    itmax = 500
    eps = 3e-16
    fpmin = 1e-300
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


def _betainc(a: float, b: float, x: float) -> float:
    """正则化不完全 Beta 函数 I_x(a,b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """t 分布双侧 p 值：P(|T_df| >= |t|)。"""
    if not np.isfinite(t):
        return 0.0
    tt = abs(float(t))
    if df <= 0:
        return float("nan")
    return float(_betainc(df / 2.0, 0.5, df / (df + tt * tt)))


def t_crit_two_sided(alpha: float, df: float) -> float:
    """双侧 alpha 水平的 t 临界值（二分法）。"""
    lo, hi = 0.0, 1.0
    while t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
        if hi > 1e6:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def _gser(a: float, x: float) -> float:
    itmax = 2000
    eps = 3e-16
    if x <= 0.0:
        return 0.0
    ap = a
    summ = 1.0 / a
    delta = summ
    for _ in range(1, itmax + 1):
        ap += 1.0
        delta *= x / ap
        summ += delta
        if abs(delta) < abs(summ) * eps:
            break
    return summ * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a: float, x: float) -> float:
    itmax = 2000
    eps = 3e-16
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, itmax + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """卡方分布右尾概率 P(chi2_df >= x)。"""
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    xx = x / 2.0
    if xx < a + 1.0:
        return 1.0 - _gser(a, xx)
    return _gcf(a, xx)


# =============================================================================
# 聚类稳健推断（加权组间差）
# =============================================================================
def _group_mean_diff(y, treated, w, codes, G):
    """加权均值差 + 聚类影响函数。

    beta = 加权 mean(y | treated=1) - 加权 mean(y | treated=0)
    影响函数（每个 cluster）：s_g = sum_{i in g, T} (w_i/N_T) e_i - sum_{i in g, C} (w_i/N_C) e_i
    其中 e_i = y_i - 组加权均值；Var(beta) = CR1 系数 * sum_g s_g^2。
    """
    t = treated.astype(bool)
    NT = float(w[t].sum())
    NC = float(w[~t].sum())
    muT = float((w[t] * y[t]).sum() / NT)
    muC = float((w[~t] * y[~t]).sum() / NC)
    e = np.where(t, y - muT, y - muC)
    contrib = np.where(t, w * e / NT, -w * e / NC)
    s = np.bincount(codes, weights=contrib, minlength=G)
    return muT - muC, s, NT, NC


def _cr1_factor(N: int, K: int, G: int) -> float:
    return (G / (G - 1.0)) * ((N - 1.0) / (N - K))


def fit_event_level(pair, y, valid, scheme, event_mask=None):
    """事件层（行级 y）WLS: y = a + b*treated，权重 1/k 或 1，按 treated symbol 聚类。

    y: 每个 matched 行（treated 或对照）的窗口结果。
    valid: 行级有效性（基线有效等）；treated 行无效则整个事件剔除。
    event_mask: 长度 = 事件数 的 bool，用于子样本（严格 1:3 / 剔除极端事件）。
    cluster 在参与估计的样本内重新编码（子样本的 cluster 数可能更少）。
    """
    ev = pair["event_code"].to_numpy()
    E = int(pair["event_code"].max()) + 1
    is_t = pair["is_treated"].to_numpy() == 1
    ok = valid & np.isfinite(y)
    if event_mask is not None:
        ok &= event_mask[ev]
    treated_ok = np.zeros(E, dtype=bool)
    treated_ok[ev[is_t & ok]] = True
    ctrl_ok = (~is_t) & ok
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    include = np.where(is_t, ok & treated_ok[ev], ok & treated_ok[ev] & (k_valid[ev] > 0))
    if scheme == "inv_k":
        w = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    elif scheme == "equal":
        w = np.ones(len(y))
    else:
        raise ValueError(scheme)
    m = include
    yv = y[m].astype(float)
    tv = is_t[m].astype(float)
    wv = w[m]
    codes, uniques = pd.factorize(pair["treated_symbol"].to_numpy()[m], sort=True)
    cv = np.asarray(codes, dtype=int)
    G = int(len(uniques))
    beta, s, NT, NC = _group_mean_diff(yv, tv, wv, cv, G)
    N = int(m.sum())
    se = math.sqrt(_cr1_factor(N, 2, G) * float((s * s).sum()))
    tstat = beta / se if se > 0 else float("nan")
    pval = t_two_sided_p(tstat, G - 1)
    crit = t_crit_two_sided(0.05, G - 1)
    n_events = int(len(np.unique(ev[m & is_t])))
    n_controls = int((m & ~is_t).sum())
    return {
        "coef": float(beta),
        "se": float(se),
        "t_stat": float(tstat),
        "p_value": float(pval),
        "ci95_low": float(beta - crit * se),
        "ci95_high": float(beta + crit * se),
        "n_events": n_events,
        "n_controls": n_controls,
        "n_symbols": int(G),
        "n_obs": N,
        "w_treated_sum": float(NT),
        "w_control_sum": float(NC),
    }


# =============================================================================
# 双向固定效应 DID（加权交替投影）
# =============================================================================
def _demean_group(v, w, codes, n_codes):
    sw = np.bincount(codes, weights=w, minlength=n_codes)
    sv = np.bincount(codes, weights=w * v, minlength=n_codes)
    mean = np.divide(sv, sw, out=np.zeros(n_codes), where=sw > 0)
    return v - mean[codes]


def twoway_demean(y, x, w, stock_codes, n_stock, date_codes, n_date, tol=1e-11, max_iter=2000):
    yd = y.astype(float).copy()
    xd = x.astype(float).copy()
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        yd_old = yd.copy()
        xd_old = xd.copy()
        yd = _demean_group(yd, w, stock_codes, n_stock)
        xd = _demean_group(xd, w, stock_codes, n_stock)
        yd = _demean_group(yd, w, date_codes, n_date)
        xd = _demean_group(xd, w, date_codes, n_date)
        delta = max(float(np.max(np.abs(yd - yd_old))) if len(yd) else 0.0,
                    float(np.max(np.abs(xd - xd_old))) if len(xd) else 0.0)
        if delta < tol:
            break
    return yd, xd, n_iter


def _project_two_way_fe(v, w, stock, n_stock, date, n_date, tol=1e-12, max_iter=20000):
    """用共轭梯度精确求解双向 FE 的加权投影：v -> v - (a[stock] + g[date])。

    正规方程 A'WA c = A'W v，其中 A = [D_stock, D_date]。
    A'WA 的棋盘块：
      [diag(sw_stock), M; M', diag(sw_date)]，M[s,d] = 该 (stock,date) 的权重和。
    该矩阵奇异（零空间 (1_S, -1_D)），但 b 与零空间正交；零空间分量不改变
    拟合值 a[stock]+g[date]，因此 CG 从 0 出发即可。
    """
    sw_s = np.bincount(stock, weights=w, minlength=n_stock)
    sw_d = np.bincount(date, weights=w, minlength=n_date)
    M = np.zeros((n_stock, n_date), dtype=float)
    np.add.at(M, (stock, date), w)
    b = np.concatenate([
        np.bincount(stock, weights=w * v, minlength=n_stock),
        np.bincount(date, weights=w * v, minlength=n_date),
    ])

    def mv(c):
        a = c[:n_stock]
        g = c[n_stock:]
        return np.concatenate([sw_s * a + M @ g, sw_d * g + M.T @ a])

    c = np.zeros(n_stock + n_date)
    r = b.copy()
    p = r.copy()
    rs = float(r @ r)
    bnorm = math.sqrt(float(b @ b))
    it = 0
    for it in range(1, max_iter + 1):
        Ap = mv(p)
        denom = float(p @ Ap)
        if denom <= 0:
            break
        alpha = rs / denom
        c += alpha * p
        r -= alpha * Ap
        rs_new = float(r @ r)
        if math.sqrt(rs_new) <= tol * max(bnorm, 1e-300):
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    a = c[:n_stock]
    g = c[n_stock:]
    out = v - (a[stock] + g[date])
    rel = math.sqrt(rs) / max(bnorm, 1e-300)
    return out, it, rel


def fit_panel_fe(y, x, w, stock_codes, n_stock, date_codes, n_date, cluster_codes, G):
    """加权双向 FE（股票 + 日历日期）DID，聚类稳健 SE。K = n_stock + n_date。"""
    yd, it_y, rel_y = _project_two_way_fe(y, w, stock_codes, n_stock, date_codes, n_date)
    xd, it_x, rel_x = _project_two_way_fe(x, w, stock_codes, n_stock, date_codes, n_date)
    n_iter = max(it_y, it_x)
    conv_rel = max(rel_y, rel_x)
    denom = float((w * xd * xd).sum())
    beta = float((w * xd * yd).sum() / denom)
    e = yd - beta * xd
    score = w * xd * e
    s = np.bincount(cluster_codes, weights=score, minlength=G)
    N = int(len(y))
    K = int(n_stock + n_date)
    c = _cr1_factor(N, K, G)
    se = math.sqrt(c * float((s * s).sum()) / (denom * denom))
    tstat = beta / se if se > 0 else float("nan")
    pval = t_two_sided_p(tstat, G - 1)
    crit = t_crit_two_sided(0.05, G - 1)
    return {
        "coef": beta,
        "se": float(se),
        "t_stat": float(tstat),
        "p_value": float(pval),
        "ci95_low": float(beta - crit * se),
        "ci95_high": float(beta + crit * se),
        "n_obs": N,
        "n_stock_fe": int(n_stock),
        "n_date_fe": int(n_date),
        "n_iter": int(n_iter),
        "cg_rel_resid": float(conv_rel),
        "n_symbols": int(G),
    }


# =============================================================================
# 数据加载与 pair 数组构建
# =============================================================================
def load_data(db_path: Path, matched_path: Path):
    mf = pd.read_csv(matched_path)
    need = ["event_id", "event_date", "year", "industry", "treated_symbol", "symbol",
            "is_treated", "n_controls_in_set"]
    missing = [c for c in need if c not in mf.columns]
    if missing:
        raise ValueError(f"matched.csv 缺少列: {missing}")
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    assert mf["is_treated"].isin([0, 1]).all()

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        meta = con.execute(
            "SELECT MIN(date) AS d0, MAX(date) AS d1, COUNT(DISTINCT date) AS nd, "
            "COUNT(DISTINCT symbol) AS ns FROM prices"
        ).fetchdf().iloc[0].to_dict()
        syms = sorted(set(mf["treated_symbol"]) | set(mf["symbol"]))
        symdf = pd.DataFrame({"symbol": syms})
        con.register("symdf", symdf)
        px = con.execute(
            """
            SELECT p.symbol, p.date, p.adj_close, p.volume, p.amount, p.tradable, p.is_st,
                   f.circulating_a_market_cap AS circ
            FROM prices p
            LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
            WHERE p.symbol IN (SELECT symbol FROM symdf)
            ORDER BY p.symbol, p.date
            """
        ).fetchdf()
    finally:
        con.close()

    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.sort_values("date", kind="mergesort").reset_index(drop=True)
    cal["eidx"] = np.arange(len(cal), dtype=int)
    cal_dates = cal["date"].to_numpy()

    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    susp = px["tradable"].to_numpy() == False  # noqa: E712
    # 停牌日收益统一记 0（价格未变；首行/浮点误差也归零）
    px.loc[susp, "ret"] = 0.0
    px["turnover"] = px["amount"] / px["circ"]

    def piv(col):
        return (
            px.pivot(index="date", columns="symbol", values=col)
            .reindex(index=cal_dates, columns=syms)
        )

    R_mat = piv("ret").to_numpy(dtype=float)
    VOL_mat = piv("volume").to_numpy(dtype=float)
    TO_mat = piv("turnover").to_numpy(dtype=float)
    TRD_mat = piv("tradable").to_numpy(dtype=float)

    cal_idx = dict(zip(cal["date"], cal["eidx"]))
    mf["eidx"] = mf["event_date"].map(cal_idx)
    if mf["eidx"].isna().any():
        raise ValueError("存在不在交易日历中的 event_date")
    mf["eidx"] = mf["eidx"].astype(int)

    pair = mf.reset_index(drop=True).copy()
    pair["k"] = pair["n_controls_in_set"].astype(int)
    sym2col = {s: i for i, s in enumerate(syms)}
    pair["col"] = pair["symbol"].map(sym2col).astype(int)
    # 事件编码（按 event_id 排序）
    ev_sorted = sorted(pair["event_id"].unique())
    ev_code = {e: i for i, e in enumerate(ev_sorted)}
    pair["event_code"] = pair["event_id"].map(ev_code).astype(int)
    E = len(ev_sorted)
    # 每个事件唯一属性
    ev_attr = (
        pair.groupby("event_code")
        .agg(event_id=("event_id", "first"), event_date=("event_date", "first"),
             treated_symbol=("treated_symbol", "first"), k=("k", "first"),
             eidx=("eidx", "first"), year=("year", "first"), industry=("industry", "first"))
        .reset_index()
    )
    assert pair.groupby("event_code")["k"].nunique().max() == 1
    k_per_event = ev_attr["k"].to_numpy()
    # 校验：每个事件恰有 1 个 treated、k 个对照
    chk = pair.groupby("event_code")["is_treated"].agg(["sum", "count"])
    assert (chk["sum"] == 1).all()
    assert (chk["count"] == chk["sum"] + k_per_event).all()

    # cluster 编码（treated symbol，按字典序）
    cl_codes, cl_uniques = pd.factorize(pair["treated_symbol"], sort=True)
    pair["cluster_code"] = cl_codes
    G = len(cl_uniques)

    row_idx = pair["eidx"].to_numpy()[:, None] + TAU[None, :]
    col_idx = pair["col"].to_numpy()[:, None]
    assert row_idx.min() >= 0 and row_idx.max() <= len(cal) - 1, "事件窗口超出数据范围"
    R = R_mat[row_idx, col_idx]
    VOL = VOL_mat[row_idx, col_idx]
    TO = TO_mat[row_idx, col_idx]
    TRD = TRD_mat[row_idx, col_idx]
    is_t = pair["is_treated"].to_numpy() == 1

    # 事件前基准（tau in [-60,-11]，即 TAU 前 50 天，可交易日）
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

    vol_base, vol_base_cnt = baseline(VOL, True)
    to_base, to_base_cnt = baseline(TO, True)
    base_ok_vol = np.isfinite(vol_base) & (vol_base > 0)
    base_ok_to = np.isfinite(to_base) & (to_base > 0)

    def log_ratio(mat, base):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = mat / base[:, None]
            out = np.where((mat > 0) & np.isfinite(mat) & np.isfinite(base)[:, None]
                           & (base[:, None] > 0), np.log(ratio), np.nan)
        return out

    LV = log_ratio(VOL, vol_base)
    LT = log_ratio(TO, to_base)
    post_idx = slice(TIDX[0], TIDX[60] + 1)
    lv_pool = LV[:, post_idx].ravel()
    lt_pool = LT[:, post_idx].ravel()
    lv_lo, lv_hi = np.percentile(lv_pool[np.isfinite(lv_pool)], np.array(WINSOR_Q) * 100)
    lt_lo, lt_hi = np.percentile(lt_pool[np.isfinite(lt_pool)], np.array(WINSOR_Q) * 100)
    LVw = np.clip(LV, lv_lo, lv_hi)
    LTw = np.clip(LT, lt_lo, lt_hi)

    # 收益缩尾（稳健性）：pooled matched-window 收益 1%/99%
    r_pool = R[:, TIDX[-60]:TIDX[60] + 1].ravel()
    r_pool = r_pool[np.isfinite(r_pool)]
    r_lo, r_hi = np.percentile(r_pool, np.array(WINSOR_Q) * 100)
    Rw = np.clip(R, r_lo, r_hi)

    data = {
        "mf": mf,
        "pair": pair,
        "ev_attr": ev_attr,
        "ev_codes": ev_attr["event_code"].to_numpy(),
        "E": E,
        "G": G,
        "cluster_names": cl_uniques,
        "k_per_event": k_per_event,
        "is_t": is_t,
        "R": R,
        "Rw": Rw,
        "VOL": VOL,
        "TO": TO,
        "TRD": TRD,
        "LV": LVw,
        "LT": LTw,
        "LV_raw": LV,
        "LT_raw": LT,
        "vol_base": vol_base,
        "to_base": to_base,
        "base_ok_vol": base_ok_vol,
        "base_ok_to": base_ok_to,
        "vol_base_cnt": vol_base_cnt,
        "to_base_cnt": to_base_cnt,
        "winsor": {
            "ret": [float(r_lo), float(r_hi)],
            "log_vol": [float(lv_lo), float(lv_hi)],
            "log_turn": [float(lt_lo), float(lt_hi)],
        },
        "meta": {
            "data_start": str(pd.Timestamp(meta["d0"]).date()),
            "data_end": str(pd.Timestamp(meta["d1"]).date()),
            "n_trading_dates": int(meta["nd"]),
            "n_symbols_db": int(meta["ns"]),
            "n_trading_dates_cal": int(len(cal)),
            "symbols_loaded": int(len(syms)),
        },
        "cal": cal,
    }
    return data


# =============================================================================
# 窗口汇总 / 事件层估计辅助
# =============================================================================
def win_sum(arr, lo, hi):
    """行级窗口收益和（缺失日按 0，仅 6 个对照单元-日）；返回 (y, cnt)。"""
    sub = arr[:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    y = np.where(fin, sub, 0.0).sum(axis=1)
    return y, cnt


def win_mean(arr, lo, hi):
    """行级窗口均值（忽略 NaN）；有效日 < MIN_LEVEL_DAYS 则为 NaN。"""
    sub = arr[:, TIDX[lo]:TIDX[hi] + 1]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    s = np.where(fin, sub, 0.0).sum(axis=1)
    y = np.where(cnt >= MIN_LEVEL_DAYS, s / np.maximum(cnt, 1), np.nan)
    return y, cnt


def build_event_mask(data, kind):
    """事件子样本 mask。"""
    E = data["E"]
    k = data["k_per_event"]
    ev_ids = data["ev_attr"]["event_id"].to_numpy()
    m = np.ones(E, dtype=bool)
    if kind == "full":
        return m
    if kind == "strict_1to3":
        return k == 3
    if kind == "excl_extreme_control":
        m &= ev_ids != "EV0306"
        return m
    if kind == "winsor_ret":
        return m
    raise ValueError(kind)


def _extreme_control_events(data):
    """窗口内任一匹配对照出现 |ret| > 阈值 的事件（用于稳健性剔除，事后识别）。"""
    E = data["E"]
    pair = data["pair"]
    is_t = data["is_t"]
    R = data["R"]
    flags = np.zeros(E, dtype=bool)
    big = np.where((np.abs(R) > EXTREME_RET_THRESHOLD) & np.isfinite(R), 1, 0).sum(axis=1)
    flags[data["pair"]["event_code"].to_numpy()[((~is_t) & (big > 0))]] = True
    # 也检查 treated 侧（本样本无）
    flags[data["pair"]["event_code"].to_numpy()[(is_t & (big > 0))]] = True
    return flags


# =============================================================================
# 事件层估计（窗口）
# =============================================================================
def event_level_estimates(data):
    pair = data["pair"]
    is_t = data["is_t"]
    E, G = data["E"], data["G"]
    cl = pair["cluster_code"].to_numpy()
    n_pairs = len(pair)
    extreme_events = _extreme_control_events(data)
    n_extreme = int(extreme_events.sum())

    # 结果矩阵（行级窗口）
    rows = {}
    for name, (lo, hi) in WINDOW_RET.items():
        y, cnt = win_sum(data["R"], lo, hi)
        rows[name] = (y, np.ones(n_pairs, dtype=bool) if cnt.min() > 0 else (cnt >= 1))
    for name, (lo, hi) in WINDOW_LVL.items():
        arr = data["LV"] if name.startswith("lv") else data["LT"]
        base_ok = data["base_ok_vol"] if name.startswith("lv") else data["base_ok_to"]
        y, cnt = win_mean(arr, lo, hi)
        valid = base_ok & np.isfinite(y)
        rows[name] = (y, valid)
    yw_rows = {}
    for name, (lo, hi) in WINDOW_RET.items():
        y, cnt = win_sum(data["Rw"], lo, hi)
        yw_rows[name] = (y, (cnt >= 1))
    # 极端事件 mask（单列）
    ev_ids = data["ev_attr"]["event_id"].to_numpy()
    masks = {
        "full": np.ones(E, dtype=bool),
        "strict_1to3": data["k_per_event"] == 3,
        "excl_extreme_control": ~extreme_events,
        "winsor_ret": np.ones(E, dtype=bool),
    }
    results = []
    car_event = pd.DataFrame({
        "event_id": data["ev_attr"]["event_id"].to_numpy(),
        "event_date": data["ev_attr"]["event_date"].dt.strftime("%Y-%m-%d").to_numpy(),
        "year": data["ev_attr"]["year"].astype(int).to_numpy(),
        "industry": data["ev_attr"]["industry"].to_numpy(),
        "treated_symbol": data["ev_attr"]["treated_symbol"].to_numpy(),
        "k_n_controls_in_set": data["k_per_event"].astype(int),
    })
    # 事件级 CAR：事件层 1/k 平均异常收益 = treated 窗口和 - 对照窗口和 1/k 均值
    ev_codes = pair["event_code"].to_numpy()
    k = data["k_per_event"].astype(float)
    treated_row = np.where(is_t)[0]

    def event_car_1k(y):
        out = np.full(E, np.nan)
        # 事件层：treated y - mean_k(controls y)（简单 1/k 权重；对照缺失不计入分母？）
        for e in range(E):
            idx = np.where(ev_codes == e)[0]
            ti = idx[is_t[idx]][0]
            ci = idx[~is_t[idx]]
            yv = y[ci]
            ok = np.isfinite(yv)
            if ok.sum() == 0 or not np.isfinite(y[ti]):
                continue
            out[e] = y[ti] - yv[ok].mean()
        return out

    # 说明：事件层 1/k 平均 = 对照等权平均；与 WLS（权重 1/k）系数一致（无缺失时）。
    for name, (lo, hi) in WINDOW_RET.items():
        y, valid = rows[name]
        car = event_car_1k(y)
        car_event[name] = car
    for name, (lo, hi) in WINDOW_LVL.items():
        y, valid = rows[name]
        car_event[name] = event_car_1k(y)

    # 估计表
    specs = []
    # 匹配 CAR：主结果 + 稳健性
    specs += [
        ("M01", "matched_car", "ret", "car_m1_p20", "inv_k", "full"),
        ("M02", "matched_car", "ret", "car_m1_p20", "equal", "full"),
        ("M03", "matched_car", "ret", "car_m1_p20", "inv_k", "strict_1to3"),
        ("M04", "matched_car", "ret", "car_m1_p20", "inv_k", "excl_extreme_control"),
        ("M05", "matched_car", "ret", "car_m1_p20", "inv_k", "winsor_ret"),
        ("M06", "matched_car", "ret", "car_0_p10", "inv_k", "full"),
        ("M07", "matched_car", "ret", "car_0_p20", "inv_k", "full"),
        ("M08", "matched_car", "ret", "car_0_p60", "inv_k", "full"),
        ("M09", "matched_car", "ret", "car_m60_m11", "inv_k", "full"),
        ("M10", "matched_car", "ret", "car_m60_m11", "equal", "full"),
        ("M11", "matched_car", "log_vol", "lv_0_p20", "inv_k", "full"),
        ("M12", "matched_car", "log_vol", "lv_0_p20", "equal", "full"),
        ("M13", "matched_car", "log_vol", "lv_0_p20", "inv_k", "strict_1to3"),
        ("M14", "matched_car", "log_vol", "lv_0_p60", "inv_k", "full"),
        ("M15", "matched_car", "log_turn", "lt_0_p20", "inv_k", "full"),
        ("M16", "matched_car", "log_turn", "lt_0_p20", "equal", "full"),
        ("M17", "matched_car", "log_turn", "lt_0_p20", "inv_k", "strict_1to3"),
        ("M18", "matched_car", "log_turn", "lt_0_p60", "inv_k", "full"),
        ("M19", "matched_car", "ret", "car_0_p20", "inv_k", "excl_extreme_control"),
        ("M20", "matched_car", "ret", "car_0_p60", "inv_k", "excl_extreme_control"),
        ("M21", "matched_car", "ret", "car_m60_m11", "inv_k", "excl_extreme_control"),
        ("M22", "matched_car", "ret", "car_m60_m11", "inv_k", "winsor_ret"),
    ]
    for sid, method, outcome, wname, scheme, sample in specs:
        if outcome == "ret" and sample == "winsor_ret":
            y, valid = yw_rows[wname]
        else:
            y, valid = rows[wname]
        em = masks[sample]
        res = fit_event_level(pair, y, valid, scheme, event_mask=em)
        results.append({
            "estimate_id": sid,
            "method": method,
            "outcome": outcome,
            "window": WINDOW_LABEL[wname],
            "unit": "window cumulative return" if outcome == "ret" else "mean daily log ratio",
            "weight_scheme": scheme,
            "sample": sample,
            "cluster": "treated_symbol",
            "event_study_ref": "",
            **res,
        })
    meta = {
        "extreme_control_events": ev_ids[extreme_events].tolist(),
        "n_extreme_control_events": n_extreme,
        "car_event": car_event,
    }
    return results, meta


# =============================================================================
# 事件研究系数（逐日 WLS，参考日 tau=-1）
# =============================================================================
def event_study_one(data, arr, scheme, event_mask, label):
    pair = data["pair"]
    is_t = data["is_t"]
    E, G = data["E"], data["G"]
    ev_codes = pair["event_code"].to_numpy()
    k = pair["k"].to_numpy().astype(float)
    # 子样本 cluster 编码（按 treated symbol 字典序）
    sub_pairs = event_mask[ev_codes]
    cl_sub, uniques = pd.factorize(pair["treated_symbol"].to_numpy()[sub_pairs], sort=True)
    Gs = len(uniques)
    # 映射回全 pair 数组
    cl_all = np.full(len(pair), -1, dtype=int)
    cl_all[sub_pairs] = cl_sub
    # 权重
    if scheme == "inv_k":
        w_all = np.where(is_t, 1.0, 1.0 / k)
    elif scheme == "equal":
        w_all = np.ones(len(pair))
    else:
        raise ValueError(scheme)

    n_days = len(TAU)
    beta_raw = np.full(n_days, np.nan)
    s_raw = np.zeros((Gs, n_days))
    n_used = np.zeros(n_days, dtype=int)
    E_all = data["E"]
    for ti in range(n_days):
        y = arr[:, ti]
        m = sub_pairs & np.isfinite(y)
        if m.sum() == 0:
            continue
        if scheme == "inv_k":
            # 逐日把每个事件的对照权重重新归一化：缺失对照日不影响该事件对照总权重=1，
            # 使 beta_tau 严格等于事件层平均 AR（与 car_by_event 的 1/k 口径一致）。
            ev_m = ev_codes[m]
            t_m = is_t[m]
            k_avail = np.bincount(ev_m[~t_m], minlength=E_all).astype(float)
            w_m = np.where(t_m, 1.0, 1.0 / np.maximum(k_avail[ev_m], 1.0))
            # 若某事件对照全部缺失：treated 剔除（保持 1/k 配对）
            has_ctrl = np.zeros(E_all, dtype=bool)
            has_ctrl[ev_m[~t_m]] = True
            keep_m = t_m | has_ctrl[ev_m]
            # 若某事件 treated 不可用，对照也不参与（保证每个事件两侧成对）
            has_tr = np.zeros(E_all, dtype=bool)
            has_tr[ev_m[t_m]] = True
            keep_m &= has_tr[ev_m]
            beta_raw[ti], s_raw[:, ti], _, _ = _group_mean_diff(
                y[m][keep_m], t_m[keep_m].astype(float), w_m[keep_m],
                cl_all[m][keep_m], Gs,
            )
            n_used[ti] = int(keep_m.sum())
        else:
            beta_raw[ti], s_raw[:, ti], _, _ = _group_mean_diff(
                y[m], is_t[m].astype(float), w_all[m], cl_all[m], Gs
            )
            n_used[ti] = int(m.sum())
    ref_i = TIDX[REF_TAU]
    c = _cr1_factor(n_used[ref_i], 2, Gs)
    dcoef = beta_raw - beta_raw[ref_i]
    dS = s_raw - s_raw[:, [ref_i]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tstat = np.divide(dcoef, se, out=np.zeros_like(dcoef), where=se > 0)
    pval = np.array([t_two_sided_p(t, Gs - 1) if se_i > 0 else 1.0 for t, se_i in zip(tstat, se)])
    crit = t_crit_two_sided(0.05, Gs - 1)
    ar_se = np.sqrt(c * (s_raw * s_raw).sum(axis=0))
    out = pd.DataFrame({
        "spec": label,
        "weight_scheme": scheme,
        "rel_day": TAU,
        "ar_mean": beta_raw,
        "ar_mean_se": ar_se,
        "coef": dcoef,
        "se": se,
        "t_stat": tstat,
        "p_value": pval,
        "ci95_low": dcoef - crit * se,
        "ci95_high": dcoef + crit * se,
        "n_obs": n_used,
        "n_events": int(event_mask.sum()),
        "n_clusters": Gs,
        "is_reference": (TAU == REF_TAU).astype(int),
    })
    out["period"] = np.select(
        [TAU <= -11, TAU <= -2, TAU == -1, TAU >= 0],
        ["pre_far[-60,-11]", "pre_near[-10,-2]", "reference[-1]", "post[0,+60]"],
        default="other",
    )
    return out, {"beta_raw_ref": float(beta_raw[ref_i]), "S": dS, "beta": dcoef, "Gs": Gs,
                 "c": c, "beta_raw": beta_raw}


def event_study_all(data):
    E = data["E"]
    ev_ids = data["ev_attr"]["event_id"].to_numpy()
    masks = {
        "ar_inv_k": np.ones(E, dtype=bool),
        "ar_equal": np.ones(E, dtype=bool),
        "ar_inv_k_winsor": np.ones(E, dtype=bool),
        "ar_inv_k_strict1to3": data["k_per_event"] == 3,
        "ar_inv_k_excl_extreme": ev_ids != "EV0306",
    }
    frames = []
    infos = {}
    arr_map = {
        "ar_inv_k": data["R"],
        "ar_equal": data["R"],
        "ar_inv_k_winsor": data["Rw"],
        "ar_inv_k_strict1to3": data["R"],
        "ar_inv_k_excl_extreme": data["R"],
    }
    scheme_map = {
        "ar_inv_k": "inv_k",
        "ar_equal": "equal",
        "ar_inv_k_winsor": "inv_k",
        "ar_inv_k_strict1to3": "inv_k",
        "ar_inv_k_excl_extreme": "inv_k",
    }
    for label in masks:
        df, info = event_study_one(data, arr_map[label], scheme_map[label], masks[label], label)
        frames.append(df)
        infos[label] = info
    coefs = pd.concat(frames, ignore_index=True)
    return coefs, infos


# =============================================================================
# 双向 FE 面板 DID
# =============================================================================
def build_long_panel(data, arr, base_ok, scheme, lo, hi, event_mask, cluster_mode="treated_symbol"):
    pair = data["pair"]
    is_t = data["is_t"]
    E = data["E"]
    ev = pair["event_code"].to_numpy()
    tau_idx = np.arange(TIDX[lo], TIDX[hi] + 1)
    n_tau = len(tau_idx)
    n_pairs = len(pair)
    # 基线有效性：treated 无效 → 整事件剔除；对照无效 → 剔除该对照
    treated_ok_ev = np.zeros(E, dtype=bool)
    treated_ok_ev[ev[is_t & base_ok]] = True
    ctrl_ok = (~is_t) & base_ok & event_mask[ev]
    k_valid = np.bincount(ev[ctrl_ok], minlength=E).astype(float)
    event_ok = treated_ok_ev & event_mask
    include_pair = np.where(
        is_t, base_ok & event_ok[ev],
        base_ok & event_ok[ev] & (k_valid[ev] > 0),
    )
    if scheme == "inv_k":
        w_pair = np.where(is_t, 1.0, 1.0 / np.maximum(k_valid[ev], 1.0))
    elif scheme == "equal":
        w_pair = np.ones(n_pairs)
    else:
        raise ValueError(scheme)
    y_long = arr[:, tau_idx].reshape(-1)
    inc_long = np.repeat(include_pair, n_tau)
    keep = inc_long & np.isfinite(y_long)
    if keep.sum() == 0:
        raise ValueError("panel 为空")
    rel_long = np.tile(TAU[tau_idx], n_pairs)
    date_long = np.repeat(pair["eidx"].to_numpy(), n_tau) + rel_long
    stock_long = np.repeat(pair["col"].to_numpy(), n_tau)
    treated_long = np.repeat(is_t.astype(float), n_tau)
    # 处理变量：Treat × Post，Post = 1[tau >= 0]
    treatpost_long = treated_long * (rel_long >= 0).astype(float)
    w_long = np.repeat(w_pair, n_tau)
    ev_long = np.repeat(ev, n_tau)
    cl_base = pair["cluster_code"].to_numpy() if cluster_mode == "treated_symbol" else pair["col"].to_numpy()
    cluster_long = np.repeat(cl_base, n_tau)
    y = y_long[keep].astype(float)
    x = treatpost_long[keep].astype(float)
    w = w_long[keep].astype(float)
    stock = stock_long[keep]
    date = date_long[keep]
    cluster = cluster_long[keep]
    ev_keep = ev_long[keep]
    pair_keep = np.repeat(np.arange(n_pairs), n_tau)[keep]
    # 紧凑编码
    _, stock_c = np.unique(stock, return_inverse=True)
    _, date_c = np.unique(date, return_inverse=True)
    uniq_cl, cl_c = np.unique(cluster, return_inverse=True)
    return {
        "y": y, "x": x, "w": w,
        "stock": stock_c.astype(int), "n_stock": int(stock_c.max()) + 1,
        "date": date_c.astype(int), "n_date": int(date_c.max()) + 1,
        "cluster": cl_c.astype(int), "G": int(len(uniq_cl)),
        "n_events": int(len(np.unique(ev_keep))),
        "n_control_units": int(len(np.unique(pair_keep[is_t[pair_keep] == 0]))),
        "n_obs": int(len(y)),
        "cluster_mode": cluster_mode,
    }


def did_panel_estimates(data):
    pair = data["pair"]
    E = data["E"]
    ev_ids = data["ev_attr"]["event_id"].to_numpy()
    extreme_events = _extreme_control_events(data)
    masks = {
        "full": np.ones(E, dtype=bool),
        "strict_1to3": data["k_per_event"] == 3,
        "excl_extreme_control": ~extreme_events,
        "winsor_ret": np.ones(E, dtype=bool),
    }
    specs = [
        # id, outcome, window, scheme, sample, cluster_mode, arr_key
        ("D01", "ret", (-1, 20), "inv_k", "full", "treated_symbol", "R"),
        ("D02", "ret", (-1, 20), "equal", "full", "treated_symbol", "R"),
        ("D03", "ret", (-10, 20), "inv_k", "full", "treated_symbol", "R"),
        ("D04", "ret", (-1, 10), "inv_k", "full", "treated_symbol", "R"),
        ("D05", "ret", (-1, 60), "inv_k", "full", "treated_symbol", "R"),
        ("D06", "ret", (-1, 20), "inv_k", "strict_1to3", "treated_symbol", "R"),
        ("D07", "ret", (-1, 20), "inv_k", "excl_extreme_control", "treated_symbol", "R"),
        ("D08", "ret", (-1, 20), "inv_k", "winsor_ret", "treated_symbol", "Rw"),
        ("D09", "ret", (-1, 20), "inv_k", "full", "stock", "R"),
        ("D10", "log_vol", (-60, 20), "inv_k", "full", "treated_symbol", "LV"),
        ("D11", "log_vol", (-60, 20), "equal", "full", "treated_symbol", "LV"),
        ("D12", "log_vol", (-60, 60), "inv_k", "full", "treated_symbol", "LV"),
        ("D13", "log_vol", (-60, 20), "inv_k", "strict_1to3", "treated_symbol", "LV"),
        ("D14", "log_turn", (-60, 20), "inv_k", "full", "treated_symbol", "LT"),
        ("D15", "log_turn", (-60, 20), "equal", "full", "treated_symbol", "LT"),
        ("D16", "log_turn", (-60, 60), "inv_k", "full", "treated_symbol", "LT"),
        ("D17", "log_turn", (-60, 20), "inv_k", "strict_1to3", "treated_symbol", "LT"),
        ("D18", "ret", (-20, 20), "inv_k", "full", "treated_symbol", "R"),
        ("D19", "ret", (-60, 60), "inv_k", "full", "treated_symbol", "R"),
        ("D20", "ret", (-60, 20), "inv_k", "full", "treated_symbol", "R"),
    ]
    arr_map = {"R": data["R"], "Rw": data["Rw"], "LV": data["LV"], "LT": data["LT"]}
    base_map = {"R": np.ones(len(pair), bool), "Rw": np.ones(len(pair), bool),
                "LV": data["base_ok_vol"], "LT": data["base_ok_to"]}
    results = []
    for sid, outcome, (lo, hi), scheme, sample, cmode, arr_key in specs:
        panel = build_long_panel(
            data, arr_map[arr_key], base_map[arr_key], scheme, lo, hi,
            masks[sample] if sample != "winsor_ret" else masks["full"], cluster_mode=cmode,
        )
        fit = fit_panel_fe(
            panel["y"], panel["x"], panel["w"], panel["stock"], panel["n_stock"],
            panel["date"], panel["n_date"], panel["cluster"], panel["G"],
        )
        label = f"[{lo:+d},{hi:+d}]"
        results.append({
            "estimate_id": sid,
            "method": "did_fe",
            "outcome": outcome,
            "window": label,
            "unit": "mean daily return (post vs pre)" if outcome == "ret" else "mean daily log ratio (post vs pre)",
            "weight_scheme": scheme,
            "sample": sample,
            "cluster": "treated_symbol" if cmode == "treated_symbol" else "stock",
            "event_study_ref": "",
            "coef": fit["coef"], "se": fit["se"], "t_stat": fit["t_stat"],
            "p_value": fit["p_value"], "ci95_low": fit["ci95_low"], "ci95_high": fit["ci95_high"],
            "n_events": panel["n_events"], "n_controls": panel["n_control_units"],
            "n_symbols": fit["n_symbols"], "n_obs": fit["n_obs"],
            "w_treated_sum": "", "w_control_sum": "",
            "n_stock_fe": fit["n_stock_fe"], "n_date_fe": fit["n_date_fe"],
            "n_iter": fit["n_iter"], "cg_rel_resid": fit["cg_rel_resid"],
        })
    return results


# =============================================================================
# 平行趋势联合检验
# =============================================================================
def parallel_trend_wald(info, pre_days=None):
    if pre_days is None:
        pre_days = np.arange(-60, -10)
    days = TAU
    idx = [TIDX[int(d)] for d in pre_days]
    b = info["beta"][idx]
    S = info["S"][:, idx]  # G × k
    V = info["c"] * (S.T @ S)
    Vinv = np.linalg.pinv(V)
    wald = float(b @ Vinv @ b)
    df = len(idx)
    p = chi2_sf(wald, df)
    return {"df": df, "wald_chi2": wald, "p_value": float(p), "reject_at_5pct": bool(p < 0.05)}


# =============================================================================
# 输出
# =============================================================================
def clean_json(obj):
    """递归把 numpy 类型转为 Python 原生，确保无 NaN/inf。"""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def fmt_pct(x, nd=3):
    return f"{x * 100:.{nd}f}%"


def main():
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="t3: DID 与事件研究估计")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--matched", type=Path, default=DEFAULT_MATCHED)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--reportdir", type=Path, default=DEFAULT_REPORTDIR)
    args = ap.parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    reportdir = args.reportdir.resolve()
    reportdir.mkdir(parents=True, exist_ok=True)

    data = load_data(args.db.resolve(), args.matched.resolve())
    pair = data["pair"]
    E, G = data["E"], data["G"]

    # 基础自检
    print(f"[load] matched rows={len(pair)} events={E} clusters(G)={G} "
          f"symbols={pair['symbol'].nunique()} controls={int((~data['is_t']).sum())}")
    extreme_events = _extreme_control_events(data)
    print("[load] extreme-control events:", data["ev_attr"]["event_id"].to_numpy()[extreme_events].tolist())
    assert len(pair) == 1278 and E == 355 and G == 341
    assert int((~data["is_t"]).sum()) == 923

    # 事件层
    event_results, emeta = event_level_estimates(data)
    # 事件研究
    coefs, infos = event_study_all(data)
    # 面板 DID
    panel_results = did_panel_estimates(data)

    # 结果表
    table = pd.DataFrame(event_results + panel_results)
    table = table.sort_values("estimate_id", kind="mergesort").reset_index(drop=True)
    table_cols = ["estimate_id", "method", "outcome", "window", "unit", "weight_scheme", "sample",
                  "cluster", "coef", "se", "t_stat", "p_value", "ci95_low", "ci95_high",
                  "n_events", "n_controls", "n_symbols", "n_obs", "n_stock_fe", "n_date_fe"]
    for c in table_cols:
        if c not in table.columns:
            table[c] = ""
    table = table[table_cols + [c for c in ["w_treated_sum", "w_control_sum", "n_iter", "cg_rel_resid"] if c in table.columns]]
    table.to_csv(outdir / "did_results_table.csv", index=False, encoding="utf-8", lineterminator="\n")

    # 事件级 CAR 表
    car_event = emeta["car_event"].copy()
    car_event["extreme_control_event"] = extreme_events.astype(int)
    car_event.to_csv(outdir / "car_by_event.csv", index=False, encoding="utf-8", lineterminator="\n")

    # 事件研究系数
    coefs.to_csv(outdir / "event_study_coefs.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---- 取数便利 ----
    def row(eid):
        r = table.loc[table["estimate_id"] == eid].iloc[0]
        return r

    primary = row("M01")
    did_primary = row("D01")

    # 平行趋势检验（pre [-60,-11]）
    wald_inv_k = parallel_trend_wald(infos["ar_inv_k"])
    wald_equal = parallel_trend_wald(infos["ar_equal"])
    cs = coefs[(coefs["spec"] == "ar_inv_k")]
    pre = cs[cs["rel_day"] <= -11]
    near = cs[(cs["rel_day"] >= -10) & (cs["rel_day"] <= -2)]
    post = cs[cs["rel_day"] >= 0]
    pre_summary = {
        "window": "[-60,-11]",
        "n_days": int(len(pre)),
        "coef_mean": float(pre["coef"].mean()),
        "coef_mean_abs": float(pre["coef"].abs().mean()),
        "coef_max_abs": float(pre["coef"].abs().max()),
        "max_abs_t": float(pre["t_stat"].abs().max()),
        "n_p_lt_005": int((pre["p_value"] < 0.05).sum()),
        "n_p_lt_010": int((pre["p_value"] < 0.10).sum()),
        "coef_at_m60": float(cs.loc[cs["rel_day"] == -60, "coef"].iloc[0]),
        "coef_at_m11": float(cs.loc[cs["rel_day"] == -11, "coef"].iloc[0]),
        "near_event_window": "[-10,-2]",
        "near_coef_mean": float(near["coef"].mean()),
        "near_n_p_lt_005": int((near["p_value"] < 0.05).sum()),
        "ar_ref_mean": float(infos["ar_inv_k"]["beta_raw_ref"]),
    }
    # 事件后逐日平均系数
    ar0 = cs.loc[cs["rel_day"] == 0].iloc[0]
    day0_ar_t = float(ar0["ar_mean"] / ar0["ar_mean_se"])
    post_summary = {
        "day0_coef": float(ar0["coef"]),
        "day0_t": float(ar0["t_stat"]),
        "day0_p": float(ar0["p_value"]),
        "day0_ar_mean": float(ar0["ar_mean"]),
        "day0_ar_se": float(ar0["ar_mean_se"]),
        "day0_ar_t": day0_ar_t,
        "day0_ar_p": float(t_two_sided_p(day0_ar_t, data["G"] - 1)),
        "day1_ar_mean": float(cs.loc[cs["rel_day"] == 1, "ar_mean"].iloc[0]),
        "day1_ar_t": float(cs.loc[cs["rel_day"] == 1, "ar_mean"].iloc[0] / cs.loc[cs["rel_day"] == 1, "ar_mean_se"].iloc[0]),
        "post_0_20_mean_coef": float(post[post["rel_day"] <= 20]["coef"].mean()),
        "post_0_20_sum_coef": float(post[post["rel_day"] <= 20]["coef"].sum()),
        "post_0_60_sum_coef": float(post["coef"].sum()),
        "post_days_p_lt_005": int((post[post["rel_day"] <= 20]["p_value"] < 0.05).sum()),
    }
    # 事件后累积异常收益（系数累加）与窗口 CAR 一致性
    # 归一化系数 b_tau = beta_raw_tau - beta_raw_-1；sum_{tau=0..20} b_tau
    #  = sum_{0..20} AR - 21*AR_-1，因此 CAR[-1,+20] = sum b + 22*AR_-1，
    #    CAR[0,+20] = sum b + 21*AR_-1。
    cum_post = float(cs.loc[(cs["rel_day"] >= 0) & (cs["rel_day"] <= 20), "coef"].sum())
    ar_ref_mean = float(infos["ar_inv_k"]["beta_raw_ref"])
    implied_car_0_20 = cum_post + 21.0 * ar_ref_mean
    implied_car_m1_20 = cum_post + 22.0 * ar_ref_mean

    # pre CAR 按年份 / k 分组（用于说明 pre-trend 来源）
    pre_by_year = {}
    for yv, g in car_event.groupby("year"):
        pre_by_year[str(int(yv))] = {
            "n": int(g["car_m60_m11"].notna().sum()),
            "mean_pre_car_m60_m11": float(g["car_m60_m11"].mean()),
            "mean_car_m1_p20": float(g["car_m1_p20"].mean()),
        }
    pre_by_k = {}
    for kv, g in car_event.groupby("k_n_controls_in_set"):
        pre_by_k[str(int(kv))] = {
            "n": int(len(g)),
            "mean_pre_car_m60_m11": float(g["car_m60_m11"].mean()),
            "mean_car_m1_p20": float(g["car_m1_p20"].mean()),
        }

    # 平行趋势汇总 CSV（供 t4 画图/写报告直接引用）
    pt_rows = [
        ("primary_spec", "ar_inv_k"),
        ("reference_day", REF_TAU),
        ("pre_window", "[-60,-11]"),
        ("n_pre_days", int(pre_summary["n_days"])),
        ("pre_car_m60_m11_coef", float(row("M09")["coef"])),
        ("pre_car_m60_m11_se", float(row("M09")["se"])),
        ("pre_car_m60_m11_t", float(row("M09")["t_stat"])),
        ("pre_car_m60_m11_p", float(row("M09")["p_value"])),
        ("pre_car_m60_m11_equal_coef", float(row("M10")["coef"])),
        ("pre_car_m60_m11_equal_t", float(row("M10")["t_stat"])),
        ("pre_car_m60_m11_winsor_coef", float(row("M22")["coef"])),
        ("pre_car_m60_m11_winsor_t", float(row("M22")["t_stat"])),
        ("wald_chi2", float(wald_inv_k["wald_chi2"])),
        ("wald_df", int(wald_inv_k["df"])),
        ("wald_p", float(wald_inv_k["p_value"])),
        ("wald_equal_chi2", float(wald_equal["wald_chi2"])),
        ("wald_equal_p", float(wald_equal["p_value"])),
        ("pre_coef_mean", pre_summary["coef_mean"]),
        ("pre_coef_mean_abs", pre_summary["coef_mean_abs"]),
        ("pre_coef_max_abs", pre_summary["coef_max_abs"]),
        ("pre_max_abs_t", pre_summary["max_abs_t"]),
        ("pre_n_p_lt_005", pre_summary["n_p_lt_005"]),
        ("pre_n_p_lt_010", pre_summary["n_p_lt_010"]),
        ("near_event_window", "[-10,-2]"),
        ("near_coef_mean", pre_summary["near_coef_mean"]),
        ("near_n_p_lt_005", pre_summary["near_n_p_lt_005"]),
        ("ar_ref_mean", pre_summary["ar_ref_mean"]),
        ("day0_coef", post_summary["day0_coef"]),
        ("day0_t", post_summary["day0_t"]),
        ("day0_p", post_summary["day0_p"]),
        ("day0_ar_mean", post_summary["day0_ar_mean"]),
        ("day0_ar_t", post_summary["day0_ar_t"]),
        ("day0_ar_p", post_summary["day0_ar_p"]),
        ("day1_ar_mean", post_summary["day1_ar_mean"]),
        ("day1_ar_t", post_summary["day1_ar_t"]),
        ("post_0_20_sum_coef", post_summary["post_0_20_sum_coef"]),
        ("implied_car_0_to_20", implied_car_0_20),
        ("implied_car_m1_to_20", implied_car_m1_20),
    ]
    for yk in sorted(pre_by_year):
        pt_rows.append((f"pre_car_m60_m11_year_{yk}", pre_by_year[yk]["mean_pre_car_m60_m11"]))
        pt_rows.append((f"car_m1_p20_year_{yk}", pre_by_year[yk]["mean_car_m1_p20"]))
        pt_rows.append((f"n_events_year_{yk}", pre_by_year[yk]["n"]))
    for kk in sorted(pre_by_k):
        pt_rows.append((f"pre_car_m60_m11_k_{kk}", pre_by_k[kk]["mean_pre_car_m60_m11"]))
        pt_rows.append((f"car_m1_p20_k_{kk}", pre_by_k[kk]["mean_car_m1_p20"]))
        pt_rows.append((f"n_events_k_{kk}", pre_by_k[kk]["n"]))
    pd.DataFrame(pt_rows, columns=["item", "value"]).to_csv(
        outdir / "parallel_trend_summary.csv", index=False, encoding="utf-8", lineterminator="\n"
    )

    # ---- 7 字段 JSON ----
    # universe 字段按课程契约必须是 list[str]；原描述性统计移到 params.universe_detail
    universe_detail = {
        "database": "market.duckdb (read-only)",
        "sample": "t2 PSM matched sample (matched.csv): 同事件日+同行业精确匹配，1:3 最近邻/卡尺 0.2*SD(ps_logit)",
        "event_definition": "is_st 由 false 变为 true 的首个交易日（t1）；全部事件 T-1 为 tradable=false（停牌），T 为复牌且 is_st=true 的首日",
        "n_events": int(E),
        "n_treated_obs": int(E),
        "n_control_obs": int((~data["is_t"]).sum()),
        "n_events_full_t1_sample": 511,
        "n_matched_fraction_of_eligible": "355/489",
        "n_treated_symbols": int(pair.loc[data["is_t"], "treated_symbol"].nunique()),
        "n_control_symbols": int(pair.loc[~data["is_t"], "symbol"].nunique()),
        "n_unique_symbols": int(pair["symbol"].nunique()),
        "n_industries": int(pair["industry"].nunique()),
        "k_distribution": {str(int(k)): int((data["k_per_event"] == k).sum()) for k in [1, 2, 3]},
        "event_years": {str(int(y)): int((data["ev_attr"]["year"] == y).sum())
                        for y in sorted(data["ev_attr"]["year"].unique())},
        "event_date_range": [str(data["ev_attr"]["event_date"].min().date()),
                             str(data["ev_attr"]["event_date"].max().date())],
        "data_period": [data["meta"]["data_start"], data["meta"]["data_end"]],
        "n_trading_dates": data["meta"]["n_trading_dates_cal"],
        "panel_window": "事件研究窗口 [-60,+60] 交易日；DID 面板窗口见 params（相对日 tau = 日历交易日索引差）",
        "n_missing_return_cells_primary_window": 6,
        "missing_return_cells_detail": "主窗口 [-1,+20] 的 6 个缺失对照单元-日全部来自 EV0306 的对照 300630.SZ（2025-05-21 后无行情，tau>=15 缺失）；[-60,+60] 共 46 个缺失单元-日同样全部来自该对照",
        "missing_cell_handling": "事件层窗口收益：对照缺失日按 0 收益计入（nansum）；事件研究逐日系数与 DID 面板：缺失单元格剔除；水平变量同样剔除缺失单元格",
    }
    universe = sorted(pair["symbol"].astype(str).unique().tolist())
    params = {
        "universe_detail": universe_detail,
        "return_definition": "ret = adj_close[t]/adj_close[t-1]-1；停牌日（tradable=false）收益记 0（价格未变；浮点误差归零）；停牌日保留在事件时间轴上",
        "turnover_definition": "turnover = amount / circulating_a_market_cap（fundamentals 同日值）；缺失为 NaN",
        "volume_change_definition": "log_vol = ln(volume / 该股 [-60,-11] 可交易日平均 volume)；volume<=0 或基准无效为 NaN；事件层窗口 [0,+20]/[0,+60]，面板 DID 使用 [-60,+20]/[-60,+60]",
        "turnover_change_definition": "log_turn = ln(turnover / 该股 [-60,-11] 可交易日平均 turnover)；turnover<=0 或基准无效为 NaN；事件层窗口 [0,+20]/[0,+60]，面板 DID 使用 [-60,+20]/[-60,+60]",
        "baseline_rule": f"事件前基准 = [-60,-11] 内 tradable=true 且量/额>0 的日均值，至少 {MIN_BASE_DAYS} 个有效日；否则该 pair 的水平变量无效（treated 无效则整事件从该结果剔除）",
        "level_min_days": MIN_LEVEL_DAYS,
        "winsorization": {
            "rule": "量能 log 比率在 pooled matched-window [0,+60] 上按 1%/99% 缩尾；收益缩尾版本仅作稳健性",
            "bounds": data["winsor"],
        },
        "abnormal_return_definition": "AR_{i,tau} = ret_treated - 同事件匹配对照的加权平均（1/k 权重时每个事件对照总权重=1；equal 时每个对照观测权重=1、treated=1）",
        "car_windows": {k: WINDOW_LABEL[k] for k in WINDOW_RET},
        "primary_car_window": "[-1,+20]",
        "event_study": "逐日 WLS y_i = a + b*treated_i（权重 1/k 或 1），按 treated symbol 聚类；b_tau 相对参考日 tau=-1 归一化（b_tau - b_-1），SE 由聚类影响函数差分得到；pre=[-60,-11]，post=[0,+60]",
        "event_study_reference_day": REF_TAU,
        "did_specification": "y_{i,s,d} = alpha_s + gamma_d + beta*(treated_{i,s} * post_tau) + e；alpha_s = 股票(symbol)固定效应，gamma_d = 日历日期固定效应；post=1[tau>=0]；加权最小二乘。面板必须含 pre 期：主面板窗口 [-1,+20]（pre 为 T-1），稳健性 [-20,+20]/[-10,+20]/[-1,+10]/[-1,+60]/[-60,+60]；量能结果面板 [-60,+20] 或 [-60,+60]（其 pre 期包含基准窗口）。beta 为 post 期日均处理效应（相对面板内 pre 期日均）",
        "did_weights": "treated=1；对照：1/k 版本 = 1/k_valid（每个事件对照总权重=1），equal 版本 = 1",
        "did_fe_estimation": "共轭梯度精确求解双向 FE 加权投影的正规方程（A'WA c = A'Wv；A=[D_stock,D_date]），相对残差容差 1e-12；K = n_stock_fe + n_date_fe",
        "clustering": {
            "primary": "treated symbol（事件所属被处理股票；同一符号多次戴帽合并为同一 cluster）；聚类的 CR1 小样本校正 G/(G-1)*(N-1)/(N-K)",
            "event_level_K": 2,
            "panel_K": "n_stock_fe + n_date_fe",
            "df_for_p": "G-1",
            "p_value": "t 分布双侧（事件层与面板均值差/回归；大 G 近似正态）",
            "robustness": "D09 按 stock(symbol) 聚类；控制股票跨事件复用造成的跨 cluster 相关未完全消除（见 risk）",
        },
        "weights_schemes": {
            "inv_k": "每个事件对照总权重=1（treated 权重=1），事件层等权",
            "equal": "每个 matched 观测等权（treated=1，每个对照=1）",
        },
        "subsample_rules": {
            "strict_1to3": "仅保留 n_controls_in_set==3 的 268 个事件（804 对照）",
            "excl_extreme_control": f"剔除窗口内任一匹配对照 |ret|>{EXTREME_RET_THRESHOLD:.0%} 的事件（事后识别；样本中为 "
                                    + ",".join(emeta["extreme_control_events"]) + "）",
            "winsor_ret": f"事件日收益按 pooled matched-window [-60,+60] 1%/99% 缩尾（bounds={data['winsor']['ret']}）",
        },
        "t1_t2_facts": {
            "all_T_minus_1_suspended": True,
            "T_is_reopen_and_first_st_day": True,
            "matching": "同事件日、同行业、is_st=false、tradable=true、事件日前>=250 观测；条件 Logit PS；1:3 最近邻；卡尺 0.2*SD(ps_logit)；部分匹配保留",
            "control_reuse_across_events": True,
        },
    }

    # 结果指标
    def pick(eid):
        r = table.loc[table["estimate_id"] == eid].iloc[0]
        return {
            "coef": float(r["coef"]), "se": float(r["se"]), "t_stat": float(r["t_stat"]),
            "p_value": float(r["p_value"]), "ci95_low": float(r["ci95_low"]),
            "ci95_high": float(r["ci95_high"]), "n_events": int(r["n_events"]),
            "n_controls": int(r["n_controls"]), "n_symbols": int(r["n_symbols"]),
            "n_obs": int(r["n_obs"]),
        }

    metrics = {
        # 主结果：匹配 CAR[-1,+20]，1/k 权重，事件层等权，按 treated symbol 聚类
        "att_car_20": float(primary["coef"]),
        "att_car_20_se": float(primary["se"]),
        "t_stat": float(primary["t_stat"]),
        "p_value": float(primary["p_value"]),
        "ci95_low": float(primary["ci95_low"]),
        "ci95_high": float(primary["ci95_high"]),
        "n_events": int(primary["n_events"]),
        "n_controls": int(primary["n_controls"]),
        "n_symbols": int(primary["n_symbols"]),
        "n_obs_matched_rows": int(primary["n_obs"]),
        "att_car_20_equal_weight": pick("M02"),
        "car_windows": {
            "car_m60_m11_pre": pick("M09"),
            "car_m1_p20": pick("M01"),
            "car_0_p10": pick("M06"),
            "car_0_p20": pick("M07"),
            "car_0_p60": pick("M08"),
            "car_m60_m11_pre_equal": pick("M10"),
        },
        "volume_turnover": {
            "log_vol_0_p20_inv_k": pick("M11"),
            "log_vol_0_p20_equal": pick("M12"),
            "log_vol_0_p20_strict_1to3": pick("M13"),
            "log_vol_0_p60_inv_k": pick("M14"),
            "log_turn_0_p20_inv_k": pick("M15"),
            "log_turn_0_p20_equal": pick("M16"),
            "log_turn_0_p20_strict_1to3": pick("M17"),
            "log_turn_0_p60_inv_k": pick("M18"),
        },
        "did_fe": {
            "ret_m1_p20_inv_k": pick("D01"),
            "ret_m1_p20_equal": pick("D02"),
            "ret_m10_p20_inv_k": pick("D03"),
            "ret_m1_p10_inv_k": pick("D04"),
            "ret_m1_p60_inv_k": pick("D05"),
            "ret_m1_p20_strict_1to3": pick("D06"),
            "ret_m1_p20_excl_extreme_control": pick("D07"),
            "ret_m1_p20_winsor": pick("D08"),
            "ret_m1_p20_cluster_stock": pick("D09"),
            "log_vol_m60_p20_inv_k": pick("D10"),
            "log_vol_m60_p20_equal": pick("D11"),
            "log_vol_m60_p60_inv_k": pick("D12"),
            "log_vol_m60_p20_strict_1to3": pick("D13"),
            "log_turn_m60_p20_inv_k": pick("D14"),
            "log_turn_m60_p20_equal": pick("D15"),
            "log_turn_m60_p60_inv_k": pick("D16"),
            "log_turn_m60_p20_strict_1to3": pick("D17"),
            "ret_m20_p20_inv_k": pick("D18"),
            "ret_m60_p60_inv_k": pick("D19"),
            "ret_m60_p20_inv_k": pick("D20"),
        },
        "robustness_matched_car": {
            "strict_1to3": pick("M03"),
            "excl_extreme_control": pick("M04"),
            "winsor_ret": pick("M05"),
            "car_0_p20_excl_extreme": pick("M19"),
            "car_0_p60_excl_extreme": pick("M20"),
            "car_m60_m11_excl_extreme": pick("M21"),
            "car_m60_m11_winsor_ret": pick("M22"),
        },
        "event_study": {
            "primary_spec": "ar_inv_k",
            "reference_day": REF_TAU,
            "pre_window": "[-60,-11]",
            "post_window": "[0,+60]",
            "pre": pre_summary,
            "post": post_summary,
            "sum_normalized_coef_0_to_20": cum_post,
            "implied_car_0_to_20": implied_car_0_20,
            "implied_car_m1_to_20": implied_car_m1_20,
            "pre_by_year": pre_by_year,
            "pre_by_k": pre_by_k,
            "parallel_trend_joint_wald": wald_inv_k,
            "parallel_trend_joint_wald_equal": wald_equal,
            "note": "coef 为相对参考日 tau=-1 的日均异常收益差（ar_mean 为未归一化的日均异常收益）；T-1 停牌使 treated 当日收益为 0，pre [-60,-11] 内部分股票存在停牌日（收益 0），会使事件前系数向 0 衰减；pre 窗口同时存在统计上显著的正向漂移（见 pre 与 pre_by_year），平行趋势仅部分成立，详见 risk",
            "coef_series_file": "event_study_coefs.csv",
        },
    }

    # 结论文字
    p = float(primary["coef"])
    t = float(primary["t_stat"])
    pv = float(primary["p_value"])
    sig = "在 1% 水平显著" if pv < 0.01 else ("在 5% 水平显著" if pv < 0.05 else ("在 10% 水平显著" if pv < 0.10 else "不显著"))
    did = pick("D01")
    di = pick("D02")
    lv = pick("M11")
    lt = pick("M15")
    d_lv = pick("D10")
    d_lt = pick("D14")
    pre_att = pick("M09")
    conclusion = (
        f"在 t2 的 355 个成功匹配事件（923 个对照、341 个被处理股票聚类）上，ST 戴帽（事件 T 为停牌后复牌且 is_st=true 首日）"
        f"在 [-1,+20] 窗口的匹配超额收益 ATT = {fmt_pct(p)}（1/k 权重、事件层等权；SE={fmt_pct(float(primary['se']))}，t={t:.2f}，p={pv:.4f}，{sig}）。"
        f"同等权（equal）版本 ATT = {fmt_pct(float(pick('M02')['coef']))}（t={float(pick('M02')['t_stat']):.2f}），方向与显著性一致。"
        f"窗口 [0,+10]/[0,+20]/[0,+60] 的 ATT 分别为 {fmt_pct(float(pick('M06')['coef']))}、{fmt_pct(float(pick('M07')['coef']))}、{fmt_pct(float(pick('M08')['coef']))}，负效应随时间累积。"
        f"双向固定效应（股票+日历日期 FE）DID 在 [-1,+20] 面板上为 {fmt_pct(did['coef'])}/日（post 期日均处理效应；SE={fmt_pct(did['se'])}，t={did['t_stat']:.2f}，p={did['p_value']:.4f}），"
        f"equal 版本 {fmt_pct(di['coef'])}/日（t={di['t_stat']:.2f}），与匹配 CAR 估计量级一致。"
        f"事件前 [-60,-11] 的匹配 CAR ATT = {fmt_pct(float(pre_att['coef']))}（t={float(pre_att['t_stat']):.2f}）；"
        f"事件研究 pre 期 {pre_summary['n_days']} 个逐日系数中 {pre_summary['n_p_lt_005']} 个在 5% 水平显著，"
        f"联合 Wald chi2({wald_inv_k['df']})={wald_inv_k['wald_chi2']:.2f}（p={wald_inv_k['p_value']:.4f}）；"
        f"pre 窗口存在统计显著的正向漂移（2025/2026 年事件与 k=1/2 部分匹配事件更大），而临近事件前 [-10,-2] 日均异常收益为 {fmt_pct(pre_summary['near_coef_mean'])}（{pre_summary['near_n_p_lt_005']}/9 天在 5% 水平显著），提示信息可能提前泄露或事件前已开始下跌；平行趋势仅部分成立；若远期正向漂移延续到事件后，会把负的 ATT 推向 0（当前负效应估计偏保守），但平行趋势不成立仍限制严格因果解释。"
        f"事件日 tau=0 的日均异常收益为 {fmt_pct(post_summary['day0_ar_mean'])}（t={post_summary['day0_ar_t']:.2f}），tau=1 为 {fmt_pct(post_summary['day1_ar_mean'])}（t={post_summary['day1_ar_t']:.2f}）。"
        f"量能方面，面板 DID 的 [0,+20] 异常 log 换手 = {float(d_lt['coef']):.3f}（t={float(d_lt['t_stat']):.2f}）、异常 log 成交量 = {float(d_lv['coef']):.3f}（t={float(d_lv['t_stat']):.2f}）；"
        f"匹配超额口径下异常 log 换手 = {float(lt['coef']):.3f}（t={float(lt['t_stat']):.2f}）、异常 log 成交量 = {float(lv['coef']):.3f}（t={float(lv['t_stat']):.2f}），均显示 ST 后换手/成交量相对匹配对照显著下降。"
        "所有数值可由 did_results_table.csv / car_by_event.csv / event_study_coefs.csv 与 market.duckdb、matched.csv 复算；"
        "注意事件 T-1 全部停牌（treated 收益记 0），事件前窗口部分股票存在停牌日，ST 非随机、对照跨事件复用等识别局限见 risk。"
    )

    risk = [
        {
            "id": "R1",
            "title": "ST 戴帽非随机（选择效应）",
            "description": "ST 由财务/合规状况触发，处理组与对照组即使经 PSM 匹配仍可能在不可观测的盈利趋势、治理、退市风险上不同；PSM 仅平衡 6 个事件前可观测特征，不能保证条件独立。",
            "mitigation": "同事件日、同行业精确匹配 + 条件 Logit PS + 1:3 最近邻 + 卡尺；报告 match 前后 SMD；平行趋势事件前系数检验；不对总体做外推，仅解释为匹配样本内的关联性因果证据。",
        },
        {
            "id": "R2",
            "title": "停牌前置：T-1 全部停牌，事件研究时间轴含 0 收益日",
            "description": "全部 511 个事件（含 355 个匹配事件）的 T-1 都是 tradable=false，treated 的 T-1 收益按 0 记录，T 是复牌且 ST 首日；事件前窗口 [-60,-11] 内部分股票也有停牌日（基准可交易日最少 15/50），收益为 0 会使 pre 期异常收益向 0 衰减，且停牌可能本身与坏消息相关（信息提前泄露/选择停牌）。",
            "mitigation": "同时报告 CAR[-1,+20]（含 T-1 停机日）与 [0,+10]/[0,+20]/[0,+60]；事件研究 pre 系数与联合 Wald 检验一并报告；停牌导致的 0 收益会使 pre 系数向 0 衰减，不能据此排除停牌前信息泄露。",
        },
        {
            "id": "R7",
            "title": "平行趋势仅部分成立：事件前 [-60,-11] 存在正向异常漂移",
            "description": f"事件前 CAR[-60,-11] = {fmt_pct(float(pre_att['coef']))}（1/k，t={float(pre_att['t_stat']):.2f}，p={float(pre_att['p_value']):.4f}）；equal 权重 {fmt_pct(float(pick('M10')['coef']))}（t={float(pick('M10')['t_stat']):.2f}）；收益缩尾后 {fmt_pct(float(pick('M22')['coef']))}（t={float(pick('M22')['t_stat']):.2f}）。逐日 50 个 pre 系数中 {pre_summary['n_p_lt_005']} 个在 5% 水平显著，但联合 Wald chi2({wald_inv_k['df']})={wald_inv_k['wald_chi2']:.2f}（p={wald_inv_k['p_value']:.4f}）；临近事件前 [-10,-2] 日均异常收益 {fmt_pct(pre_summary['near_coef_mean'])}（{pre_summary['near_n_p_lt_005']}/9 天 5% 显著）。按年份：2026 年 {fmt_pct(pre_by_year['2026']['mean_pre_car_m60_m11'])}、2025 年 {fmt_pct(pre_by_year['2025']['mean_pre_car_m60_m11'])} 最大；按 k：k=1 {fmt_pct(pre_by_k['1']['mean_pre_car_m60_m11'])}、k=2 {fmt_pct(pre_by_k['2']['mean_pre_car_m60_m11'])}、k=3 {fmt_pct(pre_by_k['3']['mean_pre_car_m60_m11'])}。pre 窗口已剔除 [-10,-1] 事件前信息窗口；漂移在剔除极端事件、仅保留事件前无停牌样本后依然存在（M21/M22 与补充检验）。",
            "mitigation": "不把平行趋势作为既定事实：报告 pre CAR、逐日系数与联合检验、按年/k 分解；主结论以事件后效应的方向与量级为主，并说明若 pre 漂移延续到事件后会把负 ATT 推向 0（当前估计偏保守）；事件后 [0,+20] 的效应（约 -23.65%）远大于 pre 漂移幅度（约 +3.61%）；后续可用 detrended DiD、短期 pre 窗口 [-10,-1] 或半参数 DiD 做补充。",
        },
        {
            "id": "R3",
            "title": "退市与数据删失",
            "description": "主窗口 [-1,+20] 内 6 个对照单元-日缺少行、[-60,+60] 内 46 个缺失，全部来自 EV0306 的对照 300630.SZ（2025-05-21 后无行情，退市/数据删失），事件层按 0 收益处理、面板剔除；ST 后长期退市风险更高，t1 已要求 n_post>=60 且以 60 日窗口为限，长窗口 [0,+60] 的对照缺失会影响长窗口估计；事件入样要求 n_post>=60，因此 2026-09-08 之后发生的戴帽事件未入样（入样的 2026 年事件 n_post 最少 62，[0,+60] 窗口完整）；样本截止 2026-12-11。",
            "mitigation": "窗口限制在 [-1,+20] 为主、[0,+60] 为稳健；缺失处理规则透明（事件层 0 收益、水平面板剔除）；报告 n_events/n_controls 与样本量；提醒不能把 60 日窗口结果外推到更长期。",
        },
        {
            "id": "R4",
            "title": "对照股票跨事件复用与聚类",
            "description": "t2 匹配允许同一对照股票在不同事件中被复用（923 个对照行对应 757 只股票），同一对照-日期可能进入多个事件，产生跨事件/跨 cluster 相关；标准误按 treated symbol 聚类只能处理同一被处理股票内部的序列相关，不能完全消除对照复用造成的跨 cluster 相关。",
            "mitigation": "标准误按 treated symbol 聚类（341 个 cluster，CR1 校正）；另报按 stock(symbol) 聚类的稳健性（D09）；严格 1:3 子样本（268 事件、804 对照行）复核；在报告中明确对照复用作为局限，建议后续做 pair-level bootstrap 或按对照去重/一对一匹配。",
        },
        {
            "id": "R5",
            "title": "极端对照/个股收益与数据质量",
            "description": f"匹配窗口内仅 1 个事件（{','.join(emeta['extreme_control_events'])}）的对照股票在窗口内出现极端收益（同时点复牌摘帽的对照，|ret|>{EXTREME_RET_THRESHOLD:.0%}，约 -74%），会放大该事件的异常收益；ST 复牌首日 20% 涨跌幅板股票收益也较大。",
            "mitigation": "主结果保留原始收益；稳健性剔除该极端事件（D07/M04）、收益 1%/99% 缩尾（D08/M05），并给出 [0,+10]/[0,+20]/[0,+60] 不同窗口；结论以稳健性结果是否同号同显著性为准。",
        },
        {
            "id": "R6",
            "title": "部分匹配与权重选择",
            "description": "355 个事件中 268 个为完整 1:3，55 个 1:1、32 个 1:2（部分匹配）；权重方案（1/k 与 equal）会改变事件权重与对照复用的影响；PS 绝对水平因事件层固定效应不可跨事件解释。",
            "mitigation": "同时报告 1/k 与 equal 两版；严格 1:3 子样本复核；事件层按 treated symbol 聚类；匹配仅在同事件日同行业内部比较。",
        },
    ]

    result_json = {
        "agent": "did-analyst",
        "as_of": data["meta"]["data_end"],
        "universe": universe,
        "params": params,
        "metrics": metrics,
        "conclusion": conclusion,
        "risk": risk,
    }
    result_json = clean_json(result_json)
    # 校验无 NaN/inf（clean_json 会把非有限浮点转为 None，这里断言不存在）
    def _assert_finite(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _assert_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _assert_finite(v, f"{path}[{i}]")
        elif isinstance(obj, float):
            assert math.isfinite(obj), f"非有限数值: {path}={obj}"
        elif obj is None:
            raise AssertionError(f"出现 None/NaN: {path}")
    _assert_finite(result_json)
    with open(outdir / "did_results.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result_json, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # ---- 摘要 Markdown ----
    def line(eid, desc):
        r = row(eid)
        return (f"| {eid} | {desc} | {r['coef']:.6f} | {r['se']:.6f} | {r['t_stat']:.2f} | "
                f"{r['p_value']:.4f} | {int(r['n_events'])} | {int(r['n_controls'])} | {int(r['n_obs'])} |")

    md = []
    md.append("# t3 DID 与事件研究估计摘要\n")
    md.append("数据：`market.duckdb`（只读）+ t2 `matched.csv`；事件时点 T 为停牌（T-1）后复牌且 is_st=true 的首日。\n")
    md.append("## 样本\n")
    md.append(f"- 匹配事件 {E} 个；treated 观测 {E}、对照观测 {int((~data['is_t']).sum())}；treated symbol 聚类 {G} 个；对照股票 {universe_detail['n_control_symbols']} 只；行业 {universe_detail['n_industries']} 个。\n")
    md.append(f"- k 分布：{universe_detail['k_distribution']}；事件年份：{universe_detail['event_years']}；事件日范围 {universe_detail['event_date_range'][0]} ~ {universe_detail['event_date_range'][1]}；数据截止 {data['meta']['data_end']}。\n")
    md.append("\n## 主要结果（匹配 CAR，1/k 权重，事件层等权，按 treated symbol 聚类）\n")
    md.append("| ID | 说明 | 估计 | SE | t | p | n_events | n_controls | n_obs |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    md.append(line("M01", "CAR[-1,+20]（主 ATT）"))
    md.append(line("M02", "CAR[-1,+20]，equal 权重"))
    md.append(line("M03", "CAR[-1,+20]，严格 1:3 子样本"))
    md.append(line("M04", "CAR[-1,+20]，剔除极端对照事件 EV0306"))
    md.append(line("M05", "CAR[-1,+20]，收益 1%/99% 缩尾"))
    md.append(line("M06", "CAR[0,+10]"))
    md.append(line("M07", "CAR[0,+20]"))
    md.append(line("M08", "CAR[0,+60]"))
    md.append(line("M09", "CAR[-60,-11]（事件前 placebo）"))
    md.append(line("M10", "CAR[-60,-11]，equal 权重"))
    md.append(line("M11", "异常 log 成交量 [0,+20]（均值）"))
    md.append(line("M12", "异常 log 成交量 [0,+20]，equal 权重"))
    md.append(line("M13", "异常 log 成交量 [0,+20]，严格 1:3"))
    md.append(line("M14", "异常 log 成交量 [0,+60]"))
    md.append(line("M15", "异常 log 换手 [0,+20]（均值）"))
    md.append(line("M16", "异常 log 换手 [0,+20]，equal 权重"))
    md.append(line("M17", "异常 log 换手 [0,+20]，严格 1:3"))
    md.append(line("M18", "异常 log 换手 [0,+60]"))
    md.append(line("M19", "CAR[0,+20]，剔除极端对照事件"))
    md.append(line("M20", "CAR[0,+60]，剔除极端对照事件"))
    md.append(line("M21", "CAR[-60,-11]，剔除极端对照事件"))
    md.append(line("M22", "CAR[-60,-11]，收益 1%/99% 缩尾"))
    md.append("\n## 双向 FE DID（股票 FE + 日历日期 FE，按 treated symbol 聚类）\n")
    md.append("> D 行估计为 post 期日均处理效应（每日），不是窗口累积；ret 单位为日收益，log 成交量/换手为日均 log 比率。匹配 CAR 的 M 行 ret 为窗口累积收益。\n")
    md.append("| ID | 说明 | 估计 | SE | t | p | n_events | 对照单元 | 面板行数 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    md.append(line("D01", "ret 面板 [-1,+20]（主 DID；post=tau>=0）"))
    md.append(line("D02", "ret 面板 [-1,+20]，equal 权重"))
    md.append(line("D03", "ret 面板 [-10,+20]"))
    md.append(line("D04", "ret 面板 [-1,+10]"))
    md.append(line("D05", "ret 面板 [-1,+60]"))
    md.append(line("D06", "ret 面板 [-1,+20]，严格 1:3"))
    md.append(line("D07", "ret 面板 [-1,+20]，剔除极端对照事件"))
    md.append(line("D08", "ret 面板 [-1,+20]，收益缩尾"))
    md.append(line("D09", "ret 面板 [-1,+20]，按股票聚类（稳健性）"))
    md.append(line("D10", "log 成交量 面板 [-60,+20]"))
    md.append(line("D11", "log 成交量 面板 [-60,+20]，equal 权重"))
    md.append(line("D12", "log 成交量 面板 [-60,+60]"))
    md.append(line("D13", "log 成交量 面板 [-60,+20]，严格 1:3"))
    md.append(line("D14", "log 换手 面板 [-60,+20]"))
    md.append(line("D15", "log 换手 面板 [-60,+20]，equal 权重"))
    md.append(line("D16", "log 换手 面板 [-60,+60]"))
    md.append(line("D17", "log 换手 面板 [-60,+20]，严格 1:3"))
    md.append(line("D18", "ret 面板 [-20,+20]"))
    md.append(line("D19", "ret 面板 [-60,+60]"))
    md.append(line("D20", "ret 面板 [-60,+20]"))
    md.append("\n## 事件研究 / 平行趋势\n")
    md.append(f"- 系数序列见 `event_study_coefs.csv`（spec=ar_inv_k 主序列；另有 ar_equal、ar_inv_k_winsor、ar_inv_k_strict1to3、ar_inv_k_excl_extreme）。参考日 tau=-1，系数为相对参考日的日均异常收益差。\n")
    md.append(f"- pre [-60,-11] 逐日系数：均值 {pre_summary['coef_mean']:.6f}，平均绝对值 {pre_summary['coef_mean_abs']:.6f}，最大绝对值 {pre_summary['coef_max_abs']:.6f}，max|t|={pre_summary['max_abs_t']:.2f}，{pre_summary['n_p_lt_005']}/{pre_summary['n_days']} 个在 5% 显著；联合 Wald chi2({wald_inv_k['df']})={wald_inv_k['wald_chi2']:.3f}，p={wald_inv_k['p_value']:.4f}。\n")
    md.append(f"- 事件日 tau=0 系数 {post_summary['day0_coef']:.6f}（t={post_summary['day0_t']:.2f}，p={post_summary['day0_p']:.4f}）；归一化系数（相对 tau=-1）在 [0,+20] 的和 = {post_summary['post_0_20_sum_coef']:.6f}。注意归一化系数之和不是 CAR；隐含 CAR[0,+20] = {implied_car_0_20:.6f}、CAR[-1,+20] = {implied_car_m1_20:.6f}，分别与 M07/M01 一致（微小差异来自 EV0306 缺失对照日的处理）。\n")
    md.append(f"- 注意：T-1 全部停牌（treated 收益记 0）；pre 窗口内部分股票有停牌日，pre 系数会向 0 衰减，不能据此排除停牌前信息泄露。尽管存在衰减，pre [-60,-11] 仍呈显著正向漂移（见上），平行趋势仅部分成立；按年份 2026/2025 与 k=1/2 事件漂移更大，详见 did_results.json 的 event_study.pre_by_year/pre_by_k 与 risk R7。\n")
    md.append("\n## 结论\n")
    md.append(conclusion + "\n")
    md.append("\n## 主要局限\n")
    for r in risk:
        md.append(f"- **{r['id']} {r['title']}**：{r['description']} 缓解：{r['mitigation']}\n")
    md.append("\n## 复算\n")
    md.append("- 主 ATT = car_by_event.csv 中 `car_m1_p20` 的事件层平均（treated − 对照 1/k 均值）；聚类标准误按 `treated_symbol` 汇总。\n")
    md.append("- 逐项定义与参数见 `did_results.json` 的 params；结果全表见 `did_results_table.csv`。\n")
    with open(reportdir / "did_summary.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")

    print("\n=== 主要结果 ===")
    print(f"M01 CAR[-1,+20] 1/k: coef={float(primary['coef']):.6f} se={float(primary['se']):.6f} "
          f"t={float(primary['t_stat']):.2f} p={float(primary['p_value']):.4f} n_events={int(primary['n_events'])}")
    print(f"M02 equal: coef={float(pick('M02')['coef']):.6f} t={float(pick('M02')['t_stat']):.2f}")
    print(f"D01 DID FE ret [-1,+20]: coef={float(did['coef']):.6f} se={float(did['se']):.6f} t={float(did['t_stat']):.2f} p={float(did['p_value']):.4f}")
    print(f"D02 DID FE equal: coef={float(di['coef']):.6f} t={float(di['t_stat']):.2f}")
    print(f"pre CAR[-60,-11]: coef={float(pre_att['coef']):.6f} t={float(pre_att['t_stat']):.2f}")
    print(f"Wald pre: chi2({wald_inv_k['df']})={wald_inv_k['wald_chi2']:.3f} p={wald_inv_k['p_value']:.4f}")
    print(f"lv 0+20 M11={float(lv['coef']):.4f} t={float(lv['t_stat']):.2f}; D10={float(d_lv['coef']):.4f} t={float(d_lv['t_stat']):.2f}")
    print(f"lt 0+20 M15={float(lt['coef']):.4f} t={float(lt['t_stat']):.2f}; D14={float(d_lt['coef']):.4f} t={float(d_lt['t_stat']):.2f}")
    print(f"outputs -> {outdir}")


if __name__ == "__main__":
    main()
