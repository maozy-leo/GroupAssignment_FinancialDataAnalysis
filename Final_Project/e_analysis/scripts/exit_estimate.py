#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t16：ST 摘帽事件（is_st true→false）的估计、稳健性、异质性、戴帽对比与报告。

数据：
  e_analysis/data/events_exit.csv（t15，350 个摘帽事件）
  e_analysis/data/matched_exit.csv（t15，229 事件 / 586 对照 / 815 行）
  e_analysis/data/psm_exit_summary.json / balance_exit.csv / unmatched_exit.csv（t15）
  e_analysis/results/did_results.json（戴帽 E 已有结果，用于对比；只读）
  market.duckdb（只读）

事件时点 T（t15 定义）：
  is_st 由 true 变为 false 的首个交易日；T-1 全部为 tradable=false（停牌），
  T 为复牌且首次 is_st=false 的可交易日，不是公告日。

方法（复用 e_analysis/scripts/did_estimate.py 只读核心，不硬编码静态数字）：
  事件层匹配超额收益 ATT：AR = treated 日收益 − 同事件同行业匹配对照加权均值
  （inv_k：每事件对照总权重=1；equal：每个匹配观测等权）；事件层等权平均；
  标准误按 treated symbol 聚类（CR1）。DID 为股票 FE + 日历日期 FE，post=τ≥0。
  量能为异常 log 成交量 / log 换手（基准 [-60,-11] 可交易日均值，post [0,+20]）。
  事件研究系数相对 τ=-1 归一化；另报告 raw AR 水平的联合 Wald 与参考日 AR
  （T-1 停牌使 treated 收益=0，参考日 AR = −对照加权均值，可能显著偏离 0）。

输出（全部 exit_ 前缀，另加 E_报告_摘帽.md；不改既有 E 文件）：
  exit_results.json              7 字段：agent=st_exit_study
  exit_key_numbers.csv           默认/equal/替代窗口等关键数值（供后续 @tool 复现）
  exit_robustness.csv            稳健性长表（平行趋势、安慰剂、窗口、严格 1:3、剔除、极端/一字）
  exit_robustness.md             稳健性结论
  exit_heterogeneity.csv         按年份/规模/行业的异质性（ATT、n）
  exit_compare_enter_exit.csv    戴帽 vs 摘帽对比表（戴帽数字来自 did_results.json）
  exit_event_study_coefs.csv     事件研究系数序列（多 spec × 121 rel_day）
  exit_car_by_event.csv          事件级 CAR / 量能
  exit_parallel_trend_summary.csv 平行趋势数值汇总
  exit_placebo_series.csv        T-60 安慰剂事件研究序列
  E_报告_摘帽.md                 完整报告

用法：
  python e_analysis/scripts/exit_estimate.py [--db PATH] [--dir RESULTS_DIR] [--datadir DATA_DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
FIGURES_DIR = E_ROOT / "figures"
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_DIR = RESULTS_DIR
DEFAULT_DATADIR = DATA_DIR

PRE_WINDOW = (-60, -11)
PLACEBO_SHIFTS = [40, 50, 60, 70, 80, 90, 100]
KEY_WINDOWS = [(-1, 20), (-1, 10), (-5, 20), (-1, 30), (0, 10), (0, 20), (0, 60), (-10, 20), (-60, 60)]
EXTREME_T_THRESHOLD = 0.15
ONEPRICE_MIN_ABS_RET = 0.045

KEY_COLS = ["item_id", "section", "outcome", "window", "weighting", "sample", "term",
            "coef", "se", "t_stat", "p_value", "ci95_low", "ci95_high",
            "n_events", "n_controls", "n_symbols", "n_obs", "notes"]


def _load_did_module():
    path = HERE / "did_estimate.py"
    src = path.read_text(encoding="utf-8")
    mod = types.ModuleType("_exit_did_estimate")
    mod.__file__ = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)  # read-only, no pycache
    return mod


def _wk(lo: int, hi: int) -> str:
    return f"[{lo:+d},{hi:+d}]"


def _tag(lo: int, hi: int) -> str:
    lo_s = f"m{abs(lo)}" if lo < 0 else str(lo)
    hi_s = f"p{hi}" if hi >= 0 else f"m{abs(hi)}"
    return f"{lo_s}_{hi_s}"


def _num(x):
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        return int(x)
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"non-finite number: {x!r}")
    return v


# ---------------------------------------------------------------------------
# Daily WLS statistics (independent of did_estimate's event-study indexing;
# works for any tau range such as extended placebo ranges)
# ---------------------------------------------------------------------------
def daily_stats(R, pair, is_t, scheme, taus):
    """Per-tau mean abnormal return and cluster influence (treated-symbol clusters).

    inv_k: event-level AR_i = treated ret - weighted mean available controls (1/k);
           beta_tau = mean_i AR_i; influence s_g=(1/N) sum_{i in g}(AR_i-beta).
    equal: row-level WLS mean_T - mean_C; influence s_g = sum_{g,T} e/N_T - sum_{g,C} e/N_C.
    """
    E = int(pair["event_code"].max()) + 1
    T = R.shape[1]
    k = pair["k"].to_numpy(dtype=float)
    ev = pair["event_code"].to_numpy()
    beta = np.full(T, np.nan)
    if scheme == "inv_k":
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
        finite = np.isfinite(AR)
        Ntau = finite.sum(axis=0)
        beta = np.where(Ntau > 0, np.nansum(np.where(finite, AR, 0.0), axis=0) / np.maximum(Ntau, 1), np.nan)
        centered = np.where(finite, AR - beta, 0.0)
        ev_treat = pair.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy()
        codes, u = pd.factorize(ev_treat, sort=True)
        G = len(u)
        s = np.zeros((G, T))
        np.add.at(s, codes, centered)
        s = s / np.maximum(Ntau, 1)
        k_ev = pair.loc[is_t].set_index("event_code")["k"].reindex(range(E)).to_numpy(dtype=float)
        n_ref = float(np.sum(1.0 + k_ev))
        c = (G / (G - 1.0)) * ((n_ref - 1.0) / (n_ref - 2.0))
        return {"beta": beta, "s": s, "c": c, "G": G, "codes": codes, "Ntau": Ntau}
    elif scheme == "equal":
        codes, u = pd.factorize(pair["treated_symbol"].to_numpy(), sort=True)
        G = len(u)
        s = np.zeros((G, T))
        Ntau = np.zeros(T, dtype=int)
        for j in range(T):
            y = R[:, j]
            m = np.isfinite(y)
            yv = y[m]
            tv = is_t[m]
            cv = codes[m]
            NT = float(tv.sum())
            NC = float((~tv).sum())
            if NT <= 0 or NC <= 0:
                continue
            muT = float(yv[tv].mean())
            muC = float(yv[~tv].mean())
            beta[j] = muT - muC
            e = np.where(tv, yv - muT, yv - muC)
            contrib = np.where(tv, e / NT, -e / NC)
            s[:, j] = np.bincount(cv, weights=contrib, minlength=G)
            Ntau[j] = int(m.sum())
        ref_n = 815
        if np.any(taus == -1):
            ref_n = int(Ntau[int(np.where(taus == -1)[0][0])])
        c = (G / (G - 1.0)) * ((ref_n - 1.0) / (ref_n - 2.0))
        return {"beta": beta, "s": s, "c": c, "G": G, "codes": codes, "Ntau": Ntau}
    raise ValueError(scheme)


def series_from_stats(st, scheme, taus, ref_tau=-1):
    beta = st["beta"]
    s = st["s"]
    c = st["c"]
    G = st["G"]
    ref = int(np.where(taus == ref_tau)[0][0])
    dcoef = beta - beta[ref]
    dS = s - s[:, [ref]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tstat = np.divide(dcoef, se, out=np.zeros_like(dcoef), where=se > 0)
    pval = np.array([_two_sided_p(t, G - 1) if se_i > 0 else 1.0 for t, se_i in zip(tstat, se)])
    crit = _t_crit(G - 1)
    se_raw = np.sqrt(c * (s * s).sum(axis=0))
    t_raw = np.divide(beta, se_raw, out=np.zeros_like(beta), where=se_raw > 0)
    p_raw = np.array([_two_sided_p(t, G - 1) if se_i > 0 else 1.0 for t, se_i in zip(t_raw, se_raw)])
    return {"beta": beta, "se_raw": se_raw, "t_raw": t_raw, "p_raw": p_raw,
            "coef": dcoef, "se": se, "t": tstat, "p": pval,
            "ci95_low": dcoef - crit * se, "ci95_high": dcoef + crit * se,
            "c": c, "G": G, "ref_idx": ref, "dS": dS}


def _two_sided_p(t, df):
    # local implementation via regularized incomplete beta (same math as did_estimate)
    t = abs(float(t))
    if not math.isfinite(t):
        return 0.0
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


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


def _t_crit(df, alpha=0.05):
    lo, hi = 0.0, 1.0
    while _two_sided_p(hi, df) > alpha:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if _two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2


def _chi2_sf(x, df):
    # regularized upper incomplete gamma Q(df/2, x/2)
    if x <= 0:
        return 1.0
    a, xx = df / 2.0, x / 2.0
    if xx < a + 1:
        return 1.0 - _gser(a, xx)
    return _gcf(a, xx)


def _gser(a, x):
    ap, summ, delta = a, 1.0 / a, 1.0 / a
    for _ in range(2000):
        ap += 1
        delta *= x / ap
        summ += delta
        if abs(delta) < abs(summ) * 3e-16:
            break
    return summ * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a, x):
    b = x + 1 - a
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
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def wald_test(st, taus, lo, hi, ref_tau=-1, level=False):
    beta, s, c = st["beta"], st["s"], st["c"]
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    if level:
        b = beta[idx]
        S = s[:, idx]
    else:
        ref = int(np.where(taus == ref_tau)[0][0])
        b = (beta - beta[ref])[idx]
        S = (s - s[:, [ref]])[:, idx]
    V = c * (S.T @ S)
    try:
        wald = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        wald = float(b @ np.linalg.pinv(V) @ b)
    df = len(idx)
    return {"chi2": wald, "df": df, "p": float(_chi2_sf(wald, df)), "reject_5pct": bool(_chi2_sf(wald, df) < 0.05)}


def window_mean_stats(st, taus, lo, hi):
    beta, s, c, G = st["beta"], st["s"], st["c"], st["G"]
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    m = float(beta[idx].mean())
    sg = s[:, idx].sum(axis=1) / len(idx)
    se = math.sqrt(c * float((sg * sg).sum()))
    t = m / se if se > 0 else float("nan")
    p = _two_sided_p(t, G - 1)
    crit = _t_crit(G - 1)
    return {"mean": m, "se": se, "t": t, "p": p, "ci95_low": m - crit * se, "ci95_high": m + crit * se}


# ---------------------------------------------------------------------------
# Extended returns for placebo (tau range [-140, +60]), read-only DB
# ---------------------------------------------------------------------------
def load_extended_returns(db_path: Path, mf: pd.DataFrame, tau_lo=-140, tau_hi=60):
    pairs = mf.copy().reset_index(drop=True)
    pairs["event_date"] = pd.to_datetime(pairs["event_date"])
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
            raise ValueError("event_date 不在交易日历")
        pairs["eidx"] = pairs["eidx"].astype(int)
        syms = sorted(set(pairs["treated_symbol"]) | set(pairs["symbol"]))
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            "SELECT symbol, date, adj_close, tradable FROM prices WHERE symbol IN (SELECT symbol FROM symdf) ORDER BY symbol, date"
        ).fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    Rmat = px.pivot(index="date", columns="symbol", values="ret").reindex(index=cal_dates, columns=syms).to_numpy(dtype=float)
    Tmat = px.pivot(index="date", columns="symbol", values="tradable").reindex(index=cal_dates, columns=syms).to_numpy(dtype=float)
    sym2col = {s: i for i, s in enumerate(syms)}
    col = pairs["symbol"].map(sym2col).to_numpy(dtype=int)
    taus = np.arange(tau_lo, tau_hi + 1, dtype=int)
    row_idx = pairs["eidx"].to_numpy()[:, None] + taus[None, :]
    if row_idx.min() < 0 or row_idx.max() > len(cal_dates) - 1:
        raise ValueError(f"extended tau window out of data range: {row_idx.min()}..{row_idx.max()}")
    return Rmat[row_idx, col[:, None]], Tmat[row_idx, col[:, None]], taus


def ext_pair_sum(R_ext, taus_ext, lo, hi):
    sel = (taus_ext >= lo) & (taus_ext <= hi)
    sub = R_ext[:, sel]
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=1)
    y = np.where(fin, sub, 0.0).sum(axis=1)
    return np.where(cnt >= 1, y, np.nan), cnt >= 1


# ---------------------------------------------------------------------------
# Event-day price facts (one-price limit / extreme) from read-only DB
# ---------------------------------------------------------------------------
def event_day_price_flags(db_path: Path, mf: pd.DataFrame):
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
    x = tr.merge(px[["symbol", "d", "high", "low", "close", "ret", "tradable"]],
                 left_on=["treated_symbol", "d"], right_on=["symbol", "d"], how="left", sort=False)
    x["one_price"] = (x["high"] == x["low"]) & (x["ret"].abs() >= ONEPRICE_MIN_ABS_RET)
    x["extreme"] = x["ret"].abs() >= EXTREME_T_THRESHOLD
    return x


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------
def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description="ST 摘帽事件估计与报告")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="输出目录（results）")
    ap.add_argument("--datadir", type=Path, default=DEFAULT_DATADIR, help="数据目录（data）")
    args = ap.parse_args()
    outdir = args.dir.resolve()
    datadir = args.datadir.resolve()
    db_path = args.db.resolve()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    de = _load_did_module()
    mf_path = datadir / "matched_exit.csv"
    ev_path = datadir / "events_exit.csv"
    mf = pd.read_csv(mf_path)
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    events = pd.read_csv(ev_path)
    events["event_date"] = pd.to_datetime(events["event_date"])

    data = de.load_data(db_path, mf_path)
    pair = data["pair"]
    if not (pair["event_id"].astype(str).tolist() == mf["event_id"].astype(str).tolist()
            and pair["symbol"].astype(str).tolist() == mf["symbol"].astype(str).tolist()):
        raise ValueError("pair 行序与 matched_exit.csv 不一致，无法安全对齐扩展/事件级数据")
    R = data["R"]
    is_t = data["is_t"]
    E = int(data["E"])
    G = int(data["G"])
    ev_attr = data["ev_attr"]
    ev_ids = ev_attr["event_id"].to_numpy()
    ev_codes = pair["event_code"].to_numpy()
    k_ev = data["k_per_event"].astype(int)
    taus = np.arange(-60, 61, dtype=int)
    ref_idx = int(np.where(taus == -1)[0][0])
    id2code = {eid: i for i, eid in enumerate(ev_ids)}
    ev_years = ev_attr["year"].to_numpy()
    ev_ind = ev_attr["industry"].to_numpy()
    n_events = E
    n_controls = int((~is_t).sum())
    n_obs = int(len(pair))
    n_control_symbols = int(pair.loc[~is_t, "symbol"].nunique())
    universe = sorted(set(mf["symbol"].astype(str)) | set(mf["treated_symbol"].astype(str)))
    print(f"[load] exit matched rows={len(pair)} events={E} controls={n_controls} treated_symbols={G} universe={len(universe)}")

    # ---------- sample facts / validation ----------
    assert len(mf) == n_obs and mf["event_id"].nunique() == E
    # matched_exit consistency with events_exit
    ev_idx = events.set_index("event_id")
    tr_ids = mf.loc[mf["is_treated"] == 1, "event_id"].unique()
    unknown = sorted(set(tr_ids) - set(ev_idx.index))
    if unknown:
        raise ValueError(f"matched_exit contains event_id not in events_exit: {unknown[:5]}")
    bad_date = [
        eid for eid in tr_ids
        if pd.Timestamp(mf.loc[(mf["event_id"] == eid) & (mf["is_treated"] == 1), "event_date"].iloc[0])
        != pd.Timestamp(ev_idx.loc[eid, "event_date"])
    ]
    if bad_date:
        raise ValueError(f"event_date mismatch vs events_exit: {bad_date[:5]}")
    for eid in tr_ids:
        sub = mf[(mf["event_id"] == eid) & (mf["is_treated"] == 1)]
        if sub["treated_symbol"].iloc[0] != ev_idx.loc[eid, "symbol"]:
            raise ValueError(f"treated_symbol mismatch vs events_exit: {eid}")
        if sub["industry"].iloc[0] != ev_idx.loc[eid, "industry"]:
            raise ValueError(f"industry mismatch vs events_exit: {eid}")

    trd = data["TRD"]
    tr_t1 = trd[is_t, de.TIDX[-1]]
    tr_t0 = trd[is_t, de.TIDX[0]]
    tr_t2 = trd[is_t, de.TIDX[-2]]
    n_t1_susp = int((tr_t1 == 0).sum())
    n_t0_trad = int((tr_t0 == 1).sum())
    n_t2_trad = int((tr_t2 == 1).sum())
    n_t1_suspend_start = int(((tr_t2 == 1) & (tr_t1 == 0)).sum())
    ref_ret_treated = R[is_t, de.TIDX[-1]]
    n_missing_cells = int((~np.isfinite(R)).sum())
    # event-day price flags
    px_flags = event_day_price_flags(db_path, mf)
    oneprice_ids = set(px_flags.loc[px_flags["one_price"], "event_id"].astype(str))
    extreme_ids = set(px_flags.loc[px_flags["extreme"], "event_id"].astype(str))
    if px_flags["ret"].isna().any():
        raise ValueError("event-day price data missing for some treated events")
    oneprice_flags = np.array([eid in oneprice_ids for eid in ev_ids], dtype=bool)
    extreme_flags = np.array([eid in extreme_ids for eid in ev_ids], dtype=bool)

    def pair_trd_any(lo, hi):
        sel = (taus >= lo) & (taus <= hi)
        return (trd[:, sel] == 0).any(axis=1)

    def pair_missing_any(lo, hi):
        sel = (taus >= lo) & (taus <= hi)
        return (~np.isfinite(R[:, sel])).any(axis=1)

    def ev_flags(pair_flag, who):
        fl = np.zeros(E, dtype=bool)
        if who in ("treated", "any"):
            fl[ev_codes[is_t & pair_flag]] = True
        if who in ("control", "any"):
            fl[ev_codes[(~is_t) & pair_flag]] = True
        return fl

    flags = {
        "extreme_T_15": extreme_flags,
        "oneprice_T": oneprice_flags,
        "extreme_or_oneprice_T": extreme_flags | oneprice_flags,
        "treated_susp_post": ev_flags(pair_trd_any(0, 20), "treated"),
        "ctl_susp_window": ev_flags(pair_trd_any(-1, 20), "control"),
        "any_susp_post": ev_flags(pair_trd_any(0, 20), "any"),
        "treated_susp_pre": ev_flags(pair_trd_any(-60, -11), "treated"),
        "any_missing_window": ev_flags(pair_missing_any(-1, 20), "any"),
    }
    flags["extreme_or_oneprice_or_susp"] = (
        flags["extreme_or_oneprice_T"] | flags["any_susp_post"] | flags["ctl_susp_window"]
    )

    # ---------- main estimates ----------
    def win_fit(lo, hi, scheme, event_mask=None):
        y, cnt = de.win_sum(R, lo, hi)
        return de.fit_event_level(pair, y, cnt >= 1, scheme, event_mask=event_mask)

    main_fit = {}
    for lo, hi in KEY_WINDOWS:
        for scheme in ("inv_k", "equal"):
            main_fit[(lo, hi, scheme)] = win_fit(lo, hi, scheme)

    def did_fit(scheme, lo=-1, hi=20, event_mask=None):
        em = np.ones(E, dtype=bool) if event_mask is None else event_mask
        panel = de.build_long_panel(data, R, np.ones(len(pair), dtype=bool), scheme, lo, hi, em, "treated_symbol")
        fit = de.fit_panel_fe(panel["y"], panel["x"], panel["w"], panel["stock"], panel["n_stock"],
                              panel["date"], panel["n_date"], panel["cluster"], panel["G"])
        fit = dict(fit)
        fit["n_events"] = int(panel["n_events"])
        fit["n_controls"] = int(panel["n_control_units"])
        return fit

    did = {s: did_fit(s) for s in ("inv_k", "equal")}

    def vol_fit(key, base_key, hi, scheme, event_mask=None):
        arr = data[key]
        base = data[base_key]
        y, _ = de.win_mean(arr, 0, hi)
        valid = base & np.isfinite(y)
        return de.fit_event_level(pair, y, valid, scheme, event_mask=event_mask)

    vol = {}
    for scheme in ("inv_k", "equal"):
        vol[("log_vol", scheme)] = vol_fit("LV", "base_ok_vol", 20, scheme)
        vol[("log_turn", scheme)] = vol_fit("LT", "base_ok_to", 20, scheme)

    # event study stats via did_estimate core and local daily_stats
    es_coefs = {}
    es_df_frames = []
    specs = [
        ("ar_inv_k", "inv_k", None),
        ("ar_equal", "equal", None),
        ("ar_inv_k_strict1to3", "inv_k", k_ev == 3),
        ("ar_inv_k_excl_extreme_or_oneprice", "inv_k", ~flags["extreme_or_oneprice_T"]),
        ("ar_inv_k_excl_oneprice", "inv_k", ~flags["oneprice_T"]),
    ]
    for label, scheme, mask in specs:
        em = np.ones(E, dtype=bool) if mask is None else mask
        df, info = de.event_study_one(data, R, scheme, em, label)
        es_coefs[label] = {"df": df, "info": info}
        es_df_frames.append(df)
    event_study_coefs = pd.concat(es_df_frames, ignore_index=True)
    event_study_coefs.to_csv(outdir / "exit_event_study_coefs.csv", index=False, encoding="utf-8", lineterminator="\n")

    st_inv = daily_stats(R, pair, is_t, "inv_k", taus)
    st_eq = daily_stats(R, pair, is_t, "equal", taus)
    ser_inv = series_from_stats(st_inv, "inv_k", taus, -1)
    ser_eq = series_from_stats(st_eq, "equal", taus, -1)
    # cross-check local daily stats vs did_estimate.event_study_one (inv_k & equal)
    for lab, ser, scheme in [("ar_inv_k", ser_inv, "inv_k"), ("ar_equal", ser_eq, "equal")]:
        d0 = es_coefs[lab]["df"].set_index("rel_day")
        assert np.max(np.abs(ser["coef"] - d0.loc[taus, "coef"].to_numpy())) < 1e-10, f"coef mismatch {lab}"
        assert np.max(np.abs(ser["se"] - d0.loc[taus, "se"].to_numpy())) < 1e-9, f"se mismatch {lab}"
        assert np.max(np.abs(ser["beta"] - d0.loc[taus, "ar_mean"].to_numpy())) < 1e-12, f"ar mismatch {lab}"

    wald_inv = wald_test(st_inv, taus, PRE_WINDOW[0], PRE_WINDOW[1], -1, level=False)
    wald_eq = wald_test(st_eq, taus, PRE_WINDOW[0], PRE_WINDOW[1], -1, level=False)
    wald_raw_inv = wald_test(st_inv, taus, PRE_WINDOW[0], PRE_WINDOW[1], -1, level=True)
    wald_raw_eq = wald_test(st_eq, taus, PRE_WINDOW[0], PRE_WINDOW[1], -1, level=True)
    # compare normalized Wald with did_estimate.parallel_trend_wald
    w_core_inv = de.parallel_trend_wald(es_coefs["ar_inv_k"]["info"])
    w_core_eq = de.parallel_trend_wald(es_coefs["ar_equal"]["info"])
    assert abs(w_core_inv["wald_chi2"] - wald_inv["chi2"]) < 1e-6
    assert abs(w_core_eq["wald_chi2"] - wald_eq["chi2"]) < 1e-6
    near_inv = window_mean_stats(st_inv, taus, -10, -2)
    near_eq = window_mean_stats(st_eq, taus, -10, -2)
    ref_ar_inv = {"mean": float(ser_inv["beta"][ref_idx]), "se": float(ser_inv["se_raw"][ref_idx]),
                  "t": float(ser_inv["t_raw"][ref_idx]), "p": float(ser_inv["p_raw"][ref_idx])}
    ref_ar_eq = {"mean": float(ser_eq["beta"][ref_idx]), "se": float(ser_eq["se_raw"][ref_idx]),
                 "t": float(ser_eq["t_raw"][ref_idx]), "p": float(ser_eq["p_raw"][ref_idx])}
    d0_idx = int(np.where(taus == 0)[0][0])
    day0_inv = {"ar_mean": float(ser_inv["beta"][d0_idx]), "ar_se": float(ser_inv["se_raw"][d0_idx]),
                "ar_t": float(ser_inv["t_raw"][d0_idx]), "ar_p": float(ser_inv["p_raw"][d0_idx]),
                "coef": float(ser_inv["coef"][d0_idx]), "se": float(ser_inv["se"][d0_idx]),
                "t": float(ser_inv["t"][d0_idx]), "p": float(ser_inv["p"][d0_idx])}
    day0_eq = {"ar_mean": float(ser_eq["beta"][d0_idx]), "ar_se": float(ser_eq["se_raw"][d0_idx]),
               "ar_t": float(ser_eq["t_raw"][d0_idx]), "ar_p": float(ser_eq["p_raw"][d0_idx]),
               "coef": float(ser_eq["coef"][d0_idx]), "se": float(ser_eq["se"][d0_idx]),
               "t": float(ser_eq["t"][d0_idx]), "p": float(ser_eq["p"][d0_idx])}

    # ---------- extended sample for placebo ----------
    R_ext, TRD_ext, taus_ext = load_extended_returns(db_path, mf, -140, 60)
    placebo = {}
    for s in PLACEBO_SHIFTS:
        lo_p, hi_p = -s - 1, -s + 20
        for scheme in (("inv_k", "equal") if s == 60 else ("inv_k",)):
            y_p, v_p = ext_pair_sum(R_ext, taus_ext, lo_p, hi_p)
            r = de.fit_event_level(pair, y_p, v_p, scheme)
            placebo[(s, scheme)] = {"fit": r, "true_window": (lo_p, hi_p)}
    st_ext = daily_stats(R_ext, pair, is_t, "inv_k", taus_ext)
    ser_ext = series_from_stats(st_ext, "inv_k", taus_ext, -61)
    ptau = np.arange(-20, 21)
    true_tau = ptau - 60
    cols_pl = np.array([int(np.where(taus_ext == tt)[0][0]) for tt in true_tau])
    pl_df = pd.DataFrame({
        "pseudo_rel_day": ptau, "true_rel_day": true_tau,
        "ar_mean": ser_ext["beta"][cols_pl], "ar_mean_se": ser_ext["se_raw"][cols_pl],
        "coef": ser_ext["coef"][cols_pl], "se": ser_ext["se"][cols_pl],
        "t_stat": ser_ext["t"][cols_pl], "p_value": ser_ext["p"][cols_pl],
        "ci95_low": ser_ext["ci95_low"][cols_pl], "ci95_high": ser_ext["ci95_high"][cols_pl],
        "is_reference": (ptau == -1).astype(int),
    })
    pl_df["period"] = np.select(
        [ptau <= -2, ptau == -1, ptau >= 0],
        ["pseudo_pre[-20,-2]", "reference[-1]", "pseudo_post[0,+20]"], default="other",
    )
    pl_df.to_csv(outdir / "exit_placebo_series.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------- rows builders ----------
    KEY_ROWS = []
    ROB_ROWS = []
    KEY_N = [0]
    ROB_N = [0]

    def _base_row(counter, item_prefix, **kw):
        counter[0] += 1
        base = {c: np.nan for c in KEY_COLS}
        base["item_id"] = f"{item_prefix}{counter[0]:03d}"
        base.update(kw)
        return base

    def add_key(section, outcome, window, weighting, sample, fit, term="att", notes=""):
        row = _base_row(KEY_N, "K", section=section, outcome=outcome, window=window,
                        weighting=weighting, sample=sample, term=term, notes=notes)
        for c in ["coef", "se", "t_stat", "p_value", "ci95_low", "ci95_high",
                  "n_events", "n_controls", "n_symbols", "n_obs"]:
            if c in fit:
                row[c] = fit[c]
        KEY_ROWS.append(row)

    def add_rob(section, outcome, window, weighting, sample, fit, term="att", notes=""):
        row = _base_row(ROB_N, "R", section=section, outcome=outcome, window=window,
                        weighting=weighting, sample=sample, term=term, notes=notes)
        for c in ["coef", "se", "t_stat", "p_value", "ci95_low", "ci95_high",
                  "n_events", "n_controls", "n_symbols", "n_obs"]:
            if c in fit:
                row[c] = fit[c]
        ROB_ROWS.append(row)

    # key numbers: windows (inv_k & equal)
    for lo, hi in KEY_WINDOWS:
        for scheme in ("inv_k", "equal"):
            tag = "baseline" if (lo, hi) == (-1, 20) else "alt_window"
            add_key("att_window", "car_matched", _wk(lo, hi), scheme, tag, main_fit[(lo, hi, scheme)],
                    notes="事件层匹配超额收益；inv_k=每事件对照总权重 1；equal=每个 matched 观测等权")
    # pre CAR
    pre_fit = {s: win_fit(PRE_WINDOW[0], PRE_WINDOW[1], s) for s in ("inv_k", "equal")}
    for scheme in ("inv_k", "equal"):
        add_key("att_pre", "pre_car_m60_m11", _wk(*PRE_WINDOW), scheme, "full", pre_fit[scheme],
                notes="事件前 [-60,-11] 匹配 CAR")
    # DID
    for scheme in ("inv_k", "equal"):
        add_key("did", "ret", _wk(-1, 20), scheme, "full", did[scheme], term="treat_x_post",
                notes="股票 FE + 日历日期 FE；post=τ≥0；聚类 treated symbol；n_obs 为面板行数")
    # volume/turnover
    for kind, outcome in [("log_vol", "log_vol_0_p20"), ("log_turn", "log_turn_0_p20")]:
        for scheme in ("inv_k", "equal"):
            add_key("volume", outcome, "[0,+20]", scheme, "full", vol[(kind, scheme)],
                    notes="异常 log 量/换手：基准 [-60,-11] 可交易日均值；[0,+20] 日均；1%/99% 缩尾")
    # event-day AR
    for scheme, day0 in [("inv_k", day0_inv), ("equal", day0_eq)]:
        rr = {"coef": day0["ar_mean"], "se": day0["ar_se"], "t_stat": day0["ar_t"], "p_value": day0["ar_p"],
              "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": n_obs}
        add_key("event_day", "ar_day0", "[0]", scheme, "full", rr, term="mean_ar",
                notes="事件日 T 的日均异常收益（原始 AR，不相对 τ=-1 归一化）")
        rr2 = {"coef": day0["coef"], "se": day0["se"], "t_stat": day0["t"], "p_value": day0["p"],
               "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": n_obs}
        add_key("event_day", "coef_day0_rel_m1", "[0]", scheme, "full", rr2, term="coef",
                notes="事件日系数（相对 τ=-1）；= AR_day0 − AR_{T-1}")

    # ---------- robustness rows ----------
    add_rob("parallel_trend", "pre_car_m60_m11", _wk(*PRE_WINDOW), "inv_k", "full", pre_fit["inv_k"],
            notes="事件前 [-60,-11] 匹配 CAR（raw AR 之和，不受参考日偏移影响）")
    add_rob("parallel_trend", "pre_car_m60_m11", _wk(*PRE_WINDOW), "equal", "full", pre_fit["equal"],
            notes="事件前 [-60,-11] 匹配 CAR，equal 权重")
    for lab, wd, scheme in [("pre_coefs_joint_wald", wald_inv, "inv_k"), ("pre_coefs_joint_wald", wald_eq, "equal"),
                            ("pre_ar_zero_joint_wald", wald_raw_inv, "inv_k"), ("pre_ar_zero_joint_wald", wald_raw_eq, "equal")]:
        add_rob("parallel_trend", "wald_chi2", _wk(*PRE_WINDOW), scheme, "full",
                {"coef": wd["chi2"], "p_value": wd["p"], "n_obs": wd["df"]}, term=lab,
                notes=("H0: pre 逐日系数（相对 τ=-1）联合为 0；卡方检验" if lab == "pre_coefs_joint_wald"
                       else "H0: pre 逐日原始 AR 均值为 0（不依赖参考日）"))
    for lab, ref in [("inv_k", ref_ar_inv), ("equal", ref_ar_eq)]:
        add_rob("parallel_trend", "ar_at_reference_day", "[-1]", lab, "full",
                {"coef": ref["mean"], "se": ref["se"], "t_stat": ref["t"], "p_value": ref["p"],
                 "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": n_obs},
                term="mean_ar", notes="参考日 τ=-1 原始 AR；treated T-1 停牌收益=0，AR = −对照加权均值")
    for lab, near in [("inv_k", near_inv), ("equal", near_eq)]:
        add_rob("parallel_trend", "near_pre_mean_ar", "[-10,-2]", lab, "full",
                {"coef": near["mean"], "se": near["se"], "t_stat": near["t"], "p_value": near["p"],
                 "ci95_low": near["ci95_low"], "ci95_high": near["ci95_high"],
                 "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": E},
                term="mean_ar", notes="临近事件前 [-10,-2] 日均原始 AR")
    # pre coefficient descriptive summary
    for lab, ser in [("inv_k", ser_inv), ("equal", ser_eq)]:
        idx = np.where((taus >= PRE_WINDOW[0]) & (taus <= PRE_WINDOW[1]))[0]
        add_rob("parallel_trend", "pre_coef_summary", _wk(*PRE_WINDOW), lab, "full",
                {"coef": float(np.mean(np.abs(ser["coef"][idx]))), "n_obs": len(idx),
                 "n_events": E, "n_symbols": G, "t_stat": float(np.max(np.abs(ser["t"][idx]))),
                 "p_value": float(np.mean(ser["p"][idx] < 0.05))},
                term="mean_abs_coef", notes="aux: max|t| 在 t_stat；p_value 为 p<0.05 天占比")
    # placebo
    for s in PLACEBO_SHIFTS:
        for scheme in (("inv_k", "equal") if s == 60 else ("inv_k",)):
            pf = placebo[(s, scheme)]
            add_rob("placebo", "car_pseudo_m1_p20", f"pseudo[-1,+20] (true{_wk(*pf['true_window'])})",
                    scheme, f"shift={s}", pf["fit"], notes="伪事件日=T-60 等前移 s 交易日；摘帽前 treated 处于 ST 期，安慰剂仅作诊断")
    # alt windows duplicated to robustness (except baseline)
    for lo, hi in KEY_WINDOWS:
        if (lo, hi) == (-1, 20):
            continue
        for scheme in ("inv_k", "equal"):
            add_rob("alternative_window", "car_matched", _wk(lo, hi), scheme, "full", main_fit[(lo, hi, scheme)])
    # strict 1:3
    strict_mask = k_ev == 3
    strict_fit = win_fit(-1, 20, "inv_k", event_mask=strict_mask)
    strict_fit_eq = win_fit(-1, 20, "equal", event_mask=strict_mask)
    strict_pre = win_fit(PRE_WINDOW[0], PRE_WINDOW[1], "inv_k", event_mask=strict_mask)
    strict_did = did_fit("inv_k", event_mask=strict_mask)
    strict_did_eq = did_fit("equal", event_mask=strict_mask)
    add_rob("strict_1to3", "car_matched", "[-1,+20]", "inv_k", "strict_k=3", strict_fit,
            notes="仅 k=3 的 164 个事件（492 对照、162 treated symbol）")
    add_rob("strict_1to3", "car_matched", "[-1,+20]", "equal", "strict_k=3", strict_fit_eq)
    add_rob("strict_1to3", "pre_car_m60_m11", _wk(*PRE_WINDOW), "inv_k", "strict_k=3", strict_pre)
    add_rob("strict_1to3", "ret", "[-1,+20]", "inv_k", "strict_k=3", strict_did, term="treat_x_post",
            notes="DID 面板仅 k=3 事件")
    add_rob("strict_1to3", "ret", "[-1,+20]", "equal", "strict_k=3", strict_did_eq, term="treat_x_post")
    # exclusions
    for name, fl in flags.items():
        keep = ~fl
        r_att = win_fit(-1, 20, "inv_k", event_mask=keep)
        r_pre = win_fit(PRE_WINDOW[0], PRE_WINDOW[1], "inv_k", event_mask=keep)
        add_rob("exclusion", "car_matched", "[-1,+20]", "inv_k", f"excl_{name}", r_att,
                notes=f"剔除 {int(fl.sum())} 个事件；规则={name}")
        add_rob("exclusion", "pre_car_m60_m11", _wk(*PRE_WINDOW), "inv_k", f"excl_{name}", r_pre,
                notes=f"剔除 {int(fl.sum())} 个事件；规则={name}")
        if name in ("extreme_or_oneprice_T", "extreme_T_15", "oneprice_T", "any_susp_post"):
            r_did = did_fit("inv_k", event_mask=keep)
            add_rob("exclusion", "ret", "[-1,+20]", "inv_k", f"excl_{name}", r_did, term="treat_x_post",
                    notes=f"剔除 {int(fl.sum())} 个事件后的 DID")
        if name == "extreme_or_oneprice_T":
            for kind, outk in [("log_vol", "log_vol_0_p20"), ("log_turn", "log_turn_0_p20")]:
                r_vol = vol_fit("LV" if kind == "log_vol" else "LT",
                                "base_ok_vol" if kind == "log_vol" else "base_ok_to", 20, "inv_k", event_mask=keep)
                add_rob("exclusion", outk, "[0,+20]", "inv_k", f"excl_{name}", r_vol,
                        notes=f"剔除 {int(fl.sum())} 个极端/一字事件后的量能")
    # exclusion counts row
    for name, fl in flags.items():
        add_rob("exclusion_count", "count", "", "", name, {"coef": int(fl.sum()), "n_events": E},
                term="n_events_excluded", notes=f"命中事件数（共 {E} 个匹配事件）")

    # ---------- heterogeneity ----------
    hetero_rows = []
    def add_hetero(dimension, group, mask, notes=""):
        if mask.sum() == 0:
            return
        r = win_fit(-1, 20, "inv_k", event_mask=mask)
        rp = win_fit(PRE_WINDOW[0], PRE_WINDOW[1], "inv_k", event_mask=mask)
        hetero_rows.append({
            "dimension": dimension, "group": group, "n_events": r["n_events"], "n_controls": r["n_controls"],
            "n_symbols": r["n_symbols"], "att_coef": r["coef"], "att_se": r["se"], "att_t": r["t_stat"],
            "att_p": r["p_value"], "pre_coef": rp["coef"], "pre_se": rp["se"], "pre_t": rp["t_stat"],
            "pre_p": rp["p_value"], "notes": notes,
        })
    add_hetero("all", "全部匹配事件", np.ones(E, dtype=bool), "基准")
    for yy in sorted(set(ev_years.tolist())):
        add_hetero("year", str(int(yy)), ev_years == yy, "事件年份")
    # treated log_mktcap from matched_exit treated rows
    tr_logmc = pair.loc[is_t].set_index("event_code")["log_mktcap"].reindex(range(E)).to_numpy(dtype=float)
    med = float(np.nanmedian(tr_logmc))
    add_hetero("size", "small (<=median)", tr_logmc <= med, f"treated log_mktcap 中位数={med:.4f}")
    add_hetero("size", "large (>median)", tr_logmc > med, f"treated log_mktcap 中位数={med:.4f}")
    ind_vc = pd.Series(ev_ind).value_counts()
    top_inds = list(ind_vc.head(5).index)
    for indname in top_inds:
        add_hetero("industry", indname, ev_ind == indname, "事件数前 5 行业")
    add_hetero("industry", "其他行业", ~pd.Series(ev_ind).isin(top_inds).to_numpy(), "其余行业合并")
    hetero_df = pd.DataFrame(hetero_rows)
    hetero_df.to_csv(outdir / "exit_heterogeneity.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------- comparison with 戴帽 ----------
    enter_path = outdir / "did_results.json"
    with open(enter_path, encoding="utf-8") as fh:
        enter = json.load(fh)
    em = enter["metrics"]
    enter_vals = {
        "att_car_m1_p20": float(em["att_car_20"]),
        "att_car_m1_p20_se": float(em["att_car_20_se"]),
        "t_stat": float(em["t_stat"]),
        "p_value": float(em["p_value"]),
        "n_events": float(em["n_events"]),
        "n_controls": float(em["n_controls"]),
        "n_symbols": float(em["n_symbols"]),
        "n_obs": float(em["n_obs_matched_rows"]),
        "att_equal": float(em["att_car_20_equal_weight"]["coef"]),
        "did_coef": float(em["did_fe"]["ret_m1_p20_inv_k"]["coef"]),
        "did_se": float(em["did_fe"]["ret_m1_p20_inv_k"]["se"]),
        "did_t": float(em["did_fe"]["ret_m1_p20_inv_k"]["t_stat"]),
        "did_p": float(em["did_fe"]["ret_m1_p20_inv_k"]["p_value"]),
        "did_n_obs": float(em["did_fe"]["ret_m1_p20_inv_k"]["n_obs"]),
        "pre_car_m60_m11": float(em["car_windows"]["car_m60_m11_pre"]["coef"]),
        "pre_t": float(em["car_windows"]["car_m60_m11_pre"]["t_stat"]),
        "log_vol": float(em["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"]),
        "log_turn": float(em["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"]),
        "event_day_ar": float(em["event_study"]["post"]["day0_ar_mean"]),
        "event_day_t": float(em["event_study"]["post"]["day0_ar_t"]),
    }
    exit_vals = {
        "att_car_m1_p20": float(main_fit[(-1, 20, "inv_k")]["coef"]),
        "att_car_m1_p20_se": float(main_fit[(-1, 20, "inv_k")]["se"]),
        "t_stat": float(main_fit[(-1, 20, "inv_k")]["t_stat"]),
        "p_value": float(main_fit[(-1, 20, "inv_k")]["p_value"]),
        "n_events": float(E),
        "n_controls": float(n_controls),
        "n_symbols": float(G),
        "n_obs": float(n_obs),
        "att_equal": float(main_fit[(-1, 20, "equal")]["coef"]),
        "did_coef": float(did["inv_k"]["coef"]),
        "did_se": float(did["inv_k"]["se"]),
        "did_t": float(did["inv_k"]["t_stat"]),
        "did_p": float(did["inv_k"]["p_value"]),
        "did_n_obs": float(did["inv_k"]["n_obs"]),
        "pre_car_m60_m11": float(pre_fit["inv_k"]["coef"]),
        "pre_t": float(pre_fit["inv_k"]["t_stat"]),
        "log_vol": float(vol[("log_vol", "inv_k")]["coef"]),
        "log_turn": float(vol[("log_turn", "inv_k")]["coef"]),
        "event_day_ar": float(day0_inv["ar_mean"]),
        "event_day_t": float(day0_inv["ar_t"]),
    }
    compare_rows = []
    for metric in enter_vals:
        compare_rows.append({
            "metric": metric, "enter_value": enter_vals[metric], "exit_value": exit_vals[metric],
            "difference_exit_minus_enter": exit_vals[metric] - enter_vals[metric],
            "enter_source": "e_analysis/results/did_results.json（agent=did-analyst；戴帽事件）",
            "exit_source": "exit_results.json（agent=st_exit_study；摘帽事件）",
            "note": "同一 did_estimate 核心、window=[-1,+20]、weighting=inv_k、按 treated symbol 聚类 CR1；样本不同（戴帽 355/923/341 vs 摘帽 229/586/224）",
        })
    compare_df = pd.DataFrame(compare_rows)
    compare_df.to_csv(outdir / "exit_compare_enter_exit.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------- event-level CAR table ----------
    # per event main CAR (raw AR sum [-1,+20]) + pre CAR + one-price/extreme flags
    car_ev = []
    for i, eid in enumerate(ev_ids):
        mask = np.zeros(E, dtype=bool); mask[i] = True
        # event-level AR sum computed from pair rows via event mask subset (quick enough for 229)
    # Efficient event-level AR sum directly from pair sums:
    # event-level matched CAR = treated row y - mean control row y (equal control weight 1/k)
    y_main, _ = de.win_sum(R, -1, 20)
    y_pre, _ = de.win_sum(R, -60, -11)
    ev_car = np.full(E, np.nan)
    ev_pre = np.full(E, np.nan)
    for e in range(E):
        idx = np.where(ev_codes == e)[0]
        ti = idx[is_t[idx]][0]
        ci = idx[~is_t[idx]]
        ok = np.isfinite(y_main[ci])
        if np.isfinite(y_main[ti]) and ok.any():
            ev_car[e] = y_main[ti] - y_main[ci][ok].mean()
        okp = np.isfinite(y_pre[ci])
        if np.isfinite(y_pre[ti]) and okp.any():
            ev_pre[e] = y_pre[ti] - y_pre[ci][okp].mean()
    t_row_all = np.zeros(E, dtype=int)
    t_row_all[ev_codes[is_t]] = np.where(is_t)[0]
    car_by_event = pd.DataFrame({
        "event_id": ev_ids, "event_date": pd.to_datetime(ev_attr["event_date"]).dt.strftime("%Y-%m-%d"),
        "year": ev_attr["year"].astype(int).to_numpy(), "industry": ev_attr["industry"].to_numpy(),
        "treated_symbol": ev_attr["treated_symbol"].to_numpy(), "k": k_ev,
        "car_m1_p20": ev_car, "pre_car_m60_m11": ev_pre,
        "ret_day0": R[t_row_all, de.TIDX[0]],
        "one_price_limit_T": oneprice_flags.astype(int), "extreme_T_15": extreme_flags.astype(int),
    })
    car_by_event.to_csv(outdir / "exit_car_by_event.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------- metrics dict ----------
    f_main = main_fit[(-1, 20, "inv_k")]
    f_eq = main_fit[(-1, 20, "equal")]
    metrics = {
        "att_car_20": _num(f_main["coef"]), "att_car_20_se": _num(f_main["se"]),
        "att_car_20_t": _num(f_main["t_stat"]), "att_car_20_p": _num(f_main["p_value"]),
        "t_stat": _num(f_main["t_stat"]), "p_value": _num(f_main["p_value"]),
        "ci95_low": _num(f_main["ci95_low"]), "ci95_high": _num(f_main["ci95_high"]),
        "n_events": int(f_main["n_events"]), "n_controls": int(f_main["n_controls"]),
        "n_symbols": int(f_main["n_symbols"]), "n_obs": int(f_main["n_obs"]),
        "att_car_20_equal": _num(f_eq["coef"]), "att_car_20_equal_se": _num(f_eq["se"]),
        "att_car_20_equal_t": _num(f_eq["t_stat"]), "att_car_20_equal_p": _num(f_eq["p_value"]),
        "att_car_20_equal_weight": _num(f_eq["coef"]),
        "att_car_m1_p20": _num(f_main["coef"]), "att_car_m1_p20_se": _num(f_main["se"]),
        "att_car_m1_p20_t": _num(f_main["t_stat"]), "att_car_m1_p20_p": _num(f_main["p_value"]),
        "att_car_m1_p20_equal": _num(f_eq["coef"]), "att_car_m1_p20_equal_se": _num(f_eq["se"]),
        "att_car_m1_p20_equal_t": _num(f_eq["t_stat"]), "att_car_m1_p20_equal_p": _num(f_eq["p_value"]),
        "pre_car_m60_m11": _num(pre_fit["inv_k"]["coef"]), "pre_car_m60_m11_se": _num(pre_fit["inv_k"]["se"]),
        "pre_car_m60_m11_t": _num(pre_fit["inv_k"]["t_stat"]), "pre_car_m60_m11_p": _num(pre_fit["inv_k"]["p_value"]),
        "pre_car_m60_m11_equal": _num(pre_fit["equal"]["coef"]), "pre_car_m60_m11_equal_se": _num(pre_fit["equal"]["se"]),
        "pre_car_m60_m11_equal_t": _num(pre_fit["equal"]["t_stat"]), "pre_car_m60_m11_equal_p": _num(pre_fit["equal"]["p_value"]),
        "did_coef": _num(did["inv_k"]["coef"]), "did_se": _num(did["inv_k"]["se"]),
        "did_t": _num(did["inv_k"]["t_stat"]), "did_p": _num(did["inv_k"]["p_value"]),
        "did_ci95_low": _num(did["inv_k"]["ci95_low"]), "did_ci95_high": _num(did["inv_k"]["ci95_high"]),
        "did_n_obs": int(did["inv_k"]["n_obs"]), "did_n_events": int(did["inv_k"]["n_events"]),
        "did_n_controls": int(did["inv_k"]["n_controls"]), "did_n_symbols": int(did["inv_k"]["n_symbols"]),
        "did_coef_equal": _num(did["equal"]["coef"]), "did_se_equal": _num(did["equal"]["se"]),
        "did_t_equal": _num(did["equal"]["t_stat"]), "did_p_equal": _num(did["equal"]["p_value"]),
        "did_n_obs_equal": int(did["equal"]["n_obs"]),
        "log_vol_0_p20_inv_k": _num(vol[("log_vol", "inv_k")]["coef"]),
        "log_vol_0_p20_inv_k_se": _num(vol[("log_vol", "inv_k")]["se"]),
        "log_vol_0_p20_inv_k_t": _num(vol[("log_vol", "inv_k")]["t_stat"]),
        "log_vol_0_p20_inv_k_p": _num(vol[("log_vol", "inv_k")]["p_value"]),
        "log_vol_0_p20_inv_k_n_events": int(vol[("log_vol", "inv_k")]["n_events"]),
        "log_vol_0_p20_equal": _num(vol[("log_vol", "equal")]["coef"]),
        "log_vol_0_p20_equal_se": _num(vol[("log_vol", "equal")]["se"]),
        "log_turn_0_p20_inv_k": _num(vol[("log_turn", "inv_k")]["coef"]),
        "log_turn_0_p20_inv_k_se": _num(vol[("log_turn", "inv_k")]["se"]),
        "log_turn_0_p20_inv_k_t": _num(vol[("log_turn", "inv_k")]["t_stat"]),
        "log_turn_0_p20_inv_k_p": _num(vol[("log_turn", "inv_k")]["p_value"]),
        "log_turn_0_p20_inv_k_n_events": int(vol[("log_turn", "inv_k")]["n_events"]),
        "log_turn_0_p20_equal": _num(vol[("log_turn", "equal")]["coef"]),
        "log_turn_0_p20_equal_se": _num(vol[("log_turn", "equal")]["se"]),
        "abnormal_log_volume": _num(vol[("log_vol", "inv_k")]["coef"]),
        "abnormal_log_volume_se": _num(vol[("log_vol", "inv_k")]["se"]),
        "abnormal_log_volume_t": _num(vol[("log_vol", "inv_k")]["t_stat"]),
        "abnormal_log_volume_p": _num(vol[("log_vol", "inv_k")]["p_value"]),
        "abnormal_log_turnover": _num(vol[("log_turn", "inv_k")]["coef"]),
        "abnormal_log_turnover_se": _num(vol[("log_turn", "inv_k")]["se"]),
        "abnormal_log_turnover_t": _num(vol[("log_turn", "inv_k")]["t_stat"]),
        "abnormal_log_turnover_p": _num(vol[("log_turn", "inv_k")]["p_value"]),
        "event_day_ar_mean": _num(day0_inv["ar_mean"]), "event_day_ar_se": _num(day0_inv["ar_se"]),
        "event_day_ar_t": _num(day0_inv["ar_t"]), "event_day_ar_p": _num(day0_inv["ar_p"]),
        "event_day_coef": _num(day0_inv["coef"]), "event_day_coef_se": _num(day0_inv["se"]),
        "event_day_coef_t": _num(day0_inv["t"]), "event_day_coef_p": _num(day0_inv["p"]),
        "event_day_ar_mean_equal": _num(day0_eq["ar_mean"]), "event_day_ar_se_equal": _num(day0_eq["ar_se"]),
        "event_day_ar_t_equal": _num(day0_eq["ar_t"]), "event_day_ar_p_equal": _num(day0_eq["ar_p"]),
        "pre_wald_chi2": _num(wald_inv["chi2"]), "pre_wald_df": int(wald_inv["df"]), "pre_wald_p": _num(wald_inv["p"]),
        "pre_wald_equal_chi2": _num(wald_eq["chi2"]), "pre_wald_equal_p": _num(wald_eq["p"]),
        "pre_wald_raw_chi2": _num(wald_raw_inv["chi2"]), "pre_wald_raw_p": _num(wald_raw_inv["p"]),
        "pre_wald_raw_equal_chi2": _num(wald_raw_eq["chi2"]), "pre_wald_raw_equal_p": _num(wald_raw_eq["p"]),
        "ar_at_reference_day": _num(ref_ar_inv["mean"]), "ar_at_reference_day_se": _num(ref_ar_inv["se"]),
        "ar_at_reference_day_t": _num(ref_ar_inv["t"]), "ar_at_reference_day_p": _num(ref_ar_inv["p"]),
        "ar_at_reference_day_equal": _num(ref_ar_eq["mean"]),
        "control_mean_return_T_minus_1": _num(-ref_ar_inv["mean"]),
        "near_pre_mean_ar": _num(near_inv["mean"]), "near_pre_mean_ar_se": _num(near_inv["se"]),
        "near_pre_mean_ar_t": _num(near_inv["t"]), "near_pre_mean_ar_p": _num(near_inv["p"]),
        "near_pre_mean_ar_equal": _num(near_eq["mean"]),
        "n_events_t_minus_1_suspended": n_t1_susp, "n_events_t_tradable": n_t0_trad,
        "n_events_t_minus_2_tradable": n_t2_trad, "n_events_t_minus_1_suspend_start": n_t1_suspend_start,
        "n_control_symbols": n_control_symbols, "n_unique_symbols": len(universe),
        "n_industries": int(pair["industry"].nunique()), "n_event_dates": int(pd.to_datetime(ev_attr["event_date"]).nunique()),
        "n_oneprice_limit_T": int(flags["oneprice_T"].sum()), "n_extreme_T_15": int(flags["extreme_T_15"].sum()),
        "n_missing_return_cells": n_missing_cells,
        "n_k1_events": int((k_ev == 1).sum()), "n_k2_events": int((k_ev == 2).sum()), "n_k3_events": int((k_ev == 3).sum()),
    }
    # equal DID extra not in main? already; ensure all finite
    for k, v in metrics.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float)):
            raise ValueError(f"metrics[{k}] not numeric: {type(v)}")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"metrics[{k}] non-finite")
    # key/robust CSV
    key_df = pd.DataFrame(KEY_ROWS, columns=KEY_COLS)
    rob_df = pd.DataFrame(ROB_ROWS, columns=KEY_COLS)
    key_df.to_csv(outdir / "exit_key_numbers.csv", index=False, encoding="utf-8", lineterminator="\n")
    rob_df.to_csv(outdir / "exit_robustness.csv", index=False, encoding="utf-8", lineterminator="\n")

    # parallel trend summary csv
    pt_rows = [
        ("pre_car_m60_m11_inv_k", float(pre_fit["inv_k"]["coef"])), ("pre_car_m60_m11_inv_k_se", float(pre_fit["inv_k"]["se"])),
        ("pre_car_m60_m11_inv_k_t", float(pre_fit["inv_k"]["t_stat"])), ("pre_car_m60_m11_inv_k_p", float(pre_fit["inv_k"]["p_value"])),
        ("pre_car_m60_m11_equal", float(pre_fit["equal"]["coef"])), ("pre_car_m60_m11_equal_t", float(pre_fit["equal"]["t_stat"])),
        ("pre_wald_normalized_inv_k_chi2", wald_inv["chi2"]), ("pre_wald_normalized_inv_k_df", wald_inv["df"]),
        ("pre_wald_normalized_inv_k_p", wald_inv["p"]),
        ("pre_wald_normalized_equal_chi2", wald_eq["chi2"]), ("pre_wald_normalized_equal_p", wald_eq["p"]),
        ("pre_wald_raw_inv_k_chi2", wald_raw_inv["chi2"]), ("pre_wald_raw_inv_k_df", wald_raw_inv["df"]),
        ("pre_wald_raw_inv_k_p", wald_raw_inv["p"]),
        ("pre_wald_raw_equal_chi2", wald_raw_eq["chi2"]), ("pre_wald_raw_equal_p", wald_raw_eq["p"]),
        ("ar_at_reference_day_inv_k", ref_ar_inv["mean"]), ("ar_at_reference_day_inv_k_se", ref_ar_inv["se"]),
        ("ar_at_reference_day_inv_k_t", ref_ar_inv["t"]), ("ar_at_reference_day_inv_k_p", ref_ar_inv["p"]),
        ("ar_at_reference_day_equal", ref_ar_eq["mean"]),
        ("control_mean_return_T_minus_1", -ref_ar_inv["mean"]),
        ("near_pre_mean_ar_inv_k", near_inv["mean"]), ("near_pre_mean_ar_inv_k_se", near_inv["se"]),
        ("near_pre_mean_ar_inv_k_t", near_inv["t"]), ("near_pre_mean_ar_inv_k_p", near_inv["p"]),
        ("near_pre_mean_ar_equal", near_eq["mean"]),
        ("n_events_t_minus_1_suspended", n_t1_susp), ("n_events_t_tradable", n_t0_trad),
    ]
    pd.DataFrame(pt_rows, columns=["item", "value"]).to_csv(outdir / "exit_parallel_trend_summary.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------- exit_results.json (7 fields) ----------
    as_of = str(data["meta"]["data_end"])
    k_counts = {int(k): int((k_ev == k).sum()) for k in (1, 2, 3)}
    params = {
        "events_file": "e_analysis/data/events_exit.csv", "matched_file": "e_analysis/data/matched_exit.csv",
        "event_type": "ST 摘帽（is_st true→false）",
        "event_definition": "对每只股票按 date 升序，is_st 由 true 变为 false 的首个交易日；事件资格：n_pre>=250、n_post>=60、事件日 tradable=true（t15）",
        "event_time_definition": "τ=0 为事件日 T（停牌后复牌且首次 is_st=false 的可交易日，不是公告日）；τ=-1 为 T-1（本样本全部 tradable=false，停牌）；停牌日收益按 0 记录",
        "window": [-1, 20], "weighting": "inv_k", "pre_window": [-60, -11],
        "did_window": [-1, 20], "volume_window": [0, 20],
        "return_definition": "日收益 = adj_close[t]/adj_close[t-1]-1；停牌日收益记 0",
        "abnormal_return_definition": "AR = treated 日收益 − 同事件同行业匹配对照加权均值（inv_k：每个事件对照总权重=1；equal：每个匹配观测等权）；事件层等权平均",
        "clustering": "按 treated symbol 聚类；CR1 校正 G/(G-1)*(N-1)/(N-K)；事件层 K=2；DID K=n_stock_fe+n_date_fe+回归元个数",
        "did_specification": "y = 股票(symbol) FE + 日历日期 FE + β·Treat×Post；Post=1[τ≥0]；加权最小二乘；inv_k 时对照权重 1/k_valid，equal 时全 1",
        "volume_definition": "异常 log 成交量/换手 = log(volume 或 turnover / 该股事件前 [-60,-11] 可交易日基准均值)，基准至少 10 个有效日；[0,+20] 日均、1%/99% 缩尾、至少 5 个有效日",
        "pre_trend_tests": {
            "normalized_wald": "H0: pre [-60,-11] 逐日系数（相对 τ=-1）联合为 0",
            "raw_level_wald": "H0: pre [-60,-11] 逐日原始 AR 均值=0（不依赖参考日）",
            "reference_day_note": "T-1 全部停牌：treated 收益=0，参考日 AR = −对照加权均值；参考日 AR 可能显著偏离 0，归一化系数含该偏移",
        },
        "t_minus_1_fact": f"本匹配样本 {n_t1_susp}/{n_events} 事件 T-1 为 tradable=false、T 日 tradable=true {n_t0_trad}/{n_events}；T-1 停牌为事件定义/样本事实，由 TRD 矩阵核验",
        "sample_counts": {
            "events_exit_rows": int(len(events)), "eligible_events": int(len(events)),
            "matched_events": int(E), "matched_rows": int(n_obs), "treated_rows": int(E), "control_rows": int(n_controls),
            "treated_symbols": int(G), "control_symbols": int(n_control_symbols), "unique_symbols": int(len(universe)),
            "industries": int(pair["industry"].nunique()), "event_dates": int(pd.to_datetime(ev_attr["event_date"]).nunique()),
            "k_distribution": {str(k): int(v) for k, v in k_counts.items()},
            "event_years": {str(int(y)): int((ev_years == y).sum()) for y in sorted(set(ev_years.tolist()))},
            "event_date_range": [str(pd.to_datetime(ev_attr["event_date"]).min().date()), str(pd.to_datetime(ev_attr["event_date"]).max().date())],
        },
        "data_state": "真实", "is_simulated": False, "data_source": "market.duckdb（只读）",
        "engine": "e_analysis/scripts/did_estimate.py（按文件路径只读加载并复用核心计算；不改既有 E 文件）",
        "as_of": as_of,
        "agent_note": "agent=st_exit_study；摘帽事件研究（加分项）；戴帽对比数字来自 e_analysis/results/did_results.json（agent=did-analyst）",
        "metrics_key_note": "att_car_20/att_car_20_se/t_stat/p_value/n_events/n_controls/n_symbols/n_obs 对应当前请求窗口 [-1,+20]；att_car_m1_p20 为窗口命名别名；equal 版本见 att_car_20_equal*；DID 见 did_*；量能见 log_vol_0_p20_inv_k*/log_turn_* 与 abnormal_log_* 别名；事件日见 event_day_ar_*",
    }
    # risk (numbers from this run's metrics/current data; static facts prefixed)
    k_txt = "、".join(f"1:{int((k_ev==k).sum())}" if k == 1 else f"{k}:{int((k_ev==k).sum())}" for k in (1, 2, 3))
    risk = [
        (
            "平行趋势/参考日（常识性）局限：事件前 [-60,-11] 匹配 CAR = "
            f"{metrics['pre_car_m60_m11']*100:+.3f}%（SE={metrics['pre_car_m60_m11_se']*100:.3f}%，t={metrics['pre_car_m60_m11_t']:.2f}，p={metrics['pre_car_m60_m11_p']:.4g}），"
            f"raw 水平联合 Wald χ²({metrics['pre_wald_df']})={metrics['pre_wald_raw_chi2']:.2f}（p={metrics['pre_wald_raw_p']:.4g}）；"
            f"但相对 τ=-1 的归一化系数联合 Wald χ²({metrics['pre_wald_df']})={metrics['pre_wald_chi2']:.2f}（p={metrics['pre_wald_p']:.4g}）拒绝；"
            f"原因是 T-1 停牌使参考日 AR={metrics['ar_at_reference_day']*100:+.3f}%（= −对照加权均值，T-1 对照加权均值 {metrics['control_mean_return_T_minus_1']*100:+.3f}%），"
            f"使归一化 pre 系数整体偏移；临近事件前 [-10,-2] 日均原始 AR={metrics['near_pre_mean_ar']*100:+.3f}%（t={metrics['near_pre_mean_ar_t']:.2f}）。需结合 pre CAR 与 raw AR 解读，稳健性见 exit_robustness.md。"
        ),
        (
            "摘帽非随机/可观测混杂：摘帽由财务/合规状况改善等触发，PSM 只平衡事件前可观测特征（log_mktcap、PE、PB、ret_60、vol_60、turnover_20）；"
            "不可观测的盈利趋势、治理、退市/重整风险与信息提前泄露仍可能混杂；估计为匹配样本内 ATT，不是总体 ATE，不主张绝对因果。"
        ),
        (
            f"T-1 全部停牌（事件定义/样本事实，非本工具重新判定）：本匹配样本 T-1 停牌 {metrics['n_events_t_minus_1_suspended']}/{metrics['n_events']}、T 日可交易 {metrics['n_events_t_tradable']}/{metrics['n_events']}；"
            "事件日 T 是停牌后复牌且首个 is_st=false 的可交易日，不是公告日；停牌日收益按 0 记录，T-1 停牌可能包含信息提前泄露/选择停牌，并影响参考日 AR。"
        ),
        (
            f"对照跨事件复用与退市删失：当前 {metrics['n_controls']} 个对照行来自 {metrics['n_control_symbols']} 只对照股票，同一对照可在跨事件复用，跨事件/跨 cluster 相关未被完全消除；"
            f"当前匹配窗口内缺失收益单元 {metrics['n_missing_return_cells']} 个；摘帽后长期退市/样本删失及 {len(events)} 个事件中 {len(events)-E} 个未匹配事件未被本估计覆盖（见 exit_robustness.md / psm_exit_summary.json）。"
        ),
        (
            f"部分匹配与权重：当前样本 k 分布 {k_txt}（部分匹配事件保留可得对照）；当前 weighting=inv_k；equal 权重 ATT={metrics['att_car_20_equal']*100:+.3f}%（t={metrics['att_car_20_equal_t']:.2f}，p={metrics['att_car_20_equal_p']:.4g}）；"
            "PS 仅在同事件日同行业内比较，绝对水平不跨事件解释。"
        ),
        (
            f"涨跌停/极端事件与行业口径：当前样本 T 日一字/接近涨停（high==low 且 |ret|≥{ONEPRICE_MIN_ABS_RET*100:.1f}%）{metrics['n_oneprice_limit_T']} 个事件、T 日 |ret|≥{EXTREME_T_THRESHOLD*100:.0f}% 的极端事件 {metrics['n_extreme_T_15']} 个；"
            "剔除这些事件后 CAR 与事件日跳升显著减弱（见 exit_robustness.md），涨跌停/复牌极端收益影响大；当前匹配样本覆盖 "
            f"{metrics['n_industries']} 个行业；事件在 {metrics['n_event_dates']} 个交易日聚集，日度横截面相关仍可能存在。"
        ),
    ]
    # conclusion
    att = metrics["att_car_20"]; se = metrics["att_car_20_se"]; t = metrics["t_stat"]; p = metrics["p_value"]
    eq = metrics["att_car_20_equal"]; eqp = metrics["att_car_20_equal_p"]
    sig = "在 5% 水平显著（边际）" if p < 0.05 else ("在 10% 水平显著" if p < 0.10 else "不显著")
    conclusion = (
        f"在匹配样本内（{metrics['n_events']} 个摘帽事件、{metrics['n_controls']} 个对照、{metrics['n_symbols']} 个 treated symbol 聚类；weighting=inv_k），"
        f"ST 摘帽后窗口 [-1,+20] 的匹配超额收益 ATT = {att*100:+.3f}%（SE={se*100:.3f}%，t={t:.2f}，p={p:.4g}），为{'正' if att>0 else '负'}且{sig}；"
        f"equal 权重 ATT = {eq*100:+.3f}%（p={eqp:.4g}）。双向固定效应 DID（股票 FE+日历日期 FE，post=τ≥0）为 {metrics['did_coef']*100:+.3f}%/日（SE={metrics['did_se']*100:.3f}%，t={metrics['did_t']:.2f}，p={metrics['did_p']:.4g}，N={metrics['did_n_obs']}）。"
        f"事件前 [-60,-11] 匹配 CAR = {metrics['pre_car_m60_m11']*100:+.3f}%（t={metrics['pre_car_m60_m11_t']:.2f}）；raw 联合 Wald p={metrics['pre_wald_raw_p']:.4g}、相对参考日联合 Wald p={metrics['pre_wald_p']:.4g}（参考日 AR={metrics['ar_at_reference_day']*100:+.3f}%，T-1 停牌导致偏移）。"
        f"事件日原始 AR={metrics['event_day_ar_mean']*100:+.3f}%（t={metrics['event_day_ar_t']:.2f}）；异常 log 成交量 [0,+20]={metrics['log_vol_0_p20_inv_k']:.3f}（t={metrics['log_vol_0_p20_inv_k_t']:.2f}），异常 log 换手={metrics['log_turn_0_p20_inv_k']:.3f}（t={metrics['log_turn_0_p20_inv_k_t']:.2f}）。"
        f"但当前样本 T 日一字/接近涨停事件 {metrics['n_oneprice_limit_T']} 个、极端事件 {metrics['n_extreme_T_15']} 个；剔除这些事件后 CAR 显著减弱（见 exit_robustness.md），故摘帽的累计超额收益结论对涨跌停/极端复牌事件敏感。"
        "以上为匹配样本内结果，不是总体 ATE，不主张绝对/无条件因果；识别局限见 risk 与 E_报告_摘帽.md。"
    )
    payload = {
        "agent": "st_exit_study", "as_of": as_of, "universe": universe,
        "params": params, "metrics": metrics, "conclusion": conclusion, "risk": risk,
    }

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o); return None if not math.isfinite(v) else v
        if isinstance(o, float):
            return None if not math.isfinite(o) else o
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    payload = _clean(payload)
    with open(outdir / "exit_results.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    # ---------- done with estimates; report/plots/verification are separate scripts ----------
    print(f"[out] exit_results.json universe={len(universe)} metrics={len(metrics)} risks={len(risk)}")
    print(f"[out] exit_key_numbers.csv rows={len(key_df)}; exit_robustness.csv rows={len(rob_df)}; "
          f"hetero={len(hetero_df)}; compare={len(compare_df)}")
    print(f"[main] ATT inv_k={f_main['coef']:.9f} se={f_main['se']:.9f} t={f_main['t_stat']:.4f} p={f_main['p_value']:.6g}; "
          f"equal={f_eq['coef']:.9f} p={f_eq['p_value']:.6g}")
    print(f"[main] DID inv_k={did['inv_k']['coef']:.9f} se={did['inv_k']['se']:.9f} t={did['inv_k']['t_stat']:.3f} n_obs={did['inv_k']['n_obs']}; "
          f"equal={did['equal']['coef']:.9f} t={did['equal']['t_stat']:.3f}")
    print(f"[main] pre CAR inv_k={pre_fit['inv_k']['coef']:.9f} t={pre_fit['inv_k']['t_stat']:.3f}; "
          f"wald_norm={wald_inv['chi2']:.3f} p={wald_inv['p']:.4g}; wald_raw={wald_raw_inv['chi2']:.3f} p={wald_raw_inv['p']:.4g}; AR_ref={ref_ar_inv['mean']:.9f}")
    print(f"[main] log_vol={vol[('log_vol','inv_k')]['coef']:.9f} t={vol[('log_vol','inv_k')]['t_stat']:.3f}; "
          f"log_turn={vol[('log_turn','inv_k')]['coef']:.9f} t={vol[('log_turn','inv_k')]['t_stat']:.3f}; day0 AR={day0_inv['ar_mean']:.6f} t={day0_inv['ar_t']:.3f}")
    print(f"[robust] strict 1:3 ATT={strict_fit['coef']:.6f} t={strict_fit['t_stat']:.3f}; DID={strict_did['coef']:.6f} t={strict_did['t_stat']:.3f}; "
          f"excl_ext_or_one ATT={next(r['coef'] for r in ROB_ROWS if r['section']=='exclusion' and r['sample']=='excl_extreme_or_oneprice_T' and r['outcome']=='car_matched'):.6f}")
    print(f"[time] {time.perf_counter() - t_start:.1f}s (excluding t15); report/plots/verification are separate steps")
    # Report is generated by exit_report.py using exit_aux.json + CSV outputs (keeps this script manageable).


if __name__ == "__main__":
    main()
