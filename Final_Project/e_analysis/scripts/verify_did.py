#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t3 独立校验脚本：不复用 did_estimate.py 的估计函数（仅用于可选对照的子样本
dense OLS 不导入主脚本），从 market.duckdb + matched.csv 重新计算并与
did_results.json / did_results_table.csv / car_by_event.csv /
event_study_coefs.csv 比对。

校验内容
--------
A. 输入与样本计数（355 事件 / 923 对照 / 341 treated symbol / k 分布）。
B. 事件层 CAR：独立构造 (pair × tau) 长表，按逐 pair 窗口求和复算全部
   car_by_event 列；从事件级 CAR 独立复算 ATT 与聚类标准误（A 的 M01/M02）。
C. 匹配超额收益事件层全表（M01–M22）：独立权重/有效性/聚类实现，复算系数、
   SE、t、p、样本量。含 1/k、equal、严格 1:3、剔除极端事件、收益缩尾。
D. 事件研究系数：独立逐日 AR（原始日收益口径）与聚类影响函数复算 ar_inv_k
   的 ar_mean / coef / SE（全部 121 个 tau）。
E. 双向 FE DID（D01–D20）：用与主脚本不同的线性代数路径（先吸收股票 FE，
   再对日期 FE 的 Schur 补做稠密求解）独立复算全部面板估计的系数、SE、样本量。
F. 输出文件结构：7 字段 JSON、风险项、无 NaN/inf；CSV 行数/关键列无缺失。
G. 数值自检：t = coef/se；p 与 t 分布一致性（大样本正态近似比对，df=G-1；
   df 较大时误差很小）；Wald 检验 p 值量级。

用法：python e_analysis/scripts/verify_did.py [--db PATH] [--matched PATH] [--dir RESULTS_DIR]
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

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_MATCHED = HERE.parent / "data" / "matched.csv"
DEFAULT_DIR = HERE.parent / "results"

TAU = np.arange(-60, 61, dtype=int)
WINSOR_Q = (1, 99)
MIN_BASE_DAYS = 10
MIN_LEVEL_DAYS = 5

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
# 数据准备（独立长表）
# =============================================================================
def prepare(db_path: Path, matched_path: Path):
    mf = pd.read_csv(matched_path)
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cal = con.execute("SELECT DISTINCT date FROM prices ORDER BY date").fetchdf()
        syms = sorted(set(mf["treated_symbol"]) | set(mf["symbol"]))
        con.register("symdf", pd.DataFrame({"symbol": syms}))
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
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.sort_values("date", kind="mergesort").reset_index(drop=True)
    cal["eidx"] = np.arange(len(cal), dtype=int)
    cal_dates = cal["date"].to_numpy()
    cal_idx = dict(zip(cal["date"], cal["eidx"]))
    mf["eidx"] = mf["event_date"].map(cal_idx)
    assert mf["eidx"].notna().all()
    mf["eidx"] = mf["eidx"].astype(int)
    mf["pair_row"] = np.arange(len(mf))

    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    px["turnover"] = px["amount"] / px["circ"]

    # (pair × tau) 长表
    base = mf[["pair_row", "event_id", "event_date", "year", "industry", "treated_symbol",
               "symbol", "is_treated", "n_controls_in_set", "eidx"]].copy()
    tdf = pd.DataFrame({"tau": TAU})
    md = base.merge(tdf, how="cross")
    md["date_idx"] = md["eidx"] + md["tau"]
    assert md["date_idx"].min() >= 0 and md["date_idx"].max() <= len(cal) - 1
    md["date"] = cal_dates[md["date_idx"].to_numpy()]
    md = md.merge(
        px[["symbol", "date", "ret", "volume", "turnover", "tradable"]],
        on=["symbol", "date"], how="left", sort=False,
    )
    md = md.sort_values(["pair_row", "tau"], kind="mergesort").reset_index(drop=True)

    # 基准（[-60,-11] 可交易日）
    pre = md[(md["tau"] >= -60) & (md["tau"] <= -11)].copy()
    pre["vol_valid"] = (pre["tradable"] == True) & pre["volume"].notna() & (pre["volume"] > 0)  # noqa: E712
    pre['to_valid'] = (pre["tradable"] == True) & pre["turnover"].notna() & (pre["turnover"] > 0)  # noqa: E712
    pre["vol_v"] = pre["volume"].where(pre["vol_valid"])
    pre["to_v"] = pre["turnover"].where(pre["to_valid"])
    gb = pre.groupby("pair_row").agg(
        vol_base=("vol_v", "mean"), vol_cnt=("vol_v", "count"),
        to_base=("to_v", "mean"), to_cnt=("to_v", "count"),
    )
    md = md.merge(gb, left_on="pair_row", right_index=True, how="left", sort=False)
    md["vol_base_ok"] = (md["vol_cnt"] >= MIN_BASE_DAYS) & (md["vol_base"] > 0)
    md["to_base_ok"] = (md["to_cnt"] >= MIN_BASE_DAYS) & (md["to_base"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        md["lv"] = np.where(
            (md["volume"] > 0) & md["vol_base_ok"] & md["vol_base"].notna(),
            np.log(md["volume"] / md["vol_base"]), np.nan,
        )
        md["lt"] = np.where(
            (md["turnover"] > 0) & md["to_base_ok"] & md["to_base"].notna(),
            np.log(md["turnover"] / md["to_base"]), np.nan,
        )
    # winsor（pooled）
    lv_post = md.loc[(md["tau"] >= 0) & (md["tau"] <= 60), "lv"].dropna().to_numpy()
    lt_post = md.loc[(md["tau"] >= 0) & (md["tau"] <= 60), "lt"].dropna().to_numpy()
    lv_lo, lv_hi = np.percentile(lv_post, WINSOR_Q)
    lt_lo, lt_hi = np.percentile(lt_post, WINSOR_Q)
    r_all = md["ret"].dropna().to_numpy()
    r_lo, r_hi = np.percentile(r_all, WINSOR_Q)
    md["lv_w"] = md["lv"].clip(lv_lo, lv_hi)
    md["lt_w"] = md["lt"].clip(lt_lo, lt_hi)
    md["ret_w"] = md["ret"].clip(r_lo, r_hi)

    pm = md.drop_duplicates("pair_row").set_index("pair_row")[
        ["event_id", "event_date", "year", "industry", "treated_symbol", "symbol",
         "is_treated", "n_controls_in_set", "vol_base_ok", "to_base_ok"]
    ].copy()
    pm["k"] = pm["n_controls_in_set"].astype(int)
    pm["is_treated"] = pm["is_treated"].astype(int)
    return mf, md, pm, cal, px, {
        "ret": (float(r_lo), float(r_hi)),
        "log_vol": (float(lv_lo), float(lv_hi)),
        "log_turn": (float(lt_lo), float(lt_hi)),
    }


# =============================================================================
# 事件层独立估计
# =============================================================================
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
    n_events = int(len(np.unique(ev[m & is_t])))
    return {
        "coef": beta, "se": se, "t_stat": beta / se, "n_obs": N,
        "n_events": n_events, "n_controls": int((m & ~is_t).sum()), "n_symbols": G,
    }


def normal_two_sided_p(t):
    if not np.isfinite(t):
        return 0.0
    return math.erfc(abs(float(t)) / math.sqrt(2.0))


# =============================================================================
# 双向 FE 独立求解（Schur 补稠密解）
# =============================================================================
def schur_twoway(y, x, w, stock, date, cluster):
    """独立实现：先吸收 stock FE，再对 date FE 的 Schur 补做稠密求解。"""
    s_codes, s_u = pd.factorize(stock, sort=True)
    d_codes, d_u = pd.factorize(date, sort=True)
    nS, nD = len(s_u), len(d_u)
    sw_s = np.bincount(s_codes, weights=w, minlength=nS)
    sw_d = np.bincount(d_codes, weights=w, minlength=nD)
    M = np.zeros((nS, nD), dtype=float)
    np.add.at(M, (s_codes, d_codes), w)
    M_over = M / sw_s[:, None]
    A = np.diag(sw_d) - M.T @ M_over

    def project(v):
        b_s = np.bincount(s_codes, weights=w * v, minlength=nS)
        b_d = np.bincount(d_codes, weights=w * v, minlength=nD)
        v_s = v - (b_s / sw_s)[s_codes]
        rhs = b_d - M.T @ (b_s / sw_s)
        try:
            gamma = np.linalg.solve(A, rhs)
            resid = float(np.max(np.abs(A @ gamma - rhs)))
            if resid > 1e-6 * (1.0 + float(np.max(np.abs(rhs)))):
                gamma = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
        except np.linalg.LinAlgError:
            gamma = np.linalg.lstsq(A, rhs, rcond=1e-12)[0]
        # 注意：吸收股票 FE 后再对日期 FE 做投影，股票 FE 需按新的 γ 校正：
        # v~ = M_S v - M_S D_D γ = v_s - γ[d] + (Mγ/sw_s)[s]
        return v_s - gamma[d_codes] + (M @ gamma / sw_s)[s_codes]

    yt = project(y)
    xt = project(x)
    denom = float((w * xt * xt).sum())
    beta = float((w * xt * yt).sum() / denom)
    e = yt - beta * xt
    cl_codes, cl_u = pd.factorize(cluster, sort=True)
    G = len(cl_u)
    s = np.bincount(cl_codes, weights=w * xt * e, minlength=G)
    N = len(y)
    K = nS + nD
    c = (G / (G - 1.0)) * ((N - 1.0) / (N - K))
    se = math.sqrt(c * float((s * s).sum())) / denom
    return {"coef": beta, "se": se, "t_stat": beta / se, "n_obs": N,
            "n_symbols": G, "n_stock_fe": nS, "n_date_fe": nD}


# =============================================================================
# 主流程
# =============================================================================
def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--matched", type=Path, default=DEFAULT_MATCHED)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    outdir = args.dir.resolve()

    # 读取主输出
    table = pd.read_csv(outdir / "did_results_table.csv")
    car_event = pd.read_csv(outdir / "car_by_event.csv")
    coefs = pd.read_csv(outdir / "event_study_coefs.csv")
    with open(outdir / "did_results.json", encoding="utf-8") as fh:
        R = json.load(fh)
    trow = table.set_index("estimate_id")

    mf, md, pm, cal, px, bounds = prepare(args.db.resolve(), args.matched.resolve())

    # ---------------- A. 样本计数 ----------------
    chk("A1 matched rows = 1278", len(mf) == 1278, str(len(mf)))
    chk("A2 events = 355", mf["event_id"].nunique() == 355, str(mf["event_id"].nunique()))
    chk("A3 treated rows = 355", int((mf["is_treated"] == 1).sum()) == 355)
    chk("A4 control rows = 923", int((mf["is_treated"] == 0).sum()) == 923)
    chk("A5 treated symbols = 341", mf.loc[mf["is_treated"] == 1, "treated_symbol"].nunique() == 341)
    chk("A6 each event has exactly 1 treated", (mf.groupby("event_id")["is_treated"].sum() == 1).all())
    kdist = mf.loc[mf["is_treated"] == 1, "n_controls_in_set"].value_counts().to_dict()
    chk("A7 k distribution {1:55,2:32,3:268}", kdist == {3: 268, 1: 55, 2: 32}, str(kdist))
    chk("A8 unique pairs 1039 symbols", mf["symbol"].nunique() == 1039, str(mf["symbol"].nunique()))
    chk("A9 JSON universe counts match",
        int(R["params"]["universe_detail"]["n_events"]) == 355 and int(R["params"]["universe_detail"]["n_control_obs"]) == 923
        and int(R["params"]["universe_detail"]["n_treated_symbols"]) == 341)

    # ---------------- 预备各窗口 pair 级 y ----------------
    Y = {}
    for name, (lo, hi) in WINDOW_RET.items():
        sub = md[(md["tau"] >= lo) & (md["tau"] <= hi)]
        g = sub.groupby("pair_row")["ret"]
        cnt = g.count()
        s = sub.assign(v=sub["ret"].fillna(0.0)).groupby("pair_row")["v"].sum()
        Y[name] = (s.where(cnt >= 1), cnt >= 1)
    for name, (lo, hi) in WINDOW_RET.items():
        sub = md[(md["tau"] >= lo) & (md["tau"] <= hi)]
        g = sub.groupby("pair_row")["ret_w"]
        cnt = g.count()
        s = sub.assign(v=sub["ret_w"].fillna(0.0)).groupby("pair_row")["v"].sum()
        Y[name + "_winsor"] = (s.where(cnt >= 1), cnt >= 1)
    for name, (lo, hi) in WINDOW_LVL.items():
        col = "lv_w" if name.startswith("lv") else "lt_w"
        base_col = "vol_base_ok" if name.startswith("lv") else "to_base_ok"
        sub = md[(md["tau"] >= lo) & (md["tau"] <= hi)]
        g = sub.groupby("pair_row")[col]
        mean = g.mean()
        cnt = g.count()
        yv = mean.where(cnt >= MIN_LEVEL_DAYS)
        base_ok = pm[base_col].reindex(yv.index).fillna(False)
        yv = yv.where(base_ok)
        Y[name] = (yv, yv.notna())

    # ---------------- B. car_by_event 与事件级主 ATT ----------------
    # B1: 逐 pair 窗口 CAR（treated CAR − 对照平均 CAR）
    ce = car_event.set_index("event_id")
    treated_pairs = pm[pm["is_treated"] == 1]
    for name, (lo, hi) in WINDOW_RET.items():
        y, valid = Y[name]
        yv = y.where(valid)
        evcar = {}
        for eid, g in treated_pairs.groupby("event_id"):
            ctrl_pairs = pm[(pm["event_id"] == eid) & (pm["is_treated"] == 0)].index
            ct = yv.reindex(ctrl_pairs).to_numpy(dtype=float)
            ct = ct[np.isfinite(ct)]
            if not np.isfinite(yv.loc[g.index[0]]) or len(ct) == 0:
                evcar[eid] = np.nan
            else:
                evcar[eid] = float(yv.loc[g.index[0]] - np.mean(ct))
        ind = pd.Series(evcar)
        diff = (car_event.set_index("event_id")[name] - ind.reindex(car_event["event_id"]).to_numpy())
        chk(f"B1 car_by_event[{name}] max|diff| < 1e-9",
            np.nanmax(np.abs(diff.to_numpy())) < 1e-9,
            f"max={np.nanmax(np.abs(diff.to_numpy())):.3e}")

    # B2: 主 ATT 与聚类 SE 从事件 CAR 复算
    ev_sorted = sorted(mf["event_id"].unique())
    for eid, scheme, yvar, keep in [
        ("M01", "inv_k", "car_m1_p20", None),
        ("M02", "equal", "car_m1_p20", None),
    ]:
        y, valid = Y[yvar]
        res = est_event(pm, y, valid, scheme, keep)
        tr = trow.loc[eid]
        close(f"B2 {eid} coef", res["coef"], tr["coef"], detail=yvar)
        close(f"B2 {eid} se", res["se"], tr["se"])
        close(f"B2 {eid} N", res["n_obs"], tr["n_obs"], rtol=0, atol=0)
        close(f"B2 {eid} n_events", res["n_events"], tr["n_events"], rtol=0, atol=0)
        close(f"B2 {eid} n_controls", res["n_controls"], tr["n_controls"], rtol=0, atol=0)

    # ---------------- C. 匹配 CAR 事件层全表 M01–M22 ----------------
    strict_events = set(mf.loc[mf["is_treated"] == 1, "event_id"][
        mf.loc[mf["is_treated"] == 1, "n_controls_in_set"] == 3])
    all_events = set(mf["event_id"].unique())
    excl_events = all_events - {"EV0306"}
    mspecs = [
        ("M01", "car_m1_p20", "inv_k", all_events),
        ("M02", "car_m1_p20", "equal", all_events),
        ("M03", "car_m1_p20", "inv_k", strict_events),
        ("M04", "car_m1_p20", "inv_k", excl_events),
        ("M05", "car_m1_p20_winsor", "inv_k", all_events),
        ("M06", "car_0_p10", "inv_k", all_events),
        ("M07", "car_0_p20", "inv_k", all_events),
        ("M08", "car_0_p60", "inv_k", all_events),
        ("M09", "car_m60_m11", "inv_k", all_events),
        ("M10", "car_m60_m11", "equal", all_events),
        ("M11", "lv_0_p20", "inv_k", all_events),
        ("M12", "lv_0_p20", "equal", all_events),
        ("M13", "lv_0_p20", "inv_k", strict_events),
        ("M14", "lv_0_p60", "inv_k", all_events),
        ("M15", "lt_0_p20", "inv_k", all_events),
        ("M16", "lt_0_p20", "equal", all_events),
        ("M17", "lt_0_p20", "inv_k", strict_events),
        ("M18", "lt_0_p60", "inv_k", all_events),
        ("M19", "car_0_p20", "inv_k", excl_events),
        ("M20", "car_0_p60", "inv_k", excl_events),
        ("M21", "car_m60_m11", "inv_k", excl_events),
        ("M22", "car_m60_m11_winsor", "inv_k", all_events),
    ]
    for eid, yvar, scheme, keep in mspecs:
        y, valid = Y[yvar]
        res = est_event(pm, y, valid, scheme, keep)
        tr = trow.loc[eid]
        close(f"C {eid} coef", res["coef"], tr["coef"], detail=yvar)
        close(f"C {eid} se", res["se"], tr["se"])
        close(f"C {eid} n_obs", res["n_obs"], tr["n_obs"], rtol=0, atol=0)
        close(f"C {eid} n_events", res["n_events"], tr["n_events"], rtol=0, atol=0)
        close(f"C {eid} n_controls", res["n_controls"], tr["n_controls"], rtol=0, atol=0)
        close(f"C {eid} n_symbols", res["n_symbols"], tr["n_symbols"], rtol=0, atol=0)
        # t = coef/se 自洽
        close(f"C {eid} t=coef/se", float(tr["coef"]) / float(tr["se"]), tr["t_stat"], rtol=1e-10)
        # p 与 t 分布一致性（正态近似，df 很大；仅作合理性检查）
        pn = normal_two_sided_p(float(tr["t_stat"]))
        chk(f"C {eid} p consistent(t,df≈正态)", abs(pn - float(tr["p_value"])) < 5e-3,
            f"p={tr['p_value']:.6g} p_norm={pn:.6g}")

    # ---------------- D. 事件研究系数（ar_inv_k） ----------------
    tr_ret = md[md["is_treated"] == 1].set_index(["event_id", "tau"])["ret"].sort_index()
    c_mean = md[md["is_treated"] == 0].groupby(["event_id", "tau"])["ret"].mean()
    ar = (tr_ret - c_mean.reindex(tr_ret.index)).rename("ar").reset_index()
    ar_piv = ar.pivot(index="event_id", columns="tau", values="ar")
    br = ar_piv.mean(axis=0)
    treat_map = mf.loc[mf["is_treated"] == 1].set_index("event_id")["treated_symbol"]
    cl = ar_piv.index.map(treat_map)
    centered = ar_piv.sub(ar_piv.mean(axis=0), axis=1)
    s_g = centered.groupby(cl).sum() / len(ar_piv)  # G × tau
    G = s_g.shape[0]
    Nref = 1278
    c_ev = (G / (G - 1.0)) * ((Nref - 1.0) / (Nref - 2.0))
    dS = s_g.sub(s_g[-1], axis=0)
    se_norm = np.sqrt(c_ev * (dS * dS).sum(axis=0))
    se_raw = np.sqrt(c_ev * (s_g * s_g).sum(axis=0))
    coef_norm = br - br.loc[-1]
    cs = coefs[coefs["spec"] == "ar_inv_k"].set_index("rel_day")
    for tau in [-60, -30, -11, -5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 60]:
        close(f"D ar_mean tau={tau}", br.loc[tau], cs.loc[tau, "ar_mean"], rtol=1e-9, atol=1e-12)
        close(f"D ar_mean_se tau={tau}", se_raw.loc[tau], cs.loc[tau, "ar_mean_se"], rtol=1e-8, atol=1e-10)
        close(f"D coef tau={tau}", coef_norm.loc[tau], cs.loc[tau, "coef"], rtol=1e-9, atol=1e-12)
        close(f"D se tau={tau}", se_norm.loc[tau], cs.loc[tau, "se"], rtol=1e-8, atol=1e-10)
    # 全 121 个 tau 的最大差异
    d1 = np.max(np.abs(br.to_numpy() - cs["ar_mean"].to_numpy()))
    d2 = np.max(np.abs(se_raw.to_numpy() - cs["ar_mean_se"].to_numpy()))
    d3 = np.max(np.abs(coef_norm.to_numpy() - cs["coef"].to_numpy()))
    d4 = np.max(np.abs(se_norm.to_numpy() - cs["se"].to_numpy()))
    chk("D1 all tau max|ar_mean diff|<1e-10", d1 < 1e-10, f"{d1:.3e}")
    chk("D2 all tau max|ar_mean_se diff|<1e-9", d2 < 1e-9, f"{d2:.3e}")
    chk("D3 all tau max|coef diff|<1e-10", d3 < 1e-10, f"{d3:.3e}")
    chk("D4 all tau max|se diff|<1e-9", d4 < 1e-9, f"{d4:.3e}")
    chk("D5 reference row coef=0,se=0", float(cs.loc[-1, "coef"]) == 0.0 and float(cs.loc[-1, "se"]) == 0.0)
    chk("D6 event_study rows = 5 specs × 121", len(coefs) == 605, str(len(coefs)))

    # ---------------- E. 双向 FE DID 全部面板行 ----------------
    # 事件集合与主脚本一致
    table_d = table[table["method"] == "did_fe"]
    ev_ids_arr = sorted(mf["event_id"].unique())
    k_of_event = mf[mf["is_treated"] == 1].set_index("event_id")["n_controls_in_set"]

    def panel_ind(eid, outcome_col, lo, hi, scheme, keep, cluster_col, base_flag=None):
        d = md[(md["tau"] >= lo) & (md["tau"] <= hi) & (md["event_id"].isin(keep))].copy()
        # pair 级有效性（与主脚本一致：treated 无效 → 整事件剔除；对照无效 → 剔除该对照
        # 并把它从 k_valid 中扣除）
        pmeta = pm.loc[pm["event_id"].isin(keep), ["event_id", "is_treated"]].copy()
        if base_flag is None:
            pmeta["ok"] = True
        else:
            pmeta["ok"] = pm.loc[pmeta.index, base_flag].fillna(False).astype(bool)
        tr_ok_events = set(pmeta.loc[(pmeta["is_treated"] == 1) & pmeta["ok"], "event_id"])
        kv = pmeta.loc[(pmeta["is_treated"] == 0) & pmeta["ok"]].groupby("event_id").size()
        d["pair_ok"] = pmeta["ok"].reindex(d["pair_row"]).to_numpy(dtype=bool)
        d["ev_treated_ok"] = d["event_id"].isin(tr_ok_events).to_numpy()
        d["k_valid"] = d["event_id"].map(kv).fillna(0).to_numpy(dtype=float)
        is_t = d["is_treated"].to_numpy() == 1
        inc = np.where(
            is_t,
            d["pair_ok"].to_numpy() & d["ev_treated_ok"].to_numpy(),
            d["pair_ok"].to_numpy() & d["ev_treated_ok"].to_numpy() & (d["k_valid"].to_numpy() > 0),
        )
        if scheme == "inv_k":
            w = np.where(is_t, 1.0, 1.0 / np.maximum(d["k_valid"].to_numpy(), 1.0))
        else:
            w = np.ones(len(d))
        y = d[outcome_col].to_numpy(dtype=float)
        keep_rows = inc & np.isfinite(y)
        d = d[keep_rows].copy()
        y = y[keep_rows]
        w = w[keep_rows]
        x = ((d["is_treated"].to_numpy() == 1) & (d["tau"].to_numpy() >= 0)).astype(float)
        cl = d[cluster_col].to_numpy()
        res = schur_twoway(y, x, w, d["symbol"].to_numpy(), d["date"].to_numpy(), cl)
        res["n_events"] = int(len(np.unique(d.loc[d["is_treated"] == 1, "event_id"])))
        res["n_controls"] = int(d.loc[d["is_treated"] == 0, "pair_row"].nunique())
        # date FE 水平数（用于核对 K）
        res["n_date_fe"] = int(pd.factorize(d["date"], sort=True)[1].size)
        res["n_stock_fe"] = int(pd.factorize(d["symbol"], sort=True)[1].size)
        return res

    all_keep = set(ev_ids_arr)
    strict_keep = set(k_of_event[k_of_event == 3].index)
    excl_keep = all_keep - {"EV0306"}
    dspecs = [
        ("D01", "ret", -1, 20, "inv_k", all_keep, "treated_symbol", None),
        ("D02", "ret", -1, 20, "equal", all_keep, "treated_symbol", None),
        ("D03", "ret", -10, 20, "inv_k", all_keep, "treated_symbol", None),
        ("D04", "ret", -1, 10, "inv_k", all_keep, "treated_symbol", None),
        ("D05", "ret", -1, 60, "inv_k", all_keep, "treated_symbol", None),
        ("D06", "ret", -1, 20, "inv_k", strict_keep, "treated_symbol", None),
        ("D07", "ret", -1, 20, "inv_k", excl_keep, "treated_symbol", None),
        ("D08", "ret_w", -1, 20, "inv_k", all_keep, "treated_symbol", None),
        ("D09", "ret", -1, 20, "inv_k", all_keep, "symbol", None),
        ("D10", "lv_w", -60, 20, "inv_k", all_keep, "treated_symbol", "vol_base_ok"),
        ("D11", "lv_w", -60, 20, "equal", all_keep, "treated_symbol", "vol_base_ok"),
        ("D12", "lv_w", -60, 60, "inv_k", all_keep, "treated_symbol", "vol_base_ok"),
        ("D13", "lv_w", -60, 20, "inv_k", strict_keep, "treated_symbol", "vol_base_ok"),
        ("D14", "lt_w", -60, 20, "inv_k", all_keep, "treated_symbol", "to_base_ok"),
        ("D15", "lt_w", -60, 20, "equal", all_keep, "treated_symbol", "to_base_ok"),
        ("D16", "lt_w", -60, 60, "inv_k", all_keep, "treated_symbol", "to_base_ok"),
        ("D17", "lt_w", -60, 20, "inv_k", strict_keep, "treated_symbol", "to_base_ok"),
        ("D18", "ret", -20, 20, "inv_k", all_keep, "treated_symbol", None),
        ("D19", "ret", -60, 60, "inv_k", all_keep, "treated_symbol", None),
        ("D20", "ret", -60, 20, "inv_k", all_keep, "treated_symbol", None),
    ]
    for eid, col, lo, hi, scheme, keep, clcol, baseflag in dspecs:
        res = panel_ind(eid, col, lo, hi, scheme, keep, clcol, baseflag)
        tr = trow.loc[eid]
        close(f"E {eid} coef", res["coef"], tr["coef"], rtol=1e-7, atol=1e-10)
        close(f"E {eid} se", res["se"], tr["se"], rtol=1e-7, atol=1e-9)
        close(f"E {eid} n_obs", res["n_obs"], tr["n_obs"], rtol=0, atol=0)
        close(f"E {eid} n_events", res["n_events"], tr["n_events"], rtol=0, atol=0)
        close(f"E {eid} n_controls", res["n_controls"], tr["n_controls"], rtol=0, atol=0)
        close(f"E {eid} n_symbols", res["n_symbols"], tr["n_symbols"], rtol=0, atol=0)
        chk(f"E {eid} n_stock_fe", res["n_stock_fe"] == int(tr["n_stock_fe"]),
            f"{res['n_stock_fe']} vs {tr['n_stock_fe']}")
        chk(f"E {eid} n_date_fe", res["n_date_fe"] == int(tr["n_date_fe"]),
            f"{res['n_date_fe']} vs {tr['n_date_fe']}")
        close(f"E {eid} t=coef/se", float(tr["coef"]) / float(tr["se"]), tr["t_stat"], rtol=1e-10)
        pn = normal_two_sided_p(float(tr["t_stat"]))
        chk(f"E {eid} p consistent(t,df≈正态)", abs(pn - float(tr["p_value"])) < 5e-3,
            f"p={tr['p_value']:.6g} p_norm={pn:.6g}")

    # ---------------- F. 输出结构 ----------------
    chk("F1 JSON has exactly 7 fields",
        set(R.keys()) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"},
        str(set(R.keys())))
    M = R["metrics"]
    for key in ["att_car_20", "t_stat", "p_value", "n_events", "n_controls", "n_symbols"]:
        chk(f"F2 metrics has {key}", key in M and isinstance(M[key], (int, float)))
    chk("F3 att_car_20 == M01 coef", abs(M["att_car_20"] - float(trow.loc["M01", "coef"])) < 1e-12)
    chk("F4 t_stat == M01 t", abs(M["t_stat"] - float(trow.loc["M01", "t_stat"])) < 1e-9)
    chk("F5 p_value == M01 p", abs(M["p_value"] - float(trow.loc["M01", "p_value"])) <= 1e-12 + 1e-12 * abs(M["p_value"]))
    chk("F6 n_events/n_controls/n_symbols = 355/923/341",
        (M["n_events"], M["n_controls"], M["n_symbols"]) == (355, 923, 341))
    risk_text = " ".join([r.get("title", "") + r.get("description", "") for r in R["risk"]])
    for kw in ["ST", "停牌", "退市", "复用", "平行趋势"]:
        chk(f"F7 risk mentions {kw}", kw in risk_text)
    raw = (outdir / "did_results.json").read_text(encoding="utf-8")
    def _reject_const(x):
        raise ValueError(f"non-finite JSON constant: {x}")
    try:
        json.loads(raw, parse_constant=_reject_const)
        chk("F8 JSON text has no NaN/Infinity numeric constants", True)
    except ValueError as exc:
        chk("F8 JSON text has no NaN/Infinity numeric constants", False, str(exc))
    # 递归检查 JSON 数值有限
    def walk(o, path=""):
        bad = []
        if isinstance(o, dict):
            for k, v in o.items():
                bad += walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                bad += walk(v, f"{path}[{i}]")
        elif isinstance(o, float) and not math.isfinite(o):
            bad.append(path)
        return bad
    chk("F9 JSON all floats finite", len(walk(R)) == 0, str(walk(R)[:5]))
    # CSV 关键列
    for fname, df, cols in [
        ("did_results_table.csv", table, ["coef", "se", "t_stat", "p_value", "n_events", "n_symbols", "n_obs"]),
        ("car_by_event.csv", car_event, ["car_m60_m11", "car_m1_p20", "car_0_p10", "car_0_p20", "car_0_p60"]),
        ("event_study_coefs.csv", coefs, ["ar_mean", "ar_mean_se", "coef", "se", "t_stat", "p_value"]),
    ]:
        val = df[cols].to_numpy(dtype=float)
        chk(f"F10 {fname} key cols finite (no NaN/inf)", np.isfinite(val).all(),
            f"n_bad={int((~np.isfinite(val)).sum())}")
    chk("F11 did_results_table rows = 42 (22 M + 20 D)", len(table) == 42, str(len(table)))
    chk("F12 car_by_event rows = 355", len(car_event) == 355, str(len(car_event)))
    chk("F13 event_study_coefs rows = 605", len(coefs) == 605, str(len(coefs)))
    chk("F14 event_study_coefs specs", set(coefs["spec"]) == {
        "ar_inv_k", "ar_equal", "ar_inv_k_winsor", "ar_inv_k_strict1to3", "ar_inv_k_excl_extreme"},
        str(set(coefs["spec"])))
    chk("F15 AI JSON fields non-empty strings", bool(R["agent"]) and bool(R["as_of"]) and len(R["conclusion"]) > 100)
    # winsor bounds 一致性
    wb = R["params"]["winsorization"]["bounds"]
    for key in ["ret", "log_vol", "log_turn"]:
        for i in (0, 1):
            close(f"F16 winsor bound {key}[{i}]", bounds[key][i], wb[key][i], rtol=1e-8, atol=1e-12)
    # parallel_trend_summary.csv
    pt_path = outdir / "parallel_trend_summary.csv"
    chk("F17 parallel_trend_summary.csv exists", pt_path.exists())
    if pt_path.exists():
        pt = pd.read_csv(pt_path)
        chk("F18 parallel_trend_summary rows >= 30", len(pt) >= 30, str(len(pt)))
        ptv = pt.set_index("item")["value"]
        close("F19 pt pre_car == metrics car_m60_m11_pre",
              float(ptv["pre_car_m60_m11_coef"]),
              R["metrics"]["car_windows"]["car_m60_m11_pre"]["coef"])
        close("F20 pt wald == metrics wald",
              float(ptv["wald_chi2"]), R["metrics"]["event_study"]["parallel_trend_joint_wald"]["wald_chi2"])
        close("F21 pt implied_car_m1_to_20 == metrics",
              float(ptv["implied_car_m1_to_20"]), R["metrics"]["event_study"]["implied_car_m1_to_20"])

    # ---------------- G. 平行趋势 / 其他数值自检 ----------------
    es = M["event_study"]
    chk("G1 pre n_days=50", int(es["pre"]["n_days"]) == 50)
    chk("G2 wald df=50", int(es["parallel_trend_joint_wald"]["df"]) == 50)
    w = es["parallel_trend_joint_wald"]
    chk("G3 wald p in (0,1) & finite", 0 <= w["p_value"] <= 1)
    # 主 ATT 与事件研究隐含 CAR 一致性（差异仅来自缺失日处理）
    implied = es["implied_car_m1_to_20"]
    chk("G4 implied CAR[-1,+20] ≈ M01 (|diff|<0.01)",
        abs(implied - M["att_car_20"]) < 0.01, f"diff={implied - M['att_car_20']:.6f}")
    # 复制风险：对照复用数
    reuse = int((~mf.loc[mf["is_treated"] == 0].duplicated(subset=["symbol", "event_id"]) == False).sum())
    chk("G5 control duplicates within event = 0",
        int(mf.loc[mf["is_treated"] == 0].duplicated(subset=["symbol", "event_id"]).sum()) == 0)
    ctrl_reuse = mf.loc[mf["is_treated"] == 0].groupby("symbol")["event_id"].nunique()
    chk("G6 control reuse exists (max events per control > 1)", ctrl_reuse.max() > 1,
        f"max={ctrl_reuse.max()} n_controls_used>1={(ctrl_reuse > 1).sum()}")

    # ---------------- 汇总 ----------------
    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\n[verify_did] checks={len(CHECKS)} passed={len(CHECKS) - n_fail} failed={n_fail}")
    if n_fail:
        print("FAILED:")
        for name, ok, detail in CHECKS:
            if not ok:
                print(" -", name, "|", detail)
        sys.exit(1)
    print("[verify_did] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
