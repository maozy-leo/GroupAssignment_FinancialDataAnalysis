#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t20：“仍 ST 对照”样本（t21 V4，matched_exit_st_bal.csv）的摘帽估计与对比。

只新增 e_analysis/results/exit_st_* 文件并追加 e_analysis/reports/E_报告_摘帽.md 章节；不改 t15/t16/t17/t18 结果、
agents/、market.duckdb。复用 did_estimate.py 只读核心（compile/exec，不写 __pycache__）。
输出：exit_st_results.json（agent=st_exit_study_st_control）、exit_st_table.csv、
exit_st_car_by_event.csv、exit_st_event_study_coefs.csv、exit_st_compare.csv。
"""
from __future__ import annotations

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
DB = HERE.parents[3] / "market.duckdb"
EVENTS = DATA_DIR / "events_exit.csv"
MF_ST = DATA_DIR / "matched_exit_st_bal.csv"
MF_MAIN = DATA_DIR / "matched_exit.csv"
PSM_ST_BAL = DATA_DIR / "psm_exit_st_bal_summary.json"
PSM_ST = DATA_DIR / "psm_exit_st_summary.json"
EXIT_RESULTS = RESULTS_DIR / "exit_results.json"
DID_RESULTS = RESULTS_DIR / "did_results.json"
PRE = (-60, -11)
KEY_WINDOWS = [(-1, 20), (-1, 10), (-5, 20), (0, 10), (0, 20), (-10, 20), (-60, 60)]
TAUS = np.arange(-60, 61, dtype=int)
REF = int(np.where(TAUS == -1)[0][0])
D0 = int(np.where(TAUS == 0)[0][0])


def load_did():
    src = (HERE / "did_estimate.py").read_text(encoding="utf-8")
    mod = types.ModuleType("_exit_st_did")
    mod.__file__ = str(HERE / "did_estimate.py")
    exec(compile(src, str(HERE / "did_estimate.py"), "exec"), mod.__dict__)
    return mod


def pct(x, d=3):
    return f"{x * 100:+.{d}f}%"


def daily_stats(R, pair, is_t, taus):
    """Raw mean AR (inv_k) + treated-symbol cluster influence (same definition as did_estimate)."""
    E = int(pair["event_code"].max()) + 1
    T = R.shape[1]
    k = pair["k"].to_numpy(dtype=float)
    ev = pair["event_code"].to_numpy()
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
    codes, u = pd.factorize(pair.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy(), sort=True)
    G = len(u)
    s = np.zeros((G, T))
    np.add.at(s, codes, centered)
    s = s / np.maximum(Ntau, 1)
    k_ev = pair.loc[is_t].set_index("event_code")["k"].reindex(range(E)).to_numpy(dtype=float)
    n_ref = float(np.sum(1.0 + k_ev))
    c = (G / (G - 1.0)) * ((n_ref - 1.0) / (n_ref - 2.0))
    return beta, s, c, G


def series_stats(beta, s, c, G, taus, de):
    ref = int(np.where(taus == -1)[0][0])
    se_raw = np.sqrt(c * (s * s).sum(axis=0))
    t_raw = np.divide(beta, se_raw, out=np.zeros_like(beta), where=se_raw > 0)
    p_raw = np.array([de.t_two_sided_p(float(x), G - 1) if np.isfinite(x) else 1.0 for x in t_raw])
    dcoef = beta - beta[ref]
    dS = s - s[:, [ref]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tstat = np.divide(dcoef, se, out=np.zeros_like(dcoef), where=se > 0)
    pval = np.array([de.t_two_sided_p(float(x), G - 1) if np.isfinite(x) else 1.0 for x in tstat])
    crit = de.t_crit_two_sided(0.05, G - 1)
    return {"beta": beta, "se_raw": se_raw, "t_raw": t_raw, "p_raw": p_raw,
            "coef": dcoef, "se": se, "t": tstat, "p": pval,
            "ci95_low": dcoef - crit * se, "ci95_high": dcoef + crit * se}


def wald_test(beta, s, c, taus, lo, hi, de, level=False):
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    if level:
        b = beta[idx]
        S = s[:, idx]
    else:
        ref = int(np.where(taus == -1)[0][0])
        b = (beta - beta[ref])[idx]
        S = (s - s[:, [ref]])[:, idx]
    V = c * (S.T @ S)
    try:
        w = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        w = float(b @ np.linalg.pinv(V) @ b)
    return w, len(idx), float(de.chi2_sf(w, len(idx)))


def near_stats(beta, s, c, G, taus, lo=-10, hi=-2):
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    mean = float(beta[idx].mean())
    sg = s[:, idx].sum(axis=1) / len(idx)
    se = math.sqrt(c * float((sg * sg).sum()))
    t = mean / se if se > 0 else float("nan")
    return mean, se, t


def event_day_flags(mf):
    tr = mf[mf["is_treated"] == 1][["event_id", "event_date", "treated_symbol"]].copy()
    tr["event_date"] = pd.to_datetime(tr["event_date"])
    tr["d"] = tr["event_date"].dt.strftime("%Y-%m-%d")
    syms = sorted(tr["treated_symbol"].unique())
    con = duckdb.connect(str(DB), read_only=True)
    try:
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            "SELECT symbol,date,high,low,adj_close,tradable FROM prices WHERE symbol IN (SELECT symbol FROM symdf) ORDER BY symbol,date"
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
    de = load_did()
    mf = pd.read_csv(MF_ST)
    mf["event_date"] = pd.to_datetime(mf["event_date"])
    ev = pd.read_csv(EVENTS)
    with open(PSM_ST_BAL, encoding="utf-8") as fh:
        psm_bal = json.load(fh)
    with open(PSM_ST, encoding="utf-8") as fh:
        psm_st = json.load(fh)
    with open(EXIT_RESULTS, encoding="utf-8") as fh:
        main_res = json.load(fh)
    with open(DID_RESULTS, encoding="utf-8") as fh:
        enter_res = json.load(fh)
    selected = psm_bal["selected"]
    bal = selected["balance_metrics"]
    counts = selected["counts"]
    if not bal.get("all_abs_smd_after_lt_0.1"):
        raise SystemExit("t21 selected variant did not achieve SMD<0.1; per task fall back to t19 strict required")
    print(f"[sample] events={counts['n_events_matched']} controls={counts['n_control_rows']} rows={counts['n_matched_rows_total']} "
          f"k={counts['k_distribution']} SMD_after_max={bal['max_abs_smd_after']:.6f}")

    data = de.load_data(DB, MF_ST)
    pair = data["pair"]
    R = data["R"]
    is_t = data["is_t"]
    E = int(data["E"])
    G = int(data["G"])
    n_events = E
    n_controls = int((~is_t).sum())
    n_obs = int(len(pair))
    n_control_symbols = int(pair.loc[~is_t, "symbol"].nunique())
    n_treated_symbols = int(pair.loc[is_t, "treated_symbol"].nunique())
    universe = sorted(set(mf["symbol"].astype(str)) | set(mf["treated_symbol"].astype(str)))

    def win_fit(lo, hi, scheme="inv_k", em=None):
        y, cnt = de.win_sum(R, lo, hi)
        return de.fit_event_level(pair, y, cnt >= 1, scheme, event_mask=em)

    def did_fit(lo=-1, hi=20, scheme="inv_k", em=None):
        em = np.ones(E, dtype=bool) if em is None else em
        panel = de.build_long_panel(data, R, np.ones(len(pair), dtype=bool), scheme, lo, hi, em, "treated_symbol")
        fit = dict(de.fit_panel_fe(panel["y"], panel["x"], panel["w"], panel["stock"], panel["n_stock"],
                                   panel["date"], panel["n_date"], panel["cluster"], panel["G"]))
        fit["n_events"] = int(panel["n_events"])
        fit["n_controls"] = int(panel["n_control_units"])
        return fit

    att = {w: win_fit(*w, "inv_k") for w in KEY_WINDOWS}
    att_eq = {w: win_fit(*w, "equal") for w in KEY_WINDOWS}
    pre = win_fit(*PRE, "inv_k")
    pre_eq = win_fit(*PRE, "equal")
    did = did_fit(-1, 20, "inv_k")
    did_eq = did_fit(-1, 20, "equal")
    lv = de.fit_event_level(pair, *((lambda y: (y, data["base_ok_vol"] & np.isfinite(y)))(de.win_mean(data["LV"], 0, 20)[0])), "inv_k")
    lt = de.fit_event_level(pair, *((lambda y: (y, data["base_ok_to"] & np.isfinite(y)))(de.win_mean(data["LT"], 0, 20)[0])), "inv_k")
    lv_eq = de.fit_event_level(pair, *((lambda y: (y, data["base_ok_vol"] & np.isfinite(y)))(de.win_mean(data["LV"], 0, 20)[0])), "equal")
    lt_eq = de.fit_event_level(pair, *((lambda y: (y, data["base_ok_to"] & np.isfinite(y)))(de.win_mean(data["LT"], 0, 20)[0])), "equal")

    # event study (normalized) + raw diagnostics
    es_df, es_info = de.event_study_one(data, R, "inv_k", np.ones(E, dtype=bool), "ar_inv_k")
    w_norm_core = de.parallel_trend_wald(es_info)
    beta, s, c, Gs = daily_stats(R, pair, is_t, TAUS)
    ser = series_stats(beta, s, c, Gs, TAUS, de)
    w_norm = wald_test(beta, s, c, TAUS, PRE[0], PRE[1], de, level=False)
    w_raw = wald_test(beta, s, c, TAUS, PRE[0], PRE[1], de, level=True)
    if abs(w_norm[0] - w_norm_core["wald_chi2"]) > 1e-5:
        raise AssertionError(f"normalized Wald mismatch vs did_estimate: {w_norm[0]} vs {w_norm_core['wald_chi2']}")
    near_mean, near_se, near_t = near_stats(beta, s, c, Gs, TAUS)
    ar_ref = float(beta[REF]); ar_ref_se = float(ser["se_raw"][REF]); ar_ref_t = float(ser["t_raw"][REF]); ar_ref_p = float(ser["p_raw"][REF])
    d0 = D0
    day0 = {"ar_mean": float(beta[d0]), "ar_se": float(ser["se_raw"][d0]), "ar_t": float(ser["t_raw"][d0]), "ar_p": float(ser["p_raw"][d0]),
            "coef": float(ser["coef"][d0]), "se": float(ser["se"][d0]), "t": float(ser["t"][d0]), "p": float(ser["p"][d0])}
    es_df.to_csv(RESULTS_DIR / "exit_st_event_study_coefs.csv", index=False, encoding="utf-8", lineterminator="\n")

    # event-day flags
    xflags = event_day_flags(mf)
    n_oneprice = int(xflags["one_price"].sum())
    n_extreme = int(xflags["extreme"].sum())
    n_missing = int((~np.isfinite(R)).sum())

    # T-1 / T suspension facts
    n_t1_susp = int((data["TRD"][is_t, de.TIDX[-1]] == 0).sum())
    n_t0 = int((data["TRD"][is_t, de.TIDX[0]] == 1).sum())
    n_t2 = int((data["TRD"][is_t, de.TIDX[-2]] == 1).sum())

    # overlap / same-event sensitivity: main non-ST control restricted to events common with still-ST sample
    mf_main = pd.read_csv(MF_MAIN)
    mf_main["event_date"] = pd.to_datetime(mf_main["event_date"])
    main_data = de.load_data(DB, MF_MAIN)
    main_ids = set(mf_main.loc[mf_main["is_treated"] == 1, "event_id"].astype(str))
    still_ids = set(mf.loc[mf["is_treated"] == 1, "event_id"].astype(str))
    overlap_ids = sorted(still_ids & main_ids)
    mask_st = data["ev_attr"]["event_id"].astype(str).isin(overlap_ids).to_numpy()
    mask_main = main_data["ev_attr"]["event_id"].astype(str).isin(overlap_ids).to_numpy()
    y_st, c_st = de.win_sum(R, -1, 20)
    ov_st_att = de.fit_event_level(pair, y_st, c_st >= 1, "inv_k", event_mask=mask_st)
    yp_st, cp_st = de.win_sum(R, PRE[0], PRE[1])
    ov_st_pre = de.fit_event_level(pair, yp_st, cp_st >= 1, "inv_k", event_mask=mask_st)
    ov_st_did = did_fit(-1, 20, "inv_k", mask_st)
    y_m, c_m = de.win_sum(main_data["R"], -1, 20)
    ov_main_att = de.fit_event_level(main_data["pair"], y_m, c_m >= 1, "inv_k", event_mask=mask_main)
    yp_m, cp_m = de.win_sum(main_data["R"], PRE[0], PRE[1])
    ov_main_pre = de.fit_event_level(main_data["pair"], yp_m, cp_m >= 1, "inv_k", event_mask=mask_main)
    ov_main_did = did_fit_main = de.build_long_panel(main_data, main_data["R"], np.ones(len(main_data["pair"]), dtype=bool), "inv_k", -1, 20, mask_main, "treated_symbol")
    ov_main_did = de.fit_panel_fe(ov_main_did["y"], ov_main_did["x"], ov_main_did["w"], ov_main_did["stock"], ov_main_did["n_stock"],
                                  ov_main_did["date"], ov_main_did["n_date"], ov_main_did["cluster"], ov_main_did["G"])
    print(f"[overlap] common events={len(overlap_ids)}; still ATT={ov_st_att['coef']:.6f} ({ov_st_att['p_value']:.3f}); "
          f"main ATT={ov_main_att['coef']:.6f} ({ov_main_att['p_value']:.3f})")

    # event-level CAR table
    t_row = np.zeros(E, dtype=int)
    t_row[pair.loc[is_t, "event_code"].to_numpy()] = np.where(is_t)[0]
    y_main, _ = de.win_sum(R, -1, 20)
    y_pre, _ = de.win_sum(R, PRE[0], PRE[1])
    ev_car = np.full(E, np.nan)
    ev_pre = np.full(E, np.nan)
    ev_ctrl = []
    for e in range(E):
        idx = np.where(pair["event_code"].to_numpy() == e)[0]
        ti = idx[is_t[idx]][0]
        ci = idx[~is_t[idx]][0]
        ev_ctrl.append(str(pair.iloc[ci]["symbol"]))
        ok = np.isfinite(y_main[ci])
        if np.isfinite(y_main[ti]) and ok:
            ev_car[e] = y_main[ti] - y_main[ci]
        okp = np.isfinite(y_pre[ci])
        if np.isfinite(y_pre[ti]) and okp:
            ev_pre[e] = y_pre[ti] - y_pre[ci]
    ev_attr = data["ev_attr"]
    car_ev = pd.DataFrame({
        "event_id": ev_attr["event_id"].astype(str).to_numpy(),
        "event_date": pd.to_datetime(ev_attr["event_date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "year": ev_attr["year"].astype(int).to_numpy(),
        "industry": ev_attr["industry"].to_numpy(),
        "treated_symbol": ev_attr["treated_symbol"].astype(str).to_numpy(),
        "control_symbol": ev_ctrl,
        "k": ev_attr["k"].astype(int).to_numpy(),
        "car_m1_p20": ev_car, "pre_car_m60_m11": ev_pre,
        "ret_day0": R[t_row, de.TIDX[0]],
        "one_price_limit_T": xflags.set_index("event_id").reindex(ev_attr["event_id"].astype(str))["one_price"].fillna(False).astype(int).to_numpy(),
        "extreme_T_15": xflags.set_index("event_id").reindex(ev_attr["event_id"].astype(str))["extreme"].fillna(False).astype(int).to_numpy(),
    })
    car_ev.to_csv(RESULTS_DIR / "exit_st_car_by_event.csv", index=False, encoding="utf-8", lineterminator="\n")

    # metrics
    m_att = att[(-1, 20)]
    m_eq = att_eq[(-1, 20)]
    metrics = {
        "att_car_20": float(m_att["coef"]), "att_car_20_se": float(m_att["se"]),
        "att_car_20_t": float(m_att["t_stat"]), "att_car_20_p": float(m_att["p_value"]),
        "t_stat": float(m_att["t_stat"]), "p_value": float(m_att["p_value"]),
        "ci95_low": float(m_att["ci95_low"]), "ci95_high": float(m_att["ci95_high"]),
        "n_events": int(m_att["n_events"]), "n_controls": int(m_att["n_controls"]),
        "n_symbols": int(m_att["n_symbols"]), "n_obs": int(m_att["n_obs"]),
        "att_car_20_equal": float(m_eq["coef"]), "att_car_20_equal_se": float(m_eq["se"]),
        "att_car_20_equal_t": float(m_eq["t_stat"]), "att_car_20_equal_p": float(m_eq["p_value"]),
        "att_car_20_equal_weight": float(m_eq["coef"]),
        "att_car_m1_p20": float(m_att["coef"]), "att_car_m1_p20_se": float(m_att["se"]),
        "att_car_m1_p20_t": float(m_att["t_stat"]), "att_car_m1_p20_p": float(m_att["p_value"]),
        "att_car_m1_p20_equal": float(m_eq["coef"]), "att_car_m1_p20_equal_se": float(m_eq["se"]),
        "att_car_m1_p20_equal_t": float(m_eq["t_stat"]), "att_car_m1_p20_equal_p": float(m_eq["p_value"]),
        "pre_car_m60_m11": float(pre["coef"]), "pre_car_m60_m11_se": float(pre["se"]),
        "pre_car_m60_m11_t": float(pre["t_stat"]), "pre_car_m60_m11_p": float(pre["p_value"]),
        "pre_car_m60_m11_equal": float(pre_eq["coef"]), "pre_car_m60_m11_equal_se": float(pre_eq["se"]),
        "pre_car_m60_m11_equal_t": float(pre_eq["t_stat"]), "pre_car_m60_m11_equal_p": float(pre_eq["p_value"]),
        "pre_wald_chi2": float(w_norm_core["wald_chi2"]), "pre_wald_df": int(w_norm_core["df"]),
        "pre_wald_p": float(w_norm_core["p_value"]),
        "pre_wald_equal_chi2": float(w_norm_core["wald_chi2"]), "pre_wald_equal_p": float(w_norm_core["p_value"]),
        "pre_wald_raw_chi2": float(w_raw[0]), "pre_wald_raw_p": float(w_raw[2]),
        "pre_wald_raw_equal_chi2": float(w_raw[0]), "pre_wald_raw_equal_p": float(w_raw[2]),
        "ar_at_reference_day": ar_ref, "ar_at_reference_day_se": ar_ref_se,
        "ar_at_reference_day_t": ar_ref_t, "ar_at_reference_day_p": ar_ref_p,
        "ar_at_reference_day_equal": ar_ref,
        "control_mean_return_T_minus_1": -ar_ref,
        "near_pre_mean_ar": near_mean, "near_pre_mean_ar_se": near_se,
        "near_pre_mean_ar_t": near_t, "near_pre_mean_ar_equal": near_mean,
        "did_coef": float(did["coef"]), "did_se": float(did["se"]), "did_t": float(did["t_stat"]),
        "did_p": float(did["p_value"]), "did_ci95_low": float(did["ci95_low"]), "did_ci95_high": float(did["ci95_high"]),
        "did_n_obs": int(did["n_obs"]), "did_n_events": int(did["n_events"]),
        "did_n_controls": int(did["n_controls"]), "did_n_symbols": int(did["n_symbols"]),
        "did_coef_equal": float(did_eq["coef"]), "did_se_equal": float(did_eq["se"]),
        "did_t_equal": float(did_eq["t_stat"]), "did_p_equal": float(did_eq["p_value"]),
        "did_n_obs_equal": int(did_eq["n_obs"]),
        "log_vol_0_p20_inv_k": float(lv["coef"]), "log_vol_0_p20_inv_k_se": float(lv["se"]),
        "log_vol_0_p20_inv_k_t": float(lv["t_stat"]), "log_vol_0_p20_inv_k_p": float(lv["p_value"]),
        "log_vol_0_p20_inv_k_n_events": int(lv["n_events"]),
        "log_vol_0_p20_equal": float(lv_eq["coef"]), "log_vol_0_p20_equal_se": float(lv_eq["se"]),
        "log_turn_0_p20_inv_k": float(lt["coef"]), "log_turn_0_p20_inv_k_se": float(lt["se"]),
        "log_turn_0_p20_inv_k_t": float(lt["t_stat"]), "log_turn_0_p20_inv_k_p": float(lt["p_value"]),
        "log_turn_0_p20_inv_k_n_events": int(lt["n_events"]),
        "log_turn_0_p20_equal": float(lt_eq["coef"]), "log_turn_0_p20_equal_se": float(lt_eq["se"]),
        "abnormal_log_volume": float(lv["coef"]), "abnormal_log_volume_se": float(lv["se"]),
        "abnormal_log_volume_t": float(lv["t_stat"]), "abnormal_log_volume_p": float(lv["p_value"]),
        "abnormal_log_turnover": float(lt["coef"]), "abnormal_log_turnover_se": float(lt["se"]),
        "abnormal_log_turnover_t": float(lt["t_stat"]), "abnormal_log_turnover_p": float(lt["p_value"]),
        "event_day_ar_mean": day0["ar_mean"], "event_day_ar_se": day0["ar_se"],
        "event_day_ar_t": day0["ar_t"], "event_day_ar_p": day0["ar_p"],
        "event_day_coef": day0["coef"], "event_day_coef_se": day0["se"],
        "event_day_coef_t": day0["t"], "event_day_coef_p": day0["p"],
        "n_events_t_minus_1_suspended": n_t1_susp, "n_events_t_tradable": n_t0,
        "n_events_t_minus_2_tradable": n_t2,
        "n_control_symbols": n_control_symbols, "n_unique_symbols": len(universe),
        "n_industries": int(pair["industry"].nunique()), "n_event_dates": int(pd.to_datetime(ev_attr["event_date"]).nunique()),
        "n_oneprice_limit_T": n_oneprice, "n_extreme_T_15": n_extreme,
        "n_missing_return_cells": n_missing,
        "n_k1_events": int((pair.loc[is_t, "k"] == 1).sum()),
        "n_k2_events": int((pair.loc[is_t, "k"] == 2).sum()),
        "n_k3_events": int((pair.loc[is_t, "k"] == 3).sum()),
        "n_events_file": int(len(ev)), "n_unmatched": int(len(ev) - E),
        "match_rate": float(E / len(ev)) if len(ev) else float("nan"),
        "max_abs_smd_before": float(bal["max_abs_smd_before"]), "max_abs_smd_after": float(bal["max_abs_smd_after"]),
        "overlap_events_common": int(len(overlap_ids)),
        "att_car_20_still_same_events": float(ov_st_att["coef"]),
        "att_car_20_main_same_events": float(ov_main_att["coef"]),
        "att_car_20_main_same_events_se": float(ov_main_att["se"]),
        "att_car_20_still_same_events_se": float(ov_st_att["se"]),
        "did_coef_still_same_events": float(ov_st_did["coef"]),
        "did_coef_main_same_events": float(ov_main_did["coef"]),
    }
    for lo, hi in KEY_WINDOWS:
        tag = "m1_p20" if (lo, hi) == (-1, 20) else f"m{abs(lo)}_{hi}" if lo < 0 else f"0_{hi}"
        # use same tag convention as t16: e.g. att_car_0_p10, att_car_m5_p20
        lo_s = f"m{abs(lo)}" if lo < 0 else str(lo)
        tag = f"{lo_s}_p{hi}" if hi >= 0 else f"{lo_s}_m{abs(hi)}"
        metrics[f"att_car_{tag}"] = float(att[(lo, hi)]["coef"])
        metrics[f"att_car_{tag}_se"] = float(att[(lo, hi)]["se"])
        metrics[f"att_car_{tag}_t"] = float(att[(lo, hi)]["t_stat"])
        metrics[f"att_car_{tag}_p"] = float(att[(lo, hi)]["p_value"])
        metrics[f"att_car_{tag}_equal"] = float(att_eq[(lo, hi)]["coef"])
        metrics[f"att_car_{tag}_equal_se"] = float(att_eq[(lo, hi)]["se"])
        metrics[f"att_car_{tag}_equal_t"] = float(att_eq[(lo, hi)]["t_stat"])
        metrics[f"att_car_{tag}_equal_p"] = float(att_eq[(lo, hi)]["p_value"])
    for k, v in metrics.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
            raise ValueError(f"metric bad {k}: {v!r}")

    # long table for still-ST estimates
    rows = []

    def add(section, outcome, window, weighting, fit, notes="", term="att"):
        rows.append({"section": section, "outcome": outcome, "window": window, "weighting": weighting,
                     "term": term, "coef": fit.get("coef"), "se": fit.get("se"), "t_stat": fit.get("t_stat"),
                     "p_value": fit.get("p_value"), "ci95_low": fit.get("ci95_low"), "ci95_high": fit.get("ci95_high"),
                     "n_events": fit.get("n_events"), "n_controls": fit.get("n_controls"),
                     "n_symbols": fit.get("n_symbols"), "n_obs": fit.get("n_obs"), "notes": notes})

    for lo, hi in KEY_WINDOWS:
        add("att_window", "car_matched", f"[{lo:+d},{hi:+d}]", "inv_k", att[(lo, hi)], "事件层匹配 CAR（仍 ST 对照，t21 V4 k=1）")
        add("att_window", "car_matched", f"[{lo:+d},{hi:+d}]", "equal", att_eq[(lo, hi)], "k=1 时 equal 与 inv_k 相同")
    add("pre", "pre_car_m60_m11", "[-60,-11]", "inv_k", pre)
    add("pre", "pre_car_m60_m11", "[-60,-11]", "equal", pre_eq)
    add("pre", "wald_normalized", "[-60,-11]", "inv_k", {"coef": w_norm_core["wald_chi2"], "p_value": w_norm_core["p_value"], "n_obs": w_norm_core["df"]}, "H0: pre 归一化系数联合为 0", term="chi2")
    add("pre", "wald_raw_level", "[-60,-11]", "inv_k", {"coef": w_raw[0], "p_value": w_raw[2], "n_obs": w_raw[1]}, "H0: pre 原始 AR 水平为 0", term="chi2")
    add("did", "ret", "[-1,+20]", "inv_k", did, "股票 FE + 日历日期 FE，post=τ≥0", term="treat_x_post")
    add("did", "ret", "[-1,+20]", "equal", did_eq, "k=1 时 equal 与 inv_k 相同", term="treat_x_post")
    add("volume", "log_vol_0_p20", "[0,+20]", "inv_k", lv, "异常 log 成交量；[0,+20]")
    add("volume", "log_turn_0_p20", "[0,+20]", "inv_k", lt, "异常 log 换手；[0,+20]")
    add("volume", "log_vol_0_p20", "[0,+20]", "equal", lv_eq)
    add("volume", "log_turn_0_p20", "[0,+20]", "equal", lt_eq)
    add("event_day", "ar_day0", "[0]", "inv_k", {"coef": day0["ar_mean"], "se": day0["ar_se"], "t_stat": day0["ar_t"], "p_value": day0["ar_p"], "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": n_obs}, "T 日原始 AR", term="mean_ar")
    add("event_day", "coef_day0_rel_m1", "[0]", "inv_k", {"coef": day0["coef"], "se": day0["se"], "t_stat": day0["t"], "p_value": day0["p"], "n_events": E, "n_controls": n_controls, "n_symbols": G, "n_obs": n_obs}, "T 日归一化系数（相对 τ=-1）", term="coef")
    add("overlap", "car_matched", "[-1,+20]", "inv_k", ov_st_att, "111 个与主样本重叠事件，仍 ST 对照")
    add("overlap", "car_matched", "[-1,+20]", "inv_k", ov_main_att, "111 个与主样本重叠事件，非 ST 主样本对照")
    add("overlap", "ret", "[-1,+20]", "inv_k", ov_st_did, "111 重叠事件 DID，仍 ST 对照", term="treat_x_post")
    add("overlap", "ret", "[-1,+20]", "inv_k", ov_main_did, "111 重叠事件 DID，非 ST 主样本对照", term="treat_x_post")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "exit_st_table.csv", index=False, encoding="utf-8", lineterminator="\n")

    # comparison table across designs
    def row_from_design(design, source, m, note):
        return {
            "design": design, "source": source,
            "att_20": m["att"], "att_se": m["att_se"], "att_t": m["att_t"], "att_p": m["att_p"],
            "n_events": m["n_events"], "n_controls": m["n_controls"], "n_symbols": m["n_symbols"],
            "pre_car": m["pre_car"], "pre_t": m["pre_t"],
            "did_coef": m["did_coef"], "did_se": m["did_se"], "did_t": m["did_t"], "did_p": m["did_p"], "did_n_obs": m["did_n_obs"],
            "log_vol": m["log_vol"], "log_turn": m["log_turn"],
            "event_day_ar": m["event_day_ar"], "event_day_t": m["event_day_t"],
            "note": note,
        }
    mm = main_res["metrics"]
    em = enter_res["metrics"]
    comp_rows = [
        row_from_design("still_ST_control_t21_V4", "exit_st_results.json", {
            "att": m_att["coef"], "att_se": m_att["se"], "att_t": m_att["t_stat"], "att_p": m_att["p_value"],
            "n_events": n_events, "n_controls": n_controls, "n_symbols": G,
            "pre_car": pre["coef"], "pre_t": pre["t_stat"],
            "did_coef": did["coef"], "did_se": did["se"], "did_t": did["t_stat"], "did_p": did["p_value"], "did_n_obs": did["n_obs"],
            "log_vol": lv["coef"], "log_turn": lt["coef"], "event_day_ar": day0["ar_mean"], "event_day_t": day0["ar_t"],
        }, "仍 ST 对照（is_st=true 持续 [T,T+20]）；t21 V4 1:1，SMD after max 0.0396；157/350 匹配"),
        row_from_design("main_nonST_control_t16", "exit_results.json", {
            "att": float(mm["att_car_20"]), "att_se": float(mm["att_car_20_se"]), "att_t": float(mm["t_stat"]), "att_p": float(mm["p_value"]),
            "n_events": int(mm["n_events"]), "n_controls": int(mm["n_controls"]), "n_symbols": int(mm["n_symbols"]),
            "pre_car": float(mm["pre_car_m60_m11"]), "pre_t": float(mm["pre_car_m60_m11_t"]),
            "did_coef": float(mm["did_coef"]), "did_se": float(mm["did_se"]), "did_t": float(mm["did_t"]), "did_p": float(mm["did_p"]), "did_n_obs": int(mm["did_n_obs"]),
            "log_vol": float(mm["log_vol_0_p20_inv_k"]), "log_turn": float(mm["log_turn_0_p20_inv_k"]),
            "event_day_ar": float(mm["event_day_ar_mean"]), "event_day_t": float(mm["event_day_ar_t"]),
        }, "非 ST 匹配对照（t15/t16 主方案）；229/350 匹配"),
        row_from_design("enter_control_t16", "did_results.json", {
            "att": float(em["att_car_20"]), "att_se": float(em["att_car_20_se"]), "att_t": float(em["t_stat"]), "att_p": float(em["p_value"]),
            "n_events": int(em["n_events"]), "n_controls": int(em["n_controls"]), "n_symbols": int(em["n_symbols"]),
            "pre_car": float(em["car_windows"]["car_m60_m11_pre"]["coef"]), "pre_t": float(em["car_windows"]["car_m60_m11_pre"]["t_stat"]),
            "did_coef": float(em["did_fe"]["ret_m1_p20_inv_k"]["coef"]), "did_se": float(em["did_fe"]["ret_m1_p20_inv_k"]["se"]),
            "did_t": float(em["did_fe"]["ret_m1_p20_inv_k"]["t_stat"]), "did_p": float(em["did_fe"]["ret_m1_p20_inv_k"]["p_value"]),
            "did_n_obs": int(em["did_fe"]["ret_m1_p20_inv_k"]["n_obs"]),
            "log_vol": float(em["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"]),
            "log_turn": float(em["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"]),
            "event_day_ar": float(em["event_study"]["post"]["day0_ar_mean"]), "event_day_t": float(em["event_study"]["post"]["day0_ar_t"]),
        }, "戴帽对照（t16 戴帽结果，对照为非 ST 匹配股；事件为戴帽）"),
        row_from_design("overlap111_still_ST", "exit_st_results.json", {
            "att": ov_st_att["coef"], "att_se": ov_st_att["se"], "att_t": ov_st_att["t_stat"], "att_p": ov_st_att["p_value"],
            "n_events": ov_st_att["n_events"], "n_controls": ov_st_att["n_controls"], "n_symbols": ov_st_att["n_symbols"],
            "pre_car": ov_st_pre["coef"], "pre_t": ov_st_pre["t_stat"],
            "did_coef": ov_st_did["coef"], "did_se": ov_st_did["se"], "did_t": ov_st_did["t_stat"], "did_p": ov_st_did["p_value"], "did_n_obs": ov_st_did["n_obs"],
            "log_vol": float("nan"), "log_turn": float("nan"), "event_day_ar": float("nan"), "event_day_t": float("nan"),
        }, "与主样本重叠的 111 个事件；仍 ST 对照"),
        row_from_design("overlap111_main_nonST", "exit_st_results.json", {
            "att": ov_main_att["coef"], "att_se": ov_main_att["se"], "att_t": ov_main_att["t_stat"], "att_p": ov_main_att["p_value"],
            "n_events": ov_main_att["n_events"], "n_controls": ov_main_att["n_controls"], "n_symbols": ov_main_att["n_symbols"],
            "pre_car": ov_main_pre["coef"], "pre_t": ov_main_pre["t_stat"],
            "did_coef": ov_main_did["coef"], "did_se": ov_main_did["se"], "did_t": ov_main_did["t_stat"], "did_p": ov_main_did["p_value"], "did_n_obs": ov_main_did["n_obs"],
            "log_vol": float("nan"), "log_turn": float("nan"), "event_day_ar": float("nan"), "event_day_t": float("nan"),
        }, "与主样本重叠的 111 个事件；非 ST 主样本对照"),
    ]
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(RESULTS_DIR / "exit_st_compare.csv", index=False, encoding="utf-8", lineterminator="\n")

    # params / risk / conclusion
    as_of = str(data["meta"]["data_end"])
    params = {
        "events_file": "e_analysis/data/events_exit.csv",
        "matched_file": "e_analysis/data/matched_exit_st_bal.csv",
        "sample_selection": "t21 V4_caliper0.20_k1（selected；after max|SMD|=0.039585<0.1）；t19 strict 基线（after max 0.133593）未达标、仅作背景；未使用 broad",
        "control_design": "仍 ST 对照：同事件日+同行业+事件日 is_st=true、tradable=true、n_pre>=250、6 特征完整、[T,T+20] 21 行全部 is_st=true；1:1 PS 最近邻（卡尺 0.2*SD(ps_logit)）；跨事件允许复用对照",
        "event_type": "ST 摘帽（is_st true→false）",
        "event_definition": "摘帽事件：is_st 由 true 变为 false 的首个交易日（t15 的 events_exit.csv）",
        "event_time_definition": "τ=0 为摘帽事件日 T（停牌后复牌且首个 is_st=false 的可交易日，不是公告日）；τ=-1 为 T-1；T-1 停牌事实见 t_minus_1_fact",
        "window": [-1, 20], "weighting": "inv_k", "pre_window": [-60, -11], "did_window": [-1, 20], "volume_window": [0, 20],
        "return_definition": "日收益 = adj_close[t]/adj_close[t-1]-1；停牌日（tradable=false）收益记 0",
        "abnormal_return_definition": "AR = treated 日收益 − 仍 ST 匹配对照加权均值；事件层等权平均（当前 k=1 全部事件）；标准误按 treated symbol 聚类 CR1",
        "clustering": "按 treated symbol 聚类（CR1）；DID K=n_stock_fe+n_date_fe+1",
        "did_specification": "y = 股票 FE + 日历日期 FE + β·Treat×Post；Post=1[τ≥0]；inv_k/equal（k=1 时相同）；聚类 treated symbol",
        "volume_definition": "异常 log 成交量/换手 = log(当日值 / 事件前 [-60,-11] 可交易日基准均值)；[0,+20] 日均、winsorize 1%/99%、至少 5 个有效日",
        "pre_trend_test": {
            "normalized_wald_chi2": float(w_norm_core["wald_chi2"]), "normalized_wald_p": float(w_norm_core["p_value"]),
            "raw_level_wald_chi2": float(w_raw[0]), "raw_level_wald_p": float(w_raw[2]),
            "ar_at_reference_day": ar_ref, "control_mean_return_T_minus_1": -ar_ref,
            "near_window": [-10, -2], "near_event_mean_ar": near_mean,
        },
        "t_minus_1_fact": f"本匹配样本 T-1 停牌 {n_t1_susp}/{n_events}、T 日可交易 {n_t0}/{n_events}；T-1 停牌由 TRD 矩阵核验",
        "sample_counts": {
            "events_file_rows": int(len(ev)), "eligible_events": int(len(ev)),
            "matched_events": n_events, "unmatched_events": int(len(ev) - n_events),
            "match_rate": float(n_events / len(ev)) if len(ev) else None,
            "matched_rows": n_obs, "treated_rows": n_events, "control_rows": n_controls,
            "treated_symbols": n_treated_symbols, "control_symbols": n_control_symbols,
            "unique_symbols": len(universe), "industries": int(pair["industry"].nunique()),
            "event_dates": int(pd.to_datetime(ev_attr["event_date"]).nunique()),
            "k_distribution": {str(int(k)): int((pair.loc[is_t, "k"] == k).sum()) for k in sorted(pair.loc[is_t, "k"].unique())},
            "event_years": {str(int(y)): int((ev_attr["year"] == y).sum()) for y in sorted(set(ev_attr["year"].tolist()))},
            "event_date_range": [str(pd.to_datetime(ev_attr["event_date"]).min().date()), str(pd.to_datetime(ev_attr["event_date"]).max().date())],
            "smd_max_before": float(bal["max_abs_smd_before"]), "smd_max_after": float(bal["max_abs_smd_after"]),
            "t19_strict_baseline": {"matched_events": int(psm_st["counts"]["n_events_matched"]),
                                     "control_rows": int(psm_st["counts"]["n_control_rows"]),
                                     "smd_max_after": float(psm_st["balance"]["max_abs_smd_after"]),
                                     "target_met": bool(psm_st["balance"]["all_abs_smd_after_lt_0.1"])},
            "overlap_events_with_main": len(overlap_ids),
        },
        "data_state": "真实", "is_simulated": False, "data_source": "market.duckdb（只读）",
        "engine": "e_analysis/scripts/did_estimate.py（只读 compile/exec 复用）；事件日价格事实用只读 DuckDB 查询",
        "agent_note": "agent=st_exit_study_st_control；t20 仍 ST 对照稳健性；主方案非 ST 对照见 results/exit_results.json（t16）；戴帽对照见 results/did_results.json",
        "metrics_key_note": "att_car_20 等为当前请求窗口（默认 [-1,+20]）；k=1 全部事件，inv_k 与 equal 数值相同；alt windows 见 att_car_{tag}；overlap_* 为与主样本 111 个共同事件的敏感性",
        "as_of": as_of,
    }
    match_rate = n_events / len(ev) if len(ev) else float("nan")
    risk = [
        (
            f"对照设计/识别量：仍 ST 对照被限定为事件日后 [T,T+20] 21 行全部 is_st=true（即“未来 21 日仍未摘帽”），"
            "属于按未来状态选择的对照，可能引入后处理选择/存活偏差；它识别的是“摘帽相对仍 ST 公司”的效应，"
            "不是“摘帽相对正常非 ST 公司”的效应，不能等同主方案或总体效应。"
        ),
        (
            f"SMD/平衡与样本：t21 V4 的 6 个可观测特征 after max|SMD|={bal['max_abs_smd_after']:.3f}（全部 <0.1），"
            f"但 t19 strict 基线 max|SMD|={psm_st['balance']['max_abs_smd_after']:.3f}（未达 0.1，残差最大 log_mktcap）；"
            f"本样本仅匹配 {n_events}/{len(ev)} 个事件（匹配率 {match_rate*100:.1f}%，{len(ev)-n_events} 个未匹配），"
            f"对照 {n_controls} 行来自 {n_control_symbols} 只股票（k 全为 1）；只平衡 6 个事件前可观测特征，仍有不可观测混杂。"
        ),
        (
            f"平行趋势/参考日：pre CAR[-60,-11]={pct(pre['coef'])}（SE={pre['se']*100:.3f}%，t={pre['t_stat']:.2f}，p={pre['p_value']:.4g}）；"
            f"但相对 τ=-1 归一化 pre 系数联合 Wald χ²({w_norm_core['df']})={w_norm_core['wald_chi2']:.2f}（p={w_norm_core['p_value']:.4g}）拒绝，"
            f"raw AR 水平 Wald χ²({w_raw[1]})={w_raw[0]:.2f}（p={w_raw[2]:.4g}）也拒绝（比主方案更强）；"
            f"T-1 停牌使参考日 AR={pct(ar_ref)}（对照 T-1 加权均值 {pct(-ar_ref)}），near pre 日均原始 AR={pct(near_mean)}（t={near_t:.2f}）；"
            "不能宣称平行趋势成立，因果解释受限。"
        ),
        (
            f"累计 CAR 与 DID/量能的分层：ATT CAR[-1,+20]={pct(m_att['coef'])}（SE={m_att['se']*100:.3f}%，t={m_att['t_stat']:.2f}，p={m_att['p_value']:.4g}），为正但不显著；"
            f"DID={pct(did['coef'])}/日（SE={did['se']*100:.3f}%，t={did['t_stat']:.2f}，p={did['p_value']:.4g}，N={did['n_obs']}）显著为正；"
            f"异常 log 成交量/换手={lv['coef']:+.3f}/{lt['coef']:+.3f}（t={lv['t_stat']:.2f}/{lt['t_stat']:.2f}）显著放大；"
            "与主方案（CAR 弱、DID/量能稳）一致，说明短期正收益证据弱、量能/DID 更稳健；CAR 对对照设计与样本敏感。"
        ),
        (
            f"事件日与参考日：T 日原始 AR={pct(day0['ar_mean'])}（SE={day0['ar_se']*100:.3f}%，t={day0['ar_t']:.2f}，p={day0['ar_p']:.4g}），"
            f"归一化系数={pct(day0['coef'])}（t={day0['t']:.2f}）；当前样本 T 日一字/接近涨停 {n_oneprice} 个、|ret|≥15% 极端 {n_extreme} 个；"
            f"T-1 全部停牌 {n_t1_susp}/{n_events}、T 日可交易 {n_t0}/{n_events}，事件日 T 是停牌后复牌且首个 is_st=false 的可交易日，不是公告日；"
            "参考日 AR/极端复牌事件会影响事件日与 [-1,+20] CAR 的解读。"
        ),
        (
            f"其他局限：当前样本 {n_events} 事件/{n_controls} 对照/{n_obs} 行，覆盖 {pair['industry'].nunique()} 个行业、"
            f"{pd.to_datetime(ev_attr['event_date']).nunique()} 个事件日，事件日期高度聚集且对照可跨事件复用，日度横截面相关仍可能存在；"
            f"匹配窗口内缺失收益单元 {n_missing} 个；与主方案仅 {len(overlap_ids)} 个共同事件；估计为匹配样本内 ATT，不是总体 ATE，不主张绝对因果；"
            "t21 V4 的 1:1 匹配使 equal 与 inv_k 完全相同，无法用权重稳健性检验。"
        ),
    ]
    conclusion = (
        f"在“仍 ST 对照”样本（t21 V4；{n_events} 个摘帽事件、{n_controls} 个对照、{n_treated_symbols} 个 treated symbol 聚类；"
        f"k 全为 1，matched rows {n_obs}；after max|SMD|={bal['max_abs_smd_after']:.3f}）中，"
        f"摘帽后 [-1,+20] 的 ATT CAR={pct(m_att['coef'])}（SE={m_att['se']*100:.3f}%，t={m_att['t_stat']:.2f}，p={m_att['p_value']:.4g}），为正但不显著；"
        f"双向 FE DID={pct(did['coef'])}/日（SE={did['se']*100:.3f}%，t={did['t_stat']:.2f}，p={did['p_value']:.4g}，N={did['n_obs']}）显著为正；"
        f"异常 log 成交量/换手={lv['coef']:+.3f}/{lt['coef']:+.3f}（t={lv['t_stat']:.2f}/{lt['t_stat']:.2f}）显著放大；"
        f"pre CAR={pct(pre['coef'])}（t={pre['t_stat']:.2f}），但归一化/raw 水平 Wald 均拒绝（p={w_norm_core['p_value']:.4g}/{w_raw[2]:.4g}），参考日 AR={pct(ar_ref)}。"
        f"与主方案（非 ST 对照：ATT +5.672%，p=0.0488；DID +0.539%/日；量能 +0.782/+0.797）相比，CAR 更小且不显著，DID 与量能方向一致且显著；"
        f"在 {len(overlap_ids)} 个共同事件上，仍 ST 对照 ATT={pct(ov_st_att['coef'])} vs 主样本对照 ATT={pct(ov_main_att['coef'])}（均不显著）。"
        "因此仍 ST 对照设计支持“DID 与量能放大更稳健”，但削弱了短期累计 CAR 的正向证据；它识别的是相对仍 ST 公司的差异，"
        "且存在未来 ST 状态选择、SMD/预趋势与样本重叠有限等局限；不是总体 ATE，不主张绝对/无条件因果。"
    )
    payload = {"agent": "st_exit_study_st_control", "as_of": as_of, "universe": universe,
               "params": params, "metrics": metrics, "conclusion": conclusion, "risk": risk}
    with open(RESULTS_DIR / "exit_st_results.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[out] exit_st_results.json metrics={len(metrics)} universe={len(universe)} risks={len(risk)}")
    print(f"[main] still-ST ATT={m_att['coef']:.9f} se={m_att['se']:.9f} t={m_att['t_stat']:.4f} p={m_att['p_value']:.4g}; "
          f"pre={pre['coef']:.9f} t={pre['t_stat']:.3f}; DID={did['coef']:.9f} se={did['se']:.9f} t={did['t_stat']:.3f} N={did['n_obs']}; "
          f"log_vol={lv['coef']:.6f} log_turn={lt['coef']:.6f}")
    print(f"[raw] AR_ref={ar_ref:.9f} t={ar_ref_t:.3f}; raw_wald={w_raw[0]:.3f} p={w_raw[2]:.4g}; norm_wald={w_norm_core['wald_chi2']:.3f} p={w_norm_core['p_value']:.4g}; day0 AR={day0['ar_mean']:.6f} t={day0['ar_t']:.3f}")
    print(f"[time] {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
