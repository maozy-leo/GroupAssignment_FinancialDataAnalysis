#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t32 补充事件估计：停牌复牌、涨停、跌停、极端上涨、极端下跌。

只读取 market.duckdb（MARKET_DB 或工作区默认位置）、t31 的 extra_events/extra_matched
与 t31 summary；只写 e_analysis/results/extra_*；不修改旧 E 结果、旧事件文件、DB、agents/、C 选题。

复用 e_analysis/scripts/did_estimate.py 的事件层/事件研究/双向 FE 核心（只读 compile/exec），
口径与 ST 主研究一致：AR = treated 日收益 − 同事件日匹配对照加权均值；事件层 inv_k/equal；
按 treated symbol 聚类 CR1；量能为事件前 [-60,-11] 基准的 log 比率，pooled 1%/99% 缩尾。
"""
from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
REPORTS_DIR = E_ROOT / "reports"
FIGURES_DIR = E_ROOT / "figures"
DB = Path(os.environ.get("MARKET_DB", str(HERE.parents[3] / "market.duckdb")))
GROUPS = ["suspend_resume", "limit_up", "limit_down", "extreme_move_pos", "extreme_move_neg"]
EVENT_FILES = {g: DATA_DIR / f"extra_events_{g}.csv" for g in GROUPS}
MATCHED_FILES = {g: DATA_DIR / f"extra_matched_{g}.csv" for g in GROUPS}
EXTRA_SUMMARY = DATA_DIR / "extra_summary.json"
EVENTS_SUMMARY = DATA_DIR / "extra_events_summary.json"
EXTRA_RESULTS = RESULTS_DIR / "extra_results.json"
EXTRA_TABLE = RESULTS_DIR / "extra_table.csv"
EXTRA_CAR = RESULTS_DIR / "extra_car_by_event.csv"
EXTRA_ES = RESULTS_DIR / "extra_event_study_coefs.csv"
EXTRA_ROB = RESULTS_DIR / "extra_robustness.csv"

MAIN_WINDOWS = [(0, 5), (0, 20), (-1, 20), (1, 5), (1, 20), (-5, 20)]
PRE_WINDOWS = [(-60, -11), (-10, -2)]
VOL_WINDOWS = [(0, 5), (0, 20), (1, 20)]
PLACEBO_OFFSET = -40  # pseudo T = true T - 40; post [0,+20] = true [-40,-20]


def load_did():
    src = (HERE / "did_estimate.py").read_text(encoding="utf-8")
    mod = types.ModuleType("_extra_did_estimate")
    mod.__file__ = str(HERE / "did_estimate.py")
    exec(compile(src, str(HERE / "did_estimate.py"), "exec"), mod.__dict__)
    return mod


def win_tag(lo, hi):
    a = f"m{abs(lo)}" if lo < 0 else str(lo)
    b = f"p{hi}" if hi >= 0 else f"m{abs(hi)}"
    return f"{a}_{b}"


def fnum(x):
    if x is None:
        return float("nan")
    try:
        return float(x)
    except Exception:
        return float("nan")


def finite_or_none(x):
    v = fnum(x)
    return None if not math.isfinite(v) else v


def event_car(y, valid, pair, is_t, t_row, idx_by_event, E):
    """Event-level treated − mean(valid controls). 与 inv_k 事件层口径一致。"""
    ok = valid & np.isfinite(y)
    out = np.full(E, np.nan)
    for e in range(E):
        ti = t_row[e]
        if ti < 0 or not ok[ti]:
            continue
        idx = idx_by_event[e]
        ci = idx[~is_t[idx]]
        o = ok[ci]
        if o.sum() == 0:
            continue
        out[e] = y[ti] - float(y[ci[o]].mean())
    return out


def main():
    for stream in (__import__("sys").stdout, __import__("sys").stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if not DB.exists():
        raise SystemExit(f"market.duckdb not found: {DB}; set MARKET_DB")
    de = load_did()
    with open(EXTRA_SUMMARY, encoding="utf-8") as fh:
        extra_sum = json.load(fh)
    with open(EVENTS_SUMMARY, encoding="utf-8") as fh:
        ev_sum = json.load(fh)
    match_sum = extra_sum["matching"]
    event_blocks = ev_sum["event_blocks"]

    table_rows = []
    rob_rows = []
    car_rows = []
    es_frames = []
    group_metrics = {}
    universe = set()
    as_of = None
    data_end = None
    data_start = None

    def add_table(group, section, metric, window, weighting, fit, note=""):
        table_rows.append({
            "group": group, "event_type": group, "direction": labels[group][1],
            "section": section, "metric": metric, "window": window,
            "weighting": weighting,
            "coef": fnum(fit.get("coef")), "se": fnum(fit.get("se")),
            "t_stat": fnum(fit.get("t_stat")), "p_value": fnum(fit.get("p_value")),
            "ci95_low": finite_or_none(fit.get("ci95_low")), "ci95_high": finite_or_none(fit.get("ci95_high")),
            "n_events": int(fit.get("n_events", np.nan)) if math.isfinite(fnum(fit.get("n_events"))) else None,
            "n_controls": int(fit.get("n_controls", np.nan)) if math.isfinite(fnum(fit.get("n_controls"))) else None,
            "n_symbols": int(fit.get("n_symbols", np.nan)) if math.isfinite(fnum(fit.get("n_symbols"))) else None,
            "n_obs": int(fit.get("n_obs", np.nan)) if math.isfinite(fnum(fit.get("n_obs"))) else None,
            "note": note,
        })

    def add_rob(group, category, metric, window, weighting, fit, note=""):
        rob_rows.append({
            "group": group, "event_type": group, "direction": labels[group][1],
            "robustness": category, "metric": metric, "window": window,
            "weighting": weighting,
            "coef": fnum(fit.get("coef")), "se": fnum(fit.get("se")),
            "t_stat": fnum(fit.get("t_stat")), "p_value": fnum(fit.get("p_value")),
            "ci95_low": finite_or_none(fit.get("ci95_low")), "ci95_high": finite_or_none(fit.get("ci95_high")),
            "n_events": int(fit.get("n_events", np.nan)) if math.isfinite(fnum(fit.get("n_events"))) else None,
            "n_controls": int(fit.get("n_controls", np.nan)) if math.isfinite(fnum(fit.get("n_controls"))) else None,
            "n_symbols": int(fit.get("n_symbols", np.nan)) if math.isfinite(fnum(fit.get("n_symbols"))) else None,
            "n_obs": int(fit.get("n_obs", np.nan)) if math.isfinite(fnum(fit.get("n_obs"))) else None,
            "note": note,
        })

    # group metadata for notes/report
    labels = {
        "suspend_resume": ("停牌复牌", "resume"),
        "limit_up": ("涨停", "up"),
        "limit_down": ("跌停", "down"),
        "extreme_move_pos": ("极端上涨", "up"),
        "extreme_move_neg": ("极端下跌", "down"),
    }
    for group in GROUPS:
        print(f"[group] {group} ...", flush=True)
        data = de.load_data(DB, MATCHED_FILES[group])
        pair = data["pair"]
        is_t = data["is_t"]
        E = int(data["E"])
        G = int(data["G"])
        R = data["R"]
        ev_attr = data["ev_attr"]
        ev_ids = ev_attr["event_id"].astype(str).to_numpy()
        ev_codes = pair["event_code"].to_numpy()
        t_row = np.zeros(E, dtype=int)
        t_row[pair.loc[is_t, "event_code"].to_numpy()] = np.where(is_t)[0]
        idx_by_event = pair.groupby("event_code").indices
        universe |= set(pair["symbol"].astype(str)) | set(pair["treated_symbol"].astype(str))
        if as_of is None:
            as_of = str(data["meta"]["data_end"])
            data_start = str(data["meta"]["data_start"])
            data_end = str(data["meta"]["data_end"])

        ef = pd.read_csv(EVENT_FILES[group])
        ef["event_id"] = ef["event_id"].astype(str)
        ef = ef.set_index("event_id").reindex(ev_ids)
        one_price = ef["one_price_limit"].fillna(0).astype(int).to_numpy()
        event_ret0 = R[t_row, de.TIDX[0]]
        years = ev_attr["year"].astype(int).to_numpy()
        full_mask = np.ones(E, dtype=bool)
        k3_mask = data["k_per_event"] == 3

        def fit_ret(lo, hi, scheme="inv_k", mask=None):
            y, cnt = de.win_sum(R, lo, hi)
            return de.fit_event_level(pair, y, cnt >= 1, scheme, event_mask=(full_mask if mask is None else mask))

        def fit_vol(arr, ok, lo, hi, scheme="inv_k", mask=None):
            y, _ = de.win_mean(arr, lo, hi)
            return de.fit_event_level(pair, y, ok & np.isfinite(y), scheme, event_mask=(full_mask if mask is None else mask))

        fits = {}
        fits[(0, 5)] = fit_ret(0, 5)
        fits[(0, 20)] = fit_ret(0, 20)
        fits[(-1, 20)] = fit_ret(-1, 20)
        fits[(1, 5)] = fit_ret(1, 5)
        fits[(1, 20)] = fit_ret(1, 20)
        fits[(-5, 20)] = fit_ret(-5, 20)
        eq_fits = {
            (0, 5): fit_ret(0, 5, "equal"),
            (0, 20): fit_ret(0, 20, "equal"),
            (-1, 20): fit_ret(-1, 20, "equal"),
        }
        pre = {w: fit_ret(*w) for w in PRE_WINDOWS}
        vol_fits = {}
        for arr, ok, name in [(data["LV"], data["base_ok_vol"], "log_vol"), (data["LT"], data["base_ok_to"], "log_turn")]:
            for w in VOL_WINDOWS:
                vol_fits[(name, w)] = fit_vol(arr, ok, *w)
            vol_fits[(name, "eq")] = fit_vol(arr, ok, 0, 20, "equal")

        # event study (normalized relative to tau=-1) + pre-trend Wald
        es_df, es_info = de.event_study_one(data, R, "inv_k", full_mask, f"extra_{group}_ar_inv_k")
        es_df.insert(0, "group", group)
        es_df.insert(1, "event_type", group)
        es_df.insert(2, "direction", labels[group][1])
        es_frames.append(es_df)
        w_pre = de.parallel_trend_wald(es_info)
        ref_ar = float(es_df.loc[es_df["rel_day"] == -1, "ar_mean"].iloc[0])
        day0_row = es_df.loc[es_df["rel_day"] == 0].iloc[0]
        day0_ar = float(day0_row["ar_mean"])
        day0_ar_se = float(day0_row["ar_mean_se"])
        day0_ar_t = day0_ar / day0_ar_se if day0_ar_se > 0 else float("nan")
        day0_ar_p = float(de.t_two_sided_p(day0_ar_t, int(day0_row["n_clusters"]) - 1)) if math.isfinite(day0_ar_t) else float("nan")

        # event-level CAR table (wide: one row per event)
        df_car = pd.DataFrame({
            "group": group, "event_type": group, "direction": labels[group][1],
            "event_id": ev_ids, "event_date": pd.to_datetime(ev_attr["event_date"]).dt.strftime("%Y-%m-%d").to_numpy(),
            "year": years, "industry": ev_attr["industry"].to_numpy(),
            "treated_symbol": ev_attr["treated_symbol"].astype(str).to_numpy(),
            "k": ev_attr["k"].astype(int).to_numpy(),
            "one_price_limit": one_price, "event_ret0": event_ret0,
        })
        for name, (lo, hi) in [("car_0_p5", (0, 5)), ("car_0_p20", (0, 20)), ("car_m1_p20", (-1, 20)),
                               ("car_1_p5", (1, 5)), ("car_1_p20", (1, 20)), ("pre_m60_m11", (-60, -11)), ("pre_m10_m2", (-10, -2))]:
            y, cnt = de.win_sum(R, lo, hi)
            df_car[name] = event_car(y, cnt >= 1, pair, is_t, t_row, idx_by_event, E)
        car_rows.append(df_car)

        # DID (two-way FE, treat x post; [-1,+20]; cluster treated symbol)
        did_fit = None
        did_err = None
        try:
            panel = de.build_long_panel(data, R, np.ones(len(pair), dtype=bool), "inv_k", -1, 20, full_mask, "treated_symbol")
            d = de.fit_panel_fe(panel["y"], panel["x"], panel["w"], panel["stock"], panel["n_stock"],
                                panel["date"], panel["n_date"], panel["cluster"], panel["G"])
            did_fit = dict(d)
            did_fit["n_events"] = int(panel["n_events"])
            did_fit["n_controls"] = int(panel["n_control_units"])
            did_fit["n_obs"] = int(panel["n_obs"])
            did_fit["n_stock_fe"] = int(panel["n_stock"])
            did_fit["n_date_fe"] = int(panel["n_date"])
        except Exception as exc:
            did_err = f"{type(exc).__name__}: {exc}"
            print(f"[warn] DID failed for {group}: {did_err}", flush=True)

        # Robustness masks
        # strict k=3
        strict_fits = {
            (0, 5): fit_ret(0, 5, "inv_k", k3_mask),
            (0, 20): fit_ret(0, 20, "inv_k", k3_mask),
        }
        # placebo pseudo event at T-40: post [0,+20] = true [-40,-20]
        if group == "suspend_resume":
            sl = ef["suspend_len"].to_numpy(dtype=float)
            placebo_mask = np.isfinite(sl) & (sl <= 19)
            pnote = "T-40 伪事件；仅 suspend_len<=19 的事件（避免伪窗口落入停牌期）"
        else:
            placebo_mask = full_mask
            pnote = "T-40 伪事件；post [0,+20] 映射真实 [-40,-20]（事件前，不含真实 T）"
        y_p, c_p = de.win_sum(R, PLACEBO_OFFSET, PLACEBO_OFFSET + 20)
        placebo_fit = de.fit_event_level(pair, y_p, c_p >= 1, "inv_k", event_mask=placebo_mask)
        # exclude T-day one-price / extreme
        if group in ("limit_up", "limit_down"):
            excl_mask = one_price == 0
            exnote = "剔除 T 日一字/接近涨跌停（one_price_limit=1）事件"
        elif group == "suspend_resume":
            excl_mask = np.abs(event_ret0) < 0.15
            exnote = "剔除 T 日 |收益|>=15% 的复牌跳变事件"
        else:
            excl_mask = np.abs(event_ret0) < 0.20
            exnote = "剔除 T 日 |收益|>=20% 的尾部极端事件"
        excl_fit = fit_ret(0, 20, "inv_k", excl_mask)
        # year descriptive heterogeneity (>=10 events)
        year_fits = {}
        for y in sorted(set(years.tolist())):
            m = years == y
            if int(m.sum()) >= 10:
                year_fits[int(y)] = fit_ret(0, 20, "inv_k", m)

        # ------------- table rows -------------
        for w in MAIN_WINDOWS:
            add_table(group, "att_window", "car", f"[{w[0]:+d},{w[1]:+d}]", "inv_k", fits[w], "事件层匹配 CAR；[0,+5]/[0,+20] 为主")
        for w in [(0, 5), (0, 20), (-1, 20)]:
            add_table(group, "att_window", "car", f"[{w[0]:+d},{w[1]:+d}]", "equal", eq_fits[w], "equal 权重敏感性")
        for w in PRE_WINDOWS:
            add_table(group, "pre_trend", "pre_car", f"[{w[0]:+d},{w[1]:+d}]", "inv_k", pre[w],
                      "事件前 CAR；suspend 的 T-1/T-2 停牌及长停牌会污染该窗口" if group == "suspend_resume" else "事件前 CAR")
        add_table(group, "pre_wald", "pre_wald", "[-60,-11]", "inv_k",
                  {"coef": w_pre["wald_chi2"], "p_value": w_pre["p_value"], "n_obs": w_pre["df"]}, "H0: 归一化 pre 系数联合为 0")
        for (name, w), fit in vol_fits.items():
            if w == "eq":
                add_table(group, "volume", name, "[+0,+20]", "equal", fit, "异常 log 量/换手的事件层均值；equal 敏感性")
            else:
                add_table(group, "volume", name, f"[{w[0]:+d},{w[1]:+d}]", "inv_k", fit, "异常 log 量/换手的事件层均值；[0,+20] 为主")
        if did_fit is not None:
            add_table(group, "did", "ret", "[-1,+20]", "inv_k", did_fit, "双向 FE：股票 FE + 日历日期 FE + Treat×Post；聚类 treated symbol")
        else:
            add_table(group, "did", "ret", "[-1,+20]", "inv_k", {"coef": float("nan"), "se": float("nan"), "t_stat": float("nan"), "p_value": float("nan")}, f"DID 未完成：{did_err}")

        # ------------- robustness rows -------------
        for w in [(1, 5), (1, 20), (-5, 20)]:
            add_rob(group, "alternative_window", "car", f"[{w[0]:+d},{w[1]:+d}]", "inv_k", fits[w], "替代窗口；[1,+5]/[1,+20] 规避 T 日机械截断/复牌跳变")
        for w in PRE_WINDOWS:
            add_rob(group, "pre_trend", "pre_car", f"[{w[0]:+d},{w[1]:+d}]", "inv_k", pre[w], "事件前趋势/预检")
        add_rob(group, "pre_trend", "pre_wald", "[-60,-11]", "inv_k",
                {"coef": w_pre["wald_chi2"], "p_value": w_pre["p_value"], "n_obs": w_pre["df"]}, "归一化 pre 联合 Wald（相对 τ=-1）")
        for w, fit in strict_fits.items():
            add_rob(group, "strict_k3", "car", f"[{w[0]:+d},{w[1]:+d}]", "inv_k", fit, "严格匹配子样本：k=3 事件")
        add_rob(group, "placebo_t40", "car", "[0,+20]", "inv_k", placebo_fit, pnote)
        add_rob(group, "exclude_t_extreme", "car", "[0,+20]", "inv_k", excl_fit, exnote)
        for y, fit in year_fits.items():
            add_rob(group, "year_heterogeneity", "car", "[0,+20]", "inv_k", fit, f"年份 {y} 描述性异质性（n>=10）")

        # ------------- metrics dict -------------
        def fit_block(fit, prefix):
            return {
                f"{prefix}_coef": finite_or_none(fit.get("coef")),
                f"{prefix}_se": finite_or_none(fit.get("se")),
                f"{prefix}_t": finite_or_none(fit.get("t_stat")),
                f"{prefix}_p": finite_or_none(fit.get("p_value")),
                f"{prefix}_ci_low": finite_or_none(fit.get("ci95_low")),
                f"{prefix}_ci_high": finite_or_none(fit.get("ci95_high")),
                f"{prefix}_n_events": int(fit.get("n_events")) if math.isfinite(fnum(fit.get("n_events"))) else None,
                f"{prefix}_n_controls": int(fit.get("n_controls")) if math.isfinite(fnum(fit.get("n_controls"))) else None,
                f"{prefix}_n_symbols": int(fit.get("n_symbols")) if math.isfinite(fnum(fit.get("n_symbols"))) else None,
                f"{prefix}_n_obs": int(fit.get("n_obs")) if math.isfinite(fnum(fit.get("n_obs"))) else None,
            }

        gm = {
            "label": labels[group][0], "event_direction": labels[group][1],
            "n_events": E, "n_events_matched": E, "n_controls": int((~is_t).sum()),
            "n_symbols": G, "n_obs": int(len(pair)),
            "n_events_full_final": int(event_blocks[group]["final_events"]),
            "n_events_matching_sample": int(event_blocks[group]["matching_sample_events"]),
            "k_distribution": {str(int(k)): int(v) for k, v in zip(*np.unique(data["k_per_event"], return_counts=True))},
            "att_car_0_p5": float(fits[(0, 5)]["coef"]), "att_car_0_p5_se": float(fits[(0, 5)]["se"]),
            "att_car_0_p5_t": float(fits[(0, 5)]["t_stat"]), "att_car_0_p5_p": float(fits[(0, 5)]["p_value"]),
            "att_car_0_p20": float(fits[(0, 20)]["coef"]), "att_car_0_p20_se": float(fits[(0, 20)]["se"]),
            "att_car_0_p20_t": float(fits[(0, 20)]["t_stat"]), "att_car_0_p20_p": float(fits[(0, 20)]["p_value"]),
            "att_car_m1_p20": float(fits[(-1, 20)]["coef"]), "att_car_m1_p20_se": float(fits[(-1, 20)]["se"]),
            "att_car_m1_p20_t": float(fits[(-1, 20)]["t_stat"]), "att_car_m1_p20_p": float(fits[(-1, 20)]["p_value"]),
            "att_car_1_p5": float(fits[(1, 5)]["coef"]), "att_car_1_p5_se": float(fits[(1, 5)]["se"]),
            "att_car_1_p5_t": float(fits[(1, 5)]["t_stat"]), "att_car_1_p5_p": float(fits[(1, 5)]["p_value"]),
            "att_car_1_p20": float(fits[(1, 20)]["coef"]), "att_car_1_p20_se": float(fits[(1, 20)]["se"]),
            "att_car_1_p20_t": float(fits[(1, 20)]["t_stat"]), "att_car_1_p20_p": float(fits[(1, 20)]["p_value"]),
            "att_car_m5_p20": float(fits[(-5, 20)]["coef"]), "att_car_m5_p20_se": float(fits[(-5, 20)]["se"]),
            "att_car_m5_p20_t": float(fits[(-5, 20)]["t_stat"]), "att_car_m5_p20_p": float(fits[(-5, 20)]["p_value"]),
            "att_car_0_p5_equal": float(eq_fits[(0, 5)]["coef"]), "att_car_0_p20_equal": float(eq_fits[(0, 20)]["coef"]),
            "att_car_m1_p20_equal": float(eq_fits[(-1, 20)]["coef"]),
            "pre_car_m60_m11": float(pre[(-60, -11)]["coef"]), "pre_car_m60_m11_se": float(pre[(-60, -11)]["se"]),
            "pre_car_m60_m11_t": float(pre[(-60, -11)]["t_stat"]), "pre_car_m60_m11_p": float(pre[(-60, -11)]["p_value"]),
            "pre_car_m10_m2": float(pre[(-10, -2)]["coef"]), "pre_car_m10_m2_se": float(pre[(-10, -2)]["se"]),
            "pre_car_m10_m2_t": float(pre[(-10, -2)]["t_stat"]), "pre_car_m10_m2_p": float(pre[(-10, -2)]["p_value"]),
            "pre_wald_chi2": float(w_pre["wald_chi2"]), "pre_wald_df": int(w_pre["df"]), "pre_wald_p": float(w_pre["p_value"]),
            "event_day_ar_mean": day0_ar, "event_day_ar_se": day0_ar_se,
            "event_day_ar_t": day0_ar_t, "event_day_ar_p": day0_ar_p,
            "event_study_ref_ar": ref_ar,
            "event_ret0_mean": float(np.nanmean(event_ret0)),
            "event_ret0_median": float(np.nanmedian(event_ret0)),
            "one_price_limit_n": int(np.nansum(one_price)),
            "log_vol_0_p5": float(vol_fits[("log_vol", (0, 5))]["coef"]),
            "log_vol_0_p5_se": float(vol_fits[("log_vol", (0, 5))]["se"]),
            "log_vol_0_p5_t": float(vol_fits[("log_vol", (0, 5))]["t_stat"]),
            "log_vol_0_p5_p": float(vol_fits[("log_vol", (0, 5))]["p_value"]),
            "log_vol_0_p20": float(vol_fits[("log_vol", (0, 20))]["coef"]),
            "log_vol_0_p20_se": float(vol_fits[("log_vol", (0, 20))]["se"]),
            "log_vol_0_p20_t": float(vol_fits[("log_vol", (0, 20))]["t_stat"]),
            "log_vol_0_p20_p": float(vol_fits[("log_vol", (0, 20))]["p_value"]),
            "log_vol_1_p20": float(vol_fits[("log_vol", (1, 20))]["coef"]),
            "log_vol_0_p20_n_events": int(vol_fits[("log_vol", (0, 20))]["n_events"]),
            "log_turn_0_p5": float(vol_fits[("log_turn", (0, 5))]["coef"]),
            "log_turn_0_p5_se": float(vol_fits[("log_turn", (0, 5))]["se"]),
            "log_turn_0_p5_t": float(vol_fits[("log_turn", (0, 5))]["t_stat"]),
            "log_turn_0_p5_p": float(vol_fits[("log_turn", (0, 5))]["p_value"]),
            "log_turn_0_p20": float(vol_fits[("log_turn", (0, 20))]["coef"]),
            "log_turn_0_p20_se": float(vol_fits[("log_turn", (0, 20))]["se"]),
            "log_turn_0_p20_t": float(vol_fits[("log_turn", (0, 20))]["t_stat"]),
            "log_turn_0_p20_p": float(vol_fits[("log_turn", (0, 20))]["p_value"]),
            "log_turn_1_p20": float(vol_fits[("log_turn", (1, 20))]["coef"]),
            "log_turn_0_p20_n_events": int(vol_fits[("log_turn", (0, 20))]["n_events"]),
            "strict_k3_n_events": int(strict_fits[(0, 20)]["n_events"]),
            "strict_k3_att_0_p20": float(strict_fits[(0, 20)]["coef"]),
            "strict_k3_att_0_p20_t": float(strict_fits[(0, 20)]["t_stat"]),
            "strict_k3_att_0_p20_p": float(strict_fits[(0, 20)]["p_value"]),
            "placebo_t40_n_events": int(placebo_fit["n_events"]),
            "placebo_t40_att_0_p20": float(placebo_fit["coef"]),
            "placebo_t40_att_0_p20_t": float(placebo_fit["t_stat"]),
            "placebo_t40_att_0_p20_p": float(placebo_fit["p_value"]),
            "exclude_t_extreme_n_events": int(excl_fit["n_events"]),
            "exclude_t_extreme_att_0_p20": float(excl_fit["coef"]),
            "exclude_t_extreme_att_0_p20_t": float(excl_fit["t_stat"]),
            "exclude_t_extreme_att_0_p20_p": float(excl_fit["p_value"]),
            "year_att_0_p20": {str(y): {"coef": float(f["coef"]), "t": float(f["t_stat"]), "p": float(f["p_value"]), "n": int(f["n_events"])} for y, f in year_fits.items()},
            "did_coef": None if did_fit is None else float(did_fit["coef"]),
            "did_se": None if did_fit is None else float(did_fit["se"]),
            "did_t": None if did_fit is None else float(did_fit["t_stat"]),
            "did_p": None if did_fit is None else float(did_fit["p_value"]),
            "did_n_obs": None if did_fit is None else int(did_fit["n_obs"]),
            "did_n_events": None if did_fit is None else int(did_fit["n_events"]),
            "did_n_controls": None if did_fit is None else int(did_fit["n_controls"]),
            "did_n_stock_fe": None if did_fit is None else int(did_fit["n_stock_fe"]),
            "did_n_date_fe": None if did_fit is None else int(did_fit["n_date_fe"]),
            "did_error": did_err,
        }
        # prefix blocks for standard names
        gm.update(fit_block(fits[(0, 5)], "att0_p5"))
        gm.update(fit_block(fits[(0, 20)], "att0_p20"))
        gm.update(fit_block(fits[(-1, 20)], "attm1_p20"))
        group_metrics[group] = gm
        print(f"  E={E} G={G} ATT[0,+5]={fits[(0,5)]['coef']*100:+.3f}% "
              f"ATT[0,+20]={fits[(0,20)]['coef']*100:+.3f}% t={fits[(0,20)]['t_stat']:.2f}; DID={None if did_fit is None else round(did_fit['coef']*100,3)}%/d",
              flush=True)

    # ---- save tables ----
    pd.DataFrame(table_rows).to_csv(EXTRA_TABLE, index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(rob_rows).to_csv(EXTRA_ROB, index=False, encoding="utf-8", lineterminator="\n")
    pd.concat(car_rows, ignore_index=True).to_csv(EXTRA_CAR, index=False, encoding="utf-8", lineterminator="\n")
    pd.concat(es_frames, ignore_index=True).to_csv(EXTRA_ES, index=False, encoding="utf-8", lineterminator="\n")

    # ---- params / conclusion / risk ----
    sample_counts = {}
    for g in GROUPS:
        m = match_sum[g]
        b = m["balance_before_after"]
        sample_counts[g] = {
            "label": labels[g][0], "direction": labels[g][1],
            "full_final_events": int(m["full_final_events"]),
            "matching_sample_events": int(m["matching_sample_events"]),
            "matched_events": int(m["matched_events"]),
            "unmatched_events": int(m["unmatched_events"]),
            "control_rows": int(m["control_rows"]),
            "matched_rows": int(m["matched_rows"]),
            "match_rate_in_sample": float(m["match_rate_in_sample"]),
            "coverage_of_full_final": float(m["coverage_of_full_final"]),
            "k_distribution": m["k_distribution"],
            "unmatched_by_reason": m["unmatched_by_reason"],
            "smd_max_before": float(b["max_abs_smd_before"]),
            "smd_max_after": float(b["max_abs_smd_after"]),
            "candidate_pool_unique": int(m["candidate_pool_unique"]),
        }
    params = {
        "events_files": {g: f"e_analysis/data/extra_events_{g}.csv" for g in GROUPS},
        "matched_files": {g: f"e_analysis/data/extra_matched_{g}.csv" for g in GROUPS},
        "t31_summary_files": ["e_analysis/data/extra_events_summary.json", "e_analysis/data/extra_summary.json"],
        "database": "market.duckdb（通过 MARKET_DB 或工作区根目录定位；只读）",
        "event_definitions": {
            "suspend_resume": "停牌后首个可交易日 T；T-1 不可交易；连续停牌>=5；n_pre>=250、n_post>=60；排除 T 日 ST 变化",
            "limit_up": "detect_events 同口径板块/ST/日期的涨停；T 日 close 距涨停价 <=0.005；同股同类型 20 个交易行内保留第一次；n_post>=60",
            "limit_down": "同上，跌停方向",
            "extreme_move_pos": "T 日 tradable，|adj_close 日收益|>=15% 且为正；排除 T 日涨跌停/一字板；pre/post 达标",
            "extreme_move_neg": "同上，日收益<=-15%",
        },
        "matching": "t31 提供：exact event_date+industry；1:3 最近邻；4 特征（log_mktcap、ret_60、vol_60、turnover_20）标准化欧氏距离；无 PS/卡尺；部分匹配；可跨事件复用；对照 T 可交易、T-1 非停牌、非事件公司、pre>=250、特征完整且 T 日不属于任何 extra 事件",
        "window": [0, 20], "main_windows": [f"[{a:+d},{b:+d}]" for a, b in MAIN_WINDOWS],
        "pre_window": [-60, -11], "near_pre_window": [-10, -2], "weighting": "inv_k（主）；equal 见敏感性",
        "clustering": "按 treated_symbol 聚类（CR1）；事件层 K=2；DID K=n_stock_fe+n_date_fe+回归元个数",
        "return_definition": "日收益 = adj_close[t]/adj_close[t-1]-1；停牌日（tradable=false）收益记 0；T 日涨跌停收益被限价截断（t31 事件表已标注）",
        "abnormal_return_definition": "AR = treated 日收益 − 同事件日匹配对照 1/k 加权均值；事件层等权平均；CAR 为窗口内 AR 求和（缺失日按 0 计，至少 1 个有效日）",
        "volume_definition": "异常 log 成交量/换手 = log(当日值 / 事件前 [-60,-11] 可交易日基准均值)；基准至少 10 个有效日；pooled matched-window [0,+60] 按 1%/99% 缩尾；[0,+5]/[0,+20] 日均，至少 5 个有效日；换手=amount/circulating_a_market_cap",
        "did_specification": "y = 股票 FE + 日历日期 FE + β·Treat×Post；Post=1[τ>=0]；加权最小二乘；inv_k；聚类 treated_symbol；窗口 [-1,+20]",
        "robustness": {
            "alternative_windows": ["[1,+5]", "[1,+20]", "[-5,+20]", "[0,+10] 未做"],
            "pre_trend": ["pre CAR[-60,-11]", "pre CAR[-10,-2]", "归一化 pre Wald（相对 τ=-1）"],
            "placebo": "T-40 伪事件；post [0,+20] 映射真实 [-40,-20]；suspend 仅 suspend_len<=19 事件",
            "strict_k3": "仅 k=3 事件",
            "exclude_t_extreme": "limit 组剔除 one_price_limit；suspend 剔除 T 日 |ret|>=15%；extreme 组剔除 T 日 |ret|>=20%",
            "year_heterogeneity": "按年份的 [0,+20] 事件层 ATT（描述性，n>=10）",
        },
        "sample_counts": sample_counts,
        "extra_events_counts": ev_sum["counts"],
        "t31_known_limitations": extra_sum["known_limitations"],
        "data_state": "真实", "is_simulated": False, "as_of": as_of,
        "engine": "e_analysis/scripts/extra_estimate.py；只读复用 e_analysis/scripts/did_estimate.py 的事件层/事件研究/双向 FE 核心；t31 的 extra_events/extra_matched 为唯一事件与匹配输入",
        "agent_note": "t32 补充事件研究；指标由本次运行计算，未硬编码；对涨跌停/极端波动只作事件研究/描述性关联，不作无条件因果解释",
    }

    # dynamic concise conclusion
    parts = []
    for g in GROUPS:
        gm = group_metrics[g]
        parts.append(
            f"{labels[g][0]}({g}): ATT[0,+5]={gm['att_car_0_p5']*100:+.3f}% (t={gm['att_car_0_p5_t']:.2f}), "
            f"ATT[0,+20]={gm['att_car_0_p20']*100:+.3f}% (t={gm['att_car_0_p20_t']:.2f}, p={gm['att_car_0_p20_p']:.4g}), "
            f"ATT[-1,+20]={gm['att_car_m1_p20']*100:+.3f}%, DID={None if gm['did_coef'] is None else format(gm['did_coef']*100, '+.3f') + '%/日'}, "
            f"log量/换手[0,+20]={gm['log_vol_0_p20']:+.3f}/{gm['log_turn_0_p20']:+.3f}"
        )
    conclusion = (
        "t32 补充事件研究（t31 匹配样本；事件层 inv_k、按 treated symbol 聚类；AR=treated−同事件日匹配对照 1/k 均值；"
        "均来自本次 extra_estimate.py 计算，不是硬编码）：" + "；".join(parts) + "。"
        "涨跌停与极端波动是内生/技术性事件（涨跌停价格受限、极端收益本身即事件定义），停牌复牌有 T-1/T-2 停牌、长停牌与复牌跳变等自身局限；"
        "这些结果只能作为事件研究/描述性关联，不能写成无条件因果效应，也不能与 ST 主研究的 ATT 直接等同。"
        "稳健性（事件前趋势、T-40 安慰剂、严格 k=3、替代窗口、剔除 T 日极端/一字板）详见 extra_robustness.csv/md；"
        f"涨跌停组 matched 覆盖全量仅约 {sample_counts['limit_up']['coverage_of_full_final']*100:.1f}%/{sample_counts['limit_down']['coverage_of_full_final']*100:.1f}%，且匹配后 SMD 未完全达标，解读时需保留这些限制。"
    )
    risk = [
        "事件类型内生/技术性：涨停/跌停的 T 日收益被涨跌停价机械截断，不能把 T 日收益或 [0,+k] CAR 当成连续处理效应；极端波动事件以 |T 日收益|>=15% 定义，本身即结果变量，只能描述事件后路径与量能，不能作无条件因果。",
        "停牌复牌自身局限：T-1/T-2（及更长停牌期）treated 日收益按 0 记录，pre [-60,-11] 与参考日 τ=-1 会被停牌机制污染；停牌时长 5–75 日、复牌跳变、停牌原因（重组/核查/ST 等）不可观测；T 不是公告日。",
        "匹配与平衡：t31 为 exact event_date+industry、4 特征最近邻、无 PS/卡尺、部分匹配、可跨事件复用；after max|SMD| 分别约 "
        f"suspend {sample_counts['suspend_resume']['smd_max_after']:.3f}、limit_up {sample_counts['limit_up']['smd_max_after']:.3f}、"
        f"limit_down {sample_counts['limit_down']['smd_max_after']:.3f}、extreme_pos {sample_counts['extreme_move_pos']['smd_max_after']:.3f}、"
        f"extreme_neg {sample_counts['extreme_move_neg']['smd_max_after']:.3f}，除 limit_up 外均明显>0.1；仅 4 个可观测特征，pe/pb 仅诊断；残余选择与不可观测混杂无法排除。",
        "样本覆盖与外部效度：limit_up/limit_down 全量 final 事件分别 "
        f"{sample_counts['limit_up']['full_final_events']}/{sample_counts['limit_down']['full_final_events']}，"
        f"匹配仅取 {sample_counts['limit_up']['matching_sample_events']}/{sample_counts['limit_down']['matching_sample_events']} 事件"
        f"（coverage {sample_counts['limit_up']['coverage_of_full_final']*100:.2f}%/{sample_counts['limit_down']['coverage_of_full_final']*100:.2f}%）；"
        f"suspend {sample_counts['suspend_resume']['matched_events']}/{sample_counts['suspend_resume']['full_final_events']}（{sample_counts['suspend_resume']['coverage_of_full_final']*100:.2f}%）、"
        f"extreme_pos {sample_counts['extreme_move_pos']['matched_events']}/{sample_counts['extreme_move_pos']['full_final_events']}（{sample_counts['extreme_move_pos']['coverage_of_full_final']*100:.2f}%）、"
        f"extreme_neg {sample_counts['extreme_move_neg']['matched_events']}/{sample_counts['extreme_move_neg']['full_final_events']}（{sample_counts['extreme_move_neg']['coverage_of_full_final']*100:.2f}%）；"
        "覆盖率低的方向尤其不能外推到全事件池；事件在年份/行业高度聚集（C39 计算机通信电子最多），存在事件间横截面相关与重叠。",
        "事件依赖与定义：同一股票同类型涨跌停 20 个交易行内只保留第一次（t31 去聚类），但仍可能有跨类型/跨窗口重叠；极端波动排除 T 日涨跌停/一字板后定义；停牌复牌排除 T 日 ST 变化；事件定义、去重与候选池选择均会影响结果，稳健性仅覆盖部分维度（未做无放回匹配、bootstrap、其他事件定义、公告日对齐、长期动态）。",
        "估计与推断：事件层标准误按 treated symbol 聚类 CR1，但事件日期/行业聚集、对照跨事件复用、同一股票多个事件（不同 event_id）可能导致相关；DID 为 [-1,+20] 双向 FE，含 T 日（涨跌停截断）与 T-1/T-2 停牌零收益，结构性假设在停牌/涨跌停下不成立，只作补充；未做多重检验校正，year 异质性为描述性。",
        "数据与实现：t31 数据层为真实 market.duckdb（只读），本脚本未写 DB；所有数字来自 extra_estimate.py 本次运行；复算需 MARKET_DB 指向 market.duckdb 且 t31 的 extra_events/extra_matched 存在；本结果与 ST 主研究共用 did_estimate 事件层口径，但事件定义/对照不同，不能直接混用或比较绝对大小。",
    ]
    payload = {"agent": "extra_event_study", "as_of": as_of, "universe": sorted(universe),
               "params": params, "metrics": group_metrics, "conclusion": conclusion, "risk": risk}
    with open(EXTRA_RESULTS, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    print(f"[out] extra_results.json universe={len(universe)} groups={len(group_metrics)}", flush=True)
    print(f"[out] extra_table={len(table_rows)} extra_robustness={len(rob_rows)} extra_car_events={sum(len(x) for x in car_rows)}", flush=True)


if __name__ == "__main__":
    main()
