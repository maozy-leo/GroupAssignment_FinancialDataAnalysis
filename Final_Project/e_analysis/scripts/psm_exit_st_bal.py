#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ST 摘帽“仍 ST”对照的平衡性改进实验（t21）。

候选池定义保持不变（与 t19 strict 相同）：
  同事件日、同行业、tradable=true、事件日前 >=250 个价格观测、
  事件日 is_st=true 且 [T,T+20] 的 21 个观测内始终 is_st=true、
  6 个事件前特征完整、不是事件公司自身。

只改变匹配规则并比较（不删除协变量、不修改事件样本）：
  - PS 卡尺 0.1/0.15/0.2 × SD(ps_logit)；
  - 匹配比例 1:1、1:2、1:3；
  - log_mktcap 显式卡尺 0.2/0.25/0.3 × SD(log_mktcap)；
  - log_mktcap 优先最近邻；
  - 上述组合。
所有变体共用同一条件 Logit（与 t19 strict 相同：6 特征 + ret/vol/turnover 平方项，
1%/99% winsorize 后 z-score，事件层固定效应）。
匹配后报告 6 个协变量的 SMD；目标 max|SMD|<0.1，优先保留 >=80 个事件。

输出：
  matched_exit_st_bal.csv / balance_exit_st_bal.csv /
  psm_exit_st_bal_summary.json（另可输出 selected unmatched 的明细 CSV）。

用法：
  python e_analysis/scripts/psm_exit_st_bal.py [--db PATH] [--events PATH] [--outdir DATA_DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_EVENTS = E_ROOT / "data" / "events_exit.csv"
DEFAULT_OUTDIR = E_ROOT / "data"

import psm_exit_st as base  # reuse SQL definitions and conditional logit

FEATURES = base.FEATURES
MATCHED_COLUMNS = base.MATCHED_COLUMNS
UNMATCHED_COLUMNS = base.UNMATCHED_COLUMNS
SMD_THRESHOLD = 0.10


def r6(x) -> float:
    return round(float(x), 6)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def match_and_balance(
    eligible: pd.DataFrame,
    candidates: pd.DataFrame,
    treated_scores: pd.DataFrame,
    sd_ps_logit: float,
    sd_cov: dict,
    variant: dict,
    winsor_bounds: dict,
) -> dict:
    """Run one matching rule; return matched/balance/variant metrics."""
    caliper = float(variant["caliper_mult"]) * sd_ps_logit
    k_neighbors = int(variant["k_neighbors"])
    lmc_cap_mult = variant.get("lmc_cap_mult")
    feature_caps = variant.get("feature_caps") or {}
    priority = variant.get("priority", "ps")
    cap_desc = (
        f" | log_mktcap cap {lmc_cap_mult}*SD" if lmc_cap_mult is not None else ""
    )
    for f, mult in feature_caps.items():
        cap_desc += f" | {f} cap {mult}*SD"
    rule = (
        f"PS caliper {variant['caliper_mult']}*SD(ps_logit), 1:{k_neighbors}, "
        f"priority={priority}{cap_desc}"
    )

    cand_groups = {eid: g for eid, g in candidates.groupby("event_id", sort=False)}
    matched_rows = []
    unmatched_rows = []
    matched_count = 0

    for eid, t in eligible.set_index("event_id").sort_index().iterrows():
        t_ps = float(treated_scores.loc[eid, "ps"])
        t_eta = float(treated_scores.loc[eid, "ps_logit"])
        g = cand_groups.get(eid)
        n_cand = 0 if g is None else int(len(g))
        base_unmatched = {
            "event_id": eid,
            "symbol": t["symbol"],
            "event_date": t["event_date"],
            "year": int(t["year"]),
            "industry": t["industry"],
            "missing_fields": "",
            "ps": t_ps,
            "ps_logit": t_eta,
        }
        if n_cand == 0:
            unmatched_rows.append(
                {
                    **base_unmatched,
                    "reason": "no_eligible_control_candidates",
                    "n_candidate_controls": 0,
                    "n_candidates_within_caliper": 0,
                    "min_ps_distance": np.nan,
                }
            )
            continue

        g2 = g.copy()
        g2["ps_distance"] = np.abs(g2["ps_logit"].to_numpy(float) - t_eta)
        within_ps = g2[g2["ps_distance"] <= caliper]
        if len(within_ps) == 0:
            unmatched_rows.append(
                {
                    **base_unmatched,
                    "reason": "no_control_within_caliper",
                    "n_candidate_controls": n_cand,
                    "n_candidates_within_caliper": 0,
                    "min_ps_distance": float(g2["ps_distance"].min()),
                }
            )
            continue

        within = within_ps.copy()
        if lmc_cap_mult is not None:
            cap = float(lmc_cap_mult) * sd_cov["log_mktcap"]
            within = within[
                (within["log_mktcap"] - float(t["log_mktcap"])).abs() <= cap
            ]
        for f, mult in feature_caps.items():
            cap = float(mult) * sd_cov[f]
            within = within[(within[f] - float(t[f])).abs() <= cap]
        if len(within) == 0:
            unmatched_rows.append(
                {
                    **base_unmatched,
                    "reason": "no_control_within_covariate_caps",
                    "n_candidate_controls": n_cand,
                    "n_candidates_within_caliper": int(len(within_ps)),
                    "min_ps_distance": float(g2["ps_distance"].min()),
                }
            )
            continue

        if priority == "log_mktcap":
            within = within.assign(
                lmc_distance=(within["log_mktcap"] - float(t["log_mktcap"])).abs()
            ).sort_values(
                ["lmc_distance", "ps_distance", "control_symbol"], kind="mergesort"
            )
        else:
            within = within.sort_values(
                ["ps_distance", "control_symbol"], kind="mergesort"
            )
        ok = within.head(k_neighbors)
        k = int(len(ok))
        matched_count += 1
        match_id = f"M{matched_count:04d}"
        row_base = {
            "event_id": eid,
            "match_id": match_id,
            "event_date": t["event_date"],
            "year": int(t["year"]),
            "industry": t["industry"],
            "treated_symbol": t["symbol"],
        }
        matched_rows.append(
            {
                **row_base,
                "symbol": t["symbol"],
                "is_treated": 1,
                "match_rank": 0,
                "control_symbol": "",
                "ps": t_ps,
                "ps_logit": t_eta,
                "ps_distance": 0.0,
                **{c: t[c] for c in FEATURES},
                "turnover_valid_days": int(t["turnover_valid_days"]),
                "n_pre": int(t["n_pre"]),
                "n_controls_in_set": k,
            }
        )
        for rank, (_, r) in enumerate(ok.iterrows(), start=1):
            matched_rows.append(
                {
                    **row_base,
                    "symbol": r["control_symbol"],
                    "is_treated": 0,
                    "match_rank": rank,
                    "control_symbol": r["control_symbol"],
                    "ps": float(r["ps"]),
                    "ps_logit": float(r["ps_logit"]),
                    "ps_distance": float(r["ps_distance"]),
                    **{c: r[c] for c in FEATURES},
                    "turnover_valid_days": int(r["turnover_valid_days"]),
                    "n_pre": int(r["n_pre"]),
                    "n_controls_in_set": k,
                }
            )

    matched = pd.DataFrame(matched_rows)
    if len(matched) == 0:
        raise RuntimeError(f"variant {variant['name']} matched zero events")
    matched = matched.sort_values(
        ["event_id", "is_treated", "match_rank"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    matched = matched[MATCHED_COLUMNS]
    unmatched = pd.DataFrame(unmatched_rows)
    if len(unmatched) == 0:
        unmatched = pd.DataFrame(columns=UNMATCHED_COLUMNS)
    else:
        for c in UNMATCHED_COLUMNS:
            if c not in unmatched.columns:
                unmatched[c] = np.nan
        unmatched = unmatched[UNMATCHED_COLUMNS].sort_values("event_id", kind="mergesort").reset_index(drop=True)
        for c in ["n_candidate_controls", "n_candidates_within_caliper"]:
            unmatched[c] = unmatched[c].fillna(0).astype(int)

    mt = matched[matched["is_treated"] == 1]
    mc = matched[matched["is_treated"] == 0]
    # Raw balance (before vs after); winsor auxiliary uses same t19 bounds.
    balance_rows = []
    for f in FEATURES:
        t_before = eligible[f].to_numpy(float)
        c_before = candidates[f].to_numpy(float)
        t_after = mt[f].to_numpy(float)
        c_after = mc[f].to_numpy(float)
        lo, hi = winsor_bounds[f]
        balance_rows.append(
            {
                "variable": f,
                "n_treated_before": int(len(eligible)),
                "n_control_before": int(len(candidates)),
                "mean_treated_before": float(np.mean(t_before)),
                "mean_control_before": float(np.mean(c_before)),
                "smd_before": base.smd(t_before, c_before),
                "n_treated_after": int(len(mt)),
                "n_control_after": int(len(mc)),
                "mean_treated_after": float(np.mean(t_after)),
                "mean_control_after": float(np.mean(c_after)),
                "smd_after": base.smd(t_after, c_after),
                "abs_smd_after": abs(base.smd(t_after, c_after)),
                "pass_abs_smd_after_lt_0.1": bool(abs(base.smd(t_after, c_after)) < SMD_THRESHOLD),
                "smd_before_winsor": base.smd(np.clip(t_before, lo, hi), np.clip(c_before, lo, hi)),
                "smd_after_winsor": base.smd(np.clip(t_after, lo, hi), np.clip(c_after, lo, hi)),
            }
        )
    balance = pd.DataFrame(balance_rows)
    max_before = float(balance["smd_before"].abs().max())
    max_after = float(balance["smd_after"].abs().max())
    max_after_w = float(balance["smd_after_winsor"].abs().max())
    kdist = mt["n_controls_in_set"].astype(int).value_counts().sort_index()
    kdist = {str(int(k)): int(v) for k, v in kdist.items()}
    reason_counts = unmatched["reason"].value_counts().to_dict() if len(unmatched) else {}
    for reason in ["missing_event_day_total_market_cap", "missing_pre_event_features",
                   "no_eligible_control_candidates", "no_control_within_caliper",
                   "no_control_within_covariate_caps"]:
        reason_counts.setdefault(reason, 0)

    return {
        "variant": variant,
        "rule": rule,
        "caliper_value": r6(caliper),
        "matched": matched,
        "balance": balance,
        "unmatched": unmatched,
        "counts": {
            "n_events_input": int(len(eligible)),
            "n_events_matched": int(len(mt)),
            "n_events_unmatched_total": int(len(unmatched)),
            "n_treated_rows": int(len(mt)),
            "n_control_rows": int(len(mc)),
            "n_matched_rows_total": int(len(matched)),
            "match_success_rate": r6(len(mt) / len(eligible)),
            "matching_ratio_controls_per_treated": r6(len(mc) / len(mt)),
            "k_distribution": kdist,
            "n_events_full_1_to_3": int((mt["n_controls_in_set"] == 3).sum()),
            "n_events_partial": int((mt["n_controls_in_set"] < 3).sum()),
        },
        "unmatched_by_reason": {k: int(v) for k, v in reason_counts.items()},
        "balance_metrics": {
            "max_abs_smd_before": r6(max_before),
            "max_abs_smd_after": r6(max_after),
            "max_abs_smd_after_winsor": r6(max_after_w),
            "all_abs_smd_after_lt_0.1": bool(max_after < SMD_THRESHOLD),
            "by_variable": {
                row["variable"]: {
                    "smd_before": r6(row["smd_before"]),
                    "smd_after": r6(row["smd_after"]),
                    "smd_after_winsor": r6(row["smd_after_winsor"]),
                }
                for _, row in balance.iterrows()
            },
        },
        "target_met": bool(max_after < SMD_THRESHOLD),
        "events_ge_80": bool(len(mt) >= 80),
    }


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="t21 仍 ST 对照平衡性改进实验")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    db_path = args.db.resolve()
    events_path = args.events.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(events_path)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register(
            "events_df",
            events[["event_id", "symbol", "event_date", "industry", "total_market_cap"]].copy(),
        )
        con.execute(base.FEATURE_SQL)
        treated_all = con.execute(base.TREATED_SQL).df()
        candidates_raw = con.execute(base.CANDIDATE_SQL_STRICT).df()
    finally:
        con.close()

    treated_all["event_date"] = pd.to_datetime(treated_all["event_date"])
    treated_all["year"] = treated_all["event_date"].dt.year.astype(int)
    candidates_raw["event_date"] = pd.to_datetime(candidates_raw["event_date"])
    candidates_raw["year"] = candidates_raw["event_date"].dt.year.astype(int)
    candidates = candidates_raw.dropna(subset=FEATURES).reset_index(drop=True)

    drop_m6 = treated_all["eventday_mktcap"].isna()
    drop_pre = (~drop_m6) & treated_all[FEATURES].isna().any(axis=1)
    eligible = (
        treated_all[~drop_m6 & ~drop_pre]
        .sort_values("event_id", kind="mergesort")
        .reset_index(drop=True)
    )
    eligible_ids = set(eligible["event_id"])
    candidates = candidates[candidates["event_id"].isin(eligible_ids)].reset_index(drop=True)

    # Fit the same conditional logit as t19 strict (pooled eligible + strict candidates).
    tr = eligible[["event_id", "symbol", "event_date", "industry"] + FEATURES].copy()
    tr["is_treated"] = 1
    ct = candidates[["event_id", "control_symbol", "event_date", "industry"] + FEATURES].rename(
        columns={"control_symbol": "symbol"}
    ).copy()
    ct["is_treated"] = 0
    stack = pd.concat(
        [
            tr[["event_id", "symbol", "event_date", "industry"] + FEATURES + ["is_treated"]],
            ct[["event_id", "symbol", "event_date", "industry"] + FEATURES + ["is_treated"]],
        ],
        ignore_index=True,
    )
    winsor_bounds = {}
    for c in FEATURES:
        lo, hi = stack[c].quantile(list(base.WINSOR_Q)).tolist()
        winsor_bounds[c] = (float(lo), float(hi))
        stack[c + "_w"] = stack[c].clip(lo, hi)
    wcols = [c + "_w" for c in FEATURES]
    z_mean = stack[wcols].mean()
    z_sd = stack[wcols].std(ddof=1)
    Z0 = ((stack[wcols] - z_mean) / z_sd).to_numpy(dtype=float)
    sq_parts = []
    term_names = list(FEATURES)
    for c in base.SQ_TERMS:
        j = FEATURES.index(c)
        sq_parts.append(Z0[:, j] ** 2)
        term_names.append(c + "_sq")
    X = np.column_stack([Z0] + sq_parts)
    y = stack["is_treated"].to_numpy(dtype=float)
    event_ids_sorted = eligible["event_id"].tolist()
    event_to_group = {eid: i for i, eid in enumerate(event_ids_sorted)}
    groups = [
        np.where(stack["event_id"].map(event_to_group).to_numpy() == g)[0]
        for g in range(len(event_ids_sorted))
    ]
    beta, beta_se, n_iter, converged = base.fit_conditional_logit(X, groups, y)
    if not converged:
        raise RuntimeError("conditional logit did not converge")
    ps_logit = X @ beta
    ps = sigmoid(ps_logit)
    sd_ps_logit = float(np.std(ps_logit, ddof=1))
    stack["ps"] = ps
    stack["ps_logit"] = ps_logit
    treated_scores = (
        stack.loc[stack["is_treated"] == 1, ["event_id", "ps", "ps_logit"]]
        .set_index("event_id").sort_index()
    )
    cand_scores = stack.loc[stack["is_treated"] == 0, ["ps", "ps_logit"]].reset_index(drop=True)
    if len(cand_scores) != len(candidates):
        raise AssertionError("candidate scores length mismatch")
    candidates["ps"] = cand_scores["ps"].to_numpy()
    candidates["ps_logit"] = cand_scores["ps_logit"].to_numpy()
    sd_cov = {c: float(stack[c].std(ddof=1)) for c in FEATURES}

    variants = [
        {"name": "V0_t19_baseline_c0.20_k3", "caliper_mult": 0.20, "k_neighbors": 3},
        {"name": "V1_caliper0.15_k3", "caliper_mult": 0.15, "k_neighbors": 3},
        {"name": "V2_caliper0.10_k3", "caliper_mult": 0.10, "k_neighbors": 3},
        {"name": "V3_caliper0.20_k2", "caliper_mult": 0.20, "k_neighbors": 2},
        {"name": "V4_caliper0.20_k1", "caliper_mult": 0.20, "k_neighbors": 1},
        {"name": "V5_caliper0.15_k2", "caliper_mult": 0.15, "k_neighbors": 2},
        {"name": "V6_caliper0.20_k3_lmc0.30SD", "caliper_mult": 0.20, "k_neighbors": 3, "lmc_cap_mult": 0.30},
        {"name": "V7_caliper0.20_k3_lmc0.25SD", "caliper_mult": 0.20, "k_neighbors": 3, "lmc_cap_mult": 0.25},
        {"name": "V8_caliper0.20_k3_lmc0.20SD", "caliper_mult": 0.20, "k_neighbors": 3, "lmc_cap_mult": 0.20},
        {"name": "V9_caliper0.15_k3_lmc0.25SD", "caliper_mult": 0.15, "k_neighbors": 3, "lmc_cap_mult": 0.25},
        {"name": "V10_caliper0.20_k3_priority_lmc", "caliper_mult": 0.20, "k_neighbors": 3, "priority": "log_mktcap"},
        {"name": "V11_caliper0.20_k2_priority_lmc", "caliper_mult": 0.20, "k_neighbors": 2, "priority": "log_mktcap"},
        {"name": "V12_caliper0.20_k3_featcap0.5SD", "caliper_mult": 0.20, "k_neighbors": 3,
         "feature_caps": {c: 0.5 for c in FEATURES}},
    ]

    results = []
    for v in variants:
        res = match_and_balance(
            eligible, candidates, treated_scores, sd_ps_logit, sd_cov, v, winsor_bounds
        )
        results.append(res)
        print(
            f"[{v['name']}] matched={res['counts']['n_events_matched']} "
            f"controls={res['counts']['n_control_rows']} k={res['counts']['k_distribution']} "
            f"SMD after={res['balance_metrics']['max_abs_smd_after']} "
            f"target={res['target_met']} rule={res['rule']}"
        )

    feasible = [r for r in results if r["events_ge_80"]]
    target_pool = [r for r in feasible if r["target_met"]]
    if target_pool:
        selected = sorted(
            target_pool,
            key=lambda r: (-r["counts"]["n_events_matched"], r["balance_metrics"]["max_abs_smd_after"]),
        )[0]
        selection_rule = "达标 (<0.1) 且事件数>=80 的变体中优先保留最多事件；并列取 min max|SMD|"
    elif feasible:
        selected = sorted(
            feasible,
            key=lambda r: (r["balance_metrics"]["max_abs_smd_after"], -r["counts"]["n_events_matched"]),
        )[0]
        selection_rule = "无达标变体：在事件数>=80 的变体中取 min max|SMD|；并列取最多事件"
    else:
        selected = sorted(results, key=lambda r: r["balance_metrics"]["max_abs_smd_after"])[0]
        selection_rule = "没有变体达到>=80事件：取 min max|SMD|"

    # Variant summaries (without huge per-event details)
    variants_summary = []
    for r in results:
        variants_summary.append(
            {
                "name": r["variant"]["name"],
                "rule": r["rule"],
                "params": r["variant"],
                "counts": r["counts"],
                "unmatched_by_reason": r["unmatched_by_reason"],
                "balance_metrics": r["balance_metrics"],
                "target_met": r["target_met"],
                "events_ge_80": r["events_ge_80"],
                "selected": r is selected,
            }
        )

    matched_out = selected["matched"].copy()
    matched_out["event_date"] = pd.to_datetime(matched_out["event_date"]).dt.strftime("%Y-%m-%d")
    for c in ["year", "is_treated", "match_rank", "n_pre", "turnover_valid_days", "n_controls_in_set"]:
        matched_out[c] = matched_out[c].astype(int)
    matched_out.to_csv(outdir / "matched_exit_st_bal.csv", index=False, encoding="utf-8", lineterminator="\n")

    balance_out = selected["balance"].copy()
    balance_out.to_csv(
        outdir / "balance_exit_st_bal.csv", index=False, encoding="utf-8",
        lineterminator="\n", float_format="%.6f"
    )

    unmatched_out = selected["unmatched"].copy()
    if len(unmatched_out) > 0:
        unmatched_out["event_date"] = pd.to_datetime(unmatched_out["event_date"]).dt.strftime("%Y-%m-%d")
        unmatched_out["year"] = unmatched_out["year"].astype(int)
        for c in ["n_candidate_controls", "n_candidates_within_caliper"]:
            unmatched_out[c] = unmatched_out[c].astype(int)
    unmatched_out.to_csv(outdir / "unmatched_exit_st_bal.csv", index=False, encoding="utf-8", lineterminator="\n")

    summary = {
        "meta": {
            "events_file": "events_exit.csv",
            "database": "market.duckdb",
            "input_events": int(len(events)),
            "eligible_events": int(len(eligible)),
            "candidate_pool_definition": "strict still-ST: same event_date+industry, is_st=true, tradable=true, "
            "n_pre>=250, 6 features complete at T-1 and before, and is_st=true for all 21 rows [T,T+20]",
            "control_group": "still ST control (is_st=true); t19 strict candidate pool",
            "feature_timing": "T-1 及之前",
        },
        "candidate_pool": {
            "n_candidates_features_complete": int(len(candidates)),
            "n_events_with_candidates": int(candidates["event_id"].nunique()),
            "n_events_zero_candidates": int(len(eligible) - candidates["event_id"].nunique()),
            "n_candidates_total_all_note": "t19 strict 报告：全候选 2058 / 特征完整 2023；本脚本使用特征完整 2023",
            "candidate_ids_note": "候选池定义未改变；只改变匹配规则",
        },
        "ps_model": {
            "type": "conditional_logit_event_fixed_effects",
            "terms": term_names,
            "winsorization": {"lower_quantile": base.WINSOR_Q[0], "upper_quantile": base.WINSOR_Q[1],
                             "bounds": {c: [r6(winsor_bounds[c][0]), r6(winsor_bounds[c][1])] for c in FEATURES}},
            "standardization": {"mean": {c: r6(z_mean[c + "_w"]) for c in FEATURES},
                                "std": {c: r6(z_sd[c + "_w"]) for c in FEATURES}},
            "coefficients": {name: r6(val) for name, val in zip(term_names, beta)},
            "std_errors": {name: r6(val) for name, val in zip(term_names, beta_se)},
            "n_iter": int(n_iter), "converged": bool(converged),
            "n_estimation_rows": int(len(stack)),
            "ps_logit_sd": r6(sd_ps_logit),
            "covariate_sd_raw": {c: r6(sd_cov[c]) for c in FEATURES},
        },
        "matching_variants": variants_summary,
        "selection_rule": selection_rule,
        "selected_variant": selected["variant"]["name"],
        "selected": {
            "name": selected["variant"]["name"],
            "rule": selected["rule"],
            "params": selected["variant"],
            "counts": selected["counts"],
            "unmatched_by_reason": selected["unmatched_by_reason"],
            "balance_metrics": selected["balance_metrics"],
            "target_met": selected["target_met"],
            "events_ge_80": selected["events_ge_80"],
        },
        "files": {
            "matched": "matched_exit_st_bal.csv",
            "balance": "balance_exit_st_bal.csv",
            "unmatched": "unmatched_exit_st_bal.csv",
            "summary": "psm_exit_st_bal_summary.json",
        },
        "notes": [
            "候选池与 t19 strict 相同：同事件日、同行业、事件日 is_st=true、tradable=true、事件日前>=250观测、6个事件前特征完整、[T,T+20] 的21个观测内始终 is_st=true。",
            "只改变匹配规则（PS卡尺、匹配比、log_mktcap显式卡尺、log_mktcap优先）；未删除协变量、未重定义/修改事件样本。",
            f"Best rule: {selected['rule']}；结果 max|SMD_after|={selected['balance_metrics']['max_abs_smd_after']}，target<0.1={selected['target_met']}。",
            "平衡指标为原始（未winsorize）特征的未加权 SMD；winsorize 只用于PS估计，winsor SMD 作为辅助。",
            f"事件数约束：本次选定 {selected['counts']['n_events_matched']} 事件（目标尽量>=80）；如 target 未达标，summary 仍如实报告全部变体。",
        ],
    }
    with open(outdir / "psm_exit_st_bal_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"[psm_exit_st_bal] selected={selected['variant']['name']} matched={selected['counts']['n_events_matched']} "
          f"target={selected['target_met']} maxSMD={selected['balance_metrics']['max_abs_smd_after']}")
    print(f"[psm_exit_st_bal] matched_exit_st_bal.csv -> {outdir / 'matched_exit_st_bal.csv'}")
    print(f"[psm_exit_st_bal] balance_exit_st_bal.csv -> {outdir / 'balance_exit_st_bal.csv'}")
    print(f"[psm_exit_st_bal] unmatched_exit_st_bal.csv -> {outdir / 'unmatched_exit_st_bal.csv'}")
    print(f"[psm_exit_st_bal] psm_exit_st_bal_summary.json -> {outdir / 'psm_exit_st_bal_summary.json'}")


if __name__ == "__main__":
    main()
