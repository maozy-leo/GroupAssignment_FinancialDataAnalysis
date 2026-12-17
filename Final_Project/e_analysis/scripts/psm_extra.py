#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t31: matching / balance for extra E event families.

Method
------
Within exact (event_date, industry) cells, match each event to up to 1:3 clean
controls by nearest standardized 4-feature distance:
    log_mktcap, ret_60, vol_60, turnover_20
  (features at T use strictly T-1 and earlier; suspend-resume treated features
   use pre-suspension data, looked up at the row after the last tradable day).
Controls: tradable at T, t-1 non-suspended (no suspend_resume), not any T-day
extra event (limit up/down, one-price, extreme >=15%), not the event company,
pre>=250, non-missing 4 matching features.  Controls may be reused across
events; partial matching allowed.  No PS model is fit; match_distance is the
Euclidean distance in these standardized 4 features.  Output keeps the base
matched.csv keys needed by did_estimate.load_data plus feature columns.

Only extra_* files are written.  DB remains read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from extra_common import (  # noqa: E402
    ALL_FEATURES,
    DEFAULT_DATA,
    DEFAULT_DB,
    FEATURE_SQL,
    FEATURES,
    FLAG_ROWS_SQL,
)

K_NEIGHBORS = 3
MATCH_SPECS = [
    ("suspend_resume", "extra_events_suspend_resume.csv", "suspend_resume"),
    ("limit_up", "extra_events_limit_up.csv", "limit_up"),
    ("limit_down", "extra_events_limit_down.csv", "limit_down"),
    ("extreme_move_pos", "extra_events_extreme_move_pos.csv", "extreme_move"),
    ("extreme_move_neg", "extra_events_extreme_move_neg.csv", "extreme_move"),
]


def r6(x):
    if x is None:
        return None
    return round(float(x), 6)


def smd(t: pd.Series, c: pd.Series):
    t = pd.to_numeric(t, errors="coerce").dropna().to_numpy(float)
    c = pd.to_numeric(c, errors="coerce").dropna().to_numpy(float)
    if len(t) < 2 or len(c) < 2:
        return None
    den = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    if not np.isfinite(den) or den == 0:
        return 0.0
    return float((t.mean() - c.mean()) / den)


def balance_block(treated: pd.DataFrame, controls: pd.DataFrame) -> dict:
    by = {}
    max_abs = 0.0
    for f in FEATURES:
        s = smd(treated[f], controls[f])
        by[f] = {
            "mean_treated": r6(treated[f].mean()) if len(treated) else None,
            "mean_control": r6(controls[f].mean()) if len(controls) else None,
            "smd": r6(s),
        }
        if s is not None:
            max_abs = max(max_abs, abs(s))
    return {
        "n_treated": int(len(treated)),
        "n_control": int(len(controls)),
        "by_variable": by,
        "max_abs_smd": r6(max_abs),
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Extra event matching (t31)")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--datadir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--k", type=int, default=K_NEIGHBORS)
    args = ap.parse_args()
    db_path = args.db.resolve()
    datadir = args.datadir.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    k_n = int(args.k)
    t0 = time.time()

    event_summary = json.loads((datadir / "extra_events_summary.json").read_text(encoding="utf-8"))
    frames = []
    for group, fname, event_type in MATCH_SPECS:
        df = pd.read_csv(datadir / fname)
        if "in_match_sample" in df.columns:
            df = df[df["in_match_sample"].astype(str).str.lower().isin(["true", "1"])].copy()
        df["match_group"] = group
        df["event_type"] = event_type
        df["event_date"] = pd.to_datetime(df["event_date"])
        if "feature_date" in df.columns:
            df["feature_date"] = pd.to_datetime(df["feature_date"])
        frames.append(df)
    events = pd.concat(frames, ignore_index=True, sort=False)
    if "treated_symbol" not in events.columns:
        events["treated_symbol"] = events["symbol"]
    events = events.sort_values(["match_group", "event_id"], kind="mergesort").reset_index(drop=True)
    events["year"] = pd.to_datetime(events["event_date"]).dt.year.astype(int)

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE flag_rows AS " + FLAG_ROWS_SQL)
        con.execute("CREATE OR REPLACE TEMP TABLE flag_keys AS SELECT DISTINCT symbol, date FROM flag_rows")
        con.execute(FEATURE_SQL)
        # Candidate controls for all sampled events.
        register_cols = [
            "event_id", "match_group", "event_type", "direction", "event_date", "industry",
            "treated_symbol", "feature_date", "n_pre", "n_post",
        ]
        ev_reg = events[register_cols].copy()
        ev_reg["event_date"] = pd.to_datetime(ev_reg["event_date"])
        ev_reg["feature_date"] = pd.to_datetime(ev_reg["feature_date"])
        con.register("evsample", ev_reg)
        cand = con.execute(
            """
            SELECT
                e.event_id, e.match_group, e.event_type, e.direction, e.event_date,
                e.industry, e.treated_symbol, e.feature_date,
                f.symbol AS control_symbol,
                f.log_mktcap, f.pe_ttm, f.pb_mrq, f.ret_60, f.vol_60, f.turnover_20,
                f.turnover_valid_days, f.prev_tradable,
                f.rn - 1 AS n_pre, f.n_obs - f.rn AS n_post,
                f.date AS control_feature_date
            FROM evsample e
            JOIN feat f
              ON f.date = CAST(e.event_date AS DATE)
             AND f.industry = e.industry
            LEFT JOIN flag_keys rf
              ON rf.symbol = f.symbol AND rf.date = f.date
            WHERE f.tradable IS TRUE
              AND f.symbol <> e.treated_symbol
              AND f.rn >= 251
              AND rf.symbol IS NULL
              AND NOT (f.prev_tradable IS FALSE)
              AND f.log_mktcap IS NOT NULL
              AND f.ret_60 IS NOT NULL
              AND f.vol_60 IS NOT NULL
              AND f.turnover_20 IS NOT NULL
            ORDER BY e.event_id, f.symbol
            """
        ).df()
        cand["event_date"] = pd.to_datetime(cand["event_date"])
        cand["feature_date"] = pd.to_datetime(cand["feature_date"])
        cand["control_feature_date"] = pd.to_datetime(cand["control_feature_date"])

        tr = con.execute(
            """
            SELECT
                e.event_id,
                f.log_mktcap, f.pe_ttm, f.pb_mrq, f.ret_60, f.vol_60, f.turnover_20,
                f.turnover_valid_days,
                f.rn - 1 AS treat_n_pre, f.n_obs - f.rn AS treat_n_post
            FROM evsample e
            LEFT JOIN feat f
              ON f.symbol = e.treated_symbol
             AND f.date = CAST(e.feature_date AS DATE)
            """
        ).df()
    finally:
        con.close()

    events = events.merge(tr, on="event_id", how="left", validate="one_to_one")
    events["event_date"] = pd.to_datetime(events["event_date"])
    events["feature_date"] = pd.to_datetime(events["feature_date"])

    required = ["log_mktcap", "ret_60", "vol_60", "turnover_20"]
    events["features_ok"] = events[required].notna().all(axis=1)
    # Standardization scale from each group's unmatched clean candidate pool.
    sd_by_group = {}
    for g, gdf in cand.groupby("match_group", sort=False):
        sd = gdf[FEATURES].astype(float).std(ddof=1)
        sd = sd.where(sd > 0, 1.0).fillna(1.0)
        sd_by_group[g] = sd.to_numpy(float)
    cand_by_event = {eid: g for eid, g in cand.groupby("event_id", sort=False)}

    matched_rows = []
    unmatched_rows = []
    event_stats = []
    match_no = 0
    for r in events.itertuples(index=False):
        eid = r.event_id
        g = cand_by_event.get(eid)
        if not bool(r.features_ok):
            unmatched_rows.append({
                "event_id": eid, "match_group": r.match_group, "event_type": r.event_type,
                "direction": r.direction, "event_date": r.event_date, "industry": r.industry,
                "treated_symbol": r.treated_symbol, "reason": "treated_features_missing",
                "n_candidates": 0,
            })
            event_stats.append((r.match_group, eid, 0, "treated_features_missing"))
            continue
        if g is None or len(g) == 0:
            unmatched_rows.append({
                "event_id": eid, "match_group": r.match_group, "event_type": r.event_type,
                "direction": r.direction, "event_date": r.event_date, "industry": r.industry,
                "treated_symbol": r.treated_symbol, "reason": "no_clean_candidate",
                "n_candidates": 0,
            })
            event_stats.append((r.match_group, eid, 0, "no_clean_candidate"))
            continue
        cvals = g[FEATURES].to_numpy(float)
        tvals = np.array([float(getattr(r, f)) for f in FEATURES])
        sd = sd_by_group.get(r.match_group, np.ones(len(FEATURES)))
        dist = np.sqrt(((cvals - tvals) / sd) ** 2).sum(axis=1)
        order = np.argsort(dist, kind="mergesort")
        k = int(min(k_n, len(g)))
        match_no += 1
        match_id = f"XM{match_no:05d}"
        chosen = g.iloc[order[:k]]
        row_base = {
            "event_id": eid, "match_id": match_id, "match_group": r.match_group,
            "event_type": r.event_type, "direction": r.direction,
            "event_date": r.event_date, "year": int(r.year), "industry": r.industry,
            "treated_symbol": r.treated_symbol, "n_controls_in_set": k,
        }
        matched_rows.append({
            **row_base,
            "symbol": r.treated_symbol, "is_treated": 1, "match_rank": 0,
            "control_symbol": "",
            "feature_date": r.feature_date,
            "log_mktcap": float(r.log_mktcap), "pe_ttm": r.pe_ttm, "pb_mrq": r.pb_mrq,
            "ret_60": float(r.ret_60), "vol_60": float(r.vol_60),
            "turnover_20": float(r.turnover_20), "turnover_valid_days": r.turnover_valid_days,
            "n_pre": int(r.n_pre) if pd.notna(r.n_pre) else int(r.treat_n_pre),
            "n_post": int(r.n_post) if pd.notna(r.n_post) else int(r.treat_n_post),
            "match_distance": 0.0,
        })
        for rank, (_, c) in enumerate(chosen.iterrows(), start=1):
            matched_rows.append({
                **row_base,
                "symbol": c["control_symbol"], "is_treated": 0, "match_rank": rank,
                "control_symbol": c["control_symbol"],
                "feature_date": c["control_feature_date"],
                "log_mktcap": float(c["log_mktcap"]), "pe_ttm": c["pe_ttm"], "pb_mrq": c["pb_mrq"],
                "ret_60": float(c["ret_60"]), "vol_60": float(c["vol_60"]),
                "turnover_20": float(c["turnover_20"]), "turnover_valid_days": c["turnover_valid_days"],
                "n_pre": int(c["n_pre"]), "n_post": int(c["n_post"]),
                "match_distance": float(dist[int(order[rank - 1])]),
            })
        event_stats.append((r.match_group, eid, k, None))

    matched = pd.DataFrame(matched_rows)
    unmatched = pd.DataFrame(unmatched_rows)
    if len(matched) == 0:
        raise RuntimeError("no events matched")
    matched["event_date"] = pd.to_datetime(matched["event_date"])
    matched["feature_date"] = pd.to_datetime(matched["feature_date"])
    matched = matched.sort_values(
        ["match_group", "event_date", "event_id", "is_treated", "match_rank"],
        ascending=[True, True, True, False, True], kind="mergesort",
    ).reset_index(drop=True)

    # Keep a compact, did_estimate-friendly column order, with extras at the end.
    base_cols = [
        "event_id", "match_id", "match_group", "event_type", "direction",
        "event_date", "year", "industry", "treated_symbol", "symbol", "is_treated",
        "match_rank", "control_symbol", "feature_date",
        "log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20",
        "turnover_valid_days", "n_pre", "n_post", "n_controls_in_set", "match_distance",
    ]
    matched = matched[base_cols]

    # Per-group coverage, k, and balance.
    matching_summary = {}
    balance_rows = []
    unmatched_summary = {}
    for group, fname, event_type in MATCH_SPECS:
        ev_g = events[events["match_group"] == group]
        m_g = matched[matched["match_group"] == group]
        u_g = unmatched[unmatched["match_group"] == group] if len(unmatched) else unmatched
        sd = pd.to_numeric(m_g.loc[m_g["is_treated"] == 1, "n_controls_in_set"], errors="coerce")
        kdist = sd.astype(int).value_counts().sort_index().to_dict()
        kdist = {str(int(k)): int(v) for k, v in kdist.items()}
        mt = m_g[m_g["is_treated"] == 1]
        mc = m_g[m_g["is_treated"] == 0]
        cand_g = cand[cand["match_group"] == group]
        # Before: unique clean candidates at these event dates/industries.
        if len(cand_g):
            cand_unique = cand_g.drop_duplicates(["event_date", "control_symbol"])
        else:
            cand_unique = cand_g
        before = balance_block(ev_g, cand_unique)
        after = balance_block(mt, mc)
        for f in FEATURES:
            balance_rows.append({
                "match_group": group, "event_type": event_type,
                "direction": ev_g["direction"].iloc[0] if len(ev_g) else "",
                "feature": f,
                "n_treated_before": before["n_treated"], "n_control_before": before["n_control"],
                "mean_treated_before": before["by_variable"][f]["mean_treated"],
                "mean_control_before": before["by_variable"][f]["mean_control"],
                "smd_before": before["by_variable"][f]["smd"],
                "n_treated_after": after["n_treated"], "n_control_after": after["n_control"],
                "mean_treated_after": after["by_variable"][f]["mean_treated"],
                "mean_control_after": after["by_variable"][f]["mean_control"],
                "smd_after": after["by_variable"][f]["smd"],
                "abs_smd_after": abs(after["by_variable"][f]["smd"]) if after["by_variable"][f]["smd"] is not None else None,
            })
        # full final counts from event builder
        if group == "suspend_resume":
            full_final = event_summary["counts"]["suspend_resume"]["final"]
            sample_seed = None
        elif group == "limit_up":
            full_final = event_summary["counts"]["limit_up"]["final"]
            sample_seed = event_summary["counts"]["limit_up"]["seed"]
        elif group == "limit_down":
            full_final = event_summary["counts"]["limit_down"]["final"]
            sample_seed = event_summary["counts"]["limit_down"]["seed"]
        elif group == "extreme_move_pos":
            full_final = event_summary["counts"]["extreme_move"]["pos"]
            sample_seed = None
        else:
            full_final = event_summary["counts"]["extreme_move"]["neg"]
            sample_seed = None
        matching_summary[group] = {
            "event_type": event_type,
            "direction": ev_g["direction"].iloc[0] if len(ev_g) else "",
            "full_final_events": int(full_final),
            "matching_sample_events": int(len(ev_g)),
            "matched_events": int(len(mt)),
            "control_rows": int(len(mc)),
            "matched_rows": int(len(m_g)),
            "unmatched_events": int(len(u_g)),
            "match_rate_in_sample": r6(len(mt) / len(ev_g)) if len(ev_g) else None,
            "coverage_of_full_final": r6(len(mt) / full_final) if full_final else None,
            "matching_sample_seed": sample_seed,
            "k_distribution": kdist,
            "k": {
                "1": int((mt["n_controls_in_set"] == 1).sum()),
                "2": int((mt["n_controls_in_set"] == 2).sum()),
                "3": int((mt["n_controls_in_set"] == 3).sum()),
            },
            "candidate_pool_unique": int(len(cand_unique)),
            "candidate_rows_for_sample_events": int(len(cand_g)),
            "balance_before_after": {
                "before": before, "after": after,
                "max_abs_smd_before": before["max_abs_smd"],
                "max_abs_smd_after": after["max_abs_smd"],
            },
            "unmatched_by_reason": {
                k: int(v) for k, v in (u_g["reason"].value_counts().to_dict().items() if len(u_g) else [])
            },
        }

    matched_out = matched.copy()
    matched_out["event_date"] = pd.to_datetime(matched_out["event_date"]).dt.strftime("%Y-%m-%d")
    matched_out["feature_date"] = pd.to_datetime(matched_out["feature_date"]).dt.strftime("%Y-%m-%d")
    matched_out.to_csv(outdir / "extra_matched_all.csv", index=False, encoding="utf-8", lineterminator="\n")
    for group, fname, _ in MATCH_SPECS:
        matched_out[matched_out["match_group"] == group].to_csv(
            outdir / f"extra_matched_{group}.csv", index=False, encoding="utf-8", lineterminator="\n"
        )
    pd.DataFrame(balance_rows).to_csv(
        outdir / "extra_balance.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    if len(unmatched):
        uout = unmatched.copy()
        uout["event_date"] = pd.to_datetime(uout["event_date"]).dt.strftime("%Y-%m-%d")
        uout.to_csv(outdir / "extra_unmatched.csv", index=False, encoding="utf-8", lineterminator="\n")
    else:
        pd.DataFrame(columns=["event_id", "match_group", "event_type", "direction", "event_date",
                              "industry", "treated_symbol", "reason", "n_candidates"]).to_csv(
            outdir / "extra_unmatched.csv", index=False, encoding="utf-8", lineterminator="\n"
        )

    summary = {
        "meta": {
            **event_summary["meta"],
            "matching_method": "exact event_date+industry; 1:3 nearest neighbor by standardized 4-feature Euclidean distance (log_mktcap, ret_60, vol_60, turnover_20); no PS model; no caliper; partial matching allowed; cross-event control reuse allowed",
            "matching_distance_scale": "per-group SD of the clean unmatched candidate pool",
            "control_requirements": "same event_date+industry, tradable=true at T, not the event company, n_pre>=250, 4 matching features complete, not suspend_resume at T (T-1 tradable), and not any T-day limit_up/limit_down/one-price/extreme>=15% event",
            "k_max": k_n,
            "ps_columns": "omitted; match_distance is standardized 4-feature Euclidean distance, not a propensity-score distance",
            "event_tables_are_full_filtered": True,
            "matching_sample": "limit_up/limit_down use fixed-seed 5000-event matching subsamples (in_match_sample flag); suspend_resume/extreme use full final event tables",
        },
        "event_layer": event_summary,
        "matching": matching_summary,
        "files": {
            "matched_all": "extra_matched_all.csv",
            "matched_by_group": {g: f"extra_matched_{g}.csv" for g, _, _ in MATCH_SPECS},
            "balance": "extra_balance.csv",
            "unmatched": "extra_unmatched.csv",
            "event_summary": "extra_events_summary.json",
            "summary": "extra_summary.json",
        },
        "known_limitations": [
            "Limit up/limit down events are still very numerous after 20-row de-clustering (full event tables); matching uses fixed-seed 5000-event subsamples, so matched coverage of full filtered events is intentionally partial.",
            "No caliper or propensity-score model: matching is direct 4-feature nearest-neighbor within event-date/industry; residual imbalance is reported for all groups.",
            "Candidate controls exclude all T-day extra events (stricter than 'not the same event'), so controls can be considered clean; this may reduce candidate availability on clustered event days.",
            "Control candidates may be reused across events; event-study standard errors must cluster by treated symbol as in the main E design.",
            "Suspend-resume treated features use the pre-suspension reference row (last tradable before T); candidate controls use T-1 data.  Suspension length and T-day resumption jump are event-specific.",
            "T-day return for limit events is mechanically truncated by the limit price; do not interpret it as an unconstrained return.",
            "Matching is at event level; not all event types have a balanced 6-feature match (only the 4 matching features are used; pe/pb are carried as diagnostics).",
        ],
    }
    with open(outdir / "extra_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    for g, v in matching_summary.items():
        print(f"[psm_extra] {g}: sample={v['matching_sample_events']} matched={v['matched_events']} "
              f"controls={v['control_rows']} rows={v['matched_rows']} k={v['k_distribution']} "
              f"SMD before/after={v['balance_before_after']['max_abs_smd_before']}/{v['balance_before_after']['max_abs_smd_after']} "
              f"unmatched={v['unmatched_events']}")
    print(f"[psm_extra] events sample={len(events)} candidate rows={len(cand)} matched rows={len(matched)} "
          f"elapsed={time.time()-t0:.1f}s -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
