#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t31: build extra E event tables (suspend_resume / limit_up / limit_down /
one-price subset / extreme_move) and event-level summary.

Source: workspace root market.duckdb (read-only).  Only writes extra_* files
under e_analysis/data.  Existing E files and the DB are untouched.

Event definitions
-----------------
suspend_resume:
    T = first tradable row after a suspension run; T-1 tradable=false.
    require consecutive suspension length >= 5 trading rows;
    n_pre>=250 and n_post>=60 (rows at T); require T is_st unchanged vs T-1
    (exclude simultaneous ST enter/exit at T).  T-1/T-2 tradability recorded.
    Features for this event are taken from the row after the last tradable day
    before T (i.e. pre-suspension data), see psm_extra.py.

limit_up / limit_down:
    T = close at the board/ST limit price with tolerance 0.005, using the same
    board/ST/date rules as data_agent.price_limits/detect_events (t7 baseline).
    Same symbol: keep only first event in any 20-trading-row window (cooldown
    measured from the last KEPT event, rn difference >=20).  Direction files
    are separate.  One-price limit is flagged; T return is truncated by the limit.
    Require n_pre>=250, n_post>=60, T tradable=true.

extreme_move:
    |adj_close daily return| >= 15%, T tradable=true; exclude rows that are
    limit_up/limit_down or one-price limit (either direction); require
    n_pre>=250, n_post>=60; directions pos/neg are separated.
    No random dropping.  A deterministic fixed-seed matching subsample is used
    only for the very large limit_up/limit_down families (full filtered event
    tables are retained).

Outputs: extra_events_<type>.csv, extra_events_extreme_move[_pos|_neg].csv,
extra_events_all.csv, extra_events_summary.json.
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
    DEFAULT_DATA,
    DEFAULT_DB,
    EXTREME_THRESHOLD,
    FLAG_ROWS_SQL,
    LIMIT_COOLDOWN,
    MATCH_SAMPLE_MAX,
    MATCH_SEED,
    MIN_POST,
    MIN_PRE,
    SUSPEND_MIN_LEN,
)

PREFIX = {
    "suspend_resume": "XSR",
    "limit_up": "XLU",
    "limit_down": "XLD",
    "extreme_move_pos": "XEP",
    "extreme_move_neg": "XEN",
}


def r6(x) -> float:
    return round(float(x), 6)


def year_distribution(df: pd.DataFrame, year_min: int, year_max: int) -> dict:
    counts = df["year"].astype(int).value_counts().to_dict()
    return {str(y): int(counts.get(y, 0)) for y in range(year_min, year_max + 1)}


def industry_distribution(df: pd.DataFrame) -> dict:
    counts = df["industry"].fillna("UNKNOWN").astype(str).value_counts()
    return {
        str(k): int(v)
        for k, v in sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    }


def attach_industry(con, df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df.assign(industry="UNKNOWN")
    tmp = df[["event_id", "symbol", "event_date"]].copy()
    con.register("evtmp", tmp)
    ind = con.execute(
        """
        SELECT e.event_id, f.industry
        FROM evtmp e
        LEFT JOIN fundamentals f
          ON f.symbol = e.symbol AND f.date = CAST(e.event_date AS DATE)
        """
    ).df()
    out = df.merge(ind, on="event_id", how="left")
    out["industry"] = out["industry"].fillna("UNKNOWN").astype(str)
    return out


def assign_ids(df: pd.DataFrame, event_type: str) -> pd.DataFrame:
    if len(df) == 0:
        return df.assign(event_id=pd.Series(dtype="string"))
    out = df.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
    prefix = PREFIX[event_type]
    out.insert(0, "event_id", [f"{prefix}{i:05d}" for i in range(1, len(out) + 1)])
    out["event_type"] = event_type
    return out


def mark_matching_sample(df: pd.DataFrame, seed: int, max_n: int) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    if n <= max_n:
        out["in_match_sample"] = True
        return out
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_n, replace=False))
    flag = np.zeros(n, dtype=bool)
    flag[idx] = True
    out["in_match_sample"] = flag
    return out


def dedup_first_in_window(df: pd.DataFrame, flag_col: str) -> pd.DataFrame:
    """Keep first event per symbol; next kept event needs rn difference >= cooldown."""
    sub = df[df[flag_col]].sort_values(["symbol", "event_date"], kind="mergesort").reset_index(drop=True)
    if len(sub) == 0:
        return sub
    keep = np.zeros(len(sub), dtype=bool)
    for _, g in sub.groupby("symbol", sort=False):
        last_rn = None
        for pos, rn in zip(g.index, g["rn"].to_numpy()):
            rn = int(rn)
            if last_rn is None or rn - last_rn >= LIMIT_COOLDOWN:
                keep[pos] = True
                last_rn = rn
    return sub[keep].reset_index(drop=True)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Build extra E event tables (t31)")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--max-match-sample", type=int, default=MATCH_SAMPLE_MAX)
    ap.add_argument("--seed", type=int, default=MATCH_SEED)
    args = ap.parse_args()
    db_path = args.db.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    max_sample = int(args.max_match_sample)
    t0 = time.time()

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        meta = con.execute(
            "SELECT MIN(date) d0, MAX(date) d1, COUNT(DISTINCT date) nd, COUNT(*) nrows FROM prices"
        ).df().iloc[0].to_dict()
        con.execute("CREATE OR REPLACE TEMP TABLE flag_rows AS " + FLAG_ROWS_SQL)
        raw = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE at_limit_up) AS limit_up_raw,
                COUNT(*) FILTER (WHERE at_limit_down) AS limit_down_raw,
                COUNT(*) FILTER (WHERE one_up) AS one_price_up_raw,
                COUNT(*) FILTER (WHERE one_down) AS one_price_down_raw,
                COUNT(*) FILTER (WHERE at_limit_up OR at_limit_down) AS limit_any_raw,
                COUNT(*) FILTER (WHERE ret_adj IS NOT NULL AND ABS(ret_adj) >= ?) AS extreme_raw,
                COUNT(*) FILTER (WHERE ret_adj IS NOT NULL AND ABS(ret_adj) >= ?
                                  AND NOT at_limit_up AND NOT at_limit_down
                                  AND NOT one_up AND NOT one_down) AS extreme_ex_limit
            FROM flag_rows
            """,
            [EXTREME_THRESHOLD, EXTREME_THRESHOLD],
        ).df().iloc[0].to_dict()
        raw = {k: int(v) for k, v in raw.items()}

        # ---------------- limit_up / limit_down (full filtered event tables) ----------------
        lim_all = con.execute(
            """
            SELECT symbol, date AS event_date, is_st, tradable, rn, n_obs,
                   rn - 1 AS n_pre, n_obs - rn AS n_post, prev_tradable,
                   board, limit_pct, limit_up, limit_down, close, high, low,
                   at_limit_up, at_limit_down, one_up, one_down, ret_adj
            FROM flag_rows
            WHERE at_limit_up OR at_limit_down
            ORDER BY event_date, symbol
            """
        ).df()
        lim_all["event_date"] = pd.to_datetime(lim_all["event_date"])
        limit_family_counts = {}
        limit_tables = {}
        for side, flag, event_type, seed_offset in [
            ("up", "at_limit_up", "limit_up", 0),
            ("down", "at_limit_down", "limit_down", 1),
        ]:
            dedup = dedup_first_in_window(lim_all, flag)
            after_prepost = dedup[
                (dedup["n_pre"] >= MIN_PRE) & (dedup["n_post"] >= MIN_POST)
            ].copy()
            after_prepost = after_prepost.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
            after_prepost["direction"] = side
            after_prepost["one_price_limit"] = (
                after_prepost["one_up"] if side == "up" else after_prepost["one_down"]
            ).astype(bool)
            after_prepost["eventday_ret"] = after_prepost["ret_adj"].astype(float)
            after_prepost["threshold"] = np.nan
            after_prepost["suspend_len"] = np.nan
            after_prepost["feature_date"] = after_prepost["event_date"]
            after_prepost = assign_ids(after_prepost, event_type)
            after_prepost = mark_matching_sample(after_prepost, args.seed + seed_offset, max_sample)
            after_prepost = attach_industry(con, after_prepost)
            after_prepost["year"] = pd.to_datetime(after_prepost["event_date"]).dt.year.astype(int)
            limit_tables[side] = after_prepost
            limit_family_counts[event_type] = {
                "raw": int(lim_all[flag].sum()),
                "after_dedup_20": int(len(dedup)),
                "after_pre_post": int(len(after_prepost)),
                "final": int(len(after_prepost)),
                "matching_sample": int(after_prepost["in_match_sample"].sum()),
                "one_price_limit_final": int(after_prepost["one_price_limit"].sum()),
                "seed": int(args.seed + seed_offset),
            }

        # ---------------- extreme_move (exclude limit / one-price at T) ----------------
        ext = con.execute(
            """
            SELECT symbol, date AS event_date, is_st, tradable, rn, n_obs,
                   rn - 1 AS n_pre, n_obs - rn AS n_post, prev_tradable,
                   board, limit_pct, limit_up, limit_down, close, high, low,
                   one_up, one_down, ret_adj
            FROM flag_rows
            WHERE ret_adj IS NOT NULL AND ABS(ret_adj) >= ?
              AND NOT at_limit_up AND NOT at_limit_down
              AND NOT one_up AND NOT one_down
            ORDER BY event_date, symbol
            """,
            [EXTREME_THRESHOLD],
        ).df()
        ext["event_date"] = pd.to_datetime(ext["event_date"])
        ext = ext[(ext["n_pre"] >= MIN_PRE) & (ext["n_post"] >= MIN_POST)].copy()
        ext["direction"] = np.where(ext["ret_adj"] > 0, "up", "down")
        ext["event_type"] = "extreme_move"
        ext["one_price_limit"] = False
        ext["eventday_ret"] = ext["ret_adj"].astype(float)
        ext["threshold"] = EXTREME_THRESHOLD
        ext["suspend_len"] = np.nan
        ext["feature_date"] = ext["event_date"]
        ext["in_match_sample"] = True
        ext = assign_ids(ext, "extreme_move_pos")  # IDs are assigned after direction split below
        # Above ID assignment is direction-neutral; regenerate by direction to keep prefixes.
        ext = ext.drop(columns=["event_id"])
        ext_pos = ext[ext["direction"] == "up"].sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
        ext_neg = ext[ext["direction"] == "down"].sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
        ext_pos = assign_ids(ext_pos, "extreme_move_pos")
        ext_neg = assign_ids(ext_neg, "extreme_move_neg")
        for d in (ext_pos, ext_neg):
            d["event_type"] = "extreme_move"
            d["in_match_sample"] = True
        ext_pos = attach_industry(con, ext_pos)
        ext_neg = attach_industry(con, ext_neg)
        for d in (ext_pos, ext_neg):
            d["year"] = pd.to_datetime(d["event_date"]).dt.year.astype(int)
        ext_all = pd.concat([ext_pos, ext_neg], ignore_index=True).sort_values(
            ["event_date", "symbol", "direction"], kind="mergesort"
        ).reset_index(drop=True)
        extreme_counts = {
            "raw_extreme_all_rows": raw["extreme_raw"],
            "after_exclude_limit_one_price": int(raw["extreme_ex_limit"]),
            "after_pre_post": int(len(ext_pos) + len(ext_neg)),
            "final": int(len(ext_pos) + len(ext_neg)),
            "pos": int(len(ext_pos)),
            "neg": int(len(ext_neg)),
            "matching_sample": int(len(ext_pos) + len(ext_neg)),
            "seed": None,
        }

        # ---------------- suspend_resume ----------------
        susp_raw = con.execute(
            """
            WITH d0 AS (
                SELECT symbol, date, is_st, tradable,
                       LAG(is_st) OVER w AS prev_is_st,
                       LAG(tradable, 1) OVER w AS prev_tr1,
                       LAG(tradable, 2) OVER w AS prev_tr2,
                       ROW_NUMBER() OVER w AS rn,
                       COUNT(*) OVER (PARTITION BY symbol) AS n_obs
                FROM prices
                WINDOW w AS (PARTITION BY symbol ORDER BY date)
            ),
            d AS (
                SELECT *,
                       MAX(CASE WHEN tradable THEN rn END) OVER (
                           PARTITION BY symbol ORDER BY date
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                       ) AS last_true_rn
                FROM d0
            ),
            x AS (
                SELECT *, rn - last_true_rn - 1 AS suspend_len
                FROM d
                WHERE tradable IS TRUE AND prev_tr1 IS FALSE
            )
            SELECT x.symbol, x.date AS event_date, x.is_st, x.prev_is_st,
                   x.prev_tr1 AS t1_tradable, x.prev_tr2 AS t2_tradable,
                   x.rn, x.n_obs, x.rn - 1 AS n_pre, x.n_obs - x.rn AS n_post,
                   x.suspend_len, x.last_true_rn,
                   ld.date AS last_tradable_date, fd.date AS feature_date
            FROM x
            LEFT JOIN d ld ON ld.symbol = x.symbol AND ld.rn = x.last_true_rn
            LEFT JOIN d fd ON fd.symbol = x.symbol AND fd.rn = x.last_true_rn + 1
            ORDER BY x.date, x.symbol
            """
        ).df()
        susp_raw["event_date"] = pd.to_datetime(susp_raw["event_date"])
        susp_raw["st_changed"] = susp_raw["prev_is_st"].notna() & (
            susp_raw["is_st"] != susp_raw["prev_is_st"]
        )
        susp_min = susp_raw[susp_raw["suspend_len"] >= SUSPEND_MIN_LEN].copy()
        susp_prepost = susp_min[
            (susp_min["n_pre"] >= MIN_PRE) & (susp_min["n_post"] >= MIN_POST)
        ].copy()
        susp_final = susp_prepost[~susp_prepost["st_changed"]].copy()
        susp_final["event_type"] = "suspend_resume"
        susp_final["direction"] = "resume"
        susp_final["in_match_sample"] = True
        susp_final["one_price_limit"] = np.nan
        susp_final["eventday_ret"] = np.nan
        susp_final["threshold"] = np.nan
        susp_final["feature_date"] = susp_final["feature_date"].astype("datetime64[ns]")
        susp_final = assign_ids(susp_final, "suspend_resume")
        susp_final = attach_industry(con, susp_final)
        susp_final["year"] = pd.to_datetime(susp_final["event_date"]).dt.year.astype(int)
        suspend_counts = {
            "raw_transitions": int(len(susp_raw)),
            "after_min_suspension_len_5": int(len(susp_min)),
            "after_pre_post": int(len(susp_prepost)),
            "excluded_st_changed_at_T": int(susp_prepost["st_changed"].sum()),
            "final": int(len(susp_final)),
            "min_suspension_len_final": int(susp_final["suspend_len"].min()) if len(susp_final) else None,
            "max_suspension_len_final": int(susp_final["suspend_len"].max()) if len(susp_final) else None,
            "t_minus_1_untradable_final": int((~susp_final["t1_tradable"]).sum()),
            "t_minus_2_untradable_final": int((~susp_final["t2_tradable"]).sum()),
            "matching_sample": int(len(susp_final)),
            "seed": None,
        }
    finally:
        con.close()

    # ---------------- write event tables ----------------
    def write_csv(df: pd.DataFrame, name: str) -> str:
        out = df.copy()
        if "event_date" in out.columns:
            out["event_date"] = pd.to_datetime(out["event_date"]).dt.strftime("%Y-%m-%d")
        for c in ["feature_date", "last_tradable_date"]:
            if c in out.columns:
                out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
        out.to_csv(outdir / name, index=False, encoding="utf-8", lineterminator="\n")
        return name

    files = {}
    files["suspend_resume"] = write_csv(susp_final, "extra_events_suspend_resume.csv")
    files["limit_up"] = write_csv(limit_tables["up"], "extra_events_limit_up.csv")
    files["limit_down"] = write_csv(limit_tables["down"], "extra_events_limit_down.csv")
    files["extreme_move"] = write_csv(ext_all, "extra_events_extreme_move.csv")
    files["extreme_move_pos"] = write_csv(ext_pos, "extra_events_extreme_move_pos.csv")
    files["extreme_move_neg"] = write_csv(ext_neg, "extra_events_extreme_move_neg.csv")
    all_frames = [susp_final, limit_tables["up"], limit_tables["down"], ext_pos, ext_neg]
    events_all = pd.concat(all_frames, ignore_index=True, sort=False).sort_values(
        ["event_date", "event_type", "symbol", "direction"], kind="mergesort"
    ).reset_index(drop=True)
    files["all"] = write_csv(events_all, "extra_events_all.csv")

    all_years = list(range(int(susp_final["year"].min()) if len(susp_final) else 2020,
                          int(susp_final["year"].max()) if len(susp_final) else 2026)) if len(events_all) else []
    if not all_years:
        all_years = list(range(int(events_all["year"].min()), int(events_all["year"].max()) + 1))
    ymin, ymax = int(events_all["year"].min()), int(events_all["year"].max())

    def event_block(df: pd.DataFrame, key: str) -> dict:
        return {
            "final_events": int(len(df)),
            "matching_sample_events": int(df["in_match_sample"].sum()) if "in_match_sample" in df else int(len(df)),
            "year_distribution_full": year_distribution(df, ymin, ymax),
            "industry_distribution_full": industry_distribution(df),
        }

    event_summary = {
        "meta": {
            "database": "market.duckdb",
            "data_start": pd.Timestamp(meta["d0"]).date().isoformat(),
            "data_end": pd.Timestamp(meta["d1"]).date().isoformat(),
            "n_trading_dates": int(meta["nd"]),
            "n_price_rows": int(meta["nrows"]),
            "features_match": ["log_mktcap", "ret_60", "vol_60", "turnover_20"],
            "features_aux": ["pe_ttm", "pb_mrq"],
            "event_feature_timing": "limit/extreme: features at T use strictly T-1 and earlier; suspend: features at the row after the last tradable day before T (pre-suspension data); never event T",
            "min_pre": MIN_PRE,
            "min_post": MIN_POST,
            "extreme_threshold": EXTREME_THRESHOLD,
            "limit_cooldown_trading_rows": LIMIT_COOLDOWN,
            "limit_cooldown_rule": "same symbol/type: keep first; next kept event requires rn - last_kept_rn >= 20",
            "suspend_min_len": SUSPEND_MIN_LEN,
            "match_sample_max": max_sample,
            "match_seed": args.seed,
            "match_seed_rule": "limit_up seed=args.seed, limit_down seed=args.seed+1; only matching sample is sampled, full event tables retained",
            "raw_reference_detect_events": {
                "suspend_resume": 3178,
                "limit_up": 126281,
                "limit_down": 48335,
                "one_price_limit": 21757,
                "extreme_move": 22037,
            },
            "raw_observed": {
                **raw,
                "suspend_resume": int(len(susp_raw)),
            },
        },
        "counts": {
            "suspend_resume": suspend_counts,
            "limit_up": limit_family_counts["limit_up"],
            "limit_down": limit_family_counts["limit_down"],
            "extreme_move": extreme_counts,
        },
        "event_blocks": {
            "suspend_resume": event_block(susp_final, "suspend_resume"),
            "limit_up": event_block(limit_tables["up"], "limit_up"),
            "limit_down": event_block(limit_tables["down"], "limit_down"),
            "extreme_move_pos": event_block(ext_pos, "extreme_move_pos"),
            "extreme_move_neg": event_block(ext_neg, "extreme_move_neg"),
        },
        "files": files,
        "notes": [
            "Limit up/down returns at T are truncated by the limit; do not interpret T-day return as a continuous treatment effect.",
            "Limit events use the same board/ST/date limit-price rules and 0.005 tolerance as data_agent.price_limits/detect_events; new-listing exceptions are not auto-detected.",
            "Extreme moves exclude any T-day limit-up/limit-down/one-price-limit event (either direction).",
            "Suspend-resume excludes T-day ST enter/exit; features use last tradable day before T and are looked up from the first suspension row, never T.",
            "limit_up/limit_down full filtered event tables are retained; fixed-seed matching subsamples (5000 each by default) are flagged by in_match_sample.",
        ],
    }
    with open(outdir / "extra_events_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(event_summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"[build_extra_events] suspend_resume final={len(susp_final)}; "
          f"limit_up raw={raw['limit_up_raw']} final={len(limit_tables['up'])} sample={limit_family_counts['limit_up']['matching_sample']}; "
          f"limit_down raw={raw['limit_down_raw']} final={len(limit_tables['down'])} sample={limit_family_counts['limit_down']['matching_sample']}; "
          f"extreme raw={raw['extreme_raw']} pos={len(ext_pos)} neg={len(ext_neg)}")
    print(f"[build_extra_events] elapsed={time.time()-t0:.1f}s files -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
