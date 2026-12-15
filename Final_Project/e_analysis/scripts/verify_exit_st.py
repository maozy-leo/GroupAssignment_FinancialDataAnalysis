#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立复核 ST 摘帽的“仍 ST”对照 PSM 产物（t19）。

复核内容：
  - matched_exit_st.csv 的 schema 与 matched.csv/matched_exit.csv 一致；
  - 每个 matched 对照在事件日 T：同事件日、同行业、is_st=true、tradable=true、
    事件日前 >=250 个 prices 观测、6 个事件前特征非空；
  - strict 模式下，对照在 [T,T+20] 的 21 个 prices 观测全部存在且 is_st=true；
  - matched/unmatched 事件守恒、k 分布、匹配卡尺、SMD after 独立重算；
  - 仍 ST 候选可行性摘要的内部一致性。
不修改任何文件，只读数据库。

用法：
  python e_analysis/scripts/verify_exit_st.py [--db PATH] [--dir DATA_DIR]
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
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
FEATURES = ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]

CONTROL_CONDITION_SQL = """
WITH controls AS (
    SELECT DISTINCT event_id, CAST(event_date AS DATE) AS event_date, control_symbol
    FROM matched_controls_df
),
ranked AS (
    SELECT symbol, date, is_st, tradable,
           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn
    FROM prices
),
c AS (
    SELECT c.event_id, c.event_date, c.control_symbol, r.rn AS rn_t,
           r.is_st AS t_is_st, r.tradable AS t_tradable
    FROM controls c
    JOIN ranked r
      ON r.symbol = c.control_symbol AND r.date = c.event_date
),
win AS (
    SELECT c.event_id, c.control_symbol,
           COUNT(r.symbol) AS win_rows,
           COUNT(*) FILTER (WHERE r.is_st IS TRUE) AS win_st_true
    FROM c
    JOIN ranked r
      ON r.symbol = c.control_symbol AND r.rn BETWEEN c.rn_t AND c.rn_t + 20
    GROUP BY c.event_id, c.control_symbol
)
SELECT c.event_id, c.control_symbol, c.t_is_st, c.t_tradable,
       (SELECT COUNT(*) FROM ranked x WHERE x.symbol = c.control_symbol AND x.rn < c.rn_t) AS n_pre,
       w.win_rows, w.win_st_true
FROM c JOIN win w ON w.event_id = c.event_id AND w.control_symbol = c.control_symbol
ORDER BY c.event_id, c.control_symbol
"""


def smd(t: np.ndarray, c: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=float)
    den = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    if not np.isfinite(den) or den == 0:
        return float("nan")
    return float((t.mean() - c.mean()) / den)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="独立复核 still-ST 对照 PSM 产物")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dir", type=Path, default=HERE.parent / "data")
    args = parser.parse_args()
    db_path = args.db.resolve()
    outdir = args.dir.resolve()

    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
        else:
            failed += 1
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))

    ev = pd.read_csv(outdir / "events_exit.csv")
    matched = pd.read_csv(outdir / "matched_exit_st.csv")
    matched_ref = pd.read_csv(outdir / "matched_exit.csv")
    matched_main = pd.read_csv(outdir / "matched.csv")
    balance = pd.read_csv(outdir / "balance_exit_st.csv")
    balance_main = pd.read_csv(outdir / "balance_exit.csv")
    unmatched = pd.read_csv(outdir / "unmatched_exit_st.csv")
    unmatched_ref = pd.read_csv(outdir / "unmatched_exit.csv")
    summary = json.loads((outdir / "psm_exit_st_summary.json").read_text(encoding="utf-8"))
    mode = summary.get("candidate_mode", "strict")

    check("matched_exit_st 列与 matched.csv 完全一致", list(matched.columns) == list(matched_ref.columns)
          and list(matched.columns) == list(matched_main.columns), f"{len(matched.columns)} cols")
    check("balance_exit_st 列与 balance_exit.csv 完全一致", list(balance.columns) == list(balance_main.columns))
    check("unmatched_exit_st 列与 unmatched_exit.csv 完全一致", list(unmatched.columns) == list(unmatched_ref.columns))
    check("candidate_mode 已记录", mode in ("strict", "broad"), mode)
    if mode == "strict":
        check("strict_window=20", summary.get("strict_window") == 20)

    # matched 事件来自 events_exit，且 event_date/industry/treated symbol 对齐
    ev_key = ev[["event_id", "event_date", "industry"]].copy()
    ev_key["event_date"] = pd.to_datetime(ev_key["event_date"])
    m = matched.copy()
    m["event_date_dt"] = pd.to_datetime(m["event_date"])
    check("matched_exit_st 事件都在 events_exit 中", set(m["event_id"]).issubset(set(ev["event_id"])))
    m_meta = (
        m[["event_id", "event_date_dt", "industry"]]
        .drop_duplicates()
        .rename(columns={"event_date_dt": "event_date"})
    )
    mev = m_meta.merge(
        ev_key, on="event_id", how="left", suffixes=("_m", "_e"), indicator=True
    )
    check("matched 事件 event_id 唯一且 event_date/industry 对齐",
          len(m["event_id"].unique()) == len(mev) and (mev["_merge"] == "both").all()
          and (mev["event_date_m"] == mev["event_date_e"]).all()
          and (mev["industry_m"] == mev["industry_e"]).all(),
          f"matched_events={m['event_id'].nunique()}")
    treated_rows = m[m["is_treated"] == 1]
    check("treated 行 symbol = events_exit.symbol",
          (treated_rows["symbol"].to_numpy() == treated_rows["treated_symbol"].to_numpy()).all())
    check("对照行不等于 treated symbol",
          (m.loc[m["is_treated"] == 0, "control_symbol"].to_numpy()
           != m.loc[m["is_treated"] == 0, "treated_symbol"].to_numpy()).all())
    check("matched 行无重复 (event_id,is_treated,match_rank)",
          not m.duplicated(["event_id", "is_treated", "match_rank"]).any())

    # 统计一致性
    c = summary["counts"]
    expected = {"strict": (157, 300, 457, 193), "broad": (173, 347, 520, 177)}
    exp_matched, exp_controls, exp_rows, exp_unmatched = expected[mode]
    kdist = treated_rows["n_controls_in_set"].astype(int).value_counts().sort_index()
    kdist = {str(int(k)): int(v) for k, v in kdist.items()}
    check(f"matched 事件数 {exp_matched}", len(treated_rows) == exp_matched and c["n_events_matched"] == exp_matched,
          str(len(treated_rows)))
    check(f"控制行数 {exp_controls} / 总行数 {exp_rows}",
          int((m["is_treated"] == 0).sum()) == exp_controls and len(m) == exp_rows
          and c["n_control_rows"] == exp_controls and c["n_matched_rows_total"] == exp_rows)
    check("k 分布与 summary 一致", kdist == c["k_distribution"], str(kdist))
    check("每个事件 1 treated + n_controls_in_set 对照",
          (m.groupby("event_id")["is_treated"].sum() == 1).all()
          and (m.groupby("event_id").size()
               == m.groupby("event_id")["n_controls_in_set"].first() + 1).all())
    check("matched/unmatched 守恒 350 且无交集",
          len(set(m["event_id"])) + len(set(unmatched["event_id"])) == 350
          and not (set(m["event_id"]) & set(unmatched["event_id"])))
    check(f"unmatched {exp_unmatched} 行", len(unmatched) == exp_unmatched and c["n_events_unmatched_total"] == exp_unmatched)
    reason_actual = {k: int(v) for k, v in unmatched["reason"].value_counts().items()}
    reason_summary = {k: int(v) for k, v in summary["unmatched_by_reason"].items() if int(v) > 0}
    check("unmatched 原因计数",
          reason_actual == reason_summary,
          str(reason_actual))
    check("卡尺内匹配", float(m["ps_distance"].max()) <= summary["matching"]["caliper"]["value"] + 1e-12,
          f"max_ps_distance={m['ps_distance'].max():.6f}")

    # 特征完整与对照 SQL 条件
    check("matched 6 个特征均非空", bool(m[FEATURES].notna().all().all()))
    ctrl = m[m["is_treated"] == 0][["event_id", "event_date", "industry", "control_symbol"]].copy()
    ctrl = ctrl.rename(columns={"control_symbol": "control_symbol"})
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register("matched_controls_df", ctrl.copy())
        cond = con.execute(CONTROL_CONDITION_SQL).df()
    finally:
        con.close()
    check("对照 SQL 条件返回所有 matched control 组合", len(cond) == len(ctrl)
          and cond[["event_id", "control_symbol"]].duplicated().sum() == 0,
          f"rows={len(cond)} vs {len(ctrl)}")
    cond = cond.merge(ctrl[["event_id", "control_symbol"]], on=["event_id", "control_symbol"], how="left")
    check("对照在事件日 is_st=true / tradable=true",
          bool(cond["t_is_st"].all()) and bool(cond["t_tradable"].all()),
          f"is_st={cond['t_is_st'].mean():.4f}, tradable={cond['t_tradable'].mean():.4f}")
    check("对照事件日前 n_pre>=250", bool((cond["n_pre"] >= 250).all()),
          f"min={int(cond['n_pre'].min())}")
    if mode == "strict":
        check("strict：每个对照 [T,T+20] 有 21 行且全部 is_st=true",
              bool((cond["win_rows"] == 21).all()) and bool((cond["win_st_true"] == 21).all()),
              f"rows_min={int(cond['win_rows'].min())}, st_min={int(cond['win_st_true'].min())}")

    # SMD after 独立重算
    mt = m[m["is_treated"] == 1]
    mc = m[m["is_treated"] == 0]
    smd_ok = True
    rows = []
    for f in FEATURES:
        s = smd(mt[f].to_numpy(float), mc[f].to_numpy(float))
        b = balance.loc[balance["variable"] == f, "smd_after"]
        ok = len(b) == 1 and abs(float(b.iloc[0]) - s) < 1e-6
        smd_ok = smd_ok and ok
        rows.append((f, round(s, 6), round(float(b.iloc[0]), 6) if len(b) else None))
    check("balance_exit_st.smd_after 由 matched 独立重算一致", smd_ok, str(rows))
    max_after = max(abs(r[1]) for r in rows)
    check("summary 记录的 max_abs_smd_after 与重算一致",
          abs(summary["balance"]["max_abs_smd_after"] - max_after) < 1e-6,
          f"tool={summary['balance']['max_abs_smd_after']} recomputed={round(max_after,6)}")
    check("summary 的 all_abs_smd_after_lt_0.1 与实际一致",
          summary["balance"]["all_abs_smd_after_lt_0.1"] == bool(max_after < 0.1),
          f"all_<0.1={summary['balance']['all_abs_smd_after_lt_0.1']}, max={round(max_after,6)}")

    # 仍 ST 候选可行性摘要基本一致性
    feas = summary["still_st_control_feasibility"]
    for label in ["event_day_still_st", "strict_window_still_st"]:
        st = feas[label]
        check(f"still_st {label}: per_event=350 且计数合计一致",
              len(st["per_event"]) == 350
              and sum(r["n_candidates_all"] for r in st["per_event"]) == st["all_candidates"]["n_candidates_total"]
              and sum(r["n_candidates_features_complete"] for r in st["per_event"])
              == st["features_complete_candidates"]["n_candidates_total"])
    check("strict 候选：2023 特征完整、43 零事件、307 正事件、222 个>=3",
          feas["strict_window_still_st"]["features_complete_candidates"]["n_candidates_total"] == 2023
          and feas["strict_window_still_st"]["features_complete_candidates"]["n_events_zero"] == 43
          and feas["strict_window_still_st"]["features_complete_candidates"]["n_events_positive"] == 307
          and feas["strict_window_still_st"]["features_complete_candidates"]["n_events_ge3"] == 222)

    print(f"\n[verify_exit_st] {passed} PASS / {failed} FAIL / {passed + failed} checks")
    if failed == 0 and not summary["balance"]["all_abs_smd_after_lt_0.1"]:
        print("[NOTE] matched sample SMD after target <0.1 not met: "
              f"max|SMD|={summary['balance']['max_abs_smd_after']} (reported in summary; not a schema/SQL failure)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
