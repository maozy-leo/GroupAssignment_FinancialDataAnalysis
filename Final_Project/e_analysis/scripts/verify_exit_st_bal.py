#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立复核 t21 平衡性改进后的 still-ST 对照样本。

检查：
  - matched_exit_st_bal 与 matched.csv/matched_exit.csv schema 一致；
  - 采用规则（V4: 1:1、PS caliper 0.2×SD(ps_logit)、PS 最近邻）与 summary 对齐；
  - 对照在事件日 T 仍 ST、可交易、T-1 前 >=250 观测、6 特征完整；
  - strict 窗口 [T,T+20] 21 行全 is_st=true；
  - SMD after 独立重算；target max|SMD|<0.1 是否真实达成；
  - matched/unmatched 事件守恒、k 分布、卡尺。
只读数据库，不修改任何文件。

用法：
  python e_analysis/scripts/verify_exit_st_bal.py [--db PATH] [--dir DATA_DIR]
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

CONTROL_SQL = """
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
    SELECT c.event_id, c.control_symbol, r.rn AS rn_t,
           r.is_st AS t_is_st, r.tradable AS t_tradable
    FROM controls c
    JOIN ranked r ON r.symbol = c.control_symbol AND r.date = c.event_date
),
win AS (
    SELECT c.event_id, c.control_symbol,
           COUNT(r.symbol) AS win_rows,
           COUNT(*) FILTER (WHERE r.is_st IS TRUE) AS win_st_true
    FROM c
    JOIN ranked r ON r.symbol = c.control_symbol AND r.rn BETWEEN c.rn_t AND c.rn_t + 20
    GROUP BY c.event_id, c.control_symbol
)
SELECT c.event_id, c.control_symbol, c.t_is_st, c.t_tradable,
       (SELECT COUNT(*) FROM ranked x WHERE x.symbol = c.control_symbol AND x.rn < c.rn_t) AS n_pre,
       w.win_rows, w.win_st_true
FROM c JOIN win w ON w.event_id = c.event_id AND w.control_symbol = c.control_symbol
ORDER BY c.event_id
"""


def smd(t: np.ndarray, c: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    c = np.asarray(c, dtype=float)
    den = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    return float((t.mean() - c.mean()) / den)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="独立复核 t21 平衡性 still-ST 样本")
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
    matched = pd.read_csv(outdir / "matched_exit_st_bal.csv")
    matched_ref = pd.read_csv(outdir / "matched_exit.csv")
    matched_main = pd.read_csv(outdir / "matched.csv")
    balance = pd.read_csv(outdir / "balance_exit_st_bal.csv")
    balance_ref = pd.read_csv(outdir / "balance_exit.csv")
    unmatched = pd.read_csv(outdir / "unmatched_exit_st_bal.csv")
    unmatched_ref = pd.read_csv(outdir / "unmatched_exit.csv")
    summary = json.loads((outdir / "psm_exit_st_bal_summary.json").read_text(encoding="utf-8"))
    selected = summary["selected"]

    check("schema: matched_exit_st_bal == matched.csv == matched_exit.csv",
          list(matched.columns) == list(matched_ref.columns) == list(matched_main.columns),
          f"{len(matched.columns)} cols")
    check("schema: balance_exit_st_bal == balance_exit.csv",
          list(balance.columns) == list(balance_ref.columns))
    check("schema: unmatched_exit_st_bal == unmatched_exit.csv",
          list(unmatched.columns) == list(unmatched_ref.columns))
    check("selected variant 记录", selected["name"] == "V4_caliper0.20_k1", selected["name"])
    check("selected rule: 1:1 / PS caliper 0.20 / priority=ps",
          selected["params"]["k_neighbors"] == 1 and selected["params"]["caliper_mult"] == 0.2
          and selected["params"].get("priority", "ps") == "ps"
          and not selected["params"].get("lmc_cap_mult")
          and not selected["params"].get("feature_caps"))
    check("selected target_met=true 且 events>=80",
          selected["target_met"] is True and selected["events_ge_80"] is True)
    check("候选池定义未变：2023 特征完整候选、307 个事件有候选",
          summary["candidate_pool"]["n_candidates_features_complete"] == 2023
          and summary["candidate_pool"]["n_events_with_candidates"] == 307)
    check(">=3 个匹配变体且 summary 有变体结果",
          len(summary["matching_variants"]) >= 3
          and all("counts" in v and "balance_metrics" in v for v in summary["matching_variants"]))

    # selected counts / schema
    c = selected["counts"]
    expected_event_ids = set(ev["event_id"])
    check("matched 事件 157、对照 157、总行 314、k 全 1",
          len(matched) == 314 and int((matched["is_treated"] == 1).sum()) == 157
          and int((matched["is_treated"] == 0).sum()) == 157
          and c["n_events_matched"] == 157 and c["n_control_rows"] == 157
          and c["n_matched_rows_total"] == 314
          and c["k_distribution"] == {"1": 157},
          f"k={c['k_distribution']}")
    check("matched 事件都来自 events_exit", set(matched["event_id"]).issubset(expected_event_ids))
    check("每个匹配事件 1 treated + 1 control",
          (matched.groupby("event_id")["is_treated"].sum() == 1).all()
          and (matched.groupby("event_id").size() == 2).all()
          and (matched["n_controls_in_set"].astype(int) == 1).all())
    check("matched 无重复 (event_id,is_treated,match_rank)",
          not matched.duplicated(["event_id", "is_treated", "match_rank"]).any())
    check("matched/unmatched 守恒 350 且无交集",
          len(set(matched["event_id"])) + len(set(unmatched["event_id"])) == 350
          and not (set(matched["event_id"]) & set(unmatched["event_id"])))
    check("unmatched 193 行", len(unmatched) == 193 and c["n_events_unmatched_total"] == 193)

    # event_date/industry/treated symbol alignment
    ev_key = ev[["event_id", "symbol", "event_date", "industry"]].copy()
    ev_key["event_date"] = pd.to_datetime(ev_key["event_date"])
    m = matched.copy()
    m["event_date_dt"] = pd.to_datetime(m["event_date"])
    m_meta = m[["event_id", "event_date_dt", "industry"]].drop_duplicates().rename(
        columns={"event_date_dt": "event_date"}
    )
    mev = m_meta.merge(ev_key, on="event_id", how="left", suffixes=("_m", "_e"), indicator=True)
    check("matched event_date/industry 对齐 events_exit",
          len(mev) == 157 and (mev["_merge"] == "both").all()
          and (mev["event_date_m"] == mev["event_date_e"]).all()
          and (mev["industry_m"] == mev["industry_e"]).all())
    treated = m[m["is_treated"] == 1]
    check("treated 行 symbol 对齐 events_exit",
          (treated["symbol"].to_numpy() == treated["treated_symbol"].to_numpy()).all())
    check("对照不是自身",
          (m.loc[m["is_treated"] == 0, "control_symbol"].to_numpy()
           != m.loc[m["is_treated"] == 0, "treated_symbol"].to_numpy()).all())

    # control conditions via SQL
    check("matched 6 特征非空", bool(m[FEATURES].notna().all().all()))
    ctrl = m[m["is_treated"] == 0][["event_id", "event_date", "industry", "control_symbol"]].copy()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register("matched_controls_df", ctrl.copy())
        cond = con.execute(CONTROL_SQL).df()
    finally:
        con.close()
    check("SQL 条件覆盖全部 157 matched controls", len(cond) == 157)
    check("对照事件日仍 ST / tradable", bool(cond["t_is_st"].all()) and bool(cond["t_tradable"].all()))
    check("对照 n_pre>=250", bool((cond["n_pre"] >= 250).all()), f"min={int(cond['n_pre'].min())}")
    check("对照 strict 窗口 [T,T+20] 21 行全 is_st=true",
          bool((cond["win_rows"] == 21).all()) and bool((cond["win_st_true"] == 21).all()))
    check("PS 卡尺未超限（0.2*SD(ps_logit)）",
          float(m["ps_distance"].max()) <= 0.2 * summary["ps_model"]["ps_logit_sd"] + 1e-9,
          f"max_ps_distance={m['ps_distance'].max():.6f}, "
          f"caliper={0.2 * summary['ps_model']['ps_logit_sd']:.6f}")

    # SMD after independent recompute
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
    check("balance_exit_st_bal.smd_after 独立重算一致", smd_ok, str(rows))
    max_after = max(abs(r[1]) for r in rows)
    check("target max|SMD_after|<0.1 真实达成",
          max_after < 0.1 and selected["balance_metrics"]["all_abs_smd_after_lt_0.1"] is True,
          f"max={round(max_after, 6)}")
    check("summary max_abs_smd_after 与重算一致",
          abs(summary["selected"]["balance_metrics"]["max_abs_smd_after"] - max_after) < 1e-6,
          f"summary={summary['selected']['balance_metrics']['max_abs_smd_after']} recomputed={round(max_after,6)}")
    check("before max|SMD| 与 t19 strict 相同",
          summary["selected"]["balance_metrics"]["max_abs_smd_before"] == 0.779761)

    print(f"\n[verify_exit_st_bal] {passed} PASS / {failed} FAIL / {passed + failed} checks")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
