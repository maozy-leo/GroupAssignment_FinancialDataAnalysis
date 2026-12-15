#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立复核 ST 摘帽事件表及 PSM 产物（t15）。

复核思路与 build_events_exit.py / psm_exit.py 不同：
  - 摘帽转换用 (symbol, 上一行) 自连接，而不是 LAG；
  - n_pre / n_post 用 correlated COUNT(*)，而不是 ROW_NUMBER；
  - T-1/T-2 tradable 用上一行/上两行的标量查询；
  - 仍 ST 候选可行性用独立 SQL 重算并对照 psm_exit_summary.json。
同时检查 events_exit.csv、matched_exit.csv、balance_exit.csv、
unmatched_exit.csv 与 psm_exit_summary.json 的字段/计数/数值一致性。

用法：
  python e_analysis/scripts/verify_exit_events.py [--db PATH] [--dir DATA_DIR]
输出全部 [PASS] 时 exit 0；任何 [FAIL] 时 exit 1。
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
MIN_PRE = 250
MIN_POST = 60
FEATURES = ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]

VERIFY_SQL = """
WITH ranked AS (
    SELECT symbol, date, is_st, tradable,
           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn
    FROM prices
),
trans AS (
    SELECT cur.symbol, cur.date AS event_date, cur.tradable, cur.rn
    FROM ranked cur
    JOIN ranked prev
      ON prev.symbol = cur.symbol
     AND prev.rn = cur.rn - 1
    WHERE cur.is_st IS FALSE
      AND prev.is_st IS TRUE
)
SELECT
    t.symbol,
    t.event_date,
    t.tradable,
    (SELECT COUNT(*) FROM prices x
      WHERE x.symbol = t.symbol AND x.date < t.event_date) AS n_pre,
    (SELECT COUNT(*) FROM prices x
      WHERE x.symbol = t.symbol AND x.date > t.event_date) AS n_post,
    (SELECT x.tradable FROM prices x
      WHERE x.symbol = t.symbol AND x.date < t.event_date
      ORDER BY x.date DESC LIMIT 1) AS prev_tradable,
    (SELECT x.tradable FROM prices x
      WHERE x.symbol = t.symbol AND x.date < t.event_date
      ORDER BY x.date DESC LIMIT 1 OFFSET 1) AS prev2_tradable,
    f.industry,
    f.total_market_cap,
    f.circulating_a_market_cap,
    f.pe_ttm,
    f.pb_mrq,
    f.ps_ttm,
    f.pcf_ncf_ttm
FROM trans t
LEFT JOIN fundamentals f
  ON f.symbol = t.symbol AND f.date = t.event_date
ORDER BY t.event_date, t.symbol
"""

STILL_ST_SQL = """
WITH ranked AS (
    SELECT p.symbol, p.date, p.is_st, p.tradable, f.industry,
           ROW_NUMBER() OVER (PARTITION BY p.symbol ORDER BY p.date) AS rn
    FROM prices p
    JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
),
still AS (
    SELECT symbol, date, industry
    FROM ranked
    WHERE is_st IS TRUE AND tradable IS TRUE AND rn >= 251
)
SELECT e.event_id, COUNT(s.symbol) AS n_still_st_candidates
FROM events_exit_df e
LEFT JOIN still s
  ON s.date = CAST(e.event_date AS DATE)
 AND s.industry = e.industry
 AND s.symbol <> e.symbol
GROUP BY e.event_id
ORDER BY e.event_id
"""


def sort_dict(d: dict) -> dict:
    return {str(k): int(v) for k, v in d.items()}


def year_counts(df: pd.DataFrame, ymin: int, ymax: int) -> dict:
    counts = df["year"].astype(int).value_counts().to_dict()
    return {str(y): int(counts.get(y, 0)) for y in range(ymin, ymax + 1)}


def industry_counts(df: pd.DataFrame) -> dict:
    c = df["industry"].fillna("UNKNOWN").value_counts()
    items = sorted(c.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    return {str(k): int(v) for k, v in items}


def t_diag(df: pd.DataFrame) -> dict:
    t1 = df["prev_tradable"] == False  # noqa: E712
    t2 = df["prev2_tradable"] == True  # noqa: E712
    t2f = df["prev2_tradable"] == False  # noqa: E712
    return {
        "n_events": int(len(df)),
        "n_t_minus_1_untradable": int(t1.sum()),
        "n_t_minus_1_tradable": int((df["prev_tradable"] == True).sum()),  # noqa: E712
        "n_t_suspend_resume": int(((df["tradable"] == True) & t1).sum()),  # noqa: E712
        "n_t_minus_2_tradable": int(t2.sum()),
        "n_t_minus_2_untradable": int(t2f.sum()),
        "n_t_minus_2_missing": int(df["prev2_tradable"].isna().sum()),
        "n_t_minus_1_suspend_start": int((t1 & t2).sum()),
        "n_t_minus_1_already_suspended_at_t_minus_2": int((t1 & t2f).sum()),
        "n_t_minus_1_prev2_missing": int((t1 & df["prev2_tradable"].isna()).sum()),
    }


def smd(treated: np.ndarray, control: np.ndarray) -> float:
    t = np.asarray(treated, dtype=float)
    c = np.asarray(control, dtype=float)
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
    parser = argparse.ArgumentParser(description="独立复核 ST 摘帽事件表与 PSM 产物")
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
    ev_ref = pd.read_csv(outdir / "events.csv")
    summary = json.loads((outdir / "events_exit_summary.json").read_text(encoding="utf-8"))
    matched = pd.read_csv(outdir / "matched_exit.csv")
    matched_ref = pd.read_csv(outdir / "matched.csv")
    balance = pd.read_csv(outdir / "balance_exit.csv")
    balance_ref = pd.read_csv(outdir / "balance.csv")
    unmatched = pd.read_csv(outdir / "unmatched_exit.csv")
    psm_summary = json.loads((outdir / "psm_exit_summary.json").read_text(encoding="utf-8"))

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        meta = con.execute(
            "SELECT COUNT(*) n_rows, COUNT(DISTINCT date) n_dates, "
            "COUNT(DISTINCT symbol) n_symbols, MIN(date) dmin, MAX(date) dmax FROM prices"
        ).df().iloc[0].to_dict()
        n_st_symbols = int(
            con.execute("SELECT COUNT(DISTINCT symbol) FROM prices WHERE is_st IS TRUE").fetchone()[0]
        )
        first_st = con.execute(
            "WITH ranked AS (SELECT symbol, is_st, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) rn FROM prices) "
            "SELECT COUNT(*) n_records, COUNT(DISTINCT symbol) n_symbols FROM ranked WHERE rn=1 AND is_st IS TRUE"
        ).df().iloc[0].to_dict()
        ver = con.execute(VERIFY_SQL).df()
        ver["event_date"] = pd.to_datetime(ver["event_date"])
        ver["year"] = ver["event_date"].dt.year.astype(int)
        # Register after the independent event query; STILL_ST_SQL is evaluated below.
        con.register("events_exit_df", ev[["event_id", "symbol", "event_date", "industry"]].copy())
        still_sql = con.execute(STILL_ST_SQL).df()
    finally:
        con.close()

    ymin, ymax = int(ver["year"].min()), int(ver["year"].max())
    after_pre = ver[ver["n_pre"] >= MIN_PRE]
    after_pp = after_pre[after_pre["n_post"] >= MIN_POST]
    final = after_pp[after_pp["tradable"] == True]  # noqa: E712
    raw_n, pre_n, pp_n, final_n = len(ver), len(after_pre), len(after_pp), len(final)
    c = summary["counts"]

    # ---------- 1. 事件计数/分布（独立 SQL） ----------
    check("SQL raw 摘帽转换 = 512，478 只股票", raw_n == 512 and ver["symbol"].nunique() == 478,
          f"raw={raw_n}, symbols={ver['symbol'].nunique()}")
    check("SQL 过滤计数 = 512/484/353/350", (raw_n, pre_n, pp_n, final_n) == (512, 484, 353, 350),
          f"{raw_n}/{pre_n}/{pp_n}/{final_n}")
    check("summary counts.n_events_raw", c["n_events_raw"] == raw_n, str(raw_n))
    check("summary counts.n_events_after_pre250", c["n_events_after_pre250"] == pre_n, str(pre_n))
    check("summary counts.n_events_after_pre250_post60", c["n_events_after_pre250_post60"] == pp_n, str(pp_n))
    check("summary counts.n_events_final", c["n_events_final"] == final_n, str(final_n))
    check("summary counts.n_symbols_with_raw_events", c["n_symbols_with_raw_events"] == int(ver["symbol"].nunique()),
          str(int(ver["symbol"].nunique())))
    check("summary counts.n_symbols_with_final_events", c["n_symbols_with_final_events"] == int(final["symbol"].nunique()),
          str(int(final["symbol"].nunique())))
    check("summary counts.n_event_dates_raw", c["n_event_dates_raw"] == int(ver["event_date"].nunique()))
    check("summary counts.n_event_dates_final", c["n_event_dates_final"] == int(final["event_date"].nunique()),
          f"{int(final['event_date'].nunique())} (expected 227)")
    check("summary by_year 2021:88/2022:62/2023:40/2024:36/2025:50/2026:74",
          sort_dict(summary["by_year"]) == year_counts(final, ymin, ymax)
          and all(summary["by_year"].get(k) == v for k, v in {"2021": 88, "2022": 62, "2023": 40, "2024": 36, "2025": 50, "2026": 74}.items()),
          str(summary["by_year"]))
    check("summary by_year_raw = 独立 SQL", sort_dict(summary["by_year_raw"]) == year_counts(ver, ymin, ymax))
    check("summary by_industry = 独立 SQL", sort_dict(summary["by_industry"]) == industry_counts(final),
          f"n={final_n}, industries={len(summary['by_industry'])}")
    check("summary by_industry_raw = 独立 SQL", sort_dict(summary["by_industry_raw"]) == industry_counts(ver))
    check("summary meta n_price_rows/n_trading_dates/n_symbols",
          summary["meta"]["n_price_rows"] == int(meta["n_rows"])
          and summary["meta"]["n_trading_dates"] == int(meta["n_dates"])
          and summary["meta"]["n_symbols"] == int(meta["n_symbols"]))
    check("summary n_st_symbols / first_obs_st", c["n_st_symbols"] == n_st_symbols
          and c["n_first_obs_st_records"] == int(first_st["n_records"])
          and c["n_first_obs_st_symbols"] == int(first_st["n_symbols"]))
    fd = {k: v for k, v in summary["event_day_diagnostics"]["final"].items()}
    rd = {k: v for k, v in summary["event_day_diagnostics"]["raw"].items()}
    check("summary T diagnostics final = 独立 SQL", fd == t_diag(final), str(fd))
    check("summary T diagnostics raw = 独立 SQL", rd == t_diag(ver), str(rd))
    check("350 事件 T-1 全部 tradable=false", int((final["prev_tradable"] == False).sum()) == 350)  # noqa: E712
    check("350 事件 T 全部为 suspend_resume", int(((final["tradable"] == True) & (final["prev_tradable"] == False)).sum()) == 350)  # noqa: E712
    check("T-2 可交易 348 / 不可交易 2", int((final["prev2_tradable"] == True).sum()) == 348 and int((final["prev2_tradable"] == False).sum()) == 2)  # noqa: E712

    # ---------- 2. events_exit.csv 与 SQL 逐项一致 ----------
    check("events_exit.csv 列与 events.csv 完全一致", list(ev.columns) == list(ev_ref.columns),
          f"{len(ev.columns)} cols")
    check("events_exit.csv 行数 = 350", len(ev) == 350, str(len(ev)))
    check("events_exit.csv event_id 唯一", not ev["event_id"].duplicated().any())
    ev["event_date_dt"] = pd.to_datetime(ev["event_date"])
    ev["year_check"] = ev["event_date_dt"].dt.year.astype(int)
    check("events_exit.csv event_id/date/year 排序与字段", ev["event_id"].tolist() == [f"EV{i:04d}" for i in range(1, 351)]
          and (ev["event_date_dt"].dt.strftime("%Y-%m-%d") == ev["event_date"]).all()
          and (ev["year"].astype(int) == ev["year_check"]).all())
    final_out = final.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
    ev_sorted = ev.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
    check("events_exit.csv 事件集合 = SQL final", len(final_out) == len(ev_sorted)
          and (final_out["symbol"].tolist() == ev_sorted["symbol"].tolist())
          and (final_out["event_date"].dt.strftime("%Y-%m-%d").tolist() == ev_sorted["event_date"].tolist()))
    merged = ev_sorted.merge(
        final_out.assign(event_date=final_out["event_date"].dt.strftime("%Y-%m-%d"))[
            ["symbol", "event_date", "n_pre", "n_post", "tradable", "industry", "total_market_cap",
             "circulating_a_market_cap", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm"]
        ],
        on=["symbol", "event_date"], suffixes=("_csv", "_sql"), how="left", indicator=True,
    )
    check("events_exit.csv 与 SQL 合并完整", len(merged) == 350 and (merged["_merge"] == "both").all())
    check("events_exit.csv n_pre/n_post", (merged["n_pre_csv"] == merged["n_pre_sql"]).all()
          and (merged["n_post_csv"] == merged["n_post_sql"]).all())
    check("events_exit.csv tradable 全为 true", bool(merged["tradable_csv"].astype(bool).all()))
    check("events_exit.csv industry 一致", (merged["industry_csv"].fillna("") == merged["industry_sql"].fillna("")).all())
    for col in ["total_market_cap", "circulating_a_market_cap", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm"]:
        a = pd.to_numeric(merged[col + "_csv"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(merged[col + "_sql"], errors="coerce").to_numpy(float)
        ok = np.all((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, atol=1e-6, rtol=0))
        check(f"events_exit.csv {col} = SQL (round 6)", bool(ok))
    lmc = np.log(merged["total_market_cap_csv"].astype(float).where(merged["total_market_cap_csv"].astype(float) > 0)).round(6)
    check("events_exit.csv log_mktcap = ln(total_market_cap)", bool(np.allclose(lmc, merged["log_mktcap"].astype(float), atol=1e-6, rtol=0)))
    check("events_exit.csv industry_code 与 industry 前缀一致",
          (merged["industry_csv"].astype("string").str.extract(r"^([A-Z]\d{2})", expand=False).fillna("").to_numpy()
           == merged["industry_code"].astype("string").fillna("").to_numpy()).all())

    # ---------- 3. matched_exit / balance_exit / unmatched_exit 一致性 ----------
    check("matched_exit.csv 列与 matched.csv 完全一致", list(matched.columns) == list(matched_ref.columns),
          f"{len(matched.columns)} cols")
    check("balance_exit.csv 列与 balance.csv 完全一致", list(balance.columns) == list(balance_ref.columns))
    check("matched_exit.csv 行数 815（229 treated + 586 controls）", len(matched) == 815
          and int((matched["is_treated"] == 1).sum()) == 229 and int((matched["is_treated"] == 0).sum()) == 586)
    check("matched_exit.csv 事件数 229", matched["event_id"].nunique() == 229, str(matched["event_id"].nunique()))
    check("matched_exit.csv 每个事件 1 treated + n_controls_in_set 个对照",
          (matched.groupby("event_id")["is_treated"].sum() == 1).all()
          and (matched.groupby("event_id").size() == matched.groupby("event_id")["n_controls_in_set"].first() + 1).all())
    kdist = matched[matched["is_treated"] == 1]["n_controls_in_set"].astype(int).value_counts().sort_index()
    kdist = {str(int(k)): int(v) for k, v in kdist.items()}
    check("k 分布 = summary", kdist == psm_summary["counts"]["k_distribution"], str(kdist))
    check("matched/unmatched 事件数守恒 = 350", matched["event_id"].nunique() + unmatched["event_id"].nunique() == 350
          and len(set(matched["event_id"]) & set(unmatched["event_id"])) == 0)
    check("unmatched_exit.csv 行数 = 121", len(unmatched) == 121, str(len(unmatched)))
    pc = psm_summary["counts"]
    check("psm summary 输入/eligible/matched/unmatched",
          (pc["n_events_input"], pc["n_events_eligible"], pc["n_events_matched"], pc["n_events_unmatched_total"]) == (350, 350, 229, 121))
    check("psm summary 匹配率 0.654286", abs(pc["match_success_rate_eligible"] - 229 / 350) < 1e-6)
    check("psm summary 控制行 586 / 匹配比 2.558952",
          pc["n_control_rows"] == 586 and abs(pc["matching_ratio_controls_per_treated"] - 586 / 229) < 1e-6)
    check("psm summary 未匹配原因", psm_summary["unmatched_by_reason"].get("no_control_within_caliper") == 119
          and psm_summary["unmatched_by_reason"].get("no_eligible_control_candidates") == 2)

    mt = matched[matched["is_treated"] == 1]
    mc = matched[matched["is_treated"] == 0]
    after_ok = True
    smd_rows = []
    for f in FEATURES:
        s = smd(mt[f].to_numpy(float), mc[f].to_numpy(float))
        b_row = balance.loc[balance["variable"] == f, "smd_after"]
        ok = len(b_row) == 1 and abs(float(b_row.iloc[0]) - s) < 1e-6
        after_ok = after_ok and ok
        smd_rows.append((f, s, float(b_row.iloc[0]) if len(b_row) else None))
    check("balance_exit.csv smd_after 由 matched_exit.csv 独立重算一致", after_ok, str([(a, round(b, 6), c) for a, b, c in smd_rows]))
    check("匹配后原始 |SMD| 全部 <0.1 且 summary 标记 true",
          bool((balance["abs_smd_after"] < 0.1).all()) and psm_summary["balance"]["all_abs_smd_after_lt_0.1"] is True,
          f"max={psm_summary['balance']['max_abs_smd_after']}")

    # ---------- 4. 仍 ST 候选可行性独立 SQL ----------
    still = ev[["event_id", "event_date", "industry"]].merge(still_sql, on="event_id", how="left")
    still["n_still_st_candidates"] = still["n_still_st_candidates"].fillna(0).astype(int)
    f = psm_summary["still_st_control_feasibility"]
    per = {r["event_id"]: int(r["n_still_st_candidates"]) for r in f["per_event"]}
    check("still_st per-event 350 条且与独立 SQL 一致",
          len(f["per_event"]) == 350 and all(per.get(r["event_id"]) == int(r["n_still_st_candidates"]) for _, r in still.iterrows()))
    check("still_st 零候选 42 / 正候选 308", int((still["n_still_st_candidates"] == 0).sum()) == 42
          and f["n_events_with_zero_candidates"] == 42 and f["n_events_with_positive_candidates"] == 308,
          f"zero={int((still['n_still_st_candidates'] == 0).sum())}")
    check("still_st 候选总数 2215 / mean 6.328571 / median 5 / max 22",
          int(still["n_still_st_candidates"].sum()) == 2215
          and abs(f["n_candidates_mean"] - 2215 / 350) < 1e-6
          and f["n_candidates_median"] == 5 and f["n_candidates_max"] == 22)

    print(f"\n[verify_exit_events] {passed} PASS / {failed} FAIL / {passed + failed} checks")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
