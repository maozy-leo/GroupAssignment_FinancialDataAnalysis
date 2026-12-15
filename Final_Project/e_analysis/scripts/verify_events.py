#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对 build_events.py 的产物做独立 SQL 复核（t1 验收）。

复核思路与 build_events.py 不同：
  - 事件识别不用 LAG，而是按 (symbol, 上一行) 的自连接识别 false -> true；
  - n_pre / n_post 不用 ROW_NUMBER，而是直接数 events 日期之前/之后的 prices 行数；
  - 首条记录 ST 的判断用 arg_min(is_st, date) 而不是 FIRST_VALUE。
然后将 SQL 重算结果与 events.csv、events_summary.json 逐项比对。

用法：
  python e_analysis/scripts/verify_events.py [--db PATH] [--dir DATA_DIR]
输出：全部通过打印 [PASS] 并 exit 0；任何不一致打印 [FAIL] 并 exit 1。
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
    WHERE cur.is_st IS TRUE
      AND prev.is_st IS FALSE
)
SELECT
    t.symbol,
    t.event_date,
    t.tradable,
    (SELECT COUNT(*) FROM prices x
      WHERE x.symbol = t.symbol AND x.date < t.event_date) AS n_pre,
    (SELECT COUNT(*) FROM prices x
      WHERE x.symbol = t.symbol AND x.date > t.event_date) AS n_post,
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

FIRST_OBS_SQL = """
SELECT symbol, arg_min(is_st, date) AS first_obs_is_st
FROM prices
GROUP BY symbol
"""


def sort_dict(d: dict) -> dict:
    return {str(k): int(v) for k, v in d.items()}


def year_counts(df: pd.DataFrame, ymin: int, ymax: int) -> dict:
    years = pd.to_datetime(df["event_date"]).dt.year
    vc = years.value_counts()
    return {str(y): int(vc.get(y, 0)) for y in range(ymin, ymax + 1)}


def industry_counts(df: pd.DataFrame) -> dict:
    vc = df["industry"].fillna("UNKNOWN").astype(str).value_counts()
    return {str(k): int(v) for k, v in vc.items()}


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="独立复核 ST 事件表")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dir", type=Path, default=HERE.parent / "data")
    args = parser.parse_args()

    outdir = args.dir.resolve()
    summary = json.loads((outdir / "events_summary.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(outdir / "events.csv")
    ev["event_date"] = pd.to_datetime(ev["event_date"])

    passed = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise AssertionError(f"{name}: {detail}")
        passed.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))

    con = duckdb.connect(str(args.db.resolve()), read_only=True)
    try:
        # ---------- 元数据 ----------
        meta = con.execute(
            """SELECT COUNT(*) AS n_rows, COUNT(DISTINCT date) AS n_dates,
                      COUNT(DISTINCT symbol) AS n_symbols,
                      MIN(date) AS dmin, MAX(date) AS dmax
               FROM prices"""
        ).df().iloc[0]
        n_st_symbols = con.execute(
            "SELECT COUNT(DISTINCT symbol) FROM prices WHERE is_st IS TRUE"
        ).fetchone()[0]
        first_obs = con.execute(FIRST_OBS_SQL).df()
        ver = con.execute(VERIFY_SQL).df()
    finally:
        con.close()

    # ---------- 独立 SQL 重算 ----------
    ver["event_date"] = pd.to_datetime(ver["event_date"])
    ver = ver.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)
    ver = ver.merge(first_obs, on="symbol", how="left")
    ver["first_obs_is_st"] = ver["first_obs_is_st"].astype(bool)

    raw_n = int(len(ver))
    after_pre = ver[ver["n_pre"] >= MIN_PRE]
    after_pp = after_pre[after_pre["n_post"] >= MIN_POST]
    final = after_pp[after_pp["tradable"] == True]  # noqa: E712
    final_n = int(len(final))

    m = summary["meta"]
    c = summary["counts"]

    # ---------- meta ----------
    check("meta.n_price_rows", m["n_price_rows"] == int(meta["n_rows"]), f"{meta['n_rows']}")
    check("meta.n_trading_dates", m["n_trading_dates"] == int(meta["n_dates"]), f"{meta['n_dates']}")
    check("meta.n_symbols", m["n_symbols"] == int(meta["n_symbols"]), f"{meta['n_symbols']}")
    check("counts.n_symbols", c["n_symbols"] == int(meta["n_symbols"]), f"{meta['n_symbols']}")
    check(
        "meta.data_start",
        m["data_start"] == pd.Timestamp(meta["dmin"]).date().isoformat(),
        m["data_start"],
    )
    check(
        "meta.data_end",
        m["data_end"] == pd.Timestamp(meta["dmax"]).date().isoformat(),
        m["data_end"],
    )
    check("counts.n_st_symbols", c["n_st_symbols"] == int(n_st_symbols), f"{n_st_symbols}")
    n_first_st = int(first_obs["first_obs_is_st"].sum())
    check("counts.n_first_obs_st_records", c["n_first_obs_st_records"] == n_first_st, f"{n_first_st}")
    check(
        "counts.n_first_obs_st_symbols",
        c["n_first_obs_st_symbols"] == n_first_st,
        f"{n_first_st}",
    )

    # ---------- 计数 ----------
    check("counts.n_events_raw", c["n_events_raw"] == raw_n, f"{raw_n}")
    check("counts.n_events_first_obs_st_excluded", c["n_events_first_obs_st_excluded"] == 0, "0")
    check(
        "counts.n_events_after_first_obs_st_exclusion",
        c["n_events_after_first_obs_st_exclusion"] == raw_n,
        f"{raw_n}",
    )
    check("counts.n_events_after_pre250", c["n_events_after_pre250"] == len(after_pre), f"{len(after_pre)}")
    check(
        "counts.n_events_after_pre250_post60",
        c["n_events_after_pre250_post60"] == len(after_pp),
        f"{len(after_pp)}",
    )
    check("counts.n_events_final", c["n_events_final"] == final_n, f"{final_n}")
    check("counts.n_events_dropped_pre_lt_250", c["n_events_dropped_pre_lt_250"] == raw_n - len(after_pre))
    check("counts.n_events_dropped_post_lt_60", c["n_events_dropped_post_lt_60"] == len(after_pre) - len(after_pp))
    check("counts.n_events_dropped_tradable_false", c["n_events_dropped_tradable_false"] == len(after_pp) - final_n)
    check("counts.n_events_dropped_total", c["n_events_dropped_total"] == raw_n - final_n)
    check("counts.n_events_event_day_tradable", c["n_events_event_day_tradable"] == int(final["tradable"].sum()))
    check("counts.n_events_event_day_not_tradable", c["n_events_event_day_not_tradable"] == 0)
    check("counts.n_symbols_with_final_events", c["n_symbols_with_final_events"] == int(final["symbol"].nunique()))
    check("counts.n_symbols_with_raw_events", c["n_symbols_with_raw_events"] == int(ver["symbol"].nunique()))
    check("counts.n_industries_final", c["n_industries_final"] == int(final["industry"].nunique(dropna=True)))
    check(
        "counts.n_events_on_first_obs_st_symbols_raw",
        c["n_events_on_first_obs_st_symbols_raw"] == int(ver["first_obs_is_st"].sum()),
        f"{int(ver['first_obs_is_st'].sum())}",
    )
    check(
        "counts.n_events_on_first_obs_st_symbols_final",
        c["n_events_on_first_obs_st_symbols_final"] == int(final["first_obs_is_st"].sum()),
        f"{int(final['first_obs_is_st'].sum())}",
    )
    n_obs_final = final["n_pre"] + final["n_post"] + 1
    check("counts.n_final_observations_min", c["n_final_observations_min"] == int(n_obs_final.min()), f"{int(n_obs_final.min())}")
    check("counts.n_final_observations_max", c["n_final_observations_max"] == int(n_obs_final.max()), f"{int(n_obs_final.max())}")
    check(
        "filter_flow 与 counts 一致",
        [s["n"] for s in summary["filter_flow"]] == [raw_n, len(after_pre), len(after_pp), final_n],
        str([s["n"] for s in summary["filter_flow"]]),
    )

    # ---------- 分布 ----------
    ymin = int(m["data_start"][:4])
    ymax = int(m["data_end"][:4])
    check("by_year", sort_dict(summary["by_year"]) == year_counts(final, ymin, ymax), f"n={final_n}")
    check("by_year_raw", sort_dict(summary["by_year_raw"]) == year_counts(ver, ymin, ymax), f"n={raw_n}")
    check(
        "by_year_before_tradable",
        sort_dict(summary["by_year_before_tradable"]) == year_counts(after_pp, ymin, ymax),
        f"n={len(after_pp)}",
    )
    check("by_industry", sort_dict(summary["by_industry"]) == industry_counts(final), f"n={final_n}")
    check("by_industry_raw", sort_dict(summary["by_industry_raw"]) == industry_counts(ver), f"n={raw_n}")
    check(
        "by_industry_before_tradable",
        sort_dict(summary["by_industry_before_tradable"]) == industry_counts(after_pp),
        f"n={len(after_pp)}",
    )

    # ---------- events.csv 与独立 SQL 逐行比对 ----------
    check("events.csv 行数", len(ev) == final_n, f"{len(ev)} vs {final_n}")
    check(
        "events.csv 无重复 (symbol, event_date)",
        not ev.duplicated(["symbol", "event_date"]).any(),
    )
    check(
        "events.csv 事件集合 = SQL 最终样本",
        set(map(tuple, ev[["symbol", "event_date"]].astype(str).to_numpy()))
        == set(map(tuple, final[["symbol", "event_date"]].astype(str).to_numpy())),
    )
    check(
        "events.csv 按 (event_date, symbol) 排序",
        ev[["event_date", "symbol"]].reset_index(drop=True).equals(
            ev.sort_values(["event_date", "symbol"], kind="mergesort")[
                ["event_date", "symbol"]
            ].reset_index(drop=True)
        ),
    )
    ids = ev["event_id"].astype(str)
    check(
        "event_id 为 EV0001..EV%04d 连续编号" % final_n,
        ids.tolist() == [f"EV{i:04d}" for i in range(1, final_n + 1)],
    )
    check("events.csv year 字段", (ev["year"].astype(int) == ev["event_date"].dt.year).all())
    check(
        "events.csv industry_code 字段",
        (ev["industry_code"].fillna("") == ev["industry"].fillna("").str.extract(r"^([A-Z]\d{2})", expand=False).fillna("")).all(),
    )

    merged = ev.merge(
        final,
        on=["symbol", "event_date"],
        how="inner",
        suffixes=("_csv", "_sql"),
        validate="one_to_one",
    )
    check("events.csv 与 SQL 合并行数", len(merged) == final_n, f"{len(merged)}")
    check("events.csv n_pre", (merged["n_pre_csv"] == merged["n_pre_sql"]).all())
    check("events.csv n_post", (merged["n_post_csv"] == merged["n_post_sql"]).all())
    check("events.csv tradable 全为 true", bool(merged["tradable_csv"].astype(bool).all()))
    check("events.csv industry 一致", (merged["industry_csv"].fillna("") == merged["industry_sql"].fillna("")).all())

    for col in ["total_market_cap", "circulating_a_market_cap", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm"]:
        a = merged[f"{col}_csv"].astype(float)
        b = merged[f"{col}_sql"].astype(float)
        ok = bool(np.all((a.isna() & b.isna()) | (np.abs(a - b) <= 1e-4)))
        check(f"events.csv {col} = SQL", ok)

    log_csv = merged["log_mktcap"].astype(float)
    mktcap_sql = merged["total_market_cap_sql"].astype(float)
    log_expected = np.log(mktcap_sql.where(mktcap_sql > 0))
    ok = bool(
        np.all(
            (log_csv.isna() & log_expected.isna())
            | (np.abs(log_csv - log_expected) <= 1e-5)
        )
    )
    check("events.csv log_mktcap = ln(total_market_cap)", ok)

    # ---------- 数据质量字段 ----------
    dq = summary["data_quality"]
    check("dq.n_final_missing_industry", dq["n_final_missing_industry"] == int(final["industry"].isna().sum()))
    check(
        "dq.n_final_missing_or_nonpositive_mktcap",
        dq["n_final_missing_or_nonpositive_mktcap"]
        == int((final["total_market_cap"].isna() | (final["total_market_cap"] <= 0)).sum()),
    )
    check(
        "dq.n_final_missing_log_mktcap",
        dq["n_final_missing_log_mktcap"]
        == int((final["total_market_cap"].isna() | (final["total_market_cap"] <= 0)).sum()),
    )
    check("dq.n_final_missing_pe_ttm", dq["n_final_missing_pe_ttm"] == int(final["pe_ttm"].isna().sum()))
    check("dq.n_final_missing_pb_mrq", dq["n_final_missing_pb_mrq"] == int(final["pb_mrq"].isna().sum()))
    check("dq.n_final_missing_ps_ttm", dq["n_final_missing_ps_ttm"] == int(final["ps_ttm"].isna().sum()))
    check("dq.n_final_missing_pcf_ncf_ttm", dq["n_final_missing_pcf_ncf_ttm"] == int(final["pcf_ncf_ttm"].isna().sum()))
    check(
        "dq.n_final_missing_circulating_mktcap",
        dq["n_final_missing_circulating_mktcap"] == int(final["circulating_a_market_cap"].isna().sum()),
    )
    check("dq.n_final_event_day_tradable_false", dq["n_final_event_day_tradable_false"] == 0)
    check("dq.n_final_missing_industry_code", dq["n_final_missing_industry_code"] == int((ev["industry_code"].fillna("") == "").sum()))

    # ---------- 事件定义再确认：事件日 is_st=true、上一交易日 is_st=false ----------
    con = duckdb.connect(str(args.db.resolve()), read_only=True)
    try:
        keys = ev[["symbol", "event_date"]].copy()
        keys["event_date"] = keys["event_date"].dt.strftime("%Y-%m-%d")
        con.register("ev_keys", keys)
        n_keys_bad = con.execute(
            """SELECT COUNT(*) FROM ev_keys k
               LEFT JOIN prices cur
                 ON cur.symbol = k.symbol AND cur.date = CAST(k.event_date AS DATE)
               WHERE cur.symbol IS NULL"""
        ).fetchone()[0]
        bad = con.execute(
            """SELECT COUNT(*) FROM ev_keys k
               JOIN prices cur
                 ON cur.symbol = k.symbol AND cur.date = CAST(k.event_date AS DATE)
               LEFT JOIN prices prev
                 ON prev.symbol = cur.symbol
                AND prev.date = (
                    SELECT MAX(p.date) FROM prices p
                    WHERE p.symbol = cur.symbol AND p.date < cur.date
                )
               WHERE cur.is_st IS NOT TRUE
                  OR prev.is_st IS NOT FALSE"""
        ).fetchone()[0]
    finally:
        con.close()
    check("events.csv 每个事件日都能在 prices 中找到", n_keys_bad == 0, f"missing={n_keys_bad}")
    check("事件日 is_st=true 且上一交易日 is_st=false", bad == 0, f"bad={bad}")

    print(f"\n[verify] ALL CHECKS PASSED ({len(passed)} checks)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
