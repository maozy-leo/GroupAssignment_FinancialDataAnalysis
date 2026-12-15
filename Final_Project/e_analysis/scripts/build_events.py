#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建 A 股 ST 戴帽（is_st: false -> true）事件表。

数据源：工作区根目录 market.duckdb（只读）
  - prices(date, symbol, is_st, tradable, ...) 日频行情 + ST 标记
  - fundamentals(date, symbol, industry, pe_ttm, pb_mrq, total_market_cap, ...)

事件定义：
  对每只股票按日期排序，is_st 由 false 变为 true 的首个交易日（LAG 窗口函数）。
  首条记录的 prev_is_st 为 NULL，不满足 prev_is_st = false，因此
  “首条记录即为 ST”的观测不会被识别为戴帽事件（共剔除 0 条此类事件；
  等价于按设计直接排除了首条记录）。若这些股票之后摘帽再戴帽，
  后续的 false -> true 仍作为事件保留。

样本过滤（按顺序，均基于 prices 日频记录数）：
  1) 事件日前至少 250 个交易观测：n_pre >= 250
  2) 事件日后至少 60 个交易观测：n_post >= 60
  3) 事件当日 tradable = true

输出（与本脚本同目录）：
  events.csv            最终事件样本（预期 511 条）
  events_summary.json   过滤前后计数、按年份/行业分布、数据质量

用法：
  python e_analysis/scripts/build_events.py [--db PATH] [--outdir DATA_DIR]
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
# HERE = .../Final_Project/e_analysis/scripts -> parents[3] = 工作区根目录
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_OUTDIR = E_ROOT / "data"

MIN_PRE = 250
MIN_POST = 60

EVENT_SQL = """
WITH daily AS (
    SELECT
        symbol,
        date,
        is_st,
        tradable,
        LAG(is_st) OVER (PARTITION BY symbol ORDER BY date) AS prev_is_st,
        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn,
        COUNT(*) OVER (PARTITION BY symbol) AS n_obs,
        FIRST_VALUE(is_st) OVER (PARTITION BY symbol ORDER BY date) AS first_obs_is_st
    FROM prices
),
transitions AS (
    SELECT
        symbol,
        date AS event_date,
        tradable,
        rn - 1 AS n_pre,
        n_obs - rn AS n_post,
        rn AS obs_index,
        first_obs_is_st
    FROM daily
    WHERE is_st IS TRUE
      AND prev_is_st IS FALSE   -- 首条记录 prev 为 NULL，不满足，自动剔除
      AND rn > 1                -- 显式冗余保护
)
SELECT
    t.symbol,
    t.event_date,
    t.tradable,
    t.n_pre,
    t.n_post,
    t.obs_index,
    t.first_obs_is_st,
    f.industry,
    f.pe_ttm,
    f.pb_mrq,
    f.ps_ttm,
    f.pcf_ncf_ttm,
    f.total_market_cap,
    f.circulating_a_market_cap
FROM transitions t
LEFT JOIN fundamentals f
  ON f.symbol = t.symbol AND f.date = t.event_date
ORDER BY t.event_date, t.symbol
"""

META_SQL = """
SELECT
    COUNT(*) AS n_price_rows,
    COUNT(DISTINCT date) AS n_trading_dates,
    COUNT(DISTINCT symbol) AS n_symbols,
    MIN(date) AS data_start,
    MAX(date) AS data_end
FROM prices
"""

FIRST_OBS_ST_SQL = """
WITH ranked AS (
    SELECT symbol, is_st, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date) AS rn
    FROM prices
)
SELECT COUNT(*) AS n_records, COUNT(DISTINCT symbol) AS n_symbols
FROM ranked
WHERE rn = 1 AND is_st IS TRUE
"""

EVENT_COLUMNS = [
    "event_id",
    "symbol",
    "event_date",
    "year",
    "industry",
    "industry_code",
    "total_market_cap",
    "log_mktcap",
    "circulating_a_market_cap",
    "pe_ttm",
    "pb_mrq",
    "ps_ttm",
    "pcf_ncf_ttm",
    "n_pre",
    "n_post",
    "tradable",
]


def value_counts_by_year(df: pd.DataFrame, year_min: int, year_max: int) -> dict:
    """按年计数（补齐区间内 0 计数的年份），键为年份字符串、升序。"""
    counts = df["year"].astype(int).value_counts().to_dict()
    return {str(y): int(counts.get(y, 0)) for y in range(year_min, year_max + 1)}


def value_counts_by_industry(df: pd.DataFrame) -> dict:
    """按行业计数，按计数降序、同计数按行业名升序排列，保证结果确定。"""
    counts = df["industry"].fillna("UNKNOWN").value_counts()
    items = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    return {str(k): int(v) for k, v in items}


def build_events(db_path: Path) -> tuple[pd.DataFrame, dict]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        meta = con.execute(META_SQL).df().iloc[0].to_dict()
        first_st_row = con.execute(FIRST_OBS_ST_SQL).df().iloc[0].to_dict()
        n_st_symbols = con.execute(
            "SELECT COUNT(DISTINCT symbol) FROM prices WHERE is_st IS TRUE"
        ).fetchone()[0]
        raw = con.execute(EVENT_SQL).df()
    finally:
        con.close()

    # 数据类型与排序（event_date 作为日期处理，但输出为 ISO 字符串）
    raw["event_date"] = pd.to_datetime(raw["event_date"])
    raw["year"] = raw["event_date"].dt.year.astype(int)
    raw = raw.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)

    if raw.duplicated(["symbol", "event_date"]).any():
        raise ValueError("检测到重复的 (symbol, event_date) 事件记录")

    # ---- 逐步过滤 ----
    after_pre = raw[raw["n_pre"] >= MIN_PRE]
    after_pre_post = after_pre[after_pre["n_post"] >= MIN_POST]
    final = after_pre_post[after_pre_post["tradable"] == True]  # noqa: E712

    n_raw = int(len(raw))
    n_after_pre = int(len(after_pre))
    n_after_pre_post = int(len(after_pre_post))
    n_final = int(len(final))

    if n_after_pre > n_raw or n_after_pre_post > n_after_pre or n_final > n_after_pre_post:
        raise AssertionError("过滤流程计数不单调，逻辑有误")

    # ---- 最终样本字段 ----
    out = final.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True).copy()
    out.insert(0, "event_id", [f"EV{i:04d}" for i in range(1, len(out) + 1)])
    out["year"] = out["event_date"].dt.year.astype(int)
    out["event_date"] = out["event_date"].dt.strftime("%Y-%m-%d")
    out["industry_code"] = (
        out["industry"].astype("string").str.extract(r"^([A-Z]\d{2})", expand=False).fillna("")
    )
    out["log_mktcap"] = np.log(
        out["total_market_cap"].astype(float).where(out["total_market_cap"].astype(float) > 0)
    ).round(6)
    for col in [
        "total_market_cap",
        "circulating_a_market_cap",
        "pe_ttm",
        "pb_mrq",
        "ps_ttm",
        "pcf_ncf_ttm",
    ]:
        out[col] = out[col].astype(float).round(6)
    out["n_pre"] = out["n_pre"].astype(int)
    out["n_post"] = out["n_post"].astype(int)
    out["tradable"] = out["tradable"].astype(bool)
    out = out[EVENT_COLUMNS]

    year_min = int(raw["year"].min())
    year_max = int(raw["year"].max())

    # ---- 汇总统计 ----
    n_obs_final = final["n_post"] + final["n_pre"] + 1  # 最终事件所在股票的观测数
    summary = {
        "meta": {
            "database": "market.duckdb",
            "prices_table": "prices",
            "fundamentals_table": "fundamentals",
            "data_start": pd.Timestamp(meta["data_start"]).date().isoformat(),
            "data_end": pd.Timestamp(meta["data_end"]).date().isoformat(),
            "n_trading_dates": int(meta["n_trading_dates"]),
            "n_price_rows": int(meta["n_price_rows"]),
            "n_symbols": int(meta["n_symbols"]),
        },
        "definitions": {
            "event": "对每只股票按 date 升序排列，is_st 由 false 变为 true 的首个交易日"
            "（LAG(is_st) OVER (PARTITION BY symbol ORDER BY date) 为 false，当日 is_st 为 true）。",
            "first_observation_st": "首条记录 prev_is_st 为 NULL，不满足 prev_is_st = false，"
            "不会生成事件（等价于剔除首条记录即为 ST 的记录）。"
            "若该股票之后摘帽再戴帽，后续 false -> true 仍保留为事件。",
            "n_pre": "事件日前该股票在 prices 表中的日频观测数（不含事件日，包含 tradable=false 的行）。",
            "n_post": "事件日后该股票在 prices 表中的日频观测数（不含事件日，包含 tradable=false 的行）。",
            "log_mktcap": "ln(total_market_cap)，total_market_cap 取事件日 fundamentals 值；非正或缺失则为空。",
            "industry": "事件日 fundamentals.industry（证监会行业分类口径）。",
            "filters": [
                f"n_pre >= {MIN_PRE}",
                f"n_post >= {MIN_POST}",
                "event day tradable = true",
            ],
        },
        "counts": {
            "n_symbols": int(meta["n_symbols"]),
            "n_st_symbols": int(n_st_symbols),
            "n_first_obs_st_records": int(first_st_row["n_records"]),
            "n_first_obs_st_symbols": int(first_st_row["n_symbols"]),
            "n_events_raw": n_raw,
            "n_events_first_obs_st_excluded": 0,  # 首条记录为 ST 的行：prev 为 NULL，本就不构成事件
            "n_events_after_first_obs_st_exclusion": n_raw,
            "n_events_after_pre250": n_after_pre,
            "n_events_after_pre250_post60": n_after_pre_post,
            "n_events_final": n_final,
            "n_events_dropped_pre_lt_250": n_raw - n_after_pre,
            "n_events_dropped_post_lt_60": n_after_pre - n_after_pre_post,
            "n_events_dropped_tradable_false": n_after_pre_post - n_final,
            "n_events_dropped_total": n_raw - n_final,
            "n_events_event_day_tradable": int(final["tradable"].sum()),
            "n_events_event_day_not_tradable": int((~final["tradable"]).sum()),
            "n_symbols_with_final_events": int(final["symbol"].nunique()),
            "n_symbols_with_raw_events": int(raw["symbol"].nunique()),
            "n_industries_final": int(final["industry"].nunique(dropna=True)),
            "n_events_on_first_obs_st_symbols_raw": int(raw["first_obs_is_st"].sum()),
            "n_events_on_first_obs_st_symbols_final": int(final["first_obs_is_st"].sum()),
            "n_final_observations_min": int(n_obs_final.min()),
            "n_final_observations_max": int(n_obs_final.max()),
        },
        "filter_flow": [
            {"step": "raw_false_to_true_transitions (首条记录不会成为事件)", "n": n_raw, "dropped": 0},
            {"step": f"n_pre >= {MIN_PRE}", "n": n_after_pre, "dropped": n_raw - n_after_pre},
            {
                "step": f"n_post >= {MIN_POST}",
                "n": n_after_pre_post,
                "dropped": n_after_pre - n_after_pre_post,
            },
            {
                "step": "event day tradable = true",
                "n": n_final,
                "dropped": n_after_pre_post - n_final,
            },
        ],
        "by_year": value_counts_by_year(final, year_min, year_max),
        "by_industry": value_counts_by_industry(final),
        "by_year_raw": value_counts_by_year(raw, year_min, year_max),
        "by_industry_raw": value_counts_by_industry(raw),
        "by_year_before_tradable": value_counts_by_year(after_pre_post, year_min, year_max),
        "by_industry_before_tradable": value_counts_by_industry(after_pre_post),
        "data_quality": {
            "n_final_missing_industry": int(final["industry"].isna().sum()),
            "n_final_missing_industry_code": int((out["industry_code"] == "").sum()),
            "n_final_missing_or_nonpositive_mktcap": int(
                (final["total_market_cap"].isna() | (final["total_market_cap"] <= 0)).sum()
            ),
            "n_final_missing_log_mktcap": int(out["log_mktcap"].isna().sum()),
            "n_final_missing_pe_ttm": int(final["pe_ttm"].isna().sum()),
            "n_final_missing_pb_mrq": int(final["pb_mrq"].isna().sum()),
            "n_final_missing_ps_ttm": int(final["ps_ttm"].isna().sum()),
            "n_final_missing_pcf_ncf_ttm": int(final["pcf_ncf_ttm"].isna().sum()),
            "n_final_missing_circulating_mktcap": int(final["circulating_a_market_cap"].isna().sum()),
            "n_final_event_day_tradable_false": int((~final["tradable"]).sum()),
        },
    }

    # 汇总数字之间的基本自洽检查
    assert summary["counts"]["n_events_final"] == len(out)
    assert sum(summary["by_year"].values()) == n_final
    assert sum(summary["by_industry"].values()) == n_final
    assert sum(summary["by_year_raw"].values()) == n_raw
    assert sum(summary["by_industry_raw"].values()) == n_raw
    assert summary["filter_flow"][-1]["n"] == n_final

    return out, summary


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="构建 ST 戴帽事件表")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="market.duckdb 路径（只读打开）")
    parser.add_argument(
        "--outdir", type=Path, default=DEFAULT_OUTDIR, help="输出目录（默认 e_analysis/data）"
    )
    args = parser.parse_args()

    db_path = args.db.resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"找不到数据库：{db_path}")

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    events, summary = build_events(db_path)

    csv_path = outdir / "events.csv"
    json_path = outdir / "events_summary.json"

    events.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    c = summary["counts"]
    print(f"[build_events] events.csv -> {csv_path} ({len(events)} rows)")
    print(f"[build_events] events_summary.json -> {json_path}")
    print(
        "[build_events] raw={n_events_raw}  pre>={p} -> {a}  +post>={q} -> {b}  "
        "+tradable -> {f}".format(
            **{
                "n_events_raw": c["n_events_raw"],
                "p": MIN_PRE,
                "a": c["n_events_after_pre250"],
                "q": MIN_POST,
                "b": c["n_events_after_pre250_post60"],
                "f": c["n_events_final"],
            }
        )
    )


if __name__ == "__main__":
    main()
