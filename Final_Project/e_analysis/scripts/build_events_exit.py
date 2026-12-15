#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
构建 A 股 ST 摘帽（is_st: true -> false）事件表（t15，第二事件研究）。

与 t1 的 ST 戴帽事件表完全对称：
  对每只股票按 date 升序，is_st 由 true 变为 false 的首个交易日
  （prev_is_st = true 且当日 is_st = false；首条记录 prev 为 NULL，不产生事件）。
  过滤 n_pre >= 250、n_post >= 60、事件日 tradable = true。

输出（与本脚本同目录，均以 _exit 为前缀）：
  events_exit.csv            最终摘帽事件样本
  events_exit_summary.json   过滤计数、年份/行业分布、T-1/T-2 诊断与数据质量

用法：
  python e_analysis/scripts/build_events_exit.py [--db PATH] [--outdir DATA_DIR]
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
        LAG(is_st) OVER w AS prev_is_st,
        LAG(tradable) OVER w AS prev_tradable,
        LAG(tradable, 2) OVER w AS prev2_tradable,
        ROW_NUMBER() OVER w AS rn,
        COUNT(*) OVER (PARTITION BY symbol) AS n_obs,
        FIRST_VALUE(is_st) OVER w AS first_obs_is_st
    FROM prices
    WINDOW w AS (PARTITION BY symbol ORDER BY date)
),
transitions AS (
    SELECT
        symbol,
        date AS event_date,
        tradable,
        rn - 1 AS n_pre,
        n_obs - rn AS n_post,
        rn AS obs_index,
        first_obs_is_st,
        prev_tradable,
        prev2_tradable
    FROM daily
    WHERE is_st IS FALSE
      AND prev_is_st IS TRUE   -- 首条记录 prev 为 NULL，不满足，自动剔除
      AND rn > 1
)
SELECT
    t.symbol,
    t.event_date,
    t.tradable,
    t.n_pre,
    t.n_post,
    t.obs_index,
    t.first_obs_is_st,
    t.prev_tradable,
    t.prev2_tradable,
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
    counts = df["year"].astype(int).value_counts().to_dict()
    return {str(y): int(counts.get(y, 0)) for y in range(year_min, year_max + 1)}


def value_counts_by_industry(df: pd.DataFrame) -> dict:
    counts = df["industry"].fillna("UNKNOWN").value_counts()
    items = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    return {str(k): int(v) for k, v in items}


def t_day_diagnostics(df: pd.DataFrame) -> dict:
    """诊断事件日 T-1 / T-2 的交易状态（全部基于 prices 相邻行）。"""
    t1_untrad = df["prev_tradable"] == False  # noqa: E712
    t2_trad = df["prev2_tradable"] == True  # noqa: E712
    t2_untrad = df["prev2_tradable"] == False  # noqa: E712
    return {
        "n_events": int(len(df)),
        "n_t_minus_1_untradable": int(t1_untrad.sum()),
        "n_t_minus_1_tradable": int((df["prev_tradable"] == True).sum()),  # noqa: E712
        "n_t_suspend_resume": int(
            ((df["tradable"] == True) & (df["prev_tradable"] == False)).sum()  # noqa: E712
        ),
        "n_t_minus_2_tradable": int(t2_trad.sum()),
        "n_t_minus_2_untradable": int(t2_untrad.sum()),
        "n_t_minus_2_missing": int(df["prev2_tradable"].isna().sum()),
        "n_t_minus_1_suspend_start": int((t1_untrad & t2_trad).sum()),
        "n_t_minus_1_already_suspended_at_t_minus_2": int((t1_untrad & t2_untrad).sum()),
        "n_t_minus_1_prev2_missing": int((t1_untrad & df["prev2_tradable"].isna()).sum()),
    }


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

    raw["event_date"] = pd.to_datetime(raw["event_date"])
    raw["year"] = raw["event_date"].dt.year.astype(int)
    raw = raw.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True)

    if raw.duplicated(["symbol", "event_date"]).any():
        raise ValueError("检测到重复的 (symbol, event_date) 摘帽事件记录")

    after_pre = raw[raw["n_pre"] >= MIN_PRE]
    after_pre_post = after_pre[after_pre["n_post"] >= MIN_POST]
    final_all = after_pre_post[after_pre_post["tradable"] == True]  # noqa: E712

    n_raw = int(len(raw))
    n_after_pre = int(len(after_pre))
    n_after_pre_post = int(len(after_pre_post))
    n_final = int(len(final_all))

    if n_after_pre > n_raw or n_after_pre_post > n_after_pre or n_final > n_after_pre_post:
        raise AssertionError("过滤流程计数不单调，逻辑有误")

    out = final_all.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True).copy()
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
    n_obs_final = final_all["n_post"] + final_all["n_pre"] + 1

    final_diag = t_day_diagnostics(final_all)
    raw_diag = t_day_diagnostics(raw)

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
            "event_type": "ST 摘帽（is_st: true -> false）",
            "event_id_prefix": "EV",
        },
        "definitions": {
            "event": "对每只股票按 date 升序排列，is_st 由 true 变为 false 的首个交易日"
            "（LAG(is_st) OVER (PARTITION BY symbol ORDER BY date) 为 true，当日 is_st 为 false）。",
            "first_observation": "首条记录 prev_is_st 为 NULL，不满足 prev_is_st = true，"
            "不会生成事件；首条记录为 ST 的股票之后正常摘帽仍会产生事件。",
            "n_pre": "事件日前该股票在 prices 表中的日频观测数（不含事件日，包含 tradable=false 的行）。",
            "n_post": "事件日后该股票在 prices 表中的日频观测数（不含事件日，包含 tradable=false 的行）。",
            "log_mktcap": "ln(total_market_cap)，total_market_cap 取事件日 fundamentals 值；非正或缺失则为空。",
            "industry": "事件日 fundamentals.industry（证监会行业分类口径）。",
            "filters": [
                f"n_pre >= {MIN_PRE}",
                f"n_post >= {MIN_POST}",
                "event day tradable = true",
            ],
            "event_day_diagnostics": "T-1/T-2 交易状态来自 prices 中该股票相邻日频观测；"
            "suspend_resume 指 tradable false->true；suspend_start 指 tradable true->false。",
        },
        "counts": {
            "n_symbols": int(meta["n_symbols"]),
            "n_st_symbols": int(n_st_symbols),
            "n_first_obs_st_records": int(first_st_row["n_records"]),
            "n_first_obs_st_symbols": int(first_st_row["n_symbols"]),
            "n_events_raw": n_raw,
            "n_events_after_pre250": n_after_pre,
            "n_events_after_pre250_post60": n_after_pre_post,
            "n_events_final": n_final,
            "n_events_dropped_pre_lt_250": n_raw - n_after_pre,
            "n_events_dropped_post_lt_60": n_after_pre - n_after_pre_post,
            "n_events_dropped_tradable_false": n_after_pre_post - n_final,
            "n_events_dropped_total": n_raw - n_final,
            "n_events_event_day_tradable": int(final_all["tradable"].sum()),
            "n_events_event_day_not_tradable": int((~final_all["tradable"]).sum()),
            "n_symbols_with_final_events": int(final_all["symbol"].nunique()),
            "n_symbols_with_raw_events": int(raw["symbol"].nunique()),
            "n_event_dates_raw": int(raw["event_date"].nunique()),
            "n_event_dates_final": int(final_all["event_date"].nunique()),
            "n_industries_final": int(final_all["industry"].nunique(dropna=True)),
            "n_events_on_first_obs_st_symbols_raw": int(raw["first_obs_is_st"].sum()),
            "n_events_on_first_obs_st_symbols_final": int(final_all["first_obs_is_st"].sum()),
            "n_final_observations_min": int(n_obs_final.min()),
            "n_final_observations_max": int(n_obs_final.max()),
            "n_events_t_minus_1_untradable": final_diag["n_t_minus_1_untradable"],
            "n_events_t_minus_2_tradable": final_diag["n_t_minus_2_tradable"],
            "n_events_t_minus_2_untradable": final_diag["n_t_minus_2_untradable"],
            "n_events_t_suspend_resume": final_diag["n_t_suspend_resume"],
        },
        "filter_flow": [
            {"step": "raw_true_to_false_transitions (首条记录不会成为事件)", "n": n_raw, "dropped": 0},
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
        "by_year": value_counts_by_year(final_all, year_min, year_max),
        "by_industry": value_counts_by_industry(final_all),
        "by_year_raw": value_counts_by_year(raw, year_min, year_max),
        "by_industry_raw": value_counts_by_industry(raw),
        "by_year_before_tradable": value_counts_by_year(after_pre_post, year_min, year_max),
        "by_industry_before_tradable": value_counts_by_industry(after_pre_post),
        "event_day_diagnostics": {"final": final_diag, "raw": raw_diag},
        "data_quality": {
            "n_final_missing_industry": int(final_all["industry"].isna().sum()),
            "n_final_missing_industry_code": int((out["industry_code"] == "").sum()),
            "n_final_missing_or_nonpositive_mktcap": int(
                (final_all["total_market_cap"].isna() | (final_all["total_market_cap"] <= 0)).sum()
            ),
            "n_final_missing_log_mktcap": int(out["log_mktcap"].isna().sum()),
            "n_final_missing_pe_ttm": int(final_all["pe_ttm"].isna().sum()),
            "n_final_missing_pb_mrq": int(final_all["pb_mrq"].isna().sum()),
            "n_final_missing_ps_ttm": int(final_all["ps_ttm"].isna().sum()),
            "n_final_missing_pcf_ncf_ttm": int(final_all["pcf_ncf_ttm"].isna().sum()),
            "n_final_missing_circulating_mktcap": int(final_all["circulating_a_market_cap"].isna().sum()),
            "n_final_event_day_tradable_false": int((~final_all["tradable"]).sum()),
        },
    }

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
    parser = argparse.ArgumentParser(description="构建 ST 摘帽事件表（t15）")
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

    csv_path = outdir / "events_exit.csv"
    json_path = outdir / "events_exit_summary.json"
    events.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    c = summary["counts"]
    print(f"[build_events_exit] events_exit.csv -> {csv_path} ({len(events)} rows)")
    print(f"[build_events_exit] events_exit_summary.json -> {json_path}")
    print(
        "[build_events_exit] raw={raw}  pre>={p} -> {a}  +post>={q} -> {b}  +tradable -> {f}".format(
            raw=c["n_events_raw"], p=MIN_PRE, a=c["n_events_after_pre250"],
            q=MIN_POST, b=c["n_events_after_pre250_post60"], f=c["n_events_final"],
        )
    )
    print("[build_events_exit] by_year:", summary["by_year"])
    print("[build_events_exit] event dates:", c["n_event_dates_final"],
          "| final symbols:", c["n_symbols_with_final_events"])
    print("[build_events_exit] T diagnostics final:", summary["event_day_diagnostics"]["final"])


if __name__ == "__main__":
    main()
