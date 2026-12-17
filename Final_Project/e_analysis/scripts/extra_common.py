#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared SQL definitions for t31 extra event layer (no writes to DB)."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_DATA = E_ROOT / "data"

FEATURES = ["log_mktcap", "ret_60", "vol_60", "turnover_20"]
FEATURES_AUX = ["pe_ttm", "pb_mrq"]
ALL_FEATURES = FEATURES + FEATURES_AUX

MIN_PRE = 250
MIN_POST = 60
EXTREME_THRESHOLD = 0.15
LIMIT_COOLDOWN = 20
SUSPEND_MIN_LEN = 5
MATCH_SAMPLE_MAX = 5000
MATCH_SEED = 20261217

# Price-limit rules are the same as agents/data_agent.py _limit_cte (t7/t8 baseline).
LIMIT_CTE = """
WITH base AS (
    SELECT
        symbol, date, open, high, low, close, adj_close, tradable, is_st, adj_factor,
        LAG(close) OVER w AS prev_close,
        LAG(adj_factor) OVER w AS prev_factor,
        LAG(adj_close) OVER w AS prev_adj_close,
        LAG(tradable) OVER w AS prev_tradable,
        LAG(date) OVER w AS prev_date,
        ROW_NUMBER() OVER w AS rn,
        COUNT(*) OVER (PARTITION BY symbol) AS n_obs
    FROM prices
    WINDOW w AS (PARTITION BY symbol ORDER BY date)
),
lim AS (
    SELECT *,
        CASE
            WHEN symbol LIKE '%.SH' THEN
                CASE WHEN LEFT(symbol, 3) IN ('688', '689') THEN 'star'
                     WHEN LEFT(symbol, 3) IN ('600', '601', '603', '605') THEN 'main_sh'
                     ELSE 'unknown' END
            WHEN symbol LIKE '%.SZ' THEN
                CASE WHEN LEFT(symbol, 3) IN ('300', '301', '302') THEN 'chinext'
                     WHEN LEFT(symbol, 3) IN ('000', '001', '002', '003') THEN 'main_sz'
                     ELSE 'unknown' END
            WHEN symbol LIKE '%.BJ' THEN 'bse'
            ELSE 'unknown'
        END AS board,
        CASE
            WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('688', '689') THEN 0.20
            WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('600', '601', '603', '605')
                THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
            WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('300', '301', '302')
                THEN CASE WHEN date < DATE '2020-08-24'
                          THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
                          ELSE 0.20 END
            WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('000', '001', '002', '003')
                THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
            WHEN symbol LIKE '%.BJ' THEN 0.30
            ELSE NULL
        END AS limit_pct,
        CASE
            WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('688', '689')
                THEN CASE WHEN is_st THEN 'star_st_20pct' ELSE 'star_20pct' END
            WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('600', '601', '603', '605')
                THEN CASE WHEN is_st THEN 'main_st_5pct' ELSE 'main_10pct' END
            WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('300', '301', '302')
                THEN CASE WHEN date < DATE '2020-08-24'
                          THEN CASE WHEN is_st THEN 'chinext_pre_reform_st_5pct' ELSE 'chinext_pre_reform_10pct' END
                          ELSE CASE WHEN is_st THEN 'chinext_st_20pct' ELSE 'chinext_20pct' END END
            WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('000', '001', '002', '003')
                THEN CASE WHEN is_st THEN 'main_st_5pct' ELSE 'main_10pct' END
            WHEN symbol LIKE '%.BJ' THEN 'bse_30pct'
            ELSE 'unknown_board'
        END AS limit_rule,
        CASE
            WHEN prev_close IS NULL THEN NULL
            WHEN prev_factor IS NOT NULL AND adj_factor IS NOT NULL AND adj_factor > 0
                THEN prev_close * prev_factor / adj_factor
            ELSE prev_close
        END AS prev_close_adj
    FROM base
),
lim2 AS (
    SELECT *,
        CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
             ELSE ROUND(prev_close_adj * (1 + limit_pct), 2) END AS limit_up,
        CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
             ELSE ROUND(prev_close_adj * (1 - limit_pct), 2) END AS limit_down
    FROM lim
),
lim3 AS (
    SELECT *,
        CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND close IS NOT NULL
                  AND ABS(close - limit_up) <= 0.005
             THEN TRUE ELSE FALSE END AS at_limit_up,
        CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND close IS NOT NULL
                  AND ABS(close - limit_down) <= 0.005
             THEN TRUE ELSE FALSE END AS at_limit_down,
        CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                  AND ABS(high - low) <= 1e-6 AND ABS(high - limit_up) <= 0.005
             THEN TRUE ELSE FALSE END AS one_up,
        CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                  AND ABS(high - low) <= 1e-6 AND ABS(high - limit_down) <= 0.005
             THEN TRUE ELSE FALSE END AS one_down,
        CASE WHEN tradable IS TRUE AND prev_adj_close > 0
             THEN adj_close / prev_adj_close - 1 END AS ret_adj
    FROM lim2
)
"""

# All price-limit events plus all >=15% extreme moves, with their T flags, in one
# small table.  It is intentionally restricted to likely-event rows, not all 8M rows.
FLAG_ROWS_SQL = LIMIT_CTE + """
SELECT
    symbol, date, is_st, tradable, rn, n_obs, prev_tradable,
    board, limit_pct, limit_rule, prev_close_adj, limit_up, limit_down,
    close, high, low, adj_close, prev_adj_close,
    at_limit_up, at_limit_down, one_up, one_down, ret_adj,
    at_limit_up AS is_limit_up,
    at_limit_down AS is_limit_down,
    one_up AS is_one_price_up,
    one_down AS is_one_price_down,
    CASE WHEN ret_adj IS NOT NULL AND ABS(ret_adj) >= """ + str(EXTREME_THRESHOLD) + """
         THEN TRUE ELSE FALSE END AS is_extreme
FROM lim3
WHERE at_limit_up OR at_limit_down OR one_up OR one_down
   OR (tradable IS TRUE AND ret_adj IS NOT NULL AND ABS(ret_adj) >= """ + str(EXTREME_THRESHOLD) + """)
"""

# Feature row at date x uses strict pre-x data:
#   log_mktcap/pe/pb: last non-missing fundamentals before x;
#   ret_60: adj_close[x-1]/adj_close[x-61]-1;
#   vol_60: sample SD of 60 daily returns [x-60,x-1] * sqrt(252);
#   turnover_20: mean turnover [x-20,x-1] (suspension amount=0 counts as 0).
FEATURE_SQL = """
CREATE OR REPLACE TEMP TABLE feat AS
WITH base AS (
    SELECT
        p.symbol, p.date, p.tradable, p.is_st, p.adj_close, p.amount,
        f.industry, f.total_market_cap, f.pe_ttm, f.pb_mrq, f.circulating_a_market_cap,
        ROW_NUMBER() OVER w AS rn,
        COUNT(*) OVER (PARTITION BY p.symbol) AS n_obs,
        LAG(p.tradable) OVER w AS prev_tradable,
        LAG(p.adj_close) OVER w AS adj_close_prev,
        LAG(p.adj_close, 61) OVER w AS adj_close_prev61,
        LAST_VALUE(f.total_market_cap IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS mktcap_prev,
        LAST_VALUE(f.pe_ttm IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS pe_prev,
        LAST_VALUE(f.pb_mrq IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS pb_prev,
        p.adj_close / NULLIF(LAG(p.adj_close) OVER w, 0) - 1 AS dret,
        CASE WHEN f.circulating_a_market_cap > 0
             THEN p.amount / f.circulating_a_market_cap END AS turn
    FROM prices p
    LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
    WINDOW w AS (PARTITION BY p.symbol ORDER BY p.date)
),
feat_calc AS (
    SELECT *,
        CASE WHEN rn >= 62 AND adj_close_prev61 > 0
             THEN adj_close_prev / adj_close_prev61 - 1 END AS ret_60,
        CASE WHEN rn >= 62
             THEN STDDEV_SAMP(dret) OVER (
                 PARTITION BY symbol ORDER BY date ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) END AS vol_60_daily,
        CASE WHEN rn >= 21
             THEN AVG(turn) OVER (
                 PARTITION BY symbol ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) END AS turnover_20,
        COUNT(turn) OVER (
            PARTITION BY symbol ORDER BY date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS turnover_valid_days
    FROM base
)
SELECT
    symbol, date, tradable, is_st, industry, rn, n_obs, prev_tradable,
    CASE WHEN rn >= 2 AND mktcap_prev > 0 THEN LN(mktcap_prev) END AS log_mktcap,
    CASE WHEN rn >= 2 THEN pe_prev END AS pe_ttm,
    CASE WHEN rn >= 2 THEN pb_prev END AS pb_mrq,
    ret_60,
    vol_60_daily * SQRT(252) AS vol_60,
    turnover_20,
    turnover_valid_days
FROM feat_calc
"""
