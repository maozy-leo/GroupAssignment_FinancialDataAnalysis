#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ST 摘帽事件的“仍 ST”对照倾向得分匹配（PSM，t19，稳健性对照）。

输入
----
  events_exit.csv（t15 产出，350 个摘帽事件：symbol、event_date、industry 等）
  market.duckdb（只读）的 prices / fundamentals 表

事件前特征（严格只用事件日 T 之前的数据，禁止前视）
--------------------------------------------------
  log_mktcap   ln(最近一次非缺失 total_market_cap)，观测日期严格 < T
  pe_ttm       最近一次非缺失 pe_ttm，观测日期严格 < T
  pb_mrq       最近一次非缺失 pb_mrq，观测日期严格 < T
  ret_60       adj_close[T-1] / adj_close[T-61] - 1（[T-60, T-1] 共 60 个日频观测）
  vol_60       [T-60, T-1] 60 个日简单收益率的样本标准差 × sqrt(252)（年化）
  turnover_20  [T-20, T-1] 的日均换手 amount / circulating_a_market_cap
               （停牌日 amount=0，换手记 0；circ 缺失的日忽略；窗口内无有效值则缺失）

  说明：数据中全部 350 个摘帽事件的 T-1 均为 tradable=false（停牌），
  pe_ttm/pb_mrq 为缺失，因此 PE/PB 取的是 T 之前最后一个有效交易日
  （通常为 T-2 或更早）。价格窗口按 prices 的日频行取（含停牌日；停牌日
  adj_close 不变，收益为 0）。以上均不使用 T 当日数据。

控制组候选（仍 ST 对照）
------------------------
  同一事件日、同一行业、事件日 is_st=true、tradable=true、
  事件日前 >=250 个价格观测、6 个事件前特征完整、且不是事件公司自身。
  默认 strict：另要求 [T, T+20] 的 21 个日频观测内始终 is_st=true（窗口内不摘帽）。
  --candidate-mode broad：仅要求事件日仍 ST，不限制窗口内是否摘帽（用于敏感性/对照）。

倾向得分模型
------------
  带事件层固定效应的条件 Logit（conditional logit）：
  每个事件为一个 stratum，含 1 个 treated 与全部候选对照。
  自变量：6 个特征（在合并估计样本上按 1%/99% winsorize，再 z-score 标准化）
          + ret_60^2、vol_60^2、turnover_20^2 三个平方项（非线性）。
  Newton-Raphson 求解条件似然；ps_logit 为线性指数，ps = sigmoid(ps_logit)。
  由于匹配在同一事件层内进行，ps_logit 的层内排序即为匹配依据。

匹配
----
  同事件日 + 同行业精确匹配；1:3 最近邻（按 |ps_logit 之差|）；
  卡尺 = 0.2 × SD(ps_logit)（合并估计样本）；跨事件允许复用对照，
  同一事件内对照不重复；卡尺内不足 3 个对照时保留可得对照（部分匹配），
  一个都没有则进入 unmatched_exit_st.csv。

输出（与本脚本同目录）
----------------------
  matched_exit_st.csv        匹配样本（长表：每个事件 1 个 treated + k 个对照，k<=3）
  balance_exit_st.csv        匹配前后 SMD（6 个协变量；原始值与 winsorize 值）
  unmatched_exit_st.csv      未匹配事件及原因
  psm_exit_st_summary.json   匹配成功事件数、匹配比、剔除数、SMD 最大值及仍 ST 候选可行性

用法：
  python e_analysis/scripts/psm_exit_st.py [--db PATH] [--events PATH] [--outdir DATA_DIR] [--candidate-mode strict|broad]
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

FEATURES = ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]
SQ_TERMS = ["ret_60", "vol_60", "turnover_20"]
K_NEIGHBORS = 3
CALIPER_MULT = 0.2
WINSOR_Q = (0.01, 0.99)
MIN_PRE = 250
SMD_THRESHOLD = 0.10

FEATURE_SQL = """
CREATE OR REPLACE TEMP TABLE feat AS
WITH base AS (
    SELECT
        p.symbol,
        p.date,
        p.tradable,
        p.is_st,
        p.amount,
        p.adj_close,
        f.industry,
        f.total_market_cap,
        f.pe_ttm,
        f.pb_mrq,
        f.circulating_a_market_cap,
        ROW_NUMBER() OVER w AS rn,
        LAG(p.tradable) OVER w AS prev_tradable,
        LAG(p.adj_close, 1) OVER w AS adj_close_t1,
        LAG(p.adj_close, 61) OVER w AS adj_close_t61,
        -- 严格取当前行之前最近一次的“非缺失”财务值（不前进到当前 T）
        LAST_VALUE(f.total_market_cap IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS mktcap_prev,
        LAST_VALUE(f.pe_ttm IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS pe_prev,
        LAST_VALUE(f.pb_mrq IGNORE NULLS) OVER (
            PARTITION BY p.symbol ORDER BY p.date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS pb_prev,
        p.adj_close / NULLIF(LAG(p.adj_close, 1) OVER w, 0) - 1 AS dret,
        CASE WHEN f.circulating_a_market_cap > 0
             THEN p.amount / f.circulating_a_market_cap END AS turn
    FROM prices p
    JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
    WINDOW w AS (PARTITION BY p.symbol ORDER BY p.date)
),
feat AS (
    SELECT
        *,
        CASE WHEN rn >= 62
             THEN adj_close_t1 / NULLIF(adj_close_t61, 0) - 1 END AS ret_60,
        CASE WHEN rn >= 62
             THEN STDDEV_SAMP(dret) OVER (
                 PARTITION BY symbol ORDER BY date
                 ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) END AS vol_60_daily,
        CASE WHEN rn >= 21
             THEN AVG(turn) OVER (
                 PARTITION BY symbol ORDER BY date
                 ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) END AS turnover_20,
        COUNT(turn) OVER (
            PARTITION BY symbol ORDER BY date
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS turnover_valid_days
    FROM base
)
SELECT
    symbol,
    date,
    tradable,
    is_st,
    industry,
    rn,
    prev_tradable,
    CASE WHEN rn >= 2 AND mktcap_prev > 0 AND mktcap_prev IS NOT NULL
         THEN LN(mktcap_prev) END AS log_mktcap,
    CASE WHEN rn >= 2 THEN pe_prev END AS pe_ttm,
    CASE WHEN rn >= 2 THEN pb_prev END AS pb_mrq,
    ret_60,
    vol_60_daily * SQRT(252) AS vol_60,
    turnover_20,
    turnover_valid_days
FROM feat
"""

TREATED_SQL = """
SELECT
    e.event_id,
    e.symbol,
    CAST(e.event_date AS DATE) AS event_date,
    e.industry,
    e.total_market_cap AS eventday_mktcap,
    f.log_mktcap,
    f.pe_ttm,
    f.pb_mrq,
    f.ret_60,
    f.vol_60,
    f.turnover_20,
    f.turnover_valid_days,
    f.prev_tradable,
    f.rn - 1 AS n_pre
FROM events_df e
LEFT JOIN feat f
  ON f.symbol = e.symbol AND f.date = CAST(e.event_date AS DATE)
ORDER BY e.event_id
"""

CANDIDATE_SQL = """
SELECT
    e.event_id,
    e.symbol AS treated_symbol,
    CAST(e.event_date AS DATE) AS event_date,
    e.industry,
    f.symbol AS control_symbol,
    f.log_mktcap,
    f.pe_ttm,
    f.pb_mrq,
    f.ret_60,
    f.vol_60,
    f.turnover_20,
    f.turnover_valid_days,
    f.rn - 1 AS n_pre
FROM events_df e
JOIN feat f
  ON f.date = CAST(e.event_date AS DATE)
 AND f.industry = e.industry
 AND f.is_st = TRUE
 AND f.tradable = TRUE
 AND f.symbol <> e.symbol
WHERE f.rn >= 251
ORDER BY e.event_id, f.symbol
"""

# 更严格口径：事件日 T 仍 ST，且在 [T, T+20] 的 21 个日频观测内始终 is_st=true。
CANDIDATE_SQL_STRICT = """
SELECT
    e.event_id,
    e.symbol AS treated_symbol,
    CAST(e.event_date AS DATE) AS event_date,
    e.industry,
    f.symbol AS control_symbol,
    f.log_mktcap,
    f.pe_ttm,
    f.pb_mrq,
    f.ret_60,
    f.vol_60,
    f.turnover_20,
    f.turnover_valid_days,
    f.rn - 1 AS n_pre
FROM events_df e
JOIN feat f
  ON f.date = CAST(e.event_date AS DATE)
 AND f.industry = e.industry
 AND f.is_st = TRUE
 AND f.tradable = TRUE
 AND f.symbol <> e.symbol
WHERE f.rn >= 251
  AND (
        SELECT COUNT(*) FROM feat f2
        WHERE f2.symbol = f.symbol AND f2.rn BETWEEN f.rn AND f.rn + 20
      ) = 21
  AND NOT EXISTS (
        SELECT 1 FROM feat f2
        WHERE f2.symbol = f.symbol AND f2.rn BETWEEN f.rn AND f.rn + 20
          AND f2.is_st IS FALSE
      )
ORDER BY e.event_id, f.symbol
"""

# 附加可行性：对每个摘帽事件，统计“同事件日、同行业、仍 ST、可交易、
# 事件日前 >=250 个价格观测、不是自身”的候选数（不要求 6 个特征完整）。
STILL_ST_SQL = """
SELECT
    e.event_id,
    COUNT(f.symbol) AS n_still_st_candidates,
    COUNT(f.symbol) FILTER (
        WHERE f.log_mktcap IS NOT NULL
          AND f.pe_ttm IS NOT NULL
          AND f.pb_mrq IS NOT NULL
          AND f.ret_60 IS NOT NULL
          AND f.vol_60 IS NOT NULL
          AND f.turnover_20 IS NOT NULL
    ) AS n_still_st_feature_complete_candidates
FROM events_df e
LEFT JOIN feat f
  ON f.date = CAST(e.event_date AS DATE)
 AND f.industry = e.industry
 AND f.is_st = TRUE
 AND f.tradable = TRUE
 AND f.symbol <> e.symbol
 AND f.rn >= 251
GROUP BY e.event_id
ORDER BY e.event_id
"""

MATCHED_COLUMNS = [
    "event_id",
    "match_id",
    "event_date",
    "year",
    "industry",
    "treated_symbol",
    "symbol",
    "is_treated",
    "match_rank",
    "control_symbol",
    "ps",
    "ps_logit",
    "ps_distance",
    "log_mktcap",
    "pe_ttm",
    "pb_mrq",
    "ret_60",
    "vol_60",
    "turnover_20",
    "turnover_valid_days",
    "n_pre",
    "n_controls_in_set",
]

UNMATCHED_COLUMNS = [
    "event_id",
    "symbol",
    "event_date",
    "year",
    "industry",
    "reason",
    "missing_fields",
    "n_candidate_controls",
    "n_candidates_within_caliper",
    "min_ps_distance",
    "ps",
    "ps_logit",
]


# ---------------------------------------------------------------------------
# 条件 Logit（事件固定效应）
# ---------------------------------------------------------------------------
def fit_conditional_logit(
    X: np.ndarray,
    groups: list[np.ndarray],
    y: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
    ridge: float = 1e-8,
):
    """Newton-Raphson 求解条件 Logit（每个事件层 1 个 treated）。

    参数
    ----
    X : (N, p) 设计矩阵（无截距；截距被事件层固定效应吸收）
    groups : 每个事件层的行索引数组
    y : (N,) 0/1，每个层恰有一个 1
    """
    p = X.shape[1]
    beta = np.zeros(p)
    converged = False
    n_iter = 0
    info = np.zeros((p, p))
    grad = np.zeros(p)
    for it in range(max_iter):
        eta = X @ beta
        grad = np.zeros(p)
        info = np.zeros((p, p))
        for idx in groups:
            e = eta[idx]
            e = e - e.max()
            w = np.exp(e)
            pr = w / w.sum()
            Xi = X[idx]
            xbar = pr @ Xi
            grad += Xi[y[idx] == 1].sum(axis=0) - xbar
            info += (Xi * pr[:, None]).T @ Xi - np.outer(xbar, xbar)
        step = np.linalg.solve(info + ridge * np.eye(p), grad)
        beta = beta + step
        n_iter = it + 1
        if np.max(np.abs(step)) < tol:
            converged = True
            break

    cov = np.linalg.inv(info + ridge * np.eye(p))
    se = np.sqrt(np.diag(cov))
    return beta, se, n_iter, converged


def smd(treated: np.ndarray, control: np.ndarray) -> float:
    """标准化差异：(mean_t - mean_c) / sqrt((var_t + var_c)/2)，样本方差。"""
    t = np.asarray(treated, dtype=float)
    c = np.asarray(control, dtype=float)
    den = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2.0)
    if not np.isfinite(den) or den == 0:
        return float("nan")
    return float((t.mean() - c.mean()) / den)


def r6(x) -> float:
    return round(float(x), 6)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="ST 摘帽事件“仍 ST”对照 PSM 匹配（t19）")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--candidate-mode",
        choices=["strict", "broad"],
        default="strict",
        help="strict：事件日仍 ST 且 [T,T+20] 仍 ST；broad：仅要求事件日仍 ST",
    )
    args = parser.parse_args()

    db_path = args.db.resolve()
    events_path = args.events.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        raise FileNotFoundError(f"找不到数据库：{db_path}")
    if not events_path.exists():
        raise FileNotFoundError(f"找不到事件表：{events_path}")

    events = pd.read_csv(events_path)
    required = {"event_id", "symbol", "event_date", "industry", "total_market_cap"}
    missing_cols = required - set(events.columns)
    if missing_cols:
        raise ValueError(f"events_exit.csv 缺少列：{sorted(missing_cols)}")
    if len(events) != 350:
        print(f"[warn] events_exit.csv 有 {len(events)} 行（t15 预期为 350）")

    # ---------- 1. 构造事件前特征并取数 ----------
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register(
            "events_df",
            events[["event_id", "symbol", "event_date", "industry", "total_market_cap"]].copy(),
        )
        con.execute(FEATURE_SQL)
        treated_all = con.execute(TREATED_SQL).df()
        broad_raw = con.execute(CANDIDATE_SQL).df()
        strict_raw = con.execute(CANDIDATE_SQL_STRICT).df()
        candidates_raw = strict_raw if args.candidate_mode == "strict" else broad_raw
    finally:
        con.close()

    treated_all["event_date"] = pd.to_datetime(treated_all["event_date"])
    treated_all["year"] = treated_all["event_date"].dt.year.astype(int)
    candidates_raw["event_date"] = pd.to_datetime(candidates_raw["event_date"])
    candidates_raw["year"] = candidates_raw["event_date"].dt.year.astype(int)

    # ---------- 2. 事件资格：剔除缺失，不插补 ----------
    m6 = treated_all["eventday_mktcap"].isna()
    pre_missing = treated_all[FEATURES].isna()
    drop_m6 = m6
    drop_pre = (~m6) & pre_missing.any(axis=1)

    def missing_fields_for(row) -> str:
        cols = [c for c in FEATURES if pd.isna(row[c])]
        if pd.isna(row["eventday_mktcap"]):
            cols = ["total_market_cap(event_day)"] + cols
        return ";".join(cols)

    treated_all["missing_fields"] = treated_all.apply(missing_fields_for, axis=1)

    eligible = (
        treated_all[~drop_m6 & ~drop_pre]
        .sort_values("event_id", kind="mergesort")
        .reset_index(drop=True)
    )
    eligible_ids = set(eligible["event_id"])

    # 候选对照：先保留全部事件的结果（用于未匹配事件的候选数统计），再限定到 eligible
    candidates_clean = candidates_raw.dropna(subset=FEATURES).reset_index(drop=True)
    pool_all = candidates_clean.groupby("event_id").size()
    candidates = candidates_clean[candidates_clean["event_id"].isin(eligible_ids)].reset_index(
        drop=True
    )
    candidates_raw_elig = candidates_raw[candidates_raw["event_id"].isin(eligible_ids)]

    # ---------- 3. 估计倾向得分（条件 Logit） ----------
    tr_part = eligible[
        ["event_id", "symbol", "event_date", "industry"] + FEATURES
    ].copy()
    tr_part["is_treated"] = 1
    ct_part = (
        candidates[["event_id", "control_symbol", "event_date", "industry"] + FEATURES]
        .rename(columns={"control_symbol": "symbol"})
        .copy()
    )
    ct_part["is_treated"] = 0

    stack = pd.concat(
        [
            tr_part[["event_id", "symbol", "event_date", "industry"] + FEATURES + ["is_treated"]],
            ct_part[["event_id", "symbol", "event_date", "industry"] + FEATURES + ["is_treated"]],
        ],
        ignore_index=True,
    )
    n_treated_est = int(len(eligible))
    n_control_est = int(len(candidates))

    # winsorize（合并估计样本，未加权）与标准化
    winsor_bounds = {}
    for c in FEATURES:
        lo, hi = stack[c].quantile([WINSOR_Q[0], WINSOR_Q[1]]).tolist()
        winsor_bounds[c] = (float(lo), float(hi))
        stack[c + "_w"] = stack[c].clip(lo, hi)
    wcols = [c + "_w" for c in FEATURES]
    z_mean = stack[wcols].mean()
    z_sd = stack[wcols].std(ddof=1)
    Z0 = ((stack[wcols] - z_mean) / z_sd).to_numpy(dtype=float)

    sq_parts = []
    term_names = list(FEATURES)
    for c in SQ_TERMS:
        j = FEATURES.index(c)
        sq_parts.append(Z0[:, j] ** 2)
        term_names.append(c + "_sq")
    X = np.column_stack([Z0] + sq_parts) if sq_parts else Z0
    y = stack["is_treated"].to_numpy(dtype=float)

    event_ids_sorted = eligible["event_id"].tolist()
    event_to_group = {eid: i for i, eid in enumerate(event_ids_sorted)}
    gid = stack["event_id"].map(event_to_group).to_numpy()
    groups = [np.where(gid == g)[0] for g in range(len(event_ids_sorted))]
    for idx in groups:
        if int(y[idx].sum()) != 1:
            raise AssertionError("每个事件层必须恰有 1 个 treated")

    beta, beta_se, n_iter, converged = fit_conditional_logit(X, groups, y)
    if not converged:
        raise RuntimeError("条件 Logit 未收敛")
    ps_logit = X @ beta
    ps = 1.0 / (1.0 + np.exp(-np.clip(ps_logit, -35, 35)))
    sd_ps_logit = float(np.std(ps_logit, ddof=1))
    caliper = CALIPER_MULT * sd_ps_logit

    stack["ps"] = ps
    stack["ps_logit"] = ps_logit
    treated_scores = (
        stack.loc[stack["is_treated"] == 1, ["event_id", "ps", "ps_logit"]]
        .set_index("event_id")
        .sort_index()
    )
    cand_scores = stack.loc[stack["is_treated"] == 0, ["ps", "ps_logit"]].reset_index(drop=True)
    if len(cand_scores) != len(candidates):
        raise AssertionError("候选对照得分行数不匹配")
    candidates = candidates.copy()
    candidates["ps"] = cand_scores["ps"].to_numpy()
    candidates["ps_logit"] = cand_scores["ps_logit"].to_numpy()

    # ---------- 4. 1:3 最近邻 + 卡尺匹配 ----------
    cand_groups = {eid: g for eid, g in candidates.groupby("event_id", sort=False)}
    matched_rows: list[dict] = []
    unmatched_eligible: list[dict] = []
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
            unmatched_eligible.append(
                {
                    **base_unmatched,
                    "reason": "no_eligible_control_candidates",
                    "n_candidate_controls": 0,
                    "n_candidates_within_caliper": 0,
                    "min_ps_distance": np.nan,
                }
            )
            continue

        absdist = np.abs(g["ps_logit"].to_numpy(dtype=float) - t_eta)
        g2 = g.assign(ps_distance=absdist)
        within = g2[g2["ps_distance"] <= caliper].sort_values(
            ["ps_distance", "control_symbol"], kind="mergesort"
        )
        if len(within) == 0:
            unmatched_eligible.append(
                {
                    **base_unmatched,
                    "reason": "no_control_within_caliper",
                    "n_candidate_controls": n_cand,
                    "n_candidates_within_caliper": 0,
                    "min_ps_distance": float(np.min(absdist)),
                }
            )
            continue

        ok = within.head(K_NEIGHBORS)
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
        # treated 行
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
        # 对照行（按 ps 距离升序）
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
        raise RuntimeError("没有任何事件匹配成功")
    matched = matched.sort_values(
        ["event_id", "is_treated", "match_rank"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    matched = matched[MATCHED_COLUMNS]

    # 未匹配事件（剔除的 + 卡尺内无对照的）
    unmatched_elig_df = pd.DataFrame(unmatched_eligible)
    if len(unmatched_elig_df) > 0:
        unmatched_elig_df["n_candidates_within_caliper"] = (
            unmatched_elig_df["n_candidates_within_caliper"].fillna(0).astype(int)
        )

    dropped_rows = []
    for _, t in treated_all[drop_m6 | drop_pre].sort_values("event_id").iterrows():
        reason = (
            "missing_event_day_total_market_cap"
            if bool(drop_m6.loc[t.name])
            else "missing_pre_event_features"
        )
        dropped_rows.append(
            {
                "event_id": t["event_id"],
                "symbol": t["symbol"],
                "event_date": t["event_date"],
                "year": int(t["year"]),
                "industry": t["industry"],
                "reason": reason,
                "missing_fields": t["missing_fields"],
                "n_candidate_controls": int(pool_all.get(t["event_id"], 0)),
                "n_candidates_within_caliper": np.nan,
                "min_ps_distance": np.nan,
                "ps": np.nan,
                "ps_logit": np.nan,
            }
        )
    unmatched_dropped = pd.DataFrame(dropped_rows)

    frames = [df for df in (unmatched_dropped, unmatched_elig_df) if len(df) > 0]
    unmatched = pd.concat(frames, ignore_index=True)
    for c in UNMATCHED_COLUMNS:
        if c not in unmatched.columns:
            unmatched[c] = np.nan
    unmatched = unmatched[UNMATCHED_COLUMNS].sort_values("event_id", kind="mergesort").reset_index(
        drop=True
    )

    # ---------- 5. 平衡性检验（SMD） ----------
    matched_t = matched[matched["is_treated"] == 1]
    matched_c = matched[matched["is_treated"] == 0]
    n_t_after = int(len(matched_t))
    n_c_after = int(len(matched_c))
    n_t_before = int(len(eligible))
    n_c_before = int(len(candidates))

    balance_rows = []
    for c in FEATURES:
        lo, hi = winsor_bounds[c]
        t_before = eligible[c].to_numpy(dtype=float)
        c_before = candidates[c].to_numpy(dtype=float)
        t_after = matched_t[c].to_numpy(dtype=float)
        c_after = matched_c[c].to_numpy(dtype=float)
        s_before = smd(t_before, c_before)
        s_after = smd(t_after, c_after)
        s_before_w = smd(np.clip(t_before, lo, hi), np.clip(c_before, lo, hi))
        s_after_w = smd(np.clip(t_after, lo, hi), np.clip(c_after, lo, hi))
        balance_rows.append(
            {
                "variable": c,
                "n_treated_before": n_t_before,
                "n_control_before": n_c_before,
                "mean_treated_before": float(np.mean(t_before)),
                "mean_control_before": float(np.mean(c_before)),
                "smd_before": s_before,
                "n_treated_after": n_t_after,
                "n_control_after": n_c_after,
                "mean_treated_after": float(np.mean(t_after)),
                "mean_control_after": float(np.mean(c_after)),
                "smd_after": s_after,
                "abs_smd_after": abs(s_after),
                "pass_abs_smd_after_lt_0.1": bool(abs(s_after) < SMD_THRESHOLD),
                "smd_before_winsor": s_before_w,
                "smd_after_winsor": s_after_w,
            }
        )
    balance = pd.DataFrame(balance_rows)
    max_smd_before = float(balance["smd_before"].abs().max())
    max_smd_after = float(balance["smd_after"].abs().max())
    max_smd_before_w = float(balance["smd_before_winsor"].abs().max())
    max_smd_after_w = float(balance["smd_after_winsor"].abs().max())

    # ---------- 6. 汇总输出 ----------
    # 每个事件的控制数分布
    k_by_event = matched_t["n_controls_in_set"].astype(int).value_counts().sort_index()
    k_dist = {str(int(k)): int(v) for k, v in k_by_event.items()}
    n_full = int((matched_t["n_controls_in_set"] == K_NEIGHBORS).sum())
    n_partial = int((matched_t["n_controls_in_set"] < K_NEIGHBORS).sum())
    pool_elig = candidates.groupby("event_id").size().reindex(eligible["event_id"]).fillna(0).astype(int)
    n_lt3_pool = int((pool_elig < K_NEIGHBORS).sum())
    lt3_event_ids = pool_elig[pool_elig < K_NEIGHBORS].index.tolist()
    lt3_events = eligible[eligible["event_id"].isin(lt3_event_ids)]

    reason_counts = unmatched["reason"].value_counts().to_dict()
    for reason in [
        "missing_event_day_total_market_cap",
        "missing_pre_event_features",
        "no_eligible_control_candidates",
        "no_control_within_caliper",
    ]:
        reason_counts.setdefault(reason, 0)

    n_events_input = int(len(events))
    n_drop_m6 = int(drop_m6.sum())
    n_drop_pre = int(drop_pre.sum())
    n_dropped = int(drop_m6.sum() + drop_pre.sum())
    n_eligible = int(len(eligible))
    n_matched = int(matched_t.shape[0])
    n_controls_matched = int(n_c_after)
    n_unmatched = int(len(unmatched))
    n_t1_untrad = int((treated_all["prev_tradable"] == False).sum())  # noqa: E712
    zero_candidate_ids = pool_elig[pool_elig == 0].index.tolist()
    if n_matched + n_unmatched != n_events_input:
        raise AssertionError("matched + unmatched 事件数 != 输入事件数")

    # ---------- 6b. 仍 ST 候选可行性（event-day 与 strict 两种口径） ----------
    def still_st_stats(raw_df: pd.DataFrame) -> dict:
        clean = raw_df.dropna(subset=FEATURES)
        all_counts = raw_df.groupby("event_id").size().reindex(events["event_id"], fill_value=0).astype(int)
        fc_counts = clean.groupby("event_id").size().reindex(events["event_id"], fill_value=0).astype(int)
        per = events[["event_id", "event_date", "industry"]].copy().sort_values(
            "event_id", kind="mergesort"
        ).reset_index(drop=True)
        per["n_candidates_all"] = all_counts.to_numpy()
        per["n_candidates_features_complete"] = fc_counts.to_numpy()
        return {
            "n_events": int(len(per)),
            "all_candidates": {
                "n_candidates_total": int(all_counts.sum()),
                "n_events_zero": int((all_counts == 0).sum()),
                "n_events_positive": int((all_counts > 0).sum()),
                "n_events_ge3": int((all_counts >= 3).sum()),
                "distribution": {
                    str(int(k)): int(v) for k, v in all_counts.value_counts().sort_index().items()
                },
            },
            "features_complete_candidates": {
                "n_candidates_total": int(fc_counts.sum()),
                "n_events_zero": int((fc_counts == 0).sum()),
                "n_events_positive": int((fc_counts > 0).sum()),
                "n_events_ge3": int((fc_counts >= 3).sum()),
                "mean": r6(float(fc_counts.mean())),
                "median": r6(float(fc_counts.median())),
                "min": int(fc_counts.min()),
                "max": int(fc_counts.max()),
                "distribution": {
                    str(int(k)): int(v) for k, v in fc_counts.value_counts().sort_index().items()
                },
                "zero_candidate_event_ids": per.loc[
                    per["n_candidates_features_complete"] == 0, "event_id"
                ].tolist(),
            },
            "per_event": [
                {
                    "event_id": str(r["event_id"]),
                    "event_date": str(r["event_date"]),
                    "industry": r["industry"],
                    "n_candidates_all": int(r["n_candidates_all"]),
                    "n_candidates_features_complete": int(r["n_candidates_features_complete"]),
                }
                for _, r in per.iterrows()
            ],
        }

    broad_stats = still_st_stats(broad_raw)
    strict_stats = still_st_stats(strict_raw)
    still_st_control_feasibility = {
        "definitions": {
            "event_day_still_st": "同事件日、同行业、事件日 is_st=true、tradable=true、"
            "事件日前 >=250 个价格观测（rn-1>=250）、不是事件公司自身。",
            "strict_window_still_st": "在 event_day_still_st 基础上，要求 [T, T+20] 的 21 个日频观测"
            "都存在且全部 is_st=true（窗口内不摘帽）。",
            "features_complete": "上述候选并满足 6 个事件前特征（log_mktcap、pe_ttm、pb_mrq、"
            "ret_60、vol_60、turnover_20）均非空；这是 PSM 实际使用的候选集。",
        },
        "event_day_still_st": broad_stats,
        "strict_window_still_st": strict_stats,
    }

    summary = {
        "candidate_mode": args.candidate_mode,
        "strict_window": 20,
        "candidate_selection_reason": (
            f"strict 窗口 [T,T+20] 仍 ST 的 6 特征完整候选 {strict_stats['features_complete_candidates']['n_candidates_total']} 个、"
            f"覆盖 {strict_stats['features_complete_candidates']['n_events_positive']} 个事件"
            f"（{strict_stats['features_complete_candidates']['n_events_ge3']} 个事件>=3）；"
            "候选数量足以运行 1:3 匹配，故主 matched_exit_st 使用 strict 版本；"
            f"event-day 特征完整候选 {broad_stats['features_complete_candidates']['n_candidates_total']} 个、"
            f"覆盖 {broad_stats['features_complete_candidates']['n_events_positive']} 个事件，作为可行性与稳健性参考。"
            if args.candidate_mode == "strict"
            else f"使用 event-day broad（仅要求事件日仍 ST）；strict 窗口候选见 still_st_control_feasibility。"
        ),
        "meta": {
            "input_events_file": "events_exit.csv",
            "event_type": "ST 摘帽（is_st: true -> false）",
            "control_group_type": "仍 ST 对照（is_st=true）",
            "database": "market.duckdb",
            "input_events": n_events_input,
            "feature_timing": "T-1 及之前（严格不使用事件日 T 的价格/财务数据）",
            "n_events_t_minus_1_untradable": n_t1_untrad,
            "n_events_missing_any_pre_feature_all": int(pre_missing.any(axis=1).sum()),
            "n_events_missing_event_day_mktcap": n_drop_m6,
        },
        "feature_definitions": {
            "log_mktcap": "ln(最近一次非缺失 total_market_cap)，严格早于 T；T-1 停牌时通常等于上一交易日市值",
            "pe_ttm": "最近一次非缺失 pe_ttm，严格早于 T（T-1 为停牌日且 pe_ttm 缺失，实际取最后可交易日，通常 <= T-2）",
            "pb_mrq": "最近一次非缺失 pb_mrq，严格早于 T（同上）",
            "ret_60": "前 60 个日频观测：adj_close[T-1]/adj_close[T-61]-1（含停牌日，停牌日收益记 0）",
            "vol_60": "前 60 个日频观测的日简单收益率样本标准差 × sqrt(252)（含停牌日，年化）",
            "turnover_20": "前 20 个日频观测的日均 amount/circulating_a_market_cap（停牌日 amount=0 记 0；circ 缺失日忽略；无有效日则缺失）",
        },
        "ps_model": {
            "type": "conditional_logit_event_fixed_effects",
            "description": "条件 Logit（事件层固定效应）；每个事件层 = 1 个 treated + 该事件全部候选对照；Newton-Raphson 求解",
            "terms": term_names,
            "winsorization": {
                "lower_quantile": WINSOR_Q[0],
                "upper_quantile": WINSOR_Q[1],
                "bounds": {c: [r6(winsor_bounds[c][0]), r6(winsor_bounds[c][1])] for c in FEATURES},
            },
            "standardization": {
                "mean": {c: r6(z_mean[c + "_w"]) for c in FEATURES},
                "std": {c: r6(z_sd[c + "_w"]) for c in FEATURES},
            },
            "coefficients": {name: r6(val) for name, val in zip(term_names, beta)},
            "std_errors": {name: r6(val) for name, val in zip(term_names, beta_se)},
            "n_iter": int(n_iter),
            "converged": bool(converged),
            "n_estimation_rows": int(len(stack)),
            "n_treated_rows": n_treated_est,
            "n_control_rows": n_control_est,
            "ps_logit_sd": r6(sd_ps_logit),
        },
        "matching": {
            "ratio": "1:3",
            "k_neighbors": K_NEIGHBORS,
            "exact": ["event_date", "industry"],
            "caliper": {
                "rule": "0.2 * SD(ps_logit)，SD 取合并估计样本（treated + 全部候选对照）",
                "multiplier": CALIPER_MULT,
                "sd_ps_logit": r6(sd_ps_logit),
                "value": r6(caliper),
            },
            "distance": "abs(ps_logit_treated - ps_logit_control)",
            "with_replacement": "跨事件允许复用对照；同一事件内对照不重复",
            "control_requirements": "同一事件日、同一行业、事件日 is_st=true、tradable=true、事件日前 >=250 个价格观测、6 个事件前特征完整、不是事件公司自身"
            + (
                "；且在 [T,T+20] 的 21 个日频观测内始终 is_st=true（strict 版本）"
                if args.candidate_mode == "strict"
                else "；不限制 [T,T+20] 内是否摘帽（broad 版本）"
            ),
            "candidate_mode": args.candidate_mode,
            "partial_matches": "卡尺内不足 3 个对照时保留可得对照（1 或 2 个）",
        },
        "counts": {
            "n_events_input": n_events_input,
            "n_events_dropped_missing_event_day_mktcap": n_drop_m6,
            "n_events_dropped_missing_pre_features": n_drop_pre,
            "n_events_dropped_missing_features": n_dropped,
            "n_events_eligible": n_eligible,
            "n_events_matched": n_matched,
            "n_events_unmatched_total": n_unmatched,
            "n_events_unmatched_after_feature_drops": int(n_unmatched - n_dropped),
            "match_success_rate_eligible": r6(n_matched / n_eligible),
            "match_success_rate_all_input": r6(n_matched / n_events_input),
            "n_treated_rows": n_matched,
            "n_control_rows": n_controls_matched,
            "n_matched_rows_total": int(n_matched + n_controls_matched),
            "matching_ratio_controls_per_treated": r6(n_controls_matched / n_matched),
            "k_distribution": k_dist,
            "n_events_full_1_to_3": n_full,
            "n_events_partial": n_partial,
            "n_events_with_lt3_candidate_controls": n_lt3_pool,
            "lt3_candidate_event_ids": lt3_event_ids,
            "n_candidate_control_rows_eligible_before_feature_drop": int(len(candidates_raw_elig)),
            "n_candidate_control_rows_dropped_missing_features": int(
                len(candidates_raw_elig) - len(candidates)
            ),
            "n_candidate_control_rows_used": int(len(candidates)),
        },
        "unmatched_by_reason": {k: int(v) for k, v in reason_counts.items()},
        "balance": {
            "threshold_abs_smd": SMD_THRESHOLD,
            "smd_formula": "(mean_treated - mean_control) / sqrt((var_treated + var_control)/2)，未加权，样本方差",
            "before": {"n_treated": n_t_before, "n_control": n_c_before},
            "after": {"n_treated": n_t_after, "n_control": n_c_after},
            "max_abs_smd_before": r6(max_smd_before),
            "max_abs_smd_after": r6(max_smd_after),
            "max_abs_smd_before_winsor": r6(max_smd_before_w),
            "max_abs_smd_after_winsor": r6(max_smd_after_w),
            "all_abs_smd_after_lt_0.1": bool(max_smd_after < SMD_THRESHOLD),
            "all_abs_smd_after_winsor_lt_0.1": bool(max_smd_after_w < SMD_THRESHOLD),
            "by_variable": {
                row["variable"]: {
                    "smd_before": r6(row["smd_before"]),
                    "smd_after": r6(row["smd_after"]),
                    "smd_after_winsor": r6(row["smd_after_winsor"]),
                }
                for _, row in balance.iterrows()
            },
        },
        "still_st_control_feasibility": still_st_control_feasibility,
        "files": {
            "matched": "matched_exit_st.csv",
            "balance": "balance_exit_st.csv",
            "unmatched": "unmatched_exit_st.csv",
        },
        "notes": [
            (
                f"全部 {n_events_input} 个摘帽事件的 T-1 均为 tradable=false（停牌）"
                if n_t1_untrad == n_events_input
                else f"本样本 {n_t1_untrad}/{n_events_input} 个摘帽事件的 T-1 为 tradable=false（停牌）"
            )
            + "；T 是停牌后复牌且首个非 ST 可交易日（不是公告日）。停牌日 pe_ttm/pb_mrq 缺失，"
              "且按事件前特征口径不得使用事件日 T 数据，因此 PE_TTM/PB_MRQ 取 T 之前最近一次非缺失值"
              "（通常为 T-2 或更早的最后可交易日），log_mktcap 取 T 之前最近一次非缺失总市值。",
            "摘帽事件与戴帽事件定义完全对称（is_st 由 true 变为 false 的首日）；事件日 T 是复牌且首个非 ST 可交易日，"
            "T-1 全为停牌；事件前特征只使用 T-1 及之前的数据。",
            "价格特征窗口按 prices 日频行取：ret_60/vol_60 为 [T-60, T-1] 的 60 行，turnover_20 为 [T-20, T-1] 的 20 行；停牌日收益记 0、换手记 0。",
            f"{n_drop_m6} 个事件日 total_market_cap 缺失的事件按不插补口径直接剔除；另有 "
            f"{n_drop_pre} 个事件因事件前 6 特征缺失（如 turnover_20 窗口内无有效值）剔除；"
            f"合计剔除 {n_dropped} 个，eligible={n_eligible}。",
            "对照候选要求事件日 is_st=true、tradable=true、事件日前 >=250 个价格观测、6 个事件前特征完整、且不是事件公司自身。"
            + (
                "strict 主版本还要求 [T,T+20] 的 21 个观测内始终 is_st=true；"
                if args.candidate_mode == "strict"
                else "broad 版本只要求事件日仍 ST，不限制 [T,T+20] 内是否摘帽；"
            )
            + "对照不要求事件后有 60 个观测；跨事件允许复用。",
            "PS 为条件 Logit（事件层固定效应）的线性指数 ps_logit 及 sigmoid 变换 ps；匹配仅在同一事件层（同事件日、同行业）内比较，ps 的绝对水平不跨事件解释。",
            "匹配允许跨事件复用对照（with replacement）；同一事件内对照不重复。卡尺内不足 3 个对照的事件保留可得对照（部分匹配），一个都没有的事件列入 unmatched_exit_st.csv。",
            "eligible 事件中候选对照<3 的为 "
            + (", ".join(lt3_event_ids) if lt3_event_ids else "无")
            + "；候选=0 的为 "
            + (", ".join(zero_candidate_ids) if zero_candidate_ids else "无")
            + "（均基于同事件日/同行业/事件日仍 ST 可交易/事件前>=250 观测候选）。"
            "为保持 DID 事件时间对齐，未启用跨年放宽匹配。",
            "balance_exit_st.csv 中 smd_before/smd_after 基于原始（未 winsorize）特征、未加权、样本方差；winsorize 仅用于条件 Logit 估计，其对应 SMD 以 *_winsor 列附加给出。",
            "matched_exit_st.csv 为长表：每个匹配事件 = 1 行 treated（is_treated=1, match_rank=0）+ k 行对照（is_treated=0, match_rank=1..k，按 ps_distance 升序）；match_id 唯一标识一个事件匹配集，match_id 与 event_id 一一对应。若做事件层等权分析，可在事件内给对照 1/k 权重。",
            "matched_exit_st.csv 的列与 matched.csv 完全相同（MATCHED_COLUMNS），可直接由 did_estimate.py 的 load_data 读取；事件日/对照规则与 t2 对称。",
            "still_st_control_feasibility 同时报告 event_day_still_st（事件日仍 ST）与 strict_window_still_st（[T,T+20] 内始终仍 ST）两种口径的全候选与 6 特征完整候选；"
            f"主 matched_exit_st 使用 candidate_mode={args.candidate_mode} 的 features_complete 候选。"
            f"strict 特征完整候选 {strict_stats['features_complete_candidates']['n_candidates_total']} 个、"
            f"覆盖 {strict_stats['features_complete_candidates']['n_events_positive']} 个事件"
            f"（其中 {strict_stats['features_complete_candidates']['n_events_ge3']} 个事件>=3 个）；"
            f"event-day 特征完整候选 {broad_stats['features_complete_candidates']['n_candidates_total']} 个、"
            f"覆盖 {broad_stats['features_complete_candidates']['n_events_positive']} 个事件。",
            f"匹配后原始 SMD 最大绝对值 max|smd_after|={r6(max_smd_after)}"
            f"（目标 <0.1，{'达标' if max_smd_after < SMD_THRESHOLD else '未达标'}；逐变量 pass_abs_smd_after_lt_0.1 见 balance_exit_st.csv）；"
            f"winsorize 辅助 SMD 最大绝对值为 {r6(max_smd_after_w)}，仅作诊断，不作为本轮匹配目标。",
        ],
    }

    # 内部一致性检查
    if n_matched + n_unmatched != n_events_input:
        raise AssertionError("事件数不守恒")
    if int(matched["event_id"].nunique()) != n_matched:
        raise AssertionError("matched 中事件数不唯一")
    if matched.duplicated(["event_id", "is_treated", "match_rank"]).any():
        raise AssertionError("matched 中存在重复匹配行")
    if not (matched["ps_distance"] <= caliper + 1e-12).all():
        raise AssertionError("存在超出卡尺的匹配")
    if not (matched["is_treated"] == 1).sum() == n_matched:
        raise AssertionError("treated 行数不匹配")
    if int((matched["is_treated"] == 0).sum()) != n_controls_matched:
        raise AssertionError("对照行数不匹配")
    if int(sum(k_dist.values())) != n_matched:
        raise AssertionError("k 分布合计 != 匹配事件数")
    if n_matched != n_full + n_partial:
        raise AssertionError("full+partial != matched")
    if unmatched.duplicated(["event_id"]).any():
        raise AssertionError("unmatched 中存在重复事件")
    if len(set(matched["event_id"]) & set(unmatched["event_id"])) > 0:
        raise AssertionError("同一事件同时出现在 matched 与 unmatched")

    # 写文件
    matched_out = matched.copy()
    matched_out["event_date"] = pd.to_datetime(matched_out["event_date"]).dt.strftime("%Y-%m-%d")
    matched_out["year"] = matched_out["year"].astype(int)
    matched_out["is_treated"] = matched_out["is_treated"].astype(int)
    matched_out["match_rank"] = matched_out["match_rank"].astype(int)
    matched_out["n_pre"] = matched_out["n_pre"].astype(int)
    matched_out["turnover_valid_days"] = matched_out["turnover_valid_days"].astype(int)
    matched_out["n_controls_in_set"] = matched_out["n_controls_in_set"].astype(int)
    matched_out.to_csv(outdir / "matched_exit_st.csv", index=False, encoding="utf-8", lineterminator="\n")

    balance_out = balance.copy()
    balance_out.to_csv(
        outdir / "balance_exit_st.csv", index=False, encoding="utf-8", lineterminator="\n", float_format="%.6f"
    )

    unmatched_out = unmatched.copy()
    unmatched_out["event_date"] = pd.to_datetime(unmatched_out["event_date"]).dt.strftime("%Y-%m-%d")
    unmatched_out["year"] = unmatched_out["year"].astype(int)
    for c in ["n_candidate_controls", "n_candidates_within_caliper"]:
        unmatched_out[c] = unmatched_out[c].astype("Int64")
    unmatched_out.to_csv(outdir / "unmatched_exit_st.csv", index=False, encoding="utf-8", lineterminator="\n")

    with open(outdir / "psm_exit_st_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"[psm_exit_st] matched_exit_st.csv -> {outdir / 'matched_exit_st.csv'} ({len(matched_out)} rows)")
    print(f"[psm_exit_st] balance_exit_st.csv -> {outdir / 'balance_exit_st.csv'} ({len(balance_out)} rows)")
    print(f"[psm_exit_st] unmatched_exit_st.csv -> {outdir / 'unmatched_exit_st.csv'} ({len(unmatched_out)} rows)")
    print(f"[psm_exit_st] psm_exit_st_summary.json -> {outdir / 'psm_exit_st_summary.json'}")
    c = summary["counts"]
    print(
        "[psm_exit_st] input={inp} dropped={dr} eligible={el} matched={ma} "
        "unmatched={un} ratio={rt:.3f} maxSMD(before/after)={b:.3f}/{a:.3f}".format(
            inp=c["n_events_input"],
            dr=c["n_events_dropped_missing_features"],
            el=c["n_events_eligible"],
            ma=c["n_events_matched"],
            un=c["n_events_unmatched_total"],
            rt=c["matching_ratio_controls_per_treated"],
            b=summary["balance"]["max_abs_smd_before"],
            a=summary["balance"]["max_abs_smd_after"],
        )
    )


if __name__ == "__main__":
    main()
