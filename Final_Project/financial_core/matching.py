"""Within-event control matching and raw covariate balance diagnostics."""

from __future__ import annotations

from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize


MatchingMethod = Literal["propensity", "nearest"]
MARKET_FEATURES = ["log_mktcap", "ret_60", "vol_60", "turnover_20"]
PS_FEATURES = ["log_mktcap", "pe_ttm", "pb_mrq", *MARKET_FEATURES[1:]]
EVENT_COLUMNS = ["event_id", "event_date", "symbol", "industry", "is_treated"]


def _validate_pool(rows: pd.DataFrame, features: list[str]) -> None:
    """Check event strata before dropping unavailable covariates.

    Args:
        rows: Candidate rows [event members, fields].
        features: Numeric covariates used by the chosen method.

    Returns:
        None. Invalid grouping or feature types raise ValueError.
    """
    missing = set(EVENT_COLUMNS + features).difference(rows)
    if rows.empty or missing or not rows.columns.is_unique:
        raise ValueError(f"event_features 应非空且列名唯一，缺少 {sorted(missing)}")
    if rows[["event_id", "event_date", "symbol"]].isna().any().any():
        raise ValueError("event_id、event_date、symbol 不得缺失")
    if rows.duplicated(["event_id", "symbol"]).any():
        raise ValueError("每个事件内 symbol 必须唯一")
    if not rows["is_treated"].isin([0, 1]).all():
        raise ValueError("is_treated 必须为 0 或 1")
    if "event_type" in rows and rows["event_type"].nunique(dropna=False) != 1:
        raise ValueError("请分事件类型独立匹配，避免混用标准化尺度和倾向得分模型")

    groups = rows.groupby("event_id", sort=False)
    if not groups["is_treated"].sum().eq(1).all():
        raise ValueError("每个 event_id 需要恰好一只处理股")
    if groups[["event_date", "industry"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("处理股和对照股的 event_date、industry 必须相同")
    if rows.loc[rows["is_treated"].eq(0), "industry"].isna().any():
        raise ValueError("对照股的 industry 不得缺失")
    cases = rows.loc[rows["is_treated"].eq(1)]
    if cases.duplicated(["event_date", "symbol"]).any():
        raise ValueError("同一日同一处理股不可重复作为多个事件")
    if "treated_symbol" in rows:
        symbols = cases.set_index("event_id")["symbol"]
        if not rows["treated_symbol"].eq(rows["event_id"].map(symbols)).fillna(False).all():
            raise ValueError("treated_symbol 与事件的处理股不一致")
    for column in features:
        if not pd.api.types.is_numeric_dtype(rows[column]) and rows[column].notna().any():
            raise ValueError(f"event_features.{column} 必须为数值")


def _logit_index(pool: pd.DataFrame, starts: np.ndarray) -> np.ndarray:
    """Fit conditional logit with one treated member per event stratum.

    Args:
        pool: Complete rows [members, fields], sorted by event, treatment first.
        starts: Integer row offsets [events] of each treatment.

    Returns:
        Float64 linear indices [members]. Matching uses within-event differences,
        so the unobserved event intercept cancels from both fit and distance.
    """
    values = pool[PS_FEATURES]
    low, high = values.quantile([0.01, 0.99]).to_numpy()
    clipped = values.clip(low, high, axis=1)
    deviation = clipped.std().replace(0, 1).fillna(1)
    scaled = (clipped - clipped.mean()) / deviation
    # [members, 9]: six standardized features and the last three squares.
    matrix = np.column_stack([scaled, scaled[MARKET_FEATURES[1:]].pow(2)])
    sizes = np.diff(np.append(starts, len(pool)))

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        """Return loss and gradient [9] with weak ridge for separated strata."""
        scores = matrix @ beta
        scores -= np.repeat(np.maximum.reduceat(scores, starts), sizes)
        weights = np.exp(scores)
        totals = np.add.reduceat(weights, starts)
        loss = np.sum(np.log(totals) - scores[starts])
        residuals = weights / np.repeat(totals, sizes)
        residuals[starts] -= 1
        ridge = 1e-8
        return float(loss + ridge * (beta @ beta) / 2), matrix.T @ residuals + ridge * beta

    fit = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 500},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("条件 Logit 拟合未收敛，请扩大样本或检查特征尺度")
    return matrix @ fit.x


def _distances(
    pool: pd.DataFrame,
    scale: pd.Series | None,
    caliper: float | None,
) -> pd.Series:
    """Compute event-relative distances and mark controls outside the caliper.

    Args:
        pool: Complete rows [members, fields], sorted by event, treatment first.
            This local copy receives match_distance and optional ps_logit.
        scale: Four raw control standard deviations, or None for conditional logit.
        caliper: Maximum logit gap in pooled index standard deviations, or None.

    Returns:
        Boolean selection mask [members] before the limit on neighbor count.
    """
    starts = np.flatnonzero(pool["is_treated"].to_numpy())
    case_rows = np.repeat(starts, np.diff(np.append(starts, len(pool))))
    if scale is None:
        scores = _logit_index(pool, starts)
        pool["ps_logit"] = scores
        pool["match_distance"] = np.abs(scores - scores[case_rows])
        if caliper is not None:
            return pool["match_distance"].le(caliper * scores.std(ddof=1))
    else:
        divisor = scale.replace(0, 1).fillna(1).to_numpy(dtype=float)
        values = pool[MARKET_FEATURES].to_numpy(dtype=float)
        # psm_extra.py sums sqrt(delta ** 2) per feature, i.e. L1 distance.
        pool["match_distance"] = np.abs((values - values[case_rows]) / divisor).sum(axis=1)
    return pd.Series(True, index=pool.index)


def _select_matches(
    pool: pd.DataFrame,
    scale: pd.Series | None,
    k: int,
    caliper: float | None,
) -> pd.DataFrame:
    """Select at most k distinct controls per stratum using code order for ties.

    Args:
        pool: Eligible treated and complete control rows [members, fields].
        scale: Per-feature standard deviations, or None for conditional logit.
        k: Maximum controls per treated stock.
        caliper: Optional propensity threshold in standard deviation units.

    Returns:
        Matched long table [selected members, fields]. Rank zero is treatment.
    """
    ranked = pool.sort_values(["event_id", "is_treated"], ascending=[True, False])
    if ranked["is_treated"].eq(0).any():
        keep = _distances(ranked, scale, caliper)
        ranked = ranked.loc[keep].sort_values(
            ["event_id", "is_treated", "match_distance", "symbol"],
            ascending=[True, False, True, True],
        )
    else:
        ranked["match_distance"] = 0.0

    ranked["match_rank"] = ranked.groupby("event_id").cumcount()
    selected = ranked.loc[ranked["match_rank"].le(k)].copy()
    groups = selected.groupby("event_id")["symbol"]
    selected["treated_symbol"] = groups.transform("first")
    selected["n_controls_in_set"] = groups.transform("size") - 1
    return selected.loc[selected["n_controls_in_set"].gt(0)]


def _balance(rows: pd.DataFrame, features: list[str], stage: str) -> pd.DataFrame:
    """Compute unweighted standardized differences in untransformed covariates.

    Args:
        rows: Complete candidate or matched rows [members, fields].
        features: Covariates included in the matching distance.
        stage: Column suffix before or after matching.

    Returns:
        Feature-indexed means and SMDs [features, 3]. Zero pooled variance or
        fewer than two rows on either side leaves the corresponding SMD missing.
    """
    treated = rows.loc[rows["is_treated"].eq(1), features].astype(float)
    controls = rows.loc[rows["is_treated"].eq(0), features].astype(float)
    pooled = np.sqrt((treated.var() + controls.var()) / 2)
    difference = (treated.mean() - controls.mean()) / pooled.where(pooled.gt(0))
    return pd.DataFrame({
        f"mean_treated_{stage}": treated.mean(),
        f"mean_control_{stage}": controls.mean(),
        f"smd_{stage}": difference,
    })


def _nearest_baseline(
    rows: pd.DataFrame,
    clean_controls: pd.Series,
) -> tuple[pd.Series, pd.DataFrame]:
    """Measure distances and balance against the original clean control pool.

    Args:
        rows: All event candidates [members, fields].
        clean_controls: Complete control-row mask [members].

    Returns:
        Standard deviations [4 features] and raw balance [4 features, 3].
        Only baseline balance counts shared controls once per stock-day.
    """
    fields = ["is_treated", *MARKET_FEATURES]
    controls = rows.loc[clean_controls, ["event_date", "symbol", *fields]]
    scale = controls[MARKET_FEATURES].astype(float).std()
    unique = controls.drop_duplicates(["event_date", "symbol"])
    cases = rows.loc[rows["is_treated"].eq(1), fields]
    baseline = pd.concat([cases, unique[fields]], ignore_index=True)
    return scale, _balance(baseline, MARKET_FEATURES, "before")


def match_controls(
    event_features: pd.DataFrame,
    method: MatchingMethod = "propensity",
    k: int = 3,
    caliper: float | None = 0.2,
) -> dict[str, pd.DataFrame]:
    """Match each event to its own same-day, same-industry candidate controls.

    Args:
        event_features: Long table [event members, fields] with one treated row
            per event_id. Each member has its own symbol and pre-event features.
        method: 'propensity' uses a six-feature conditional logit, 'nearest'
            uses four market features standardized by control sample deviations.
        k: Number of controls sought per event, from 1 to 10. Partial sets stay.
        caliper: Propensity only. Multiple of pooled logit SD, or None to disable.

    Returns:
        metrics [1, fields], matches [matched members, fields], unmatched
        [excluded events, fields] and balance [features, diagnostics].
    """
    if method not in ("propensity", "nearest") or type(k) is not int or not 1 <= k <= 10:
        raise ValueError(
            f"method 应为 propensity 或 nearest，k 应为 1 至 10，收到 {method!r}, {k!r}"
        )
    if caliper is not None and (
        type(caliper) not in (int, float) or not isfinite(caliper) or caliper < 0
    ):
        raise ValueError(f"caliper 应为非负有限数或 None，收到 {caliper!r}")

    features = PS_FEATURES if method == "propensity" else MARKET_FEATURES
    _validate_pool(event_features, features)
    # Keep only matching fields in the large sorts. Row numbers recover all
    # other metadata, including source revision, for the selected members.
    event_features = event_features.reset_index(drop=True)
    cases = event_features["is_treated"].eq(1)
    complete = np.isfinite(
        event_features[features].to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    missing_cap = pd.Series(False, index=event_features.index)
    if method == "propensity" and {"event_type", "has_event_market_cap"} <= set(event_features):
        # Both ST samples screen on market capitalization availability at T. The
        # actual level used in the score remains strictly prior to T.
        missing_cap = (
            cases
            & event_features["event_type"].isin(["st_enter", "st_exit"])
            & ~event_features["has_event_market_cap"].eq(True).fillna(False)
        )
    eligible_ids = event_features.loc[cases & complete & ~missing_cap, "event_id"]
    keep = complete & event_features["event_id"].isin(eligible_ids)
    pool = event_features.loc[keep, ["event_id", "symbol", "is_treated", *features]].copy()
    pool["is_treated"] = pool["is_treated"].astype(int)
    pool[features] = pool[features].astype(float)
    if method == "nearest":
        scale, before = _nearest_baseline(event_features, ~cases & complete)
    else:
        scale = None
        before = _balance(pool, features, "before")

    matches = _select_matches(
        pool,
        scale,
        k,
        caliper,
    )
    metadata = event_features.columns.difference(matches.columns, sort=False)
    matches = matches.join(event_features.loc[matches.index, metadata]).reset_index(drop=True)

    unmatched = event_features.loc[
        cases & ~event_features["event_id"].isin(matches["event_id"]),
        EVENT_COLUMNS,
    ].copy()
    controls = event_features.loc[~cases & complete, "event_id"].value_counts()
    unmatched["n_candidates"] = unmatched["event_id"].map(controls).fillna(0).astype(int)
    unmatched["reason"] = "outside_caliper"
    unmatched.loc[unmatched["n_candidates"].eq(0), "reason"] = "no_complete_control"
    incomplete = ~unmatched["event_id"].isin(eligible_ids)
    unmatched.loc[incomplete, "reason"] = "missing_treated_features"
    missing_ids = event_features.loc[missing_cap, "event_id"]
    unmatched.loc[unmatched["event_id"].isin(missing_ids), "reason"] = "missing_event_market_cap"

    after = _balance(matches, features, "after")
    balance = before.join(after).rename_axis("variable").reset_index()
    balance["abs_smd_after"] = balance["smd_after"].abs()
    counts = matches.loc[matches["is_treated"].eq(1), "n_controls_in_set"]
    metrics = {
        "n_events": int(cases.sum()),
        "n_matched": len(counts),
        "n_controls": int(counts.sum()),
        "n_partial": int(counts.lt(k).sum()),
        "match_rate": len(counts) / int(cases.sum()),
        "max_abs_smd_before": balance["smd_before"].abs().max(skipna=False),
        "max_abs_smd_after": balance["abs_smd_after"].max(skipna=False),
    }
    return {
        "metrics": pd.DataFrame([metrics]),
        "matches": matches,
        "unmatched": unmatched.reset_index(drop=True),
        "balance": balance,
    }
