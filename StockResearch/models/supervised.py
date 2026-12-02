"""Walk-forward supervised learning on features supplied by the research graph."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from .signals import forward_returns


def fit_forecasts(
    prices: pd.DataFrame,
    opening: pd.DataFrame | None,
    features: dict[str, pd.DataFrame],
    params: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit pooled stock-return models at scheduled closes using matured labels only.

    Args:
        prices: Adjusted closing prices [sessions, stocks], in chronological order.
        opening: Adjusted tradable opening quotes on the same grid, if available.
        features: Named upstream feature panels, each aligned to the price grid.
        params: Validated model, training window, horizon and retraining parameters.

    Returns:
        Annualized arithmetic expected returns [sessions, stocks], chronological fit
        records, and model-specific training feature coefficients or importance.
    """
    labels, maturity = forward_returns(prices, opening, params["horizon"])
    # [sessions, stocks, features] flattens to one row per (decision date, stock).
    cube = np.stack(
        [panel.reindex_like(prices).to_numpy(dtype=float) for panel in features.values()], axis=-1
    )
    expected = np.full(prices.shape, np.nan)
    target = labels.to_numpy(dtype=float)
    offset = params["horizon"] + int(opening is None)
    window = params["window"]
    fit_rows: list[dict] = []
    importance_rows: list[dict] = []
    feature_count = len(features)
    for refit in range(window + offset - 1, len(prices), params["refit_every"]):
        last = refit - offset
        first = last - window + 1
        stop = min(refit + params["refit_every"], len(prices))
        train_x = cube[first : last + 1].reshape(-1, feature_count)
        train_y = target[first : last + 1].reshape(-1)
        valid = np.isfinite(train_x).all(axis=1) & np.isfinite(train_y)
        score_x = cube[refit:stop].reshape(-1, feature_count)
        observable = np.isfinite(score_x).all(axis=1)
        if valid.sum() < params["min_observations"] or not observable.any():
            continue
        # Fit every transform on its training fold. Inference uses the same mapping.
        if params["method"] in {"ridge", "elastic_net"}:
            scaler = StandardScaler().fit(train_x[valid])
            estimator = (
                ElasticNet(
                    alpha=params["elastic_alpha"],
                    l1_ratio=params["l1_ratio"],
                    max_iter=5000,
                    tol=1e-6,
                )
                if params["method"] == "elastic_net"
                else Ridge(alpha=params["ridge_penalty"])
            )
            model = estimator.fit(scaler.transform(train_x[valid]), train_y[valid])
            prediction = model.predict(scaler.transform(score_x[observable]))
            importance = model.coef_
            statistic = "standardized_coefficient"
        else:
            model = GradientBoostingRegressor(
                n_estimators=params["trees"],
                max_depth=params["max_depth"],
                learning_rate=params["learning_rate"],
                loss="squared_error",
                random_state=0,
            ).fit(train_x[valid], train_y[valid])
            prediction = model.predict(score_x[observable])
            importance = model.feature_importances_
            statistic = "impurity_importance"
        expected[refit:stop].reshape(-1)[observable] = prediction * (252 / params["horizon"])
        used_dates = np.flatnonzero(valid.reshape(window, len(prices.columns)).any(axis=1)) + first
        fit_rows.append(
            {
                "date": prices.index[refit],
                "model": params["method"],
                "train_start": prices.index[used_dates[0]],
                "train_end": prices.index[used_dates[-1]],
                "last_label_date": maturity.iloc[used_dates[-1]],
                "observations": int(valid.sum()),
                "last_prediction_date": prices.index[stop - 1],
            }
        )
        importance_rows.extend(
            {
                "date": prices.index[refit],
                "feature": name,
                "statistic": statistic,
                "value": float(value),
            }
            for name, value in zip(features, importance, strict=True)
        )
    if not fit_rows:
        raise ValueError("预热期或已成熟的训练样本不足，请补充历史行情或缩短训练窗口。")
    predictions = pd.DataFrame(expected, index=prices.index, columns=prices.columns)
    return predictions, {
        "fits": pd.DataFrame(fit_rows),
        "importance": pd.DataFrame(importance_rows),
    }
