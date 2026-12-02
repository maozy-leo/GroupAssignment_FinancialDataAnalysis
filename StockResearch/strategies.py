"""Turn dated alpha and timing conditions into executable stock targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .allocation import decision_dates
from .signals import long_panel


def _capped_proportions(strengths: np.ndarray, gross: float, cap: float) -> np.ndarray:
    """Distribute a budget pro rata with iterative redistribution of capped weights.

    Args:
        strengths: Positive finite preferences [selected stocks].
        gross: Maximum portfolio fraction to invest.
        cap: Maximum fraction invested in one stock.

    Returns:
        Feasible target weights [selected stocks], leaving excess budget in cash.
    """
    n = len(strengths)
    weights = np.zeros(n)
    remaining = min(gross, n * cap)
    pending = np.arange(n)
    while len(pending) and remaining > 0:
        # Re-scale after every cap to accommodate scores of very different magnitudes.
        relative = strengths[pending] / strengths[pending].max()
        proposed = remaining * relative / relative.sum()
        binding = proposed >= cap
        if not binding.any():
            weights[pending] = proposed
            break
        weights[pending[binding]] = cap
        remaining -= binding.sum() * cap
        pending = pending[~binding]
    return weights


def strategy_weights(
    prices: pd.DataFrame,
    score: pd.DataFrame,
    gate: pd.DataFrame | None,
    start: str,
    params: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Generate targets from the observable cross section at each decision close.

    Args:
        prices: Adjusted closes [sessions, stocks] including warmup history.
        score: Higher-is-better score on the same grid as prices.
        gate: Optional entry/holding condition, strictly above threshold per stock.
        start: First execution session, or a calendar day before it.
        params: Frequency, threshold, top-k, allocation mode, cap and gross budget.

    Returns:
        Target weights [decision dates, stocks] and dated, auditable tables. Missing
        inputs exclude a stock. A date without eligible stocks has explicit zero
        targets so that the ledger can try to sell at the next opening.
    """
    dates = decision_dates(prices.index, start, params["frequency"])
    # Alphabetical order resolves ties reproducibly across different input column orders.
    symbols = prices.columns.sort_values()
    scores = score.loc[dates, symbols]
    eligible = np.isfinite(scores) & prices.loc[dates, symbols].notna()
    gates = None
    if gate is not None:
        gates = gate.loc[dates, symbols]
        eligible &= np.isfinite(gates) & gates.gt(params["threshold"])
    if params["mode"] == "proportional":
        eligible &= scores.gt(0)
    ranks = scores.where(eligible).rank(axis=1, ascending=False, method="first")
    selected = ranks.le(params["top_k"])

    weights = pd.DataFrame(0.0, index=dates, columns=symbols)
    gross = params["gross_exposure"]
    cap = params["max_weight"]
    for day in dates:
        chosen = symbols[selected.loc[day]]
        if not len(chosen):
            continue
        if params["mode"] == "equal":
            weights.loc[day, chosen] = min(cap, gross / len(chosen))
        else:
            weights.loc[day, chosen] = _capped_proportions(
                scores.loc[day, chosen].to_numpy(), gross, cap
            )

    exposure = weights.sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = exposure.iloc[0]
    diagnostics = (
        pd.DataFrame(
            {
                "gross_exposure": exposure,
                "cash_weight": (1 - exposure).clip(lower=0),
                "target_turnover": turnover,
                "eligible_count": eligible.sum(axis=1),
                "selected_count": selected.sum(axis=1),
            }
        )
        .rename_axis("date")
        .reset_index()
    )
    audit = long_panel(weights, "weight")
    # All weight cells, including explicit cash exits, are present in row-major order.
    decisions = audit.assign(
        score=scores.to_numpy().ravel(),
        gate_value=np.nan if gates is None else gates.to_numpy().ravel(),
        is_eligible=eligible.to_numpy().ravel(),
    )
    return weights.reindex(columns=prices.columns), {
        "weights": audit,
        "diagnostics": diagnostics,
        "decisions": decisions,
    }
