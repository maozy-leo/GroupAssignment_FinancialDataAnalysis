"""Sample diagnostics, hypothesis tests and time-series uncertainty estimates."""

import numpy as np
import pandas as pd

from .types import StatisticalResult


def describe(values: pd.DataFrame) -> pd.DataFrame:
    """Summarize numeric observations, excluding missing values per column.

    Args:
        values: Numeric variables [observations, variables].

    Returns:
        Count, central tendency, dispersion and shape [variables, statistics].
    """
    summary = values.describe().T
    return summary.assign(skew=values.skew(), excess_kurtosis=values.kurt())


def correlation(values: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Estimate pairwise complete correlations.

    Args:
        values: Numeric observations [rows, variables].
        method: pearson, spearman or kendall.

    Returns:
        Symmetric matrix [variables, variables].
    """
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"不支持 method={method!r}")
    return values.corr(method=method, min_periods=2)


def mean_test(values: pd.Series, null_mean: float = 0.0) -> StatisticalResult:
    """Run a two-sided one-sample Student test assuming independent observations.

    Args:
        values: Finite sample [observations].
        null_mean: Mean under the null hypothesis.

    Returns:
        Student statistic, two-sided p-value and count.
    """
    from scipy.stats import ttest_1samp

    sample = values.to_numpy(dtype=float)
    if len(sample) < 2 or values.nunique() < 2 or not np.isfinite(sample).all():
        raise ValueError("values 应至少包含两个不同的有限观测值")
    if not np.isfinite(null_mean):
        raise ValueError("null_mean 必须为有限数值")
    test = ttest_1samp(sample, null_mean)
    return StatisticalResult(float(test.statistic), float(test.pvalue), len(values))


def bootstrap_mean(
    values: pd.Series,
    block_size: int = 1,
    repetitions: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Estimate a 95% mean interval using circular block resampling.

    Args:
        values: Chronological finite observations [days].
        block_size: Consecutive sessions per block, one for independent draws.
        repetitions: Number of bootstrap samples.
        seed: Seed for the local NumPy generator.

    Returns:
        Lower and upper empirical percentiles of the resampled means.
    """
    sample = values.to_numpy(dtype=float)
    size = len(sample)
    if not np.isfinite(sample).all() or not 1 <= block_size < size:
        raise ValueError("values 须为有限数值且 block_size 应在 1 和样本长度减 1 之间")
    if type(repetitions) is not int or repetitions < 2:
        raise ValueError(f"repetitions 应至少为 2，收到 {repetitions!r}")

    random = np.random.default_rng(seed)
    draws = np.empty(repetitions)
    blocks = (size + block_size - 1) // block_size
    offsets = np.arange(block_size)
    for index in range(repetitions):
        starts = random.integers(0, size, size=blocks)
        positions = (starts[:, None] + offsets).ravel()[:size] % size
        draws[index] = sample[positions].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)
