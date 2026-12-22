"""Reusable validation splits for models whose labels mature after the signal date."""

from collections.abc import Iterator

import pandas as pd


def purged_folds(
    label_dates: pd.Series,
    start: str,
    min_train: int = 60,
    min_test: int = 10,
    max_folds: int = 5,
) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Split chronological dates into expanding training and non-overlapping test folds.

    Args:
        label_dates: Realization timestamps [samples] indexed by forecast date.
        start: First permitted test date in YYYY-MM-DD format.
        min_train: Minimum matured training labels in every fold.
        min_test: Minimum observations per test fold.
        max_folds: Upper bound on the number of folds.

    Returns:
        Iterator of (training dates, testing dates). Each training outcome is
        observed strictly before the first decision date of its test fold.
    """
    if any(type(value) is not int or value < 1 for value in (min_train, min_test, max_folds)):
        raise ValueError("min_train、min_test、max_folds 必须为正整数")
    dates = label_dates.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or not dates.is_monotonic_increasing
        or not dates.is_unique
    ):
        raise ValueError("label_dates 应以严格递增的交易日为索引")
    if label_dates.isna().any() or not label_dates.gt(dates).all():
        raise ValueError("label_dates 的每个标签必须在信号日期后才实现")
    if len(dates) < min_train + min_test:
        raise ValueError(f"有效预测样本仅 {len(dates)} 条，需至少 {min_train + min_test} 条")

    cutoff = label_dates.nsmallest(min_train).iloc[-1]
    eligible = dates[(dates >= pd.Timestamp(start)) & (dates > cutoff)]
    if len(eligible) < min_test:
        raise ValueError(f"评分期内仅有 {len(eligible)} 条可评估样本，至少需要 {min_test} 条")
    count = min(max_folds, len(eligible) // min_test)
    for index in range(count):
        first = index * len(eligible) // count
        last = (index + 1) * len(eligible) // count
        testing = eligible[first:last]
        yield dates[label_dates < testing[0]], testing
