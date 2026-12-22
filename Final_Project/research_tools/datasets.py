"""Shared quote selection and immutable evaluation boundaries for L2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core import data

from .contracts import StrictModel
from .registry import Experiment, Identifier, RESEARCH_REGISTRY, require_samples


Symbol = Annotated[str, Field(pattern=r"^\d{6}\.(SH|SZ)$")]
Universe = Annotated[list[Symbol], Field(min_length=1, max_length=100)]
Day = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]


class Selection(StrictModel):
    """Supply an immutable dataset_id or an explicit universe and inclusive dates."""

    dataset_id: Identifier | None = None
    universe: Universe | None = None
    start: Day | None = None
    end: Day | None = None


    @model_validator(mode="after")
    def check_source(self) -> Self:
        """Reject ambiguous or incomplete date ranges before opening any files."""
        if not self.dataset_id and not (self.universe and self.start and self.end):
            raise ValueError("指定 dataset_id，或同时提供 universe、start、end")
        if self.universe and len(set(self.universe)) != len(self.universe):
            raise ValueError("universe 的证券不能重复")
        if self.start or self.end:
            if not self.start or not self.end:
                raise ValueError("start 和 end 需要同时提供")
            data.date_range(self.start, self.end)
        return self


class Preparation(StrictModel):
    """A fresh market slice with separate signal history and scoring dates."""

    universe: Universe
    start: Day
    end: Day
    warmup: int = Field(default=300, ge=0, le=2000)
    include_fundamentals: bool = False


class Inspection(StrictModel):
    """Inspect a saved table, one listed symbol or the local market catalog."""

    dataset_id: Identifier | None = None
    symbol: Symbol | None = None


class Reference(StrictModel):
    """Use an existing table by reference, never a filesystem path."""

    artifact_id: Identifier


@dataclass(frozen=True)
class Sample:
    """Checked observations [stock days, fields] and inclusive scoring dates."""

    prices: pd.DataFrame
    start: str
    end: str


    def returns(self, call: Experiment) -> pd.DataFrame:
        """Keep common trading dates and disclose shortened effective windows.

        Args:
            call: Current invocation, used to record the actual observation window.

        Returns:
            Decimal returns [complete evaluation dates, symbols].
        """
        raw = data.return_matrix(self.prices).loc[self.start:self.end]
        matrix = raw.dropna()
        require_samples(len(matrix), 2, "共同收益日")
        call.provenance.update({
            "common_start": matrix.index[0].date().isoformat(),
            "common_end": matrix.index[-1].date().isoformat(),
            "common_days": len(matrix),
        })
        if len(raw) != len(matrix):
            call.warnings.append(
                f"已剔除 {len(raw) - len(matrix)} 个收益不完整的交易日，"
                f"实际共同区间为 {matrix.index[0].date()} 至 {matrix.index[-1].date()}。"
            )
        return matrix


def _load(params: Preparation, call: Experiment) -> pd.DataFrame:
    """Read the same daily fields for a data task or a self-contained study.

    Args:
        params: Explicit universe, evaluation dates and history depth.
        call: Current task's unpublished evidence.

    Returns:
        Quotes [stock days, fields] with a boolean scoring mask.
    """
    source = data.DATABASE.stat()
    quotes = data.load_prices(
        params.universe,
        params.start,
        params.end,
        warmup=params.warmup,
    )
    if params.include_fundamentals:
        fundamentals = data.load_fundamentals(
            params.universe,
            quotes["date"].min().date().isoformat(),
            params.end,
        )
        quotes = quotes.merge(
            fundamentals.drop(columns=["available_at", "updated_at"]),
            on=["date", "symbol"],
            how="left",
            validate="one_to_one",
        )
        call.warnings.append("available_at 仅指收盘行情。行业、估值和市值缺少可核验的披露时刻。")
    quotes["is_evaluation"] = quotes["date"].ge(pd.Timestamp(params.start))
    if data.DATABASE.stat().st_mtime_ns != source.st_mtime_ns:
        raise ValueError("读取期间行情库发生更新，请等待同步完成后重试")
    call.provenance["revision"] = f"{source.st_size}-{source.st_mtime_ns}"
    call.tables["prices"] = quotes
    call.provenance["source"] = "market.duckdb"
    return quotes


def select(
    params: Selection,
    call: Experiment,
    warmup: int = 1,
    *,
    include_fundamentals: bool = False,
) -> Sample:
    """Resolve an authorized snapshot or create an explicit standalone slice.

    Args:
        params: Requested scope, optionally narrowing a saved universe or interval.
        call: Scoped storage and current task evidence.
        warmup: Pre-start sessions to fetch for a fresh database read.
        include_fundamentals: Attach observed valuations to fresh reads only.
            Existing snapshots are never supplemented by a database lookup.

    Returns:
        A sample honoring the original evaluation boundary. History never scores.
    """
    if not params.dataset_id:
        preparation = Preparation(
            universe=params.universe,
            start=params.start,
            end=params.end,
            warmup=warmup,
            include_fundamentals=include_fundamentals,
        )
        prices = _load(preparation, call)
    else:
        columns = {"symbol", "date", "adj_close", "tradable", "is_evaluation"}
        prices = call.read(params.dataset_id, columns)
        call.provenance["dataset_id"] = params.dataset_id
        if params.universe:
            prices = prices.loc[prices["symbol"].isin(params.universe)]

    data.validate_data(prices)
    mask = prices["is_evaluation"]
    if not pd.api.types.is_bool_dtype(mask) or mask.isna().any():
        raise ValueError("is_evaluation 必须是非空布尔标记")
    evaluation = prices.loc[mask]
    if (prices.loc[~mask, "date"] >= evaluation["date"].min()).any():
        raise ValueError("is_evaluation 必须在股票间一致且预热日全部早于评分日")
    if params.start:
        dates = evaluation["date"].between(pd.Timestamp(params.start), pd.Timestamp(params.end))
        evaluation = evaluation.loc[dates]
    require_samples(len(evaluation), 1, "评分期行情")
    expected = set(params.universe or prices["symbol"].unique())
    missing = expected - set(evaluation["symbol"])
    if missing:
        raise ValueError(f"指定标的无评分期行情 {sorted(missing)}")

    first = evaluation["date"].min().date().isoformat()
    last = evaluation["date"].max().date().isoformat()
    call.provenance.update({"evaluation_start": first, "evaluation_end": last})
    return Sample(prices.loc[prices["date"].le(pd.Timestamp(last))], first, last)


@RESEARCH_REGISTRY.register("data", ("prices",), capabilities=("data_quality",))
def prepare_dataset(params: Preparation, call: Experiment) -> str:
    """检查日行情并冻结带有预热期标记的研究数据集。

    Args:
        params: Selected symbols, inclusive dates and pre-start observations.
        call: Evidence and capabilities for this data task.

    Returns:
        Description of the frozen price slice.
    """
    frame = _load(params, call)
    data.validate_data(frame)
    dates = frame["date"]
    scored = frame.loc[frame["is_evaluation"], "date"]
    call.metrics.update({
        "n_symbols": frame["symbol"].nunique(),
        "n_rows": len(frame),
        "n_days": scored.nunique(),
        "warmup": dates.nunique() - scored.nunique(),
        "start": scored.min().date().isoformat(),
        "end": scored.max().date().isoformat(),
        "suspended_rows": int((~frame["tradable"]).sum()),
    })
    if call.metrics["warmup"] < params.warmup:
        call.warnings.append("可用历史少于请求的预热期，请核对下游策略窗口。")
    return f"已冻结 {len(params.universe)} 只证券、{scored.nunique()} 个评分日的行情"


@RESEARCH_REGISTRY.register("data", (), requires=("market_catalog_or_dataset",))
def inspect_dataset(params: Inspection, call: Experiment) -> str:
    """检查本地市场覆盖范围或已授权研究表的行列和缺失情况。

    Args:
        params: Optional table reference or security code.
        call: Task-local artifact permissions and summary.

    Returns:
        Brief description without raw observations.
    """
    if not params.dataset_id:
        call.metrics.update(data.MarketDataStore().inspect(params.symbol))
        return "本地行情覆盖范围已核对"
    if params.symbol:
        raise ValueError("symbol 和 dataset_id 不能同时指定")

    frame = call.read(params.dataset_id, set())
    counts = frame.isna().sum()
    missing = {name: int(count) for name, count in counts.items() if count}
    call.metrics.update({
        "n_rows": len(frame),
        "n_columns": len(frame.columns),
        "missing_cells": sum(missing.values()),
    })
    call.provenance["dataset_id"] = params.dataset_id
    call.provenance["columns"] = {name: str(kind) for name, kind in frame.dtypes.items()}
    call.provenance["missing_by_column"] = missing
    if "adj_close" in frame:
        call.metrics["missing_adj_close"] = missing.get("adj_close", 0)
    if "updated_at" in missing:
        call.metrics["missing_ingestion_timestamps"] = missing["updated_at"]
        return "缺失按列统计空单元格。updated_at 为未记录的入库时间，不代表缺失行情。"
    return "已按列核对数据结构与空单元格数"
