"""Point-in-time industry sample construction for data tasks."""

from typing import Literal

from pydantic import Field

from financial_core.selection import SECTORS, industry_sample

from .contracts import StrictModel
from .datasets import Day
from .registry import Experiment, RESEARCH_REGISTRY


Industry = Literal["银行", "医药", "科技"]


class IndustryRequest(StrictModel):
    """Define the industry proxy, first scoring date and pre-period sample size."""

    industry: Industry
    start: Day
    size: int = Field(default=5, ge=1, le=30)


@RESEARCH_REGISTRY.register("data", ("universe",), requires=("fundamentals", "prices"))
def select_industry(params: IndustryRequest, call: Experiment) -> str:
    """在期初前一交易日按行业及总市值筛选可交易的非 ST 证券。

    Args:
        params: Industry label, sample count and evaluation start.
        call: Output store and short, authorized universe reference.

    Returns:
        Sample definition, selection date and proxy caveat.
    """
    sample = industry_sample(params.industry, params.start, params.size)
    call.tables["universe"] = sample
    date = sample["date"].iat[0].date().isoformat()
    call.metrics.update({"n_symbols": len(sample), "selection_date": date})
    call.provenance.update({"universe": sample["symbol"].tolist(), "source": "market.duckdb"})
    call.warnings.append("行业和市值使用期初前一交易日记录，原库无法核实历史披露与修订时间。")
    return f"{SECTORS[params.industry]}，取 {date} 总市值前 {params.size} 名作为固定样本"
