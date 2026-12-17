"""Course snapshots and in-memory calls to the same registry used by the Agents."""

from pathlib import Path

import pandas as pd
from pydantic import JsonValue

from financial_core.data import validate_data
from research_tools import RESEARCH_REGISTRY, MemoryContext, ToolRequest, ToolResult


INPUTS = Path(__file__).resolve().parent / "inputs"


class Study(MemoryContext):
    """Keep one notebook's input tables and results in the same local context."""

    def run(self, tool: str, **inputs: JsonValue) -> ToolResult:
        """Invoke a registered tool, stopping immediately on an invalid study.

        Args:
            tool: Registered L2 name.
            **inputs: JSON parameters, including local table references.

        Returns:
            Successful result with metrics and references in this context.
        """
        request = ToolRequest(
            tool=tool,
            run_id="offline",
            task_id=tool,
            inputs=inputs,
        )
        result = RESEARCH_REGISTRY.invoke(request, self)
        if result.error:
            raise ValueError(f"{tool} · {result.error.code} · {result.error.message}")
        return result


    @staticmethod
    def reference(result: ToolResult, name: str) -> str:
        """Resolve a unique registered artifact type to its local ID."""
        matches = [item.id for item in result.artifacts if item.type == name]
        if len(matches) != 1:
            raise ValueError(f"{result.tool} 应提供一份 {name}，实际 {len(matches)} 份")
        return matches[0]


    def table(self, result: ToolResult, name: str) -> pd.DataFrame:
        """Read a copy of a named result table [records, fields]."""
        return self.read_table(self.reference(result, name))


    def image(self, result: ToolResult, name: str) -> bytes:
        """Read the PNG bytes of a named result figure."""
        return self.images[self.reference(result, name)]


def etf_prices() -> pd.DataFrame:
    """Read the fixed course ETF snapshot without querying the equity database.

    Returns:
        Daily prices [679 sessions, fields] using the supplied adjusted close.
    """
    quotes = pd.read_csv(INPUTS / "etf_510050_daily.csv", parse_dates=["日期"])
    prices = quotes.rename(columns={"日期": "date", "收盘": "adj_close", "成交量": "volume"})
    prices = prices[["date", "adj_close", "volume"]].assign(
        symbol="510050.SH",
        tradable=True,
        is_evaluation=True,
    )
    validate_data(prices)
    if len(prices) != 679 or not prices["date"].is_monotonic_increasing:
        raise ValueError("50ETF 课程快照应有按日期升序排列的 679 行行情")
    return prices
