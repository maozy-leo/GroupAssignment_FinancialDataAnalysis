"""Versioned JSON requests for the research service. Paths and executable code are excluded."""

from typing import Literal, Self

from pydantic import Field, model_validator

from .contracts import Plan, StrictModel


OPERATIONS = {
    "baseline": "market.baseline",
    "backtest": "strategy.ma_backtest",
    "compare": "strategy.ma_compare",
    "predict": "prediction.walk_forward",
    "st_enter": "event.st_study",
    "st_exit": "event.st_study",
}


def operation_for(plan: Plan) -> str:
    """Select the public tool matching the mode and optional signal."""
    return "strategy.signal_backtest" if plan.formula else OPERATIONS[plan.mode]


class Request(StrictModel):
    """Explicit typed requests bypass natural-language interpretation entirely."""

    protocol_version: Literal["1.0"]
    tool: Literal[
        "market.baseline",
        "strategy.ma_backtest",
        "strategy.signal_backtest",
        "strategy.ma_compare",
        "prediction.walk_forward",
        "event.st_study",
    ]
    tool_version: Literal["1.0.0"]
    params: Plan
    parent_run_id: str | None = Field(default=None, pattern="^[0-9a-f]{32}$")


    @classmethod
    def from_plan(cls, plan: Plan) -> Self:
        """Build a portable, editable request from a reviewed plan.

        Args:
            plan: Validated settings from a form or a natural-language proposal.

        Returns:
            A versioned request without claims about the source of future edits.
        """
        return cls(
            protocol_version="1.0",
            tool=operation_for(plan),
            tool_version="1.0.0",
            params=plan.model_copy(update={"plan_mode": "表单"}),
        )


    @model_validator(mode="after")
    def check_operation(self) -> Self:
        """Reject a mismatched tool, method or planning attribution."""
        expected = operation_for(self.params)
        if expected != self.tool:
            raise ValueError(f"当前参数对应 {expected}，收到 {self.tool}")
        if self.params.plan_mode != "表单":
            raise ValueError("显式协议请求不能冒充模型生成方案")
        return self
