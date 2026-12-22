"""Registered L2 research tools and their shared protocol."""

from .registry import (
    RESEARCH_REGISTRY,
    Artifact,
    MemoryContext,
    ResearchRegistry,
    ToolContext,
    ToolError,
    ToolRequest,
    ToolResult,
)

# Import each provider once so decorators populate the same registry for all callers.
from . import (
    allocation as allocation,
    analysis as analysis,
    constrained_portfolio as constrained_portfolio,
    datasets as datasets,
    event_detection as event_detection,
    event_studies as event_studies,
    factors as factors,
    forecasting as forecasting,
    market_checks as market_checks,
    matching as matching,
    strategies as strategies,
    time_series as time_series,
    tree_models as tree_models,
    universe as universe,
)


__all__ = [
    "RESEARCH_REGISTRY",
    "Artifact",
    "MemoryContext",
    "ResearchRegistry",
    "ToolContext",
    "ToolError",
    "ToolRequest",
    "ToolResult",
]
