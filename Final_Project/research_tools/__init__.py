"""L2 research tools and compatibility exports for historical form requests."""

from .catalog import REGISTRY, compile_plan
from .contracts import Invocation, Node, Plan, Tables, Variant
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
from . import analysis as analysis, datasets as datasets, strategies as strategies
from . import allocation as allocation
from . import universe as universe


__all__ = [
    "RESEARCH_REGISTRY",
    "Artifact",
    "MemoryContext",
    "ResearchRegistry",
    "ToolContext",
    "ToolError",
    "ToolRequest",
    "ToolResult",
    "REGISTRY",
    "Invocation",
    "Node",
    "Plan",
    "Tables",
    "Variant",
    "compile_plan",
]
