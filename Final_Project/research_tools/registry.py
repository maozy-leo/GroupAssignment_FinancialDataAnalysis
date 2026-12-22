"""Versioned L2 tool contracts, capability discovery and artifact publication."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
import logging
from time import monotonic
from typing import Annotated, Callable, Literal, Protocol, Self, get_type_hints

import pandas as pd
from pydantic import Field, JsonValue, ValidationError, model_validator

from .contracts import StrictModel, Tables


Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_:.\-]{1,128}$")]
Scalar = int | float | str | bool | None
VERSION = "1.0.0"
LOGGER = logging.getLogger(__name__)


class ToolContext(Protocol):
    """An invocation's storage authority, supplied by its owning conversation."""

    def read_table(self, artifact_id: str) -> pd.DataFrame:
        """Read a verified, authorized artifact as [observations, fields]."""
        ...


    def save_table(self, name: str, frame: pd.DataFrame) -> str:
        """Persist a named [observations, fields] table and return its opaque ID."""
        ...


    def save_image(self, name: str, content: bytes) -> str:
        """Persist a named PNG and return its opaque ID."""
        ...


class MemoryContext:
    """Ephemeral storage for an isolated worker or a single notebook session.

    Reference IDs are local to this instance. Persistent studies should use
    the host's scoped artifact storage instead.
    """

    def __init__(self, prices: pd.DataFrame | None = None) -> None:
        """Optionally bind a read-only market slice as dataset_id='prices'.

        Args:
            prices: Frozen [stock days, fields] with the is_evaluation marker,
                or None for workflows that start with a non-price artifact.

        Returns:
            None. Results remain in this process until explicitly exported.
        """
        self._tables: dict[str, pd.DataFrame] = {}
        if prices is not None:
            if not isinstance(prices, pd.DataFrame) or "is_evaluation" not in prices:
                raise ValueError("prices 必须是含 is_evaluation 的行情快照")
            self._tables["prices"] = prices.copy()
        self.images: dict[str, bytes] = {}


    def read_table(self, artifact_id: str) -> pd.DataFrame:
        """Read a private copy of a local table.

        Args:
            artifact_id: The input ID or a table ID returned by this context.

        Returns:
            An independent DataFrame [records, fields].
        """
        if artifact_id not in self._tables:
            raise ValueError(f"当前执行环境不存在表 {artifact_id}")
        return self._tables[artifact_id].copy()


    def save_table(self, name: str, frame: pd.DataFrame) -> str:
        """Keep a separate local copy of a tool's tabular evidence.

        Args:
            name: Semantic table type.
            frame: Output table [records, fields].

        Returns:
            A new context-local ID, even for a repeated study.
        """
        key = f"{name}_{len(self._tables)}"
        self._tables[key] = frame.copy()
        return key


    def save_image(self, name: str, content: bytes) -> str:
        """Keep a rendered figure in this process.

        Args:
            name: Semantic chart type.
            content: Validated PNG bytes.

        Returns:
            A context-local ID accepted by the images mapping.
        """
        key = f"{name}_{len(self.images)}"
        self.images[key] = content
        return key


class ToolRequest(StrictModel):
    """A portable invocation. Only references and validated JSON cross the boundary."""

    tool: Identifier
    version: str = VERSION
    run_id: Identifier
    task_id: Identifier
    inputs: dict[str, JsonValue] = Field(default_factory=dict)


class Artifact(StrictModel):
    """An opaque reference. Never expose filesystem paths to the model."""

    id: Identifier
    type: Identifier
    format: Literal["parquet", "png", "py", "txt", "json", "csv"]


class ToolError(StrictModel):
    """Machine-readable recovery guidance for a failed attempt."""

    code: str
    message: str
    retryable: bool = False
    details: dict[str, JsonValue] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)


class ToolResult(StrictModel):
    """Shared wire response for all research tools."""

    status: Literal["success", "failed"]
    tool: Identifier
    version: str
    run_id: Identifier
    task_id: Identifier
    summary: str
    metrics: dict[str, Scalar] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: dict[str, JsonValue] = Field(default_factory=dict)
    error: ToolError | None = None


    @model_validator(mode="after")
    def check_error(self) -> Self:
        """Require a diagnostic exactly when the tool failed."""
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("failed 必须包含 error，success 不能包含 error")
        return self


class ToolFailure(Exception):
    """Expected diagnostic, including structured information for the planner."""

    def __init__(self, error: ToolError) -> None:
        super().__init__(error.message)
        self.error = error


def require_samples(available: int, required: int, unit: str) -> None:
    """Reject undersized samples with precise recovery information.

    Args:
        available: Observed count.
        required: Minimum needed for the current calculation.
        unit: Label of the observation unit, e.g. trading days.

    Returns:
        None. Raises ToolFailure on insufficient coverage.
    """
    if available < required:
        raise ToolFailure(ToolError(
            code="INSUFFICIENT_DATA",
            message=f"{unit}不足，至少需要 {required}，实际 {available}",
            retryable=True,
            details={"required": required, "available": available, "unit": unit},
            suggestions=["extend_date_range", "increase_warmup", "reduce_window"],
        ))


@dataclass
class Experiment:
    """Private materialization for one call. Publish only after all stages validate."""

    context: ToolContext
    deadline: float
    metrics: dict[str, Scalar] = field(default_factory=dict)
    tables: Tables = field(default_factory=dict)
    images: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, JsonValue] = field(default_factory=dict)


    def check_deadline(self) -> None:
        """Enforce a cooperative deadline between expensive, trusted L1 calls."""
        if monotonic() > self.deadline:
            raise ToolFailure(ToolError(
                code="TIMEOUT",
                message="工具执行超过时间预算",
                retryable=True,
                suggestions=["reduce_universe", "reduce_variants"],
            ))


    def read(self, artifact_id: str, columns: set[str]) -> pd.DataFrame:
        """Resolve a typed input from the authorized context.

        Args:
            artifact_id: Opaque artifact ID in the current conversation.
            columns: Required field names, possibly empty for inspection.

        Returns:
            Verified table [observations, fields] with all requested columns.
        """
        frame = self.context.read_table(artifact_id)
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"产物缺少列 {sorted(missing)}，请核对输入类型")
        return frame


    def collect(self, tables: Tables) -> None:
        """Accept L1 output and lift scalar metrics into the model-visible summary.

        Args:
            tables: Named [observations, fields] tables and one metrics row.

        Returns:
            None. Retains the detailed evidence in the execution layer.
        """
        if len(tables["metrics"]) != 1:
            raise ValueError("metrics 必须恰有一行")
        self.metrics.update(tables["metrics"].to_dict("records")[0])
        self.tables.update(tables)


    def publish(self) -> list[Artifact]:
        """Materialize checked evidence through the authorized artifact store.

        Returns:
            Typed references to all output tables and images.
        """
        self.check_deadline()
        references: list[Artifact] = []
        for name, frame in self.tables.items():
            artifact_id = self.context.save_table(name, frame)
            if name == "prices":
                self.provenance["dataset_id"] = artifact_id
            references.append(Artifact(id=artifact_id, type=name, format="parquet"))

        for name, content in self.images.items():
            if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"{name} 未生成有效 PNG")
            artifact_id = self.context.save_image(name, content)
            references.append(Artifact(id=artifact_id, type=name, format="png"))
        return references


Handler = Callable[..., str]


@dataclass(frozen=True)
class ResearchTool:
    """Static L2 manifest paired with a validated Python handler."""

    handler: Handler
    model: type[StrictModel]
    category: str
    capabilities: tuple[str, ...]
    data_requirements: tuple[str, ...]
    artifacts: tuple[str, ...]
    components: tuple[str, ...]
    timeout_seconds: int
    version: str = VERSION


    @cached_property
    def _manifest(self) -> dict:
        """Return JSON metadata with complete schemas for discovery adapters."""
        outputs = list(self.artifacts)
        if {"dataset_id", "universe"} <= self.model.model_fields.keys():
            outputs.append("prices")
        return {
            "name": self.handler.__name__,
            "version": self.version,
            "category": self.category,
            "description": self.handler.__doc__.splitlines()[0],
            "capabilities": list(self.capabilities),
            "input_schema": self.model.model_json_schema(),
            "output_schema": ToolResult.model_json_schema(),
            "data_requirements": list(self.data_requirements),
            "execution": {
                "timeout_seconds": self.timeout_seconds,
                "cacheable": True,
                "deterministic": True,
                "read_only": True,
            },
            "artifacts": outputs,
            "components": list(self.components),
            "kind": "composite" if self.components else "atomic",
            "maturity": "stable",
        }


    def describe(self) -> dict:
        """Return a mutable copy of the manifest without rebuilding JSON schemas."""
        return deepcopy(self._manifest)


class ResearchRegistry:
    """Register approved functions only. User parameters never select Python imports."""

    def __init__(self) -> None:
        self._tools: dict[str, ResearchTool] = {}


    def register(
        self,
        category: str,
        artifacts: tuple[str, ...],
        *,
        requires: tuple[str, ...] = ("prices", "trading_calendar"),
        capabilities: tuple[str, ...] = (),
        components: tuple[str, ...] = (),
        timeout_seconds: int = 120,
    ) -> Callable[[Handler], Handler]:
        """Bind a documented handler and infer its exact Pydantic input model.

        Args:
            category: Research area for capability matching.
            artifacts: Possible output types, excluding automatically saved prices.
            requires: Input data families.
            capabilities: Additional searchable capabilities.
            components: Atomic dependencies of a composite study.
            timeout_seconds: Cooperative execution budget in seconds.

        Returns:
            Registration decorator for handlers taking (params, experiment).
        """
        def register_handler(handler: Handler) -> Handler:
            name = handler.__name__
            if name in self._tools:
                raise ValueError(f"重复注册研究工具 {name}")
            model = get_type_hints(handler)["params"]
            if not issubclass(model, StrictModel) or not handler.__doc__:
                raise TypeError(f"{name} 必须具有严格的输入模型和工具说明")
            self._tools[name] = ResearchTool(
                handler=handler,
                model=model,
                category=category,
                capabilities=(name, *capabilities),
                data_requirements=requires,
                artifacts=artifacts,
                components=components,
                timeout_seconds=timeout_seconds,
            )
            return handler

        return register_handler


    def __getitem__(self, name: str) -> ResearchTool:
        if name not in self._tools:
            raise ToolFailure(ToolError(
                code="UNKNOWN_TOOL",
                message=f"未注册研究工具 {name}",
                suggestions=["search_catalog", "delegate_to_code_agent"],
            ))
        return self._tools[name]


    def catalog(self) -> list[dict]:
        """Return the current manifests without any runtime data or credentials."""
        return [tool.describe() for tool in self._tools.values()]


    def invoke(self, request: ToolRequest, context: ToolContext) -> ToolResult:
        """Validate, run and publish a scoped L2 invocation.

        Args:
            request: Typed routing envelope and JSON parameters.
            context: Storage authority scoped to the current conversation.

        Returns:
            A JSON-safe result with references or a structured diagnostic.
        """
        identity = request.model_dump(exclude={"inputs"})
        trace = {
            "tool_name": request.tool,
            "task_id": request.task_id,
            "run_id": request.run_id,
            "strategy": request.inputs.get("strategy"),
        }
        LOGGER.info("Starting %s", request.tool, extra=trace)
        try:
            tool = self[request.tool]
            if request.version != tool.version:
                raise ToolFailure(ToolError(
                    code="VERSION_MISMATCH",
                    message=f"{request.tool} 版本应为 {tool.version}，收到 {request.version}",
                    details={"supported": tool.version},
                ))

            params = tool.model.model_validate(request.inputs)
            call = Experiment(context, monotonic() + tool.timeout_seconds)
            call.provenance.update({
                "engine_version": tool.version,
                "parameters": params.model_dump(mode="json"),
                "components": list(tool.components),
            })
            summary = tool.handler(params, call)
            metrics = {
                name: None if pd.isna(value) else value
                for name, value in call.metrics.items()
            }
            result = ToolResult(
                **identity,
                status="success",
                summary=summary,
                metrics=metrics,
                artifacts=call.publish(),
                warnings=call.warnings,
                provenance=call.provenance,
            )
            LOGGER.info("Completed %s", request.tool, extra={**trace, "succeeded": True})
            return result
        except ToolFailure as failure:
            error = failure.error
        except ValidationError as failure:
            issue = failure.errors()[0]
            error = ToolError(
                code="INVALID_INPUT",
                message=f"{'.'.join(map(str, issue['loc'])) or 'inputs'} · {issue['msg']}",
                details={"location": list(issue["loc"]), "type": issue["type"]},
                suggestions=["check_input_schema"],
            )
        except (FileNotFoundError, PermissionError) as failure:
            error = ToolError(code="DATA_UNAVAILABLE", message=str(failure))
        except ValueError as failure:
            error = ToolError(
                code="INVALID_DATA",
                message=str(failure),
                suggestions=["inspect_dataset", "check_parameters"],
            )
        except Exception as failure:
            # Do not expose local stack traces, SQL or paths via the model protocol.
            LOGGER.exception("L2 handler failed: %s", request.tool)
            error = ToolError(
                code="EXECUTION_ERROR",
                message=f"工具执行异常 · {type(failure).__name__}",
            )
        LOGGER.info("Failed %s", request.tool, extra={**trace, "succeeded": False})
        return ToolResult(
            **identity,
            status="failed",
            summary=error.message,
            error=error,
        )


RESEARCH_REGISTRY = ResearchRegistry()
