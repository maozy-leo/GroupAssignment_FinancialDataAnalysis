"""Scoped Data and Tool agents. Only registered L2 tools receive data permissions."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field, JsonValue

from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .coding import CodeAgent
from .design import Design, Scope, Task
from .model import Model


DIRECT = {
    "performance": "analyze_stock",
    "market": "analyze_market",
    "backtest": "backtest_strategy",
    "comparison": "compare_strategies",
    "robustness": "evaluate_strategy",
    "costs": "transaction_cost_test",
    "sensitivity": "parameter_sensitivity",
    "stress": "stress_test",
    "factor": "analyze_factor",
    "factors": "compare_factors",
    "portfolio": "analyze_portfolio",
    "allocation": "optimize_portfolio",
    "risk": "analyze_risk",
    "attribution": "risk_attribution",
    "prediction": "train_predictor",
    "event": "event_study",
    "did": "estimate_did",
}


class Step(StrictModel):
    """A single approved L2 operation with optional overrides."""

    tool: str
    inputs: dict[str, JsonValue] = Field(default_factory=dict)


class Composition(StrictModel):
    """One direct tool, a small composition, or an explicit delegation to Code."""

    steps: list[Step] = Field(max_length=6)


@dataclass
class Assignment:
    """One scheduler grant. Full tables never cross an agent boundary."""

    run_id: str
    task_id: str
    task: Task
    question: str
    design: Design
    context: ArtifactContext
    snapshot: dict | None = None


    def reference(self, kind: str) -> str:
        """Resolve a dependency by its declared kind.

        Args:
            kind: Required artifact type.

        Returns:
            The latest matching authorized identifier.
        """
        for ref in reversed(list(self.context.refs.values())):
            if ref["type"] == kind:
                return ref["id"]
        raise ValueError(f"缺少必需的上游产物 {kind}")


    def request(self, tool: str, inputs: dict) -> ToolRequest:
        """Bind the scheduler's identity to a typed tool call.

        Args:
            tool: Registered operation or the Code Agent entry point.
            inputs: Method parameters and granted references.

        Returns:
            Request with this run's actual task ID.
        """
        return ToolRequest(
            tool=tool,
            run_id=self.run_id,
            task_id=self.task_id,
            inputs=inputs,
        )


class DataAgent:
    """Own market selection and warmup, granting only a frozen slice to consumers."""

    def run(self, job: Assignment) -> list[ToolResult]:
        """Prepare and inspect data through the data-only L2 surface.

        Args:
            job: Validated goals and current scope.

        Returns:
            Preparation and inspection summaries with a shared dataset ID.
        """
        scope = job.design.scope
        if job.task.objective == "coverage":
            return [RESEARCH_REGISTRY.invoke(job.request("inspect_dataset", {}), job.context)]
        objectives = {task.objective for task in job.design.tasks}
        warmup = max([scope.lookback + 1, 120, *(item.slow for item in scope.variants)])
        if objectives.intersection({"prediction", "custom", "robustness", "sensitivity"}):
            warmup = max(warmup, 300)
        results = []
        universe = scope.universe
        if job.task.industry:
            selection = job.request("select_industry", {
                "industry": job.task.industry,
                "start": scope.start,
                "size": scope.sample_size,
            })
            sample = RESEARCH_REGISTRY.invoke(selection, job.context)
            if sample.error:
                return [sample]
            results.append(sample)
            universe = sample.provenance["universe"]
        params = {
            "universe": universe,
            "start": scope.start,
            "end": scope.end,
            "warmup": warmup,
            "include_fundamentals": "custom" in objectives,
        }
        prior = job.snapshot
        if prior and prior["provenance"]["parameters"] == params:
            prepared = ToolResult.model_validate(prior)
            prepared.provenance = {
                **prepared.provenance,
                "reused_from": prepared.run_id,
                "reused_task": prepared.task_id,
            }
            prepared.run_id = job.run_id
            prepared.task_id = job.task_id
            prepared.summary = "复用本对话已冻结的同口径行情"
            for ref in prepared.artifacts:
                job.context.refs[ref.id] = ref.model_dump()
        else:
            prepared = RESEARCH_REGISTRY.invoke(job.request("prepare_dataset", params), job.context)
        if prepared.error:
            return [*results, prepared]
        request = job.request("inspect_dataset", {"dataset_id": job.reference("prices")})
        return [*results, prepared, RESEARCH_REGISTRY.invoke(request, job.context)]


def _strategy_inputs(scope: Scope, tool: str) -> dict:
    """Translate common research assumptions to the strategy protocol.

    Args:
        scope: Settings with fees expressed in decimal rates.
        tool: Specific registered strategy study.

    Returns:
        Tool-specific configuration without an input data reference.
    """
    execution = scope.model_dump(include={"rebalance", "commission", "slippage", "sell_tax"})
    windows = [variant.model_dump() for variant in scope.variants] or [{"fast": 20, "slow": 120}]
    momentum = {"strategy": "momentum", "parameters": {"lookback": scope.lookback}}
    averages = [{"strategy": "moving_average_cross", "parameters": item} for item in windows]
    if tool == "compare_strategies":
        variants = averages if len(averages) > 1 else [averages[0], momentum]
        return {"strategies": variants, "execution": execution}
    params = {"strategy": scope.strategy, "execution": execution}
    if scope.strategy == "moving_average_cross":
        params.update(averages[0])
    if scope.strategy == "momentum":
        params.update(momentum)
    if tool == "parameter_sensitivity" and len(windows) > 1:
        params["variants"] = windows
    return params


def _inputs(job: Assignment, step: Step) -> dict:
    """Bind all references from the current DAG and protect its evaluation range.

    Args:
        job: Scoped assignment.
        step: Direct operation or one step of a composition.

    Returns:
        Concrete parameters to validate against the registered schema.
    """
    scope = job.design.scope
    tool = step.tool
    if tool == "event_study":
        return scope.model_dump(include={"start", "end", "direction", "window"})
    references = {
        "plot_equity": "equity_curve",
        "plot_factor_analysis": "factor_daily",
        "evaluate_predictor": "predictions",
    }
    if tool in references:
        return {"artifact_id": job.reference(references[tool])}
    params = {}
    if tool in {
        "backtest_strategy", "compare_strategies", "transaction_cost_test", "stress_test",
        "parameter_sensitivity", "evaluate_strategy", "compare_benchmark", "walk_forward_test",
    }:
        params.update(_strategy_inputs(scope, tool))
    elif tool in {"analyze_factor", "compare_factors"}:
        params.update(lookback=scope.lookback, horizon=scope.horizon)
        if tool == "analyze_factor":
            params["factor"] = scope.factor
    elif tool == "train_predictor":
        params["horizon"] = scope.horizon
    elif tool == "estimate_did":
        params.update(scope.model_dump(include={"treated_symbols", "intervention_date"}))
    protected = {"universe", "start", "end", "dataset_id", "artifact_id"}
    if protected.intersection(step.inputs):
        raise ValueError("参数覆盖了已冻结的研究样本")
    return {**params, **step.inputs, "dataset_id": job.reference("prices")}


class ToolAgent:
    """Match capabilities, compose registered tools, then delegate unmet questions."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.coder = CodeAgent(model)


    def select(self, job: Assignment) -> list[Step]:
        """Prefer a directly registered capability over generated code.

        Args:
            job: A methodological objective, never a raw database query.

        Returns:
            Ordered L2 calls. An empty list delegates to Code Agent.
        """
        direct = DIRECT.get(job.task.objective)
        catalog = {
            item["name"]: item for item in RESEARCH_REGISTRY.catalog()
            if item["category"] != "data"
        }
        if direct in catalog:
            comparing = any(node.objective == "comparison" for node in job.design.tasks)
            if direct in {"transaction_cost_test", "stress_test"} and comparing:
                comparison = _strategy_inputs(job.design.scope, "compare_strategies")
                return [Step(tool=direct, inputs=spec) for spec in comparison["strategies"]]
            steps = [Step(tool=direct)]
            if direct == "train_predictor":
                steps.append(Step(tool="evaluate_predictor"))
            return steps
        composition = self.model.decide(
            "Tool",
            "优先选一个完全匹配的高级工具，其次组合多步。无法完整满足时返回空 steps 转交 Code。"
            "inputs 仅填方法参数，数据与日期由系统绑定。不得以近似方法替代指定算法。",
            {
                "goal": job.task.goal,
                "question": job.question,
                "scope": job.design.scope.model_dump(),
                "tools": [
                    {
                        "name": spec["name"],
                        "description": spec["description"],
                        "capabilities": spec["capabilities"],
                        "inputs": list(spec["input_schema"]["properties"]),
                        "artifacts": spec["artifacts"],
                    }
                    for spec in catalog.values()
                ],
            },
            Composition,
        )
        if composition and all(step.tool in catalog for step in composition.steps):
            return composition.steps
        return []


    def run(self, job: Assignment) -> list[ToolResult]:
        """Execute a checked sequence and retain references between calls.

        Args:
            job: Scoped research task.

        Returns:
            Structured evidence, including failures that stop the sequence.
        """
        steps = self.select(job)
        if not steps:
            request = job.request("execute_python", {
                "goal": job.task.goal,
                "question": job.question,
                "scope": job.design.scope.model_dump(),
                "dataset_id": job.reference("prices"),
            })
            return [self.coder.run(request, job.context)]

        results = []
        for step in steps:
            request = job.request(step.tool, _inputs(job, step))
            result = RESEARCH_REGISTRY.invoke(request, job.context)
            if result.error and result.error.code == "INVALID_INPUT" and step.inputs:
                replacement = self.model.decide(
                    "Tool",
                    "根据输入协议修复当前调用一次。禁止更改研究目标、数据、股票池和日期。"
                    "只填必要的方法参数，保留工具名称。",
                    {
                        "task": job.task.model_dump(),
                        "step": step.model_dump(),
                        "error": result.error.model_dump(),
                        "schema": RESEARCH_REGISTRY[step.tool].model.model_json_schema(),
                    },
                    Step,
                )
                if replacement and replacement.tool == step.tool:
                    retry = job.request(step.tool, _inputs(job, replacement))
                    diagnostic = result.error.model_dump()
                    result = RESEARCH_REGISTRY.invoke(retry, job.context)
                    result.provenance["repaired_input"] = diagnostic
                    request = retry
            if step.tool in {"transaction_cost_test", "stress_test"} and not result.error:
                inputs = request.inputs
                windows = inputs.get("parameters", {})
                label = "买入持有"
                if inputs["strategy"] == "momentum":
                    label = f"{windows['lookback']} 日动量"
                if inputs["strategy"] == "moving_average_cross":
                    label = f"{windows['fast']}/{windows['slow']} 双均线"
                result.summary = f"{label} · {result.summary}"
            results.append(result)
            if result.error:
                break
        return results
