"""Scoped Data and Tool agents. Only registered L2 tools receive data permissions."""

from __future__ import annotations

from dataclasses import dataclass
import re

from pydantic import Field, JsonValue

from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .coding import CodeAgent
from .design import Design, Strategy, Task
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

    @staticmethod
    def _resolve(job: Assignment, request: ToolRequest) -> ToolResult:
        """Reuse a matching authorized table, including the original stock selection.

        Args:
            job: Current conversation and task grant.
            request: Full set of requested data parameters.

        Returns:
            A freshly bound reference, or a new L2 result when parameters changed.
        """
        prior = (job.snapshot or {}).get(request.tool)
        if not prior or prior["provenance"]["parameters"] != request.inputs:
            return RESEARCH_REGISTRY.invoke(request, job.context)
        result = ToolResult.model_validate(prior)
        result.provenance.update(reused_from=result.run_id, reused_task=result.task_id)
        result.run_id = job.run_id
        result.task_id = job.task_id
        if request.tool == "prepare_dataset":
            result.summary = "复用本对话已冻结的同口径行情"
        for ref in result.artifacts:
            job.context.refs[ref.id] = ref.model_dump()
        return result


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
            sample = self._resolve(job, selection)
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
        prepared = self._resolve(job, job.request("prepare_dataset", params))
        if prepared.error:
            return [*results, prepared]
        request = job.request("inspect_dataset", {"dataset_id": job.reference("prices")})
        return [*results, prepared, RESEARCH_REGISTRY.invoke(request, job.context)]


def _strategy_hint(task: Task) -> Strategy | None:
    """Read an explicit strategy or a single unambiguous legacy goal.

    Args:
        task: One planner node. Older plans only have a textual goal.

    Returns:
        A single strategy, or None for shared or unspecified goals.
    """
    if task.strategy:
        return task.strategy
    moving_average = bool(re.search(r"均线|moving_average_cross|\bMA\b", task.goal, re.I))
    momentum = bool(re.search(r"动量|momentum", task.goal, re.I))
    if moving_average != momentum:
        return "moving_average_cross" if moving_average else "momentum"
    if not moving_average and re.search("买入持有策略|buy_and_hold", task.goal):
        return "buy_and_hold"
    return None


def _strategies(job: Assignment, compare: bool = False) -> list[dict]:
    """Resolve the signals tested by this particular branch of the graph.

    Args:
        job: Validated design, selected node and original question.
        compare: A composed tool call requests the full strategy comparison.

    Returns:
        One signal for a named task or the full set for a shared comparison.
    """
    scope = job.design.scope
    task = job.task
    peers = [node for node in job.design.tasks if node.industry == task.industry]
    windows = [variant.model_dump() for variant in scope.variants] or [{"fast": 20, "slow": 120}]
    momentum = {"strategy": "momentum", "parameters": {"lookback": scope.lookback}}
    averages = [{"strategy": "moving_average_cross", "parameters": item} for item in windows]
    backtests = [node for node in peers if node.objective == "backtest"]
    parents = [node for node in backtests if node.id in task.parents]
    parent = parents[0] if len(parents) == 1 else None
    chosen = _strategy_hint(task) or (_strategy_hint(parent) if parent else None)
    named = {_strategy_hint(node) for node in backtests}
    both = "动量" in job.question and "均线" in job.question
    comparing = any(node.objective == "comparison" for node in peers)
    shared_test = task.objective in {"costs", "stress"} and not chosen
    siblings = [node for node in peers if node.objective == task.objective]
    if not chosen and len(siblings) > 1 and task.objective in {"backtest", "costs", "stress"}:
        raise ValueError(f"{task.id} 缺少明确策略，无法区分同级任务")
    if compare or task.objective == "comparison" or (
        shared_test and (comparing or both or len(backtests) > 1 or len(windows) > 1)
    ):
        if len(averages) == 1 or both or "momentum" in named:
            return [*averages, momentum]
        return averages

    strategy = chosen or scope.strategy
    if strategy == "momentum":
        return [momentum]
    if strategy == "buy_and_hold":
        return [{"strategy": strategy, "parameters": {}}]

    goal = task.goal + (" " + parent.goal if parent else "")
    pairs = re.findall(r"(\d+)\s*[/／]\s*(\d+)", goal)
    if len(windows) > 1 and pairs:
        specified = {(int(fast), int(slow)) for fast, slow in pairs}
        selected = [item for item in windows if (item["fast"], item["slow"]) in specified]
        if selected:
            return [{"strategy": strategy, "parameters": item} for item in selected]
    return [averages[0]]


def _strategy_inputs(job: Assignment, step: Step) -> dict:
    """Bind the validated branch to an L2 request and apply common execution assumptions.

    Args:
        job: Scoped assignment with decimal fee rates.
        step: Current tool call with optional per-signal overrides.

    Returns:
        Method inputs without the authorized dataset reference.
    """
    scope = job.design.scope
    execution = scope.model_dump(
        include={"rebalance", "commission", "slippage", "sell_tax", "max_weight"},
    )
    params = {"execution": execution}
    if scope.oos_start:
        params["oos_start"] = scope.oos_start
    if step.tool == "compare_strategies":
        return {**params, "strategies": _strategies(job, compare=True)}
    if "strategy" not in step.inputs:
        params.update(_strategies(job)[0])
    if step.tool == "parameter_sensitivity" and len(scope.variants) > 1:
        params["variants"] = [item.model_dump() for item in scope.variants]
    if step.tool in {"transaction_cost_test", "evaluate_strategy", "stress_test"}:
        params["cost_multipliers"] = scope.cost_multipliers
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
        params.update(_strategy_inputs(job, step))
    elif tool in {"analyze_factor", "compare_factors"}:
        params.update(lookback=scope.lookback, groups=scope.groups)
        if tool == "compare_factors" and (scope.horizons or scope.include_composite):
            params["horizons"] = scope.horizons or [scope.horizon]
            params["include_composite"] = scope.include_composite
        else:
            params["horizon"] = scope.horizon
        if tool == "analyze_factor":
            params["factor"] = scope.factor
    elif tool in {"optimize_portfolio", "evaluate_allocation"}:
        params["max_weight"] = scope.max_weight
        if tool == "evaluate_allocation":
            params["oos_start"] = scope.oos_start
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
        if direct == "analyze_risk" and "归因" in job.task.goal and "归因" in job.question:
            direct = "risk_attribution"
        catalog = {
            item["name"]: item for item in RESEARCH_REGISTRY.catalog()
            if item["category"] != "data"
        }
        # A custom event definition does not grant a market-wide ST study.
        if job.task.objective == "custom" and not re.search(
            r"摘帽|戴帽|\bST\b", job.question, re.I
        ):
            catalog.pop("event_study", None)
        if job.task.custom_predictor:
            # train_predictor cannot be configured with an alternative estimator.
            catalog.pop("train_predictor", None)
        if direct in catalog:
            if direct in {"backtest_strategy", "transaction_cost_test", "stress_test"}:
                return [Step(tool=direct, inputs=spec) for spec in _strategies(job)]
            scope = job.design.scope
            if direct == "optimize_portfolio" and scope.oos_start:
                return [Step(tool="evaluate_allocation")]
            if direct == "train_predictor":
                steps = []
                for horizon in scope.horizons or [scope.horizon]:
                    steps.append(Step(tool=direct, inputs={"horizon": horizon}))
                    steps.append(Step(tool="evaluate_predictor"))
                return steps
            if direct == "analyze_factor" and scope.horizons:
                return [
                    Step(tool=direct, inputs={"horizon": horizon})
                    for horizon in scope.horizons
                ]
            return [Step(tool=direct)]
        composition = self.model.decide(
            "Tool",
            "优先选一个完全匹配的高级工具，其次组合多步。无法完整满足时返回空 steps 转交 Code。"
            "inputs 仅填方法参数，系统自动绑定数据与日期，不得填写 dataset_id、artifact_id、"
            "universe、start、end。不得以近似方法替代指定算法。",
            {
                "goal": job.task.goal,
                "question": job.question,
                "required_predictor": job.task.custom_predictor,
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
        # Only an explicit empty proposal authorizes delegation to the Code Agent.
        if composition is None:
            if job.task.custom_predictor:
                raise ValueError(
                    f"无法为指定模型「{job.task.custom_predictor}」选择工具。"
                    "内置预测仅支持逻辑回归，请检查在线模型配置后重试。"
                )
            raise ValueError("工具选择未获得有效模型决策，不能转交代码执行")
        if any(step.tool not in catalog for step in composition.steps):
            raise ValueError("工具选择超出当前研究范围，请重新规划")
        return composition.steps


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
                "required_predictor": job.task.custom_predictor,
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
                inputs = result.provenance["parameters"]
                windows = inputs.get("parameters", {})
                label = "买入持有"
                if inputs["strategy"] == "momentum":
                    label = f"{windows['lookback']} 日动量"
                if inputs["strategy"] == "moving_average_cross":
                    label = f"{windows['fast']}/{windows['slow']} 双均线"
                result.summary = f"{label} · {result.summary}"
            if step.tool == "evaluate_predictor" and results and not result.error:
                training = results[-1]
                if training.tool == "train_predictor":
                    horizon = training.provenance["parameters"]["horizon"]
                    result.provenance["horizon"] = horizon
                    result.summary = f"{horizon} 日 · {result.summary}"
            results.append(result)
            if result.error:
                break
        return results
