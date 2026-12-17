"""Scoped Data and Tool agents. Only registered L2 tools receive data permissions."""

from __future__ import annotations

from dataclasses import dataclass
import re

from research_tools import RESEARCH_REGISTRY, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from research_tools.strategies import Strategy
from workspace.artifacts import ArtifactContext

from .coding import CodeAgent
from .design import Design, Scope, Step, Task
from .event_plans import EVENT_INPUTS, EVENT_LABELS, POOL_LABELS, event_steps
from .market_plans import ALLOCATIONS, MARKET_METHODS, TIME_SERIES
from .model import Model


OFFLINE_TOOLS = {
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
    "limits": "price_limits",
    "benchmark": "build_benchmark",
    "quality": "data_quality_report",
    "asof": "asof_lookup",
    "did": "estimate_did",
}

# Panel column aliases are meaningful only for prebuilt panels. This planner
# supplies frozen market quotes and the registry builds the panel internally.
HOST_INPUTS = {
    "execution", "parameters", "dataset_id", "artifact_id", "outcome", "treated", "post",
}


def _automatic(tool: str) -> set[str]:
    """Keep local model windows separate from the shared event-study window."""
    fields = (Scope.model_fields.keys() - {"factor", "strategy"}) | HOST_INPUTS
    if tool in TIME_SERIES:
        fields.discard("window")
    return fields


class Routing(StrictModel):
    """One explicit composition per experiment, keyed by the Planner's task ID."""

    routes: dict[str, list[Step]]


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
        if objectives.intersection({"prediction", "custom", "robustness", "sensitivity", "study", "asof"}):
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
            # Replanning can switch from a registered method to a custom diagnostic.
            # Freeze the same columns on both routes to preserve snapshot identity.
            "include_fundamentals": bool(objectives & {"custom", "study", "benchmark", "asof"}),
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


def _strategies(job: Assignment) -> list[dict]:
    """Resolve the signals for an offline branch without an explicit tool route.

    Args:
        job: Validated design, selected node and original question.

    Returns:
        One signal for a named task or the full set for a shared comparison.
    """
    scope = job.design.scope
    task = job.task
    peers = [node for node in job.design.tasks if node.industry == task.industry]
    averages = _signal_specs(scope, ["moving_average_cross"])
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
    if task.objective == "comparison" or (
        shared_test and (comparing or both or len(backtests) > 1 or len(averages) > 1)
    ):
        if len(averages) == 1 or both or "momentum" in named:
            return averages + _signal_specs(scope, ["momentum"])
        return averages

    strategy = chosen or scope.strategy
    if strategy != "moving_average_cross":
        return _signal_specs(scope, [strategy])

    goal = task.goal + (" " + parent.goal if parent else "")
    pairs = re.findall(r"(\d+)\s*[/／]\s*(\d+)", goal)
    if len(averages) > 1 and pairs:
        specified = {(int(fast), int(slow)) for fast, slow in pairs}
        selected = [
            spec for spec in averages
            if (spec["parameters"]["fast"], spec["parameters"]["slow"]) in specified
        ]
        if selected:
            return selected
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
    if "strategies" in step.inputs:
        return params
    if step.tool == "compare_strategies":
        return {**params, "strategies": _strategies(job)}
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
        return {**scope.model_dump(include={"start", "end", "direction", "window"}), **step.inputs}
    if tool == "detect_events":
        return {**step.inputs, "start": scope.start, "end": scope.end}
    if tool in EVENT_INPUTS:
        params = {**step.inputs, "artifact_id": job.reference(EVENT_INPUTS[tool])}
        if tool in {"matched_event_study", "estimate_matched_did"}:
            params["end"] = scope.end
        return params
    references = {
        "plot_equity": "equity_curve",
        "plot_factor_analysis": "factor_daily",
        "evaluate_predictor": "predictions",
    }
    if tool in references:
        return {"artifact_id": job.reference(references[tool])}
    params = {}
    if tool == "asof_lookup":
        params.update(start=scope.start, end=scope.end)
    if tool in {
        "backtest_strategy", "compare_strategies", "transaction_cost_test", "stress_test",
        "parameter_sensitivity", "evaluate_strategy", "compare_benchmark", "walk_forward_test",
    }:
        params.update(_strategy_inputs(job, step))
    elif tool in {"analyze_factor", "compare_factors"}:
        params.update(lookback=scope.lookback, groups=scope.groups)
        if tool == "analyze_factor":
            params["factor"] = scope.factor
        elif scope.horizons or scope.include_composite:
            params["horizons"] = scope.horizons or [scope.horizon]
            params["include_composite"] = scope.include_composite
        else:
            params["horizon"] = scope.horizon
    elif tool in TIME_SERIES or tool in ALLOCATIONS:
        fields = RESEARCH_REGISTRY[tool].model.model_fields
        if "max_weight" in fields:
            params["max_weight"] = scope.max_weight
        if "lookback" in fields:
            params["lookback"] = scope.lookback
        if "oos_start" in fields:
            if fields["oos_start"].is_required() and not scope.oos_start:
                raise ValueError(f"{tool} 需要指定样本外起始日，例如「样本外从 2024-01-01」")
            params["oos_start"] = scope.oos_start
    elif tool in {"optimize_portfolio", "evaluate_allocation"}:
        params["max_weight"] = scope.max_weight
        if tool == "evaluate_allocation":
            params["oos_start"] = scope.oos_start
    elif tool == "estimate_did":
        params.update(scope.model_dump(include={"treated_symbols", "intervention_date"}))
    protected = {"universe", "start", "end", "dataset_id", "artifact_id"}
    if protected.intersection(step.inputs):
        raise ValueError("参数覆盖了已冻结的研究样本")
    return {**params, **step.inputs, "dataset_id": job.reference("prices")}


def _signal_specs(scope: Scope, names: list) -> list[dict]:
    """Bind strategy names to the same windows in every comparison arm.

    Args:
        scope: Frozen windows and assumptions.
        names: Signal names from the chosen method.

    Returns:
        Distinct strategy settings including all requested moving average pairs.
    """
    variants = [item.model_dump() for item in scope.variants] or [{"fast": 20, "slow": 120}]
    parameters = {
        "moving_average_cross": variants,
        "momentum": [{"lookback": scope.lookback}],
        "buy_and_hold": [{}],
    }
    specs = []
    for entry in names:
        name = entry.get("strategy", entry.get("type")) if isinstance(entry, dict) else entry
        if not isinstance(name, str) or name not in parameters:
            raise ValueError("请选择已注册的交易信号，其余方法须交给 Code")
        for windows in parameters[name]:
            spec = {"strategy": name, "parameters": windows}
            if spec not in specs:
                specs.append(spec)
    return specs


def _expand_step(scope: Scope, step: Step) -> list[Step]:
    """Bind one capability to the authorized method grid without changing the sample.

    Args:
        scope: Frozen settings shared across experiments.
        step: Tool Agent's proposal for one registered capability.

    Returns:
        Concrete operations, expanding only dimensions unsupported in one L2 call.
    """
    tool = step.tool
    fields = RESEARCH_REGISTRY[tool].model.model_fields
    if {"dataset_id", "artifact_id", "universe", "start", "end"} & step.inputs.keys():
        raise ValueError("工具选择不能修改冻结的行情与产物引用")
    bound = _automatic(tool) | {"strategy", "strategies"}
    inputs = {key: value for key, value in step.inputs.items() if key not in bound}
    if "weights" in fields and isinstance(inputs.get("weights"), list):
        weights = inputs["weights"]
        if not scope.universe or len(weights) != len(scope.universe):
            raise ValueError("权重列表必须与明确指定的证券一一对应")
        inputs["weights"] = dict(zip(scope.universe, weights, strict=True))
    if "strategy" in fields or "strategies" in fields:
        names = step.inputs.get("strategies") or [step.inputs.get("strategy", scope.strategy)]
        if not isinstance(names, list):
            raise ValueError("strategies 应提供交易信号列表")
        specs = _signal_specs(scope, names)
        if "strategies" in fields:
            if len(specs) < 2:
                raise ValueError("比较策略须提供两种交易信号或多组参数")
            return [Step(tool=tool, inputs={**inputs, "strategies": specs})]
        return [Step(tool=tool, inputs={**inputs, **spec}) for spec in specs]

    if "horizon" in fields and "horizons" not in fields:
        expanded = []
        for horizon in scope.horizons or [scope.horizon]:
            expanded.append(Step(tool=tool, inputs={**inputs, "horizon": horizon}))
            if tool == "train_predictor":
                expanded.append(Step(tool="evaluate_predictor"))
        return expanded
    return [Step(tool=tool, inputs=inputs)]


def _expand_route(scope: Scope, route: list[Step]) -> list[Step]:
    """Resolve the same sequence for task comparison and execution.

    Args:
        scope: Frozen research settings, including all requested horizons.
        route: Ordered registered steps, or an empty list for custom code.

    Returns:
        Distinct calls with each training step followed by its own evaluation.
    """
    selected: list[Step] = []
    has_training = any(step.tool == "train_predictor" for step in route)
    for step in route:
        if has_training and step.tool == "evaluate_predictor":
            continue
        if step.tool == "train_predictor" and any(item.tool == step.tool for item in selected):
            continue
        for operation in _expand_step(scope, step):
            # Identical scoring steps consume different prediction artifacts.
            if operation.tool == "evaluate_predictor" or operation not in selected:
                selected.append(operation)
    return selected


def _capability(spec: dict) -> dict:
    """Describe the callable surface after sample and method bindings are applied.

    Args:
        spec: A live registry manifest, including components and schemas.

    Returns:
        Compact method metadata that separates model choices from host inputs.
    """
    fields = spec["input_schema"]["properties"].keys()
    frozen = _automatic(spec["name"])
    options = fields - frozen
    if "strategy" in options:
        options.remove("strategy")
        options.add("strategies")
    outputs = spec["artifacts"]
    description = spec["description"]
    if "comparison_equity" in outputs:
        description += "每组均有累计收益、最大回撤和逐日净值。"
    if "execution" in fields:
        description += "支持多股、日周月调仓和三项费用。"
    if "include_composite" in fields:
        description += "等权合成日截面标准分数，多期限含分组毛收益和 IC 均值 Newey-West t 值。"
    if "predictions" in outputs:
        description += "含训练标签边界隔离、逐折验证、AUC、F1、准确率和多数类基准。"
    if "did_panel" in outputs:
        description += "按日收益，含干预前中点时间安慰剂。"
    details = {}
    if spec["name"] in MARKET_METHODS:
        # Preserve enum choices and nested allocation bounds without exposing
        # the long, host-only quote selection schema to the routing model.
        schema = spec["input_schema"]
        details["parameters"] = {
            key: schema["properties"][key] for key in sorted(options)
        }
        if "$defs" in schema:
            details["definitions"] = schema["$defs"]
    return {
        "name": spec["name"],
        "description": description,
        "capabilities": spec["capabilities"],
        "automatic": sorted(fields & frozen),
        "inputs": sorted(options),
        **details,
        "outputs": [name for name in outputs if name != "prices"],
        "components": spec["components"],
    }


class ToolAgent:
    """Match capabilities, compose registered tools, then delegate unmet questions."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.coder = CodeAgent(model)


    def route(
        self,
        question: str,
        graph: Design,
        current: str,
    ) -> Design:
        """Choose capabilities jointly so shared experiments use consistent methods.

        Args:
            question: User's research constraints.
            graph: Valid method graph before industry replication.
            current: Current stage as selected by the Research Agent.

        Returns:
            Validated graph recording each explicit implementation proposal.
        """
        studies = {node.id: node for node in graph.tasks if node.objective in {"study", "custom"}}
        if not studies:
            return graph
        manifests = RESEARCH_REGISTRY.catalog()
        catalog = {
            item["name"]: item for item in manifests
            if item["category"] != "data"
            and (item["category"] != "event" or item["name"] == "estimate_did")
        }
        context = {
            "question": question,
            "current_experiment": current,
            "scope": graph.scope.model_dump(),
            "experiments": [task.model_dump() for task in studies.values()],
            "upstream": [
                item["description"] for item in manifests
                if item["category"] == "data"
            ],
            "catalog": [_capability(spec) for spec in catalog.values()],
        }
        proposal = self.model.decide(
            "Tool",
            "为 experiments 每个 id 提交一条 routes 映射，值为最多六步的数组，每步填 tool 和 inputs。"
            "只实现当前阶段各实验的 goal，不做后续阶段或其他实验。validation 供 Reviewer 评判，"
            "无需新增额外指标。Data 已执行 upstream，分行业已按期初前一交易日总市值冻结可交易非 ST 样本，"
            "系统把本方案复制到每个行业，工具只计算单个已冻结股票池。"
            "选择最小充分组合，不得为基准实验附加稳健性测试。已含 components 不重复调用，"
            "outputs 中 *_plot 已自动画图。注册工具组合仍无法满足指定方法时，"
            "不得偷换方法，必须将该 id 映射为空数组，显式委托 Code。"
            "指定 custom_predictor 必须委托 Code。automatic 均由系统按 scope 绑定。"
            "inputs 默认填空对象，不填数据或产物引用。系统一次展开全部预测期限并自动重算分类评分，"
            "训练和单因子各只选一次。因子可指定 factor 为 momentum 或 low_volatility。"
            '策略步骤只填字符串数组，如 {"strategies":["moving_average_cross","momentum"]}，'
            "双均线用 moving_average_cross，动量用 momentum，"
            "持有用 buy_and_hold。多策略每步列全所有信号，系统自动绑定 variants、lookback、"
            "rebalance、commission、slippage 和 sell_tax。策略间基准比较可与交易成本检验组合，"
            "成本检验自动按策略展开并一次覆盖 cost_multipliers 的全部档位。"
            '等权直接填 inputs={}，非等权 weights 为股票代码到权重的字典。'
            "独立风险归因或分股风险贡献选 risk_attribution，普通风险分析用 analyze_risk。"
            "固定权重的单次样本外最小方差对照用 evaluate_allocation。"
            "收益或篮子约束用 optimize_mean_variance、efficient_frontier，滚动重估用 rolling_allocation。"
            "每种配置方案单独传入相应参数。group_caps 每项含 symbols 数组和上限小数 cap。"
            "收益门槛用小数，只有指定效用优化时才给静态优化传 risk_aversion。"
            "AR 和 GARCH 的 window 为估计日数，与事件窗口无关。双向协整分别指定 dependent。"
            "比较树分类器用 compare_tree_models，默认四模型，另有按组消融和独立校准，不需要单独评分。"
            "有 parameters 的按其 schema 填写，除明确要求外沿用默认值。已有图表不要重复生成。",
            context,
            Routing,
        )
        if proposal is None or proposal.routes.keys() != studies.keys():
            raise ValueError("工具选择未完整覆盖本轮实验，不能授权执行。")
        tasks = []
        for task in graph.tasks:
            if task.id not in studies:
                tasks.append(task)
                continue
            steps = proposal.routes[task.id]
            if any(step.tool not in catalog for step in steps):
                raise ValueError("工具选择超出本轮数据授权或使用了未注册能力")
            if task.custom_predictor and steps:
                raise ValueError("指定的预测模型不可用其他工具替代")
            # The general risk tool has a contribution table but omits the
            # decomposition plot and absolute contributions from the report.
            if (
                len(steps) == 1 and steps[0].tool == "analyze_risk"
                and re.search("风险归因|风险贡献|波动归因", question)
                and re.search("风险归因|风险贡献|波动归因", task.goal)
                and not re.search("回撤|VaR|尾部风险|风险价值", question, re.I)
            ):
                steps = [Step(tool="risk_attribution", inputs=steps[0].inputs)]
            tasks.append(Task.model_validate({
                **task.model_dump(),
                "objective": "study" if steps else "custom",
                "route": steps,
            }))
        return Design(scope=graph.scope, tasks=tasks)


    def select(self, job: Assignment) -> list[Step]:
        """Prefer a directly registered capability over generated code.

        Args:
            job: A methodological objective, never a raw database query.

        Returns:
            Ordered L2 calls. An empty list delegates to Code Agent.
        """
        if job.task.route == [] and not self.model.enabled:
            raise ValueError("离线模式不能执行历史自定义实验，请启用在线研究后重试。")
        if job.task.route is not None:
            return _expand_route(job.design.scope, job.task.route)

        scope = job.design.scope
        if job.task.objective == "event" and scope.events:
            return [
                Step(tool=tool, inputs=inputs)
                for tool, inputs in event_steps(scope.events, scope.window, scope.event_windows)
            ]
        direct = OFFLINE_TOOLS.get(job.task.objective)
        if direct == "build_benchmark":
            method = "mcap" if "市值" in job.question else "equal"
            return [Step(tool=direct, inputs={"method": method})]
        if direct == "asof_lookup":
            fields = {
                "市值": "total_market_cap", "市盈率": "pe_ttm", "市净率": "pb_mrq",
                "行业": "industry", "收盘": "adj_close", "成交量": "volume", "成交额": "amount",
            }
            requested = [key for label, key in fields.items() if label in job.question]
            return [Step(tool=direct, inputs={"fields": requested or ["adj_close"]})]
        if not direct:
            method = job.task.custom_predictor or job.task.goal
            raise ValueError(f"离线工具无法实现「{method}」，请启用在线研究后重试。")
        if direct in {"backtest_strategy", "transaction_cost_test", "stress_test"}:
            return [Step(tool=direct, inputs=spec) for spec in _strategies(job)]
        if direct == "optimize_portfolio" and job.design.scope.oos_start:
            return [Step(tool="evaluate_allocation")]
        if direct in {"train_predictor", "analyze_factor"}:
            return _expand_step(job.design.scope, Step(tool=direct))
        return [Step(tool=direct)]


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
                "validation": job.task.validation,
                "industry": job.task.industry,
                "question": job.question,
                "required_predictor": job.task.custom_predictor,
                "scope": job.design.scope.model_dump(),
                "dataset_id": job.reference("prices"),
            })
            return [self.coder.run(request, job.context)]

        results = []
        event_type = ""
        pool = ""
        for step in steps:
            request = job.request(step.tool, _inputs(job, step))
            result = RESEARCH_REGISTRY.invoke(request, job.context)
            # A task may compare several event families or reuse one event
            # table with different pools. Carry that identity into each citation.
            if step.tool == "detect_events":
                event_type, pool = step.inputs["event_type"], ""
                result.summary = result.summary.replace(event_type, EVENT_LABELS[event_type], 1)
            elif step.tool == "event_study":
                event_type = "st_" + request.inputs["direction"]
            elif step.tool == "get_event_features":
                pool = step.inputs["control_pool"]
            if event_type and not result.error:
                label = EVENT_LABELS[event_type]
                if pool:
                    label += f" · {POOL_LABELS[pool]}"
                result.provenance["event_label"] = label
                if step.tool in EVENT_INPUTS:
                    result.summary = f"{label} · {result.summary}"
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
