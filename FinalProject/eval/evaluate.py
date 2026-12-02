"""Rebuild the course acceptance cases and trace report numbers to research artifacts."""

import csv
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from FinalProject.agents.report import render_report
from FinalProject.contracts import REQUIRED_RESULT, SIMULATED, ResearchError, preset
from FinalProject.tests.test_data import MarketDataTests
from FinalProject.workflow import ResearchService

DIRECTORY = Path(__file__).resolve().parent
EXPECTED = {
    "portfolio_comparison": [
        "market_summary",
        "optimize_portfolio",
        "analyze_portfolio_risk",
        "compare_backtests",
    ],
    "strategy_backtest": [
        "market_summary",
        "generate_rule_signals",
        "train_predict_walk_forward",
        "run_backtest",
    ],
    "volatility_forecast": [
        "market_summary",
        "diagnose_series",
        "forecast_series",
        "evaluate_forecast",
    ],
    "combined_allocation": [
        "market_summary",
        "generate_allocation_targets",
        "apply_risk_overlay",
        "compare_backtests",
    ],
}


@dataclass(frozen=True)
class Case:
    """One acceptance case, the actual observed outcome and its pass/fail status."""

    case_id: str
    query: str
    expected_topic: str
    expected_agents: str
    must_have_keys: str
    expected_range: str
    pass_criteria: str
    observed: str
    passed: bool


@dataclass(frozen=True)
class NumberCheck:
    """A displayed fact reconciled with an independently aggregated value."""

    fact: str
    value: float
    independent: float
    source: str
    in_report: bool

    @property
    def passed(self) -> bool:
        return bool(
            self.in_report
            and np.isclose(
                self.value,
                self.independent,
                rtol=1e-8,
                atol=1e-10,
            )
        )


def number_check(
    state: dict,
    fact: str,
    computed: float,
    source: str,
) -> NumberCheck:
    """Trace one metric to its exact row in the final rendered Markdown.

    Args:
        state: Completed service state.
        fact: Tool and metric path separated by a dot.
        computed: Independently computed numeric value.
        source: Calculation source for human verification.

    Returns:
        Machine-verifiable reconciliation result.
    """
    agent, metric = fact.split(".")
    value = float(state["analysis"][agent]["metrics"][metric])
    rendered = f"| {fact} | {value:.6g} |" in state["report"]
    return NumberCheck(
        fact=fact,
        value=value,
        independent=float(computed),
        source=source,
        in_report=rendered,
    )


def check_finance(
    service: ResearchService,
    states: dict[str, dict],
) -> tuple[list[NumberCheck], list[Case]]:
    """Recompute financial metrics from held-out predictions and trading records.

    Args:
        service: Research service owning the named CSV artifacts.
        states: Successful states indexed by research task.

    Returns:
        Number checks and task-specific invariants feeding the evaluation report.
    """
    portfolio = states["portfolio_comparison"]
    strategy = states["strategy_backtest"]
    volatility = states["volatility_forecast"]
    combined = states["combined_allocation"]
    risk = service.read_artifact(portfolio["run_id"], "risk_contributions")
    nav = service.read_artifact(portfolio["run_id"], "nav").query("strategy_id == 'max_sharpe'")
    market_value = np.r_[1.0, nav["nav"].to_numpy()]
    drawdown = (market_value / np.maximum.accumulate(market_value) - 1).min()
    trades = service.read_artifact(portfolio["run_id"], "trades").query(
        "strategy_id == 'max_sharpe'"
    )
    computed_fee = (trades["quantity_delta"].abs() * trades["price"] * 0.001).sum()
    weight_ok = (
        np.isclose(risk["weight"].sum(), 1) and risk["weight"].between(-1e-9, 0.30000001).all()
    )

    entries = service.read_artifact(strategy["run_id"], "predictions").dropna(subset=["actual"])
    labels = entries["actual"].map({"True": True, "False": False, True: True, False: False})
    if labels.isna().any():
        raise ValueError("无法解析回归验证表中的实际涨跌标签。")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    ranks = entries["probability"].rank()
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    pred = entries["probability"] >= strategy["parameters"]["probability_threshold"]
    f1 = 2 * (pred & labels).sum() / (pred.sum() + positives)
    timing = (
        (entries["train_label_end"] <= entries["date"])
        & (entries["date"] < entries["target_start"])
        & (entries["target_start"] < entries["target_end"])
    ).all()

    intervals = service.read_artifact(volatility["run_id"], "forecasts").query("model == 'garch'")
    inside = intervals["actual"].between(intervals["lower"], intervals["upper"])
    targets = service.read_artifact(combined["run_id"], "allocation_signals")
    returns = service.read_artifact(combined["run_id"], "nav")
    dates = [group["date"].tolist() for _, group in returns.groupby("strategy_id")]
    shared_dates = len(dates) == 4 and all(d == dates[0] for d in dates)
    nested = (targets["ml_overlay"] <= targets["volatility_overlay"] + 1e-9).all()
    nested &= (targets["volatility_overlay"] <= targets["mean_variance"] + 1e-9).all()

    numbers = [
        number_check(
            portfolio,
            "compare_backtests.cum_return",
            market_value[-1] - 1,
            "最大夏普账户期末净值减初始单位本金",
        ),
        number_check(
            portfolio,
            "compare_backtests.max_drawdown",
            drawdown,
            "从初始净值起，用逐周净值除以历史峰值再减一",
        ),
        number_check(
            portfolio,
            "compare_backtests.total_fees",
            computed_fee,
            "逐笔绝对成交金额乘单边费率后求和",
        ),
        number_check(
            portfolio,
            "optimize_portfolio.volatility",
            risk["volatility_contribution"].sum(),
            "五只股票年度波动贡献之和",
        ),
        number_check(
            strategy,
            "train_predict_walk_forward.auc",
            auc,
            "按样本外预测概率的秩和复算 AUC",
        ),
        number_check(
            strategy,
            "train_predict_walk_forward.f1",
            f1,
            "实际正例数、预测正例数和真阳性数复算 F1",
        ),
        number_check(
            volatility,
            "evaluate_forecast.garch_coverage",
            inside.mean(),
            "实际收益落在两条区间边界之内的日期占比",
        ),
    ]
    cases = [
        Case(
            "05",
            "五股约束、风险与费用",
            "B",
            "optimize_portfolio,compare_backtests",
            "weight,volatility_contribution,total_fees",
            "误差≤1e-8",
            "权重符合30%上限，四个金融数值可复算",
            f"最大仓位 {risk['weight'].max():.6f}",
            bool(weight_ok and all(n.passed for n in numbers[:4])),
        ),
        Case(
            "06",
            "时序划分与模型评分",
            "C",
            "train_predict_walk_forward",
            "auc,f1,train_label_end",
            "0≤AUC,F1≤1",
            "训练标签已实现，信号先于成交，AUC 与 F1 可复算",
            f"验证标签 {len(labels)} 条",
            bool(timing and all(n.passed for n in numbers[4:6])),
        ),
        Case(
            "07",
            "检验预测越界",
            "D",
            "evaluate_forecast",
            "garch_coverage",
            "0≤覆盖率≤1",
            "区间上下界有序，覆盖率可复算",
            f"越界 {int((~inside).sum())}/{len(inside)}",
            bool((intervals.lower <= intervals.upper).all() and numbers[-1].passed),
        ),
        Case(
            "08",
            "核对综合实验调仓",
            "B",
            "apply_risk_overlay",
            "allocation_signals,nav",
            "4组",
            "估值日完全一致，逐层仓位收缩",
            f"共同估值 {len(dates[0])} 日，信号 {len(targets)} 次",
            bool(shared_dates and nested),
        ),
    ]
    return numbers, cases


def boundary_cases(service: ResearchService, portfolio: dict) -> list[Case]:
    """Exercise invalid input, review, idempotency and report fallback.

    Args:
        service: Service used by the acceptance run.
        portfolio: Completed B run in awaiting-confirmation state.

    Returns:
        Acceptance case results with actual error codes or state.
    """
    cases = []
    bad_requests = [
        ("09", "空输入", {"query": ""}, "INVALID_REQUEST"),
        (
            "10",
            "股票上限各15%",
            {"parameters": {"max_weight": 0.15}},
            "INFEASIBLE_CONSTRAINTS",
        ),
        ("11", "未知标的", {"instruments": ["ABC"]}, "INVALID_REQUEST"),
    ]
    for case_id, label, overrides, expected in bad_requests:
        try:
            service.submit_run({**preset("portfolio_comparison"), **overrides}, case_id)
            observed = "意外接受"
        except ResearchError as error:
            observed = error.code
        cases.append(
            Case(
                case_id,
                label,
                "B",
                "validate_request",
                "error.code",
                expected,
                "返回预期错误码",
                observed,
                observed == expected,
            )
        )

    run_id = portfolio["run_id"]
    repeated = service.submit_run(preset("portfolio_comparison"), "portfolio_comparison")
    version = portfolio["report_version"]
    reviewed = service.confirm_run(run_id, version, "confirmed")
    repeated_review = service.confirm_run(run_id, version, "confirmed")
    cases.append(
        Case(
            "12",
            "重复提交与确认",
            "B",
            "confirm_run",
            "run_id,status",
            "confirmed",
            "同请求与报告重复操作幂等",
            repeated_review["status"],
            repeated == run_id and reviewed == repeated_review,
        )
    )

    language = Mock()
    language.json_reply.return_value = {
        "comment": "不存在的指标",
        "evidence": ["missing_metric"],
    }
    _, mode, detail, facts = render_report(
        portfolio["request"],
        portfolio["data_info"],
        portfolio["analysis"],
        language,
    )
    cases.append(
        Case(
            "13",
            "LLM 返回未知事实",
            "B",
            "render_report",
            "report_mode,facts",
            "Fallback",
            "模板降级且事实完全一致",
            detail,
            mode == "Fallback" and facts == portfolio["facts"],
        )
    )

    simulated = {
        **preset("volatility_forecast"),
        "snapshot_id": SIMULATED,
        "end": "2025-03-28",
    }
    sim = service.wait(service.submit_run(simulated, "simulation"))
    kind = sim["data_info"].get("data_kind", "")
    cases.append(
        Case(
            "14",
            "显式选择模拟指数",
            "D",
            "market_summary,forecast_series",
            "data_kind",
            "simulated",
            "报告与快照均表明模拟",
            kind,
            kind == "simulated" and kind in sim["report"],
        )
    )
    result = unittest.TestResult()
    MarketDataTests("test_reimport_and_atomic_conflict").run(result)
    cases.append(
        Case(
            "15",
            "重复入库及冲突回滚",
            "数据",
            "ingest_snapshot",
            "主键,日期范围",
            "2个标的各3行",
            "SQL 对账并确认冲突事务回滚",
            "两标的微型模拟样本"
            if result.wasSuccessful()
            else str(result.errors + result.failures),
            result.wasSuccessful(),
        )
    )
    return cases


def write_reports(cases: list[Case], numbers: list[NumberCheck]) -> None:
    """Write case CSV, metric reconciliation and readable offline acceptance summary.

    Args:
        cases: Ordered cases with observed outcomes.
        numbers: Independent numerical reconciliations.

    Returns:
        None. Replaces the three generated reports in this evaluation folder.
    """
    with (DIRECTORY / "eval_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=asdict(cases[0]).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(case) for case in cases)
    metrics = [
        ("验收用例通过率", sum(case.passed for case in cases), len(cases)),
        ("独立金融数值复核通过率", sum(n.passed for n in numbers), len(numbers)),
        ("抽查数字可回溯率", sum(n.in_report for n in numbers), len(numbers)),
    ]
    summary = [
        "# 离线验收报告",
        "",
        "运行命令为 `python -m FinalProject.eval.evaluate`。每次使用独立的临时运行目录与已发布的 DuckDB 快照，四个默认研究由同一个研究服务顺序执行。",
        "",
        "| 指标 | 通过 / 总数 |",
        "| --- | ---: |",
        *[f"| {label} | {passed} / {count} |" for label, passed, count in metrics],
        "",
        "| 用例 | 观察结果 | 判定 |",
        "| --- | --- | --- |",
        *[
            f"| {c.case_id} {c.query} | {c.observed} | {'通过' if c.passed else '失败'} |"
            for c in cases
        ],
        "",
        "## 失败场景与改进",
        "",
        "空输入、不可行的满仓约束和未知证券在提交时返回错误码。模型引用缺失的事实时，系统保存相同的计算指标并输出模板解读。模拟数据使用独立的快照，结果报告保留模拟标识。",
        "",
        "评估采用固定资产、费率和一个历史区间。扩展样本期或新增模型时，应重新冻结参数，再用新的股票池、成本和时段验证结论。",
        "",
        "逐项数值及独立计算口径见[数字抽查](number_check.md)。",
        "",
        "## 独立联网验证",
        "",
        "另一次实际 DeepSeek 调用将自然语言中的 35% 仓位上限解析为 0.35。使用默认 30% 上限完成的 B 运行由 deepseek-flash 解析问题并生成报告，经过版本确认；与同输入离线 B 运行的 21 个事实及分析结果一致。此项联网观察独立于上表的离线用例。[联网报告样本](../demo/DeepSeek报告.md)",
    ]
    (DIRECTORY / "eval_report.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    details = [
        "# 报告数字抽查",
        "",
        "从分析 JSON 读取原值，从报告校验格式化文本，再从预测或成交明细独立重算。通过阈值为相对误差不高于 $10^{-8}$、绝对容差 $10^{-10}$。",
        "",
        "| 指标路径 | 原值 | 独立重算 | 来源 | 核验 |",
        "| --- | ---: | ---: | --- | --- |",
        *[
            f"| `{n.fact}` | {n.value:.9g} | {n.independent:.9g} | {n.source} | {'通过' if n.passed else '失败'} |"
            for n in numbers
        ],
    ]
    (DIRECTORY / "number_check.md").write_text("\n".join(details) + "\n", encoding="utf-8")


def main() -> None:
    """Execute all offline acceptance cases; return a nonzero exit on failure."""
    with TemporaryDirectory() as directory:
        service = ResearchService(Path(directory))
        try:
            states, cases = {}, []
            for index, (task, expected) in enumerate(EXPECTED.items(), start=1):
                state = service.wait(service.submit_run(preset(task), task))
                if state["status"] != "awaiting_confirmation":
                    raise RuntimeError(f"{task}: {state['error']}")
                states[task] = state
                results = state["analysis"]
                fields_ok = all(REQUIRED_RESULT <= r.keys() for r in results.values())
                cases.append(
                    Case(
                        f"{index:02}",
                        state["query"],
                        state["topic"],
                        ",".join(expected),
                        ",".join(sorted(REQUIRED_RESULT)),
                        "≥3个分析",
                        "字段、工具和离线报告齐全",
                        f"{len(results)} 个分析，{len(state['artifacts'])} 张表",
                        fields_ok
                        and set(expected) <= results.keys()
                        and state["report_mode"] == "Fallback",
                    )
                )
            numbers, finance = check_finance(service, states)
            cases.extend(finance)
            cases.extend(boundary_cases(service, states["portfolio_comparison"]))
            write_reports(cases, numbers)
        finally:
            service.close()
    failed = [case.case_id for case in cases if not case.passed]
    if failed:
        raise SystemExit(f"失败用例：{failed}")
    print(f"{len(cases)} acceptance cases, {len(numbers)} financial reconciliations passed.")


if __name__ == "__main__":
    main()
