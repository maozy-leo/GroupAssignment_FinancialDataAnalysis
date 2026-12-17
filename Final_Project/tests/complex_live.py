"""Billable integration checks for multi-industry, factor and custom pair research."""

from __future__ import annotations

from collections import Counter
from math import isclose

from tests.live_e2e import LiveDashboard, require
from workspace.artifacts import ArtifactContext


INDUSTRY = (
    "2023-01-03 至 2025-12-31，银行、医药、科技三个行业各取期初前一交易日"
    "总市值前 4 只可交易非 ST 股票，冻结样本。各行业分别比较 8/35 双均线和 15 日动量策略，"
    "每周调仓，佣金 2 个基点、滑点 4 个基点、卖出税费 5 个基点。"
    "对每种策略分别检验交易成本整体为 1、1.5、2 倍时的累计收益和最大回撤。"
)
REPRICE = (
    "沿用第一次研究的股票池和日期，只把滑点调整到 8 个基点，其他参数不变，"
    "重新进行各行业的策略比较和相同三档成本检验。"
)
REFERENCE = "请用第一次研究的证据解释三个行业中哪种策略对成本更敏感，并说明局限。"
FACTORS = (
    "对 600519.SH、000858.SZ、600036.SH、601318.SH、000333.SZ、600276.SH，"
    "2023-01-03 至 2025-12-31，比较 20 日动量和 20 日低波动因子，以及"
    "将两者每天在横截面上分别标准化后等权合成的复合因子，分别预测未来 "
    "1、5、10 个交易日收益的效果。报告 IC、Rank IC、有效天数及三组收益，画图，"
    "独立做等权组合风险归因。"
)
PAIR = (
    "定制配对价差事件研究。600519.SH 为 A，000858.SZ 为 B，评分期 2023-01-03 至 "
    "2025-12-31。按公共交易日对齐复权收盘价，s=ln(A/B)。用 t 之前 40 个交易日"
    "（不含 t，允许预热）的均值和样本标准差计算 z。若 |z|≥1.5 则触发事件。"
    "z 正时多 B 空 A，负时反向。计算 t 至 t+5 的多头简单收益减空头简单收益，"
    "不除以二，允许重叠，t 和 t+5 均须在评分期。仅返回 event_count、mean_spread、"
    "win_rate（严格正收益占比，后两项为小数）。导出 CSV 列 date,exit_date,z,spread_return。"
)
DID = (
    "用 2023-01-03 至 2025-12-31 数据做模拟 DID。处理组 600519.SH、000858.SZ，"
    "对照组 600036.SH、601318.SH、000333.SZ、600276.SH，干预日 2024-07-01。"
    "日简单收益为结果，报告双重差分，检查干预前组间收益差线性趋势，"
    "在干预前样本中点做时间安慰剂检验，画图，明确识别限制。"
)
PREDICT = (
    "对 600519.SH，2023-01-03 至 2025-12-31，用量价特征训练逻辑回归，"
    "分别预测未来 1、5、10 个交易日的涨跌。扩张窗口样本外验证，清除跨越训练边界的标签，"
    "按期限对比 AUC、F1、准确率与训练集多数类基准，并检查每折的时间边界。"
)
PORTFOLIO = (
    "600519.SH、000858.SZ、600036.SH、601318.SH、000333.SZ、600276.SH，"
    "2023-01-03 至 2025-12-31，2025-01-02 起样本外。仅用此前历史训练一次最小方差组合，"
    "单股上限 25%，非负满仓。冻结权重，与等权组合对照，按日恢复目标权重。"
    "样本外比较毛收益、最大回撤、年化波动率和分股风险贡献并画图。"
)


CASES = (INDUSTRY, REPRICE, REFERENCE, FACTORS, DID, PREDICT, PORTFOLIO, PAIR)


def _items(reply: dict, industry: str | None = None) -> list[dict]:
    return [
        item for task in reply["tasks"] if task["industry"] == industry
        for item in task["results"]
    ]


def verify_industries(reply: dict, prior: dict | None = None) -> dict:
    """Reconcile the comparison, transaction-cost scenarios and snapshot identity.

    Args:
        reply: Current study with three industry branches.
        prior: Original study when checking the change in slippage.

    Returns:
        Industry-to-strategy mapping of the three stressed returns per strategy.
    """
    outcomes = {}
    industries = {"银行", "医药", "科技"}
    require({node["industry"] for node in reply["tasks"]} == industries, "行业覆盖不完整")
    expected = {
        "select_industry": 1,
        "prepare_dataset": 1,
        "inspect_dataset": 1,
        "compare_strategies": 1,
        "transaction_cost_test": 2,
    }
    for industry in sorted(industries):
        items = _items(reply, industry)
        require(Counter(item["tool"] for item in items) == expected, f"{industry} 任务缺失或重复")
        indexed = {item["tool"]: item for item in items}
        selection = indexed["select_industry"]
        universe = selection["provenance"]["universe"]
        require(len(set(universe)) == 4, "行业样本数量不符")
        require(selection["metrics"]["selection_date"] == "2022-12-30", "未按期初前一交易日抽样")
        frozen = indexed["prepare_dataset"]["provenance"]
        require(frozen["parameters"]["universe"] == universe, "冻结股票池与抽样结果不一致")
        if prior:
            original = {item["tool"]: item for item in _items(prior, industry)}
            for tool in ("select_industry", "prepare_dataset"):
                before = original[tool]
                after = indexed[tool]
                require(after["provenance"]["reused_from"] == prior["run_id"], "未复用原始快照")
                require(before["artifacts"] == after["artifacts"], "调费后快照变化")
        comparison = indexed["compare_strategies"]
        params = comparison["provenance"]["parameters"]
        require(params["dataset_id"] == frozen["dataset_id"], "跨行业读取报价")
        execution = params["execution"]
        require(execution["rebalance"] == "weekly", "调仓频率错误")
        require(execution["commission"] == 0.0002 and execution["sell_tax"] == 0.0005, "费用错误")
        require(execution["slippage"] == (0.0008 if prior else 0.0004), "滑点未正确绑定")
        outcomes[industry] = _check_costs(items, comparison)
    return outcomes


def _check_costs(items: list[dict], comparison: dict) -> dict:
    """Check two distinct strategy baselines and the exact decimal cost ladder.

    Args:
        items: One industry's completed L2 operations.
        comparison: Baseline result from the independent comparison tool.

    Returns:
        Three net cumulative returns indexed by the verified strategy label.
    """
    outcomes = {}
    parameters = comparison["provenance"]["parameters"]
    for item in items:
        if item["tool"] != "transaction_cost_test":
            continue
        inputs = item["provenance"]["parameters"]
        require(inputs["dataset_id"] == parameters["dataset_id"], "成本试验样本不一致")
        require(inputs["execution"] == parameters["execution"], "成本试验基准不一致")
        require(inputs["cost_multipliers"] == [1, 1.5, 2], "丢失指定的非整数成本倍数")
        label = item["provenance"]["strategy_label"]
        require(label not in outcomes, "同一策略的成本实验重复")
        for metric in ("total_return", "max_drawdown"):
            actual = item["metrics"][f"cost_1.0x_{metric}"]
            require(isclose(actual, comparison["metrics"][f"{label}_{metric}"]), "基准档与策略结果不同")
        outcomes[label] = [
            item["metrics"][f"cost_{level}x_total_return"] for level in (1.0, 1.5, 2.0)
        ]
    require(set(outcomes) == {"MA_8_35", "Momentum_15"}, "策略或参数未按要求执行")
    return outcomes


def verify_pair_run(dashboard: LiveDashboard, thread: str, reply: dict) -> dict:
    """Verify the generated program, container separation and all CSV rows.

    Args:
        dashboard: Running dashboard with actual model and worker receipts.
        thread: Owner of the private pair-study artifacts.
        reply: Reviewed Code Agent reply.

    Returns:
        Independently computed event outcomes and the executed assertion count.
    """
    from tests.pair_oracle import verify_pairs

    items = _items(reply)
    require([item["tool"] for item in items] == [
        "prepare_dataset", "inspect_dataset", "execute_python",
    ], "配对事件不应被近似方法替代")
    code = items[-1]
    info = code["provenance"]
    require(info["tests_passed"] and info["assertions_run"] > 0, "没有有效的容器测试回执")
    require(info["maturity"] == "candidate", "代码未通过审查")
    stages = dashboard.workers[-2:]
    require([(kind, status) for kind, _, status in stages] == [("test", 0), ("run", 0)], "容器失败")
    require(stages[0][1] != stages[1][1], "测试与执行复用了容器")
    csv_ref, = [ref for ref in code["artifacts"] if ref["format"] == "csv"]
    raw = dashboard.artifact(thread, csv_ref)
    context = ArtifactContext(dashboard.chat.workspace, reply["artifacts"])
    prices = context.read_table(info["dataset_id"])
    result = verify_pairs(prices, code["metrics"], raw)
    require(code["metrics"].keys() == result.keys(), "配对研究返回了额外指标")
    require(list(info["csv_rows"].values()) == [result["event_count"]], "CSV 行数不正确")
    return {**result, "assertions": info["assertions_run"]}


class ComplexSuite:
    """Submit six real research questions, a repricing and a historical follow-up."""

    def __init__(self, dashboard: LiveDashboard) -> None:
        self.dashboard = dashboard
        self.original: dict = {}
        self.industry_thread = ""
        self.threads: set[str] = set()


    def verify(self, question: str, thread: str, reply: dict) -> dict:
        """Verify the selected experiment without giving the model expected answers.

        Args:
            question: One of the fixed cases.
            thread: Owning conversation.
            reply: Completed response from a real Dash callback.

        Returns:
            Verified measurements suitable for reporting and live observation.
        """
        from tests.allocation_oracle import verify_allocation
        from tests.did_oracle import verify_did
        from tests.factor_oracle import verify_factors
        from tests.prediction_oracle import verify_predictions

        context = ArtifactContext(self.dashboard.chat.workspace, reply["artifacts"])
        if question in {REPRICE, REFERENCE}:
            require(thread == self.industry_thread, "后续实验未使用原对话")
        else:
            require(thread not in self.threads, "独立研究复用了对话")
            self.threads.add(thread)
        if question == REFERENCE:
            require(reply["based_on"] == self.original["run_id"], "追问引用了最近一次而非第一次实验")
            require(not reply["tasks"], "追问不应重新计算")
            return {"based_on": reply["based_on"]}
        require(reply.get("planner") == "模型规划", "在线规划未生效")
        require(all(node["round"] == 1 for node in reply["tasks"]), "追加了计划外实验")
        if question != PAIR:
            plots = [ref for ref in reply["artifacts"] if ref["format"] == "png"]
            require(bool(plots), "未生成研究图表")
            for ref in plots:
                content = self.dashboard.artifact(thread, ref)
                require(content.startswith(b"\x89PNG"), "图像接口返回的文件类型错误")
        if question == INDUSTRY:
            self.original = reply
            self.industry_thread = thread
            return verify_industries(reply)
        if question == REPRICE:
            return verify_industries(reply, self.original)
        if question == FACTORS:
            audit = verify_factors(reply, context)
            require(len(audit["rows"]) == 9, "未覆盖三种因子的三个预测期限")
            return audit
        if question == DID:
            return verify_did(reply, context)
        if question == PREDICT:
            return {"predictions": verify_predictions(reply, context)}
        if question == PORTFOLIO:
            return verify_allocation(reply, context)
        if question == PAIR:
            return verify_pair_run(self.dashboard, thread, reply)
        raise ValueError("未知测试案例")


def main() -> None:
    """Run all online cases, checking the dashboard and exported evidence.

    Returns:
        None. Prints the verified outcomes without headers or model prompts.
    """
    with LiveDashboard() as dashboard:
        suite = ComplexSuite(dashboard)
        for question in CASES:
            prior = suite.industry_thread if question in {REPRICE, REFERENCE} else None
            thread, reply = dashboard.exchange(question, prior)
            print(suite.verify(question, thread, reply))
        print(f"完成 {len(suite.threads)} 段研究、{len(dashboard.calls)} 次在线调用")


if __name__ == "__main__":
    main()
