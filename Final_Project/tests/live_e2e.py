"""Opt-in, billable integration test. Execute from Final_Project with python -m tests.live_e2e."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from hashlib import sha256
import json
import logging
from math import isclose
from time import monotonic, sleep
from typing import Self
from urllib.parse import parse_qs

from dotenv import dotenv_values

from data_center.app import create_app
from data_center.chat import _chat
from orchestration.model import ENV_FILE
from tests.live_oracle import verify_custom, verify_events
from workspace.artifacts import ArtifactContext


STRATEGY = (
    "对 600519.SH 和 000858.SZ，研究 2024-01-02 至 2025-12-31。"
    "比较 10/40 双均线策略和 20 日动量策略，滑点 3 个基点。"
    "再对两种策略分别检验不同交易成本的影响，并独立做股票池等权组合风险分析。"
)
CUSTOM = (
    "请定制一个连续上涨事件统计实验。标的 600519.SH，"
    "评分期 2024-01-02 至 2025-12-31。用复权收盘价，"
    "若 t 日和前一交易日的单日收益率都严格大于零，则记 t 为一个事件。"
    "计算第 t+3 个交易日收盘价相对 t 日收盘价的简单收益，允许事件重叠。"
    "可使用预热期判断条件，但 t 和 t+3 必须都在评分期。"
    "请只返回三个指标 event_count 事件数、mean_return 平均收益、"
    "win_rate 正收益比例（后两者为小数），并导出逐事件 CSV。"
)


FOLLOWUP = "请结合上次结果，解释两种策略的成本敏感性和证据局限。"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class LiveDashboard(logging.Handler):
    """Exercise the actual Dash callbacks, model transport and local Docker service."""

    def __init__(self) -> None:
        super().__init__()
        self.app = create_app()
        self.client = self.app.server.test_client()
        self.chat = _chat()
        model = self.chat.agent.model
        settings = dotenv_values(ENV_FILE)
        token = settings.get("DEEPSEEK_API_KEY") or settings.get("OPENAI_API_KEY")
        if not model.enabled or not token or token != model.token:
            raise RuntimeError("需要启用 .env 中配置的 DeepSeek 密钥")
        self.calls: list[dict] = []
        self.workers: list[tuple[str, str, int]] = []
        self.loggers: dict[logging.Logger, int] = {}


    def __enter__(self) -> Self:
        for name in ("orchestration.model", "execution.sandbox"):
            logger = logging.getLogger(name)
            self.loggers[logger] = logger.level
            logger.setLevel(logging.INFO)
            logger.addHandler(self)
        return self


    def __exit__(self, *args: object) -> None:
        for logger, level in self.loggers.items():
            logger.removeHandler(self)
            logger.setLevel(level)
        self.close()


    def emit(self, record: logging.LogRecord) -> None:
        """Collect only provider receipts and completed worker exit codes.

        Args:
            record: Local application diagnostics, never HTTP headers or prompts.

        Returns:
            None. Role receipts and worker identities are retained for verification.
        """
        if hasattr(record, "validated"):
            self.calls.append({
                key: getattr(record, key, None)
                for key in (
                    "agent_role", "completion_id", "http_status", "model_name",
                    "total_tokens", "finish_reason", "validated",
                )
            })
        if getattr(record, "worker_exit", None) is not None:
            self.workers.append((record.worker_stage, record.container_name, record.worker_exit))


    def _callback(self, trigger: str, values: dict) -> dict:
        """POST the dashboard's declared input and state structure.

        Args:
            trigger: Component ID and property of the changed input.
            values: Input and state values indexed by component ID.

        Returns:
            The real Dash JSON update returned to the UI.
        """
        key, spec = next(
            (name, spec) for name, spec in self.app.callback_map.items()
            if any(field["id"] == trigger.split(".")[0] for field in spec["inputs"])
        )
        payload = {
            "output": key,
            "outputs": [
                {"id": item.component_id, "property": item.component_property}
                for item in spec["output"]
            ],
            "changedPropIds": [trigger],
        }
        for group in ("inputs", "state"):
            payload[group] = [
                {**field, "value": values.get(field["id"])} for field in spec[group]
            ]
        response = self.client.post("/_dash-update-component", json=payload)
        require(response.status_code == 200, f"Dash 返回 HTTP {response.status_code}")
        return response.get_json()["response"]


    def exchange(
        self,
        question: str,
        conversation: str | None = None,
        checkpoint: Callable[[dict], None] | None = None,
    ) -> tuple[str, dict]:
        """Submit a chat message through Dash and check its rendered reply.

        Args:
            question: Fixed regression question without any expected values.
            conversation: Existing thread for follow-up, otherwise start a new one.
            checkpoint: Optional read-only observer for the current experiment.

        Returns:
            Conversation ID and successfully persisted reply.
        """
        start = len(self.calls)
        response = self._callback("chat-send.n_clicks", {
            "chat-send": 1,
            "chat-current": conversation,
            "chat-question": question,
        })
        require(not response["chat-error"]["children"], "研究区拒绝了提交")
        if not conversation:
            query = response["route"]["search"].lstrip("?")
            conversation = parse_qs(query)["conversation"][0]
        deadline = monotonic() + 360
        while monotonic() < deadline:
            reply = self.chat.get(conversation)["messages"][-1]
            if checkpoint:
                checkpoint(reply)
            if reply["status"] != "running":
                break
            sleep(0.2)
        require(reply["status"] == "succeeded", reply["content"][:500])
        rendered = self._callback("chat-tick.n_intervals", {
            "chat-current": conversation,
            "chat-tick": 1,
        })
        transcript = json.dumps(rendered["chat-thread"]["children"], ensure_ascii=False)
        require("Markdown" in transcript, "回复未通过 Markdown 组件展示")
        if "design" in reply:
            require(reply["planner"] == "模型规划", "研究规划退回本地规则")
            require("## 研究结果" in transcript, "缺少研究报告")
            require(all(t["status"] == "SUCCEEDED" for t in reply["tasks"]), "任务图未完成")
            expected = {"Planner", "Reviewer", "Report"}
            if question == CUSTOM or any(node["agent"] == "Code" for node in reply["tasks"]):
                expected.update({"Tool", "Code"})
        else:
            require(bool(reply.get("based_on")), "没有实际执行研究或引用既有证据")
            expected = {"Research"}
        self._verify_receipts(start, expected)
        print(conversation, reply["run_id"], [item["agent_role"] for item in self.calls[start:]])
        return conversation, reply


    def _verify_receipts(self, start: int, expected: set[str]) -> None:
        """Refuse a local fallback or an unverified completion.

        Args:
            start: First call of this exchange in the audit log.
            expected: Required provider roles for this route.

        Returns:
            None. Raises if any decision is incomplete or lacks its own receipt.
        """
        calls = self.calls[start:]
        require(expected <= {call["agent_role"] for call in calls}, "缺少真实模型调用")
        for call in calls:
            require(call["http_status"] == 200 and call["validated"], "模型输出无效或调用失败")
            require(call["finish_reason"] == "stop", "模型未完整输出")
            require(bool(call["completion_id"] and call["total_tokens"]), "缺少服务端回执")
        require(len({call["completion_id"] for call in calls}) == len(calls), "模型回执重复")


    def artifact(self, conversation: str, ref: dict) -> bytes:
        """Download an artifact through the same route as the results pane.

        Args:
            conversation: Owning conversation ID.
            ref: Persisted reference containing the SHA-256 identifier.

        Returns:
            Bytes checked against the immutable manifest.
        """
        response = self.client.get(f"/research/artifacts/{conversation}/{ref['id']}")
        require(response.status_code == 200, "研究产物下载失败")
        require(sha256(response.data).hexdigest() == ref["id"], "研究产物摘要错误")
        return response.data


def verify_strategy(reply: dict) -> dict:
    """Check the task graph, shared scope and both cost ladders.

    Args:
        reply: Reviewed response to STRATEGY.

    Returns:
        Strategy returns, cost stresses and equal-weight risk for inspection.
    """
    items = [item for task in reply["tasks"] for item in task["results"]]
    counts = Counter(item["tool"] for item in items)
    expected = {
        "prepare_dataset": 1,
        "inspect_dataset": 1,
        "compare_strategies": 1,
        "transaction_cost_test": 2,
        "analyze_risk": 1,
    }
    require(counts == expected, f"缺少或重复计算工具 {counts}")
    scope = reply["design"]["scope"]
    require(scope["universe"] == ["600519.SH", "000858.SZ"], "股票池变动")
    require((scope["start"], scope["end"]) == ("2024-01-02", "2025-12-31"), "评分期变动")
    indexed = {item["tool"]: item for item in items}
    compare = indexed["compare_strategies"]
    config = compare["provenance"]["parameters"]
    snapshot = indexed["prepare_dataset"]["provenance"]["dataset_id"]
    require(config["dataset_id"] == snapshot, "比较组未使用同一数据集")
    require(isclose(config["execution"]["slippage"], 0.0003), "滑点应为三个基点")
    names = {"moving_average_cross": "MA_10_40", "momentum": "Momentum_20"}
    stress = {}
    for item in items:
        if item["tool"] != "transaction_cost_test":
            continue
        params = item["provenance"]["parameters"]
        require(params["dataset_id"] == snapshot, "成本组未使用同一数据集")
        require(params["execution"] == config["execution"], "成本实验基准配置不一致")
        label = names[params["strategy"]]
        require(label not in stress, "成本检验重复")
        metrics = item["metrics"]
        for field in ("total_return", "max_drawdown"):
            baseline = compare["metrics"][f"{label}_{field}"]
            require(isclose(baseline, metrics[f"cost_1.0x_{field}"]), "基准成本档不一致")
        stress[label] = [metrics[f"cost_{level}.0x_total_return"] for level in (1, 2, 3)]
    risk = indexed["analyze_risk"]
    require(risk["provenance"]["dataset_id"] == snapshot, "风险分析未使用共同样本")
    require(isclose(risk["metrics"]["weight_hhi"], 0.5), "两只股票未按等权配置")
    return {"returns": stress, "risk": risk["metrics"]}


def verify_code(dashboard: LiveDashboard, thread: str, reply: dict) -> dict:
    """Check the isolated handoff, final artifacts and independent event audit.

    Args:
        dashboard: Instrumented live Dash application.
        thread: User-visible conversation ID.
        reply: Reviewed custom study.

    Returns:
        Recomputed metrics and test/CSV counts.
    """
    items = [item for task in reply["tasks"] for item in task["results"]]
    names = Counter(item["tool"] for item in items)
    require(names == {"prepare_dataset": 1, "inspect_dataset": 1, "execute_python": 1}, str(names))
    code = next(item for item in items if item["tool"] == "execute_python")
    meta = code["provenance"]
    require(meta["tests_passed"] and meta["assertions_run"] > 0, "未实际执行断言")
    require(meta["maturity"] == "candidate", "审查完成后没有留下候选清单")
    stages = dashboard.workers[-2:]
    outcomes = [(stage, exit_code) for stage, _, exit_code in stages]
    require(outcomes == [("test", 0), ("run", 0)], "Docker 测试或研究执行未通过")
    require(stages[0][1] != stages[1][1], "测试与执行容器没有隔离")
    refs = code["artifacts"]
    csvs = [ref for ref in refs if ref["format"] == "csv"]
    require(len(csvs) == 1, "缺少唯一的逐事件表")
    raw = dashboard.artifact(thread, csvs[0])
    context = ArtifactContext(dashboard.chat.workspace, reply["artifacts"])
    prices = context.read_table(meta["dataset_id"])
    require(set(prices["symbol"]) == {"600519.SH"}, "事件研究样本错误")
    days = prices.loc[prices["is_evaluation"], "date"].astype(str).str[:10]
    require((days.min(), days.max()) == ("2024-01-02", "2025-12-31"), "事件研究评分期错误")
    expected = verify_custom(prices, code["metrics"])
    require(code["metrics"].keys() == expected.keys(), "返回了额外指标")
    rows = verify_events(prices, raw)
    require(list(meta["csv_rows"].values()) == [rows], "CSV 记录数与登记不符")
    return {**expected, "csv_rows": rows, "assertions": meta["assertions_run"]}


def main() -> None:
    """Run two live research threads and one evidence-only follow-up.

    Returns:
        None. The dashboard retains each exchange for subsequent inspection.
    """
    with LiveDashboard() as dashboard:
        first, strategy = dashboard.exchange(STRATEGY)
        print(verify_strategy(strategy))
        chart = next(ref for ref in strategy["artifacts"] if ref["format"] == "png")
        require(dashboard.artifact(first, chart).startswith(b"\x89PNG"), "图像内容错误")
        _, answer = dashboard.exchange(FOLLOWUP, first)
        require(answer.get("based_on") == strategy["run_id"], "追问引用了错误的实验")
        second, code = dashboard.exchange(CUSTOM)
        require(first != second, "自定义研究未隔离")
        print(verify_code(dashboard, second, code))


if __name__ == "__main__":
    main()
