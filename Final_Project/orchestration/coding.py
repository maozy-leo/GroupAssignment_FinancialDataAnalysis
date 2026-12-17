"""Code Agent library discovery, bounded repair, test and publication protocol."""

from __future__ import annotations

import csv
from importlib import import_module
import inspect
from io import StringIO
import json
import logging
from pathlib import Path
import re
from types import FunctionType

from pydantic import Field

from execution.sandbox import ExecutionManager, Script
import financial_core
from research_tools import RESEARCH_REGISTRY, ToolError, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .design import Scope
from .model import Model
from .validation import check_prediction_splits


LOGGER = logging.getLogger(__name__)


class Findings(StrictModel):
    """Only bounded scalar measurements may leave the worker as a summary."""

    metrics: dict[str, int | float] = Field(min_length=1, max_length=32)


def nominate(result: dict, context: ArtifactContext, review: list[str]) -> dict:
    """Package the tested revision as a proposal, without registering Python code.

    Args:
        result: A successful Code Agent result after method review.
        context: Artifacts owned by the current experiment.
        review: Method and evidence checks for the human maintainer.

    Returns:
        Immutable candidate manifest reference. Stable registration is a separate
        reviewed source-code change, never a model action.
    """
    provenance = result["provenance"]
    if not provenance.get("tests_passed") or result["status"] != "success":
        raise ValueError("仅已通过测试的程序可以提交候选工具")
    attempt = provenance["attempts"]
    refs = {ref["type"]: ref["id"] for ref in result["artifacts"] if ref["format"] == "py"}
    manifest = {
        "maturity": "candidate",
        "version": "0.1.0",
        "source_id": refs[f"study_{attempt}"],
        "tests_id": refs[f"checks_{attempt}"],
        "input": {"prices": "Parquet", "evaluation_mask": "is_evaluation"},
        "output_schema": Findings.model_json_schema(),
        "example_metrics": result["metrics"],
        "review": review,
        "requires_human_review": True,
    }
    raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    ref = context.save_artifact("candidate", raw, "json")
    provenance.update(maturity="candidate", manifest_id=ref["id"])
    return ref


def search_library() -> dict[str, FunctionType]:
    """Index public L1 functions without importing a model-selected module.

    Returns:
        Qualified names and function handles from the installed financial library.
    """
    functions = {}
    for path in sorted(Path(financial_core.__file__).parent.glob("[a-z]*.py")):
        module = import_module(f"financial_core.{path.stem}")
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("_") and function.__module__ == module.__name__:
                functions[f"{module.__name__}.{name}"] = function
    return functions


def inspect_function(function: FunctionType) -> str:
    """Supply the installed signature and documented shape conventions.

    Args:
        function: A trusted function from search_library.

    Returns:
        Import statement, signature and bounded documentation for program synthesis.
    """
    module = function.__module__
    name = function.__name__
    usage = f"from {module} import {name}\n{name}{inspect.signature(function)}"
    if module in {"financial_core.features", "financial_core.machine_learning"}:
        return f"{usage}\n{(inspect.getdoc(function) or '')[:600]}"
    return usage


def read_execution_log(log: str) -> str:
    """Extract bounded failure diagnostics without sending printed quote rows.

    Args:
        log: Untrusted worker log.

    Returns:
        Error category and traceback line number when available.
    """
    lines = re.findall(r'File "/input/(study|checks).py", line (\d+)', log)
    errors = re.findall(r"^([a-zA-Z]+Error)\b", log, flags=re.MULTILINE)
    hints = {
        "All arrays must be of the same length": "测试数据各列长度必须一致",
        "AssertionError": "逐行复核独立小样本、预期值和边界，保留有效断言",
        "NoAssertionExecutedError": "必须显式调用测试入口并执行 assert",
        "JSON serializable": "将 numpy 标量转为 Python 基本类型",
        "Permission denied": "只可写入当前工作目录",
    }
    hint = next((note for pattern, note in hints.items() if pattern in log), "")
    return f"{lines[-2:]} {errors[-1:] or ['WorkerFailure']} {hint}".strip()


def _csv_rows(content: bytes) -> int:
    """Validate a generated CSV and count observations without exposing their values.

    Args:
        content: UTF-8 CSV bytes returned by the isolated worker.

    Returns:
        Number of records excluding the header and empty lines.
    """
    reader = csv.reader(StringIO(content.decode("utf-8-sig")), strict=True)
    try:
        header = next(reader, None)
        if not header:
            raise ValueError("CSV 缺少表头")
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError("CSV 字段数量不一致")
            count += 1
    except csv.Error as error:
        raise ValueError("CSV 格式无效") from error
    return count


class CodeAgent:
    """Generate source and tests only after higher-level tools cannot cover a goal."""

    def __init__(self, model: Model, manager: ExecutionManager | None = None) -> None:
        self.model = model
        self.manager = manager or ExecutionManager()


    def run(self, request: ToolRequest, context: ArtifactContext) -> ToolResult:
        """Synthesize, test and repair a custom research task at most once.

        Args:
            request: Authorized dataset ID and financial specification.
            context: Read access to the task's prerequisites only.

        Returns:
            Scalar metrics and versioned source, tests, logs and research artifacts.
        """
        identity = request.model_dump(exclude={"inputs"})
        dataset_id = request.inputs["dataset_id"]
        check = RESEARCH_REGISTRY.invoke(
            ToolRequest(
                tool="inspect_dataset",
                run_id=request.run_id,
                task_id=request.task_id,
                inputs={"dataset_id": dataset_id},
            ),
            context,
        )
        if check.error:
            return ToolResult(
                **identity,
                status="failed",
                summary=check.summary,
                error=check.error,
            )
        snapshot, _ = context.read_file(dataset_id)
        library = search_library()
        payload = {
            "request": request.inputs,
            "columns": check.provenance["columns"],
            "library": {key: inspect_function(value) for key, value in library.items()},
            "research_tools": [item["name"] for item in RESEARCH_REGISTRY.catalog()],
        }
        if request.inputs.get("required_predictor"):
            payload["prediction_protocol"] = (
                "使用 required_predictor 指定的模型和 scope.horizons 或 scope.horizon 指定的期限。"
                "以下为未另行指定时沿用的量价预测口径。单股用 price_history、price_volume_features。"
                "在完整交易日历上构建未来标签及兑现日期，随后仅保留可交易、特征及标签完整的日期。"
                "用 purged_folds(label_dates, start) 逐折拟合，每折仅用训练集确定多数类。"
                "训练标签兑现日必须严格早于该折首个测试日，相等也不能进入训练集。"
                "测试期按评分区间截取，合并样本外预测后计算指标。保存 predictions.csv，"
                "至少含 date（信号日期）、horizon（整数交易日数）、y_true（到期复权价上涨为 1，否则为 0）。"
                "必须另存 folds.csv，每行代表实际拟合的一折，列 horizon（整数交易日数）、"
                "train_end_date（最后训练样本的信号日，不是标签兑现日）、test_start_date（首个测试日），"
                "日期格式 YYYY-MM-DD。系统将根据原始交易日历复核。"
            )
        artifacts = []
        provenance = {"dataset_id": dataset_id, "maturity": "experimental"}
        reason = "未获得有效研究代码。请检查模型配置，或尝试已有研究方法。"
        for attempt in (1, 2):
            repair = (
                "上一版失败。必须根据 failure 和 previous 重新推算小样本并修复问题，"
                "不可原样重发失败版本，不可删除、跳过或弱化断言。"
                if attempt > 1 else ""
            )
            script = self.model.decide(
                "Code",
                repair + "编写可复现 Python 3.11 研究脚本 source 及独立 checks.py 测试 tests。"
                "优先用 financial_core。可用 research_tools.MemoryContext(prices) 作为 L2 上下文，"
                "对应 dataset_id='prices'。只读 duckdb.read_parquet('/input/prices.parquet').df()，"
                "date 为交易日期，adj_close 为复权收盘价，is_evaluation 布尔值为评分期。"
                "先按 symbol、date 排序。禁止用未来数据生成信号，禁止网络、系统命令。"
                "定义有文档的可测试函数，"
                "使用类型注解和 Args、Returns 文档，超过三个参数的定义和调用每行一个参数。"
                "在 if __name__ == '__main__' 下将 {'metrics':{英文指标名:有限数字}} "
                "用 json.dump 写到工作目录 result.json，不能写入 /input。导出文件用英文文件名。"
                "如要求导出明细，请用 UTF-8 CSV，含日期与对应指标的完整精度数值。"
                "可另存 PNG。测试从 study 导入被测函数，以独立小样本 assert 验证数值与时序，"
                "使用 len(样本) 确定日期数，测试用连续交易日序号。逐行手工核算预期值和边界，"
                "若 n 行数据需要向前 k 期、向后 h 期，则有效位置只能在 range(k,n-h) 中。"
                "涉及滚动窗口或持有期时将其设为函数参数。小样本测试须显式传入对应的短周期，"
                "主程序仍使用用户指定值。断言存在事件前，确保 n 至少为 k+h+1，"
                "标准化所用的历史窗口方差非零，入场和出场均在评分期内。"
                "不要在测试里复制被测算法。优先测试纯计算函数。"
                "测试直接以 python checks.py 运行，必须显式调用测试函数，"
                "无 pytest。脚本尽量简洁，先推算预期数值和有效行。只返回两个 JSON 字符串字段 source 和 tests，正确转义换行。"
                "不能在给定数据下完成时拒绝捏造。",
                payload,
                Script,
            )
            if script is None:
                if attempt == 1 and getattr(self.model, "enabled", False):
                    payload.update(failure="上一回复无法解析，请精简程序并确保代码与测试为合法 JSON 字符串。")
                    continue
                break
            for name, source in (("study", script.source), ("checks", script.tests)):
                artifacts.append(context.save_artifact(f"{name}_{attempt}", source.encode(), "py"))
            LOGGER.info(
                "Stored generated study and tests",
                extra={
                    "run_id": request.run_id,
                    "source_id": artifacts[-2]["id"],
                    "tests_id": artifacts[-1]["id"],
                    "revision": attempt,
                },
            )
            try:
                worker = self.manager.run(script, snapshot)
                artifacts.append(context.save_artifact(
                    f"log_{attempt}", worker.log.encode(), "txt",
                ))
                if worker.exit_code:
                    reason = f"隔离测试或执行失败，{read_execution_log(worker.log)}"
                    payload.update(previous=script.model_dump(), failure=reason)
                    continue
                if request.inputs.get("required_predictor"):
                    try:
                        check_prediction_splits(
                            Scope.model_validate(request.inputs["scope"]),
                            context.read_table(dataset_id),
                            worker.inspect_artifact("folds.csv"),
                        )
                    except (ValueError, KeyError):
                        reason = "请核对 folds.csv 的期限及日期，训练标签兑现日须严格早于测试折首日"
                        payload.update(previous=script.model_dump(), failure=reason)
                        continue
                findings = Findings.model_validate_json(worker.inspect_artifact("result.json"))
                if any(not key.isidentifier() or len(key) > 60 for key in findings.metrics):
                    raise ValueError("指标名应是简短标识符")
                outputs = []
                csv_rows = {}
                for name in worker.files:
                    stem, suffix = name.rsplit(".", 1)
                    content = worker.inspect_artifact(name)
                    if suffix == "csv":
                        csv_rows[name] = _csv_rows(content)
                    outputs.append(context.save_artifact(stem, content, suffix))
            except (RuntimeError, OSError) as error:
                reason = str(error)
                break
            except (ValueError, KeyError) as error:
                reason = f"脚本或产物不符合协议，{type(error).__name__}"
                payload.update(previous=script.model_dump(), failure=reason)
                continue

            export = r"(?:导出|提供|保存|返回|生成)[^，。\n]{0,18}CSV"
            question = request.inputs["question"]
            if not csv_rows and re.search(export, question, re.I) and not re.search(
                r"(?:不需要|无需|不用|不要|禁止)[^，。\n]*CSV", question, re.I
            ):
                reason = "没有返回所需的 CSV 文件"
                payload.update(previous=script.model_dump(), failure=reason)
                continue

            return ToolResult(
                **identity,
                status="success",
                summary="自定义算法已在隔离环境通过测试并完成计算，等待审查",
                metrics=findings.metrics,
                artifacts=artifacts + outputs,
                provenance={
                    **provenance,
                    "tests_passed": True,
                    "attempts": attempt,
                    "assertions_run": worker.assertions_run,
                    "csv_rows": csv_rows,
                },
            )
        return ToolResult(
            **identity,
            status="failed",
            summary=reason,
            error=ToolError(code="CUSTOM_STUDY_FAILED", message=reason),
            artifacts=artifacts,
            provenance=provenance,
        )
