"""Code Agent library discovery, bounded repair, test and publication protocol."""

from __future__ import annotations

import ast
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
PROGRAM_FORMAT_ERROR = (
    "上一回复未能解析。请精简代码，只返回符合指定结构的完整 JSON，"
    "source 和 tests 分别是转义后的字符串。"
)
PROGRAM_GUIDANCE = (
    r"仅返回一个 JSON 对象。source 和 tests 必须分别是完整的 JSON 字符串，换行写成 \n，"
    r"Python 内部优先使用单引号，双引号和反斜杠须按 JSON 规则转义。禁止代码围栏。"
    "source 为 Python 3.11 模块，实现 research(prices: pd.DataFrame) -> dict，"
    "返回扁平的英文指标名到有限数字的字典，保留原始精度，最多 32 项。"
    "系统在容器内提供完整行情并保存 result.json，不写主入口、文件读取、下载或安装代码。"
    "导入所有依赖，可用 numpy、pandas、scipy、statsmodels、sklearn，禁止联网与系统命令。"
    "按 symbol 和 date 排序，adj_close 为复权收盘价，is_evaluation 是评分期布尔标志。"
    "允许预热时使用完整历史计算信号，最后才按评分期过滤；交易日按实际行情行位置移动，"
    "不可用自然日近似。涉及事件或条件筛选时，在完整的对齐序列上计算未来日期、价格和收益，"
    "再选出有效事件。禁止在筛选后的稀疏事件子表上移动交易日。测试应包含不触发的中间交易日。"
    "交易日期没有固定频率，直接使用位置 i+h 或 date 列的 Series.shift，不对日期索引做 shift。"
    "严格区分每个方向，不能让未来收益进入信号。"
    "将计算逻辑提取成简短、可传参数的函数，注明类型和 Args、Returns，超过三个参数分行。"
    "tests 从 study 导入被测函数，在独立容器以 python checks.py 执行，不使用 pytest。"
    "只写一个最小合成样本，在 tests 模块顶层执行 assert 验证数值和时序边界。"
    "如果定义测试函数，必须在 tests 末行显式调用。禁止断言盈利或假设成立。"
    "用独立标量公式计算期望值，浮点比较用容差。测试必须调用 research，"
    "使用与正式研究完全相同的历史窗口 k 和未来期限 h，禁止缩短周期。"
    "事件测试取 n=k+h+1 个交易日，自评分期起点生成，所有日期均在评分期内，"
    "每个标的的 is_evaluation 列必须为 [True] * n。它只表示日期范围，不能当作触发信号。"
    "只有下标 k 同时有足够历史与未来，退出位置 k+h 为最后一天。"
    "要求双端都在评分期时须检查 t 和 t+h 的标记。"
    "多标的测试为每个标的单独建表（相同 dates，各自的 symbol 常量和价格向量），再 pd.concat，"
    "不可将交替的日期或标的与按标的分块的价格向量混用。"
    "单事件的胜率断言用 float(expected_return > 0)，从预期收益标量计算，禁止手写胜率。"
    "边界反例可从所有标的同时删掉最后一天，"
    "此时未来行情不足，不能计入任何事件。"
    "连续上涨条件需要几次日收益就取 k 为几。下标 0 没有前收盘价，首个收益在下标 1，"
    "可枚举事件的下标为 range(k, n-h)，末笔退出价取下标 i+h。使用递增的前 k+1 个价格，"
    "中途回落，最后一天与触发日价格不同，用末价除以第 k 个下标的价格算收益。"
    "仅当检验滚动标准分数时，构造非零方差历史，用 statistics.mean、stdev 独立计算。"
    "对数价差可用 B 恒为 100，A=100*exp(s)，历史 s 为交替的正负 0.01 共 k 项，"
    "第 k 个下标取均值加明显超过阈值的若干倍标准差，避免对数舍入误差，"
    "后续 h 项取零。不要手写长数组。"
)
EXPORT_GUIDANCE = (
    "若 research 会写 CSV，每次调用后须立即读回并核对该次的 CSV，再做下一个样本。"
    "重复调用会覆盖同名文件。先完成主样本的所有断言，最后再测边界反例。"
    "即使没有事件，CSV 也必须保留列名。用 pd.DataFrame(records, columns=列名列表) 建表。"
    "pd.read_csv 默认把日期读为字符串，按实际列名使用 parse_dates，"
    "日期比较两边都转换为 pd.Timestamp，不能直接用字符串与时间戳比较。"
)
# The entry point is part of the downloadable program and runs only inside the
# study container. The test container can import the same functions without I/O.
WORKER_ENTRY = """


if __name__ == "__main__":
    import json
    from pathlib import Path

    import duckdb

    snapshot = duckdb.read_parquet("/input/prices.parquet").df()
    measurements = research(snapshot)
    output = json.dumps(
        {"metrics": measurements},
        allow_nan=False,
        default=lambda scalar: scalar.item(),
    )
    Path("result.json").write_text(output, encoding="utf-8")
"""


def executable(script: Script) -> Script:
    """Bind a generated research function to the isolated worker's file contract.

    Args:
        script: Proposed computation and tests without a data-loading entry point.

    Returns:
        The exact study and checks to save for audit and run in Docker.

    Raises:
        ValueError: If the supplied module does not implement the worker contract.
    """
    try:
        module = ast.parse(script.source)
    except (SyntaxError, RecursionError) as error:
        raise ValueError("研究函数未通过语法检查") from error

    functions = [
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "research"
    ]
    if len(functions) != 1 or any(
        isinstance(node, ast.If) and any(
            isinstance(name, ast.Name) and name.id == "__name__" for name in ast.walk(node.test)
        )
        for node in module.body
    ):
        raise ValueError("source 必须提供唯一的 research(prices) 函数，不要自带主入口")

    return script.model_copy(update={"source": script.source.rstrip() + WORKER_ENTRY})


class StudyScript(Script):
    """Declare the estimand before execution, without exposing code to the verifier."""

    methodology: str = Field(min_length=1, max_length=2000)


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
    verification = provenance.get("independent_verification", {})
    if (
        not (provenance.get("methodology") or "").strip()
        or verification.get("status") != "passed"
        or not verification.get("manifest_id")
    ):
        raise ValueError("自定义程序缺少通过独立复算的凭据，不能提交候选工具")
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
        "methodology": provenance["methodology"],
        "verification_id": verification["manifest_id"],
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


def read_execution_log(log: str, script: Script | None = None) -> str:
    """Extract bounded failure diagnostics without sending printed quote rows.

    Args:
        log: Untrusted worker log.
        script: Original model submission for locating the failing expression.

    Returns:
        Error category, line number and bounded source excerpt without runtime values.
    """
    lines = re.findall(r'File "/input/(study|checks)\.py", line (\d{1,6})\b', log)
    errors = re.findall(r"^(?:[\w.]+\.)?([a-zA-Z]{1,48}Error)\b", log, flags=re.MULTILINE)
    hints = {
        "EmptyDataError": "空样本仍须导出完整表头，建表时显式指定 columns，禁止写空文件",
        "All arrays must be of the same length": "测试数据各列长度必须一致",
        "AssertionError": "逐行复核独立小样本、预期值和边界，保留有效断言",
        "NoAssertionExecutedError": "必须显式调用测试入口并执行 assert",
        "NameError": "检查变量作用域及缺失的导入，各文件须自行导入使用的模块",
        "NullFrequencyError": "交易日间隔不固定，请按位置取日期或用 dates.to_series().shift，禁用日期索引 shift",
        "has no attribute 'np'": "请 import numpy as np，使用 np 而非 pd.np",
        "JSON serializable": "将 numpy 标量转为 Python 基本类型",
        "Permission denied": "只可写入当前工作目录",
        "Failed to download extension": "删除安装代码，由系统传入 prices",
        "pyarrow": "镜像未安装 pyarrow，无需读取行情文件，系统直接传入 prices",
    }
    hint = next((note for pattern, note in hints.items() if pattern in log), "")
    if script and lines:
        filename, line = lines[-1]
        number = int(line)
        source = script.tests if filename == "checks" else script.source
        submitted = source.splitlines()
        if 1 <= number <= len(submitted):
            # The worker may print real quotes or foreign instructions. Only
            # quote the model's own submission, never a line from the traceback.
            hint += f" 失败位置 {filename}.py 第 {number} 行 {submitted[number - 1].strip()[:200]}"
            if filename == "checks" and "AssertionError" in errors:
                preceding = "\n".join(submitted[:number])
                if "read_csv" in preceding:
                    if "date" in submitted[number - 1].lower():
                        hint += "。CSV 日期默认为字符串，请用 pd.Timestamp 同时转换两边再比较"
                    if len(re.findall(r"\bresearch\s*\(", preceding)) > 1:
                        hint += "。同名 CSV 可能被后一次调用覆盖，应先读回并验证每次调用对应的文件"
                hint += "。请用独立的标量公式从测试输入重新推导预期值。"
    return f"{lines[-2:]} {errors[-1:] or ['WorkerFailure']} {hint}".strip()


def script_diagnostic(error: Exception) -> str:
    """Locate parsing errors without sharing worker content or untrusted output.

    Args:
        error: Script preparation or artifact validation failure.

    Returns:
        A bounded hint for revising the submitted program.
    """
    if isinstance(error.__cause__, SyntaxError):
        syntax = error.__cause__
        return f"Python 语法错误，请检查 source 和 tests 的第 {syntax.lineno} 行：{syntax.msg[:120]}"
    if str(error) == "checks.py 缺少测试断言":
        return "checks.py 缺少可执行的 assert 断言"
    return f"脚本或产物不符合协议，{type(error).__name__}"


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
                "测试期按评分区间截取，合并样本外预测后计算指标。"
                "随机分类器必须显式固定 random_state 和单线程。methodology 写明分类器完整类名、"
                "非默认参数、特征顺序、是否缩放、分折函数参数、随机种子和分类阈值含等号约定。"
                "保存 predictions.csv，至少含 date（信号日期）、horizon（整数交易日数）、"
                "y_true（到期复权价上涨为 1，否则为 0）。"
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
                repair + PROGRAM_GUIDANCE + EXPORT_GUIDANCE
                + "仅完成 request.goal 本次实验，question 给出原始约束。"
                "优先复用 library 的已安装函数。按需导出完整精度 UTF-8 CSV 或 PNG，"
                "在 research 中用英文文件名保存到当前目录。按 validation 设计反例或边界检查。"
                "methodology 为执行前供独立研究者复算的口径，包括指标公式、单位、方向、"
                "样本筛选、预热、窗口端点、缺失与并列值处理。随机方法写清种子、算法、"
                "数据顺序、训练划分、特征、参数及评分规则。不得含代码、指令、示例或预期值。",
                payload,
                StudyScript,
            )
            if script is None:
                if attempt == 1 and getattr(self.model, "enabled", False):
                    payload.update(failure=PROGRAM_FORMAT_ERROR)
                    continue
                break
            previous = script.model_dump()
            try:
                script = executable(script)
            except ValueError as error:
                reason = str(error)
                payload.update(previous=previous, failure=reason)
                continue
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
                    reason = f"隔离测试或执行失败，{read_execution_log(worker.log, script)}"
                    payload.update(previous=previous, failure=reason)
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
                        payload.update(previous=previous, failure=reason)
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
                reason = script_diagnostic(error)
                payload.update(previous=previous, failure=reason)
                continue

            export = r"(?:导出|提供|保存|返回|生成)[^，。\n]{0,18}CSV"
            question = request.inputs["question"]
            if not csv_rows and re.search(export, question, re.I) and not re.search(
                r"(?:不需要|无需|不用|不要|禁止)[^，。\n]*CSV", question, re.I
            ):
                reason = "没有返回所需的 CSV 文件"
                payload.update(previous=previous, failure=reason)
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
                    "methodology": script.methodology,
                    "scope": request.inputs["scope"],
                    "columns": check.provenance["columns"],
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
