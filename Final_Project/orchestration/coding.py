"""Code Agent library discovery, bounded repair, test and publication protocol."""

from __future__ import annotations

from importlib import import_module
import inspect
import json
from pathlib import Path
import re
from types import FunctionType

from pydantic import Field

from execution.sandbox import ExecutionManager, Script
import financial_core
from research_tools import RESEARCH_REGISTRY, ToolError, ToolRequest, ToolResult
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .model import Model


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
    refs = {ref["type"]: ref["id"] for ref in result["artifacts"]}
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
        Concise documentation for program synthesis.
    """
    return f"{inspect.signature(function)}\n{(inspect.getdoc(function) or '')[:600]}"


def read_execution_log(log: str) -> str:
    """Extract bounded failure diagnostics without sending printed quote rows.

    Args:
        log: Untrusted worker log.

    Returns:
        Error category and traceback line number when available.
    """
    lines = re.findall(r'File "/input/(study|checks).py", line (\d+)', log)
    errors = re.findall(r"^([a-zA-Z]+Error)\b", log, flags=re.MULTILINE)
    return f"{lines[-2:]} {errors[-1:] or ['WorkerFailure']}"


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
        artifacts = []
        provenance = {"dataset_id": dataset_id, "maturity": "experimental"}
        reason = "未获得有效研究代码。请检查模型配置，或尝试已有研究方法。"
        for attempt in (1, 2):
            script = self.model.decide(
                "Code",
                "编写可复现 Python 3.11 研究脚本 source 及独立 checks.py 测试 tests。"
                "优先用 financial_core。可用 research_tools.MemoryContext(prices) 作为 L2 上下文，"
                "对应 dataset_id='prices'。只读 duckdb.read_parquet('/input/prices.parquet').df()，"
                "is_evaluation 为评分期。禁止未来数据、网络、系统命令。定义有文档的可测试函数，"
                "使用类型注解和 Args、Returns 文档，超过三个参数的定义和调用每行一个参数。"
                "用 main 入口将 {'metrics':{英文指标名:有限数字}} 写到当前目录 result.json。"
                "可另存 PNG 或 CSV。测试从 study 导入被测函数，以独立小样本 assert 验证数值与时序。"
                "不能在给定数据下完成时拒绝捏造。",
                payload,
                Script,
            )
            if script is None:
                break
            for name, source in (("study", script.source), ("checks", script.tests)):
                artifacts.append(context.save_artifact(f"{name}_{attempt}", source.encode(), "py"))
            try:
                worker = self.manager.run(script, snapshot)
                artifacts.append(context.save_artifact(
                    f"log_{attempt}", worker.log.encode(), "txt",
                ))
                if worker.exit_code:
                    reason = f"隔离测试或执行失败，{read_execution_log(worker.log)}"
                    payload.update(previous=script.model_dump(), failure=reason)
                    continue
                findings = Findings.model_validate_json(worker.inspect_artifact("result.json"))
                if any(not key.isidentifier() or len(key) > 60 for key in findings.metrics):
                    raise ValueError("指标名应是简短标识符")
                outputs = []
                for name in worker.files:
                    stem, suffix = name.rsplit(".", 1)
                    outputs.append(context.save_artifact(stem, worker.inspect_artifact(name), suffix))
            except (RuntimeError, OSError) as error:
                reason = str(error)
                break
            except (ValueError, KeyError) as error:
                reason = f"脚本或产物不符合协议，{type(error).__name__}"
                payload.update(previous=script.model_dump(), failure=reason)
                continue

            return ToolResult(
                **identity,
                status="success",
                summary="自定义算法已在隔离环境通过测试并完成计算，等待审查",
                metrics=findings.metrics,
                artifacts=artifacts + outputs,
                provenance={**provenance, "tests_passed": True, "attempts": attempt},
            )
        return ToolResult(
            **identity,
            status="failed",
            summary=reason,
            error=ToolError(code="CUSTOM_STUDY_FAILED", message=reason),
            artifacts=artifacts,
            provenance=provenance,
        )
