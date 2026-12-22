"""Validated MCP inputs and a small discovery surface over the L2 registry."""

from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import Field, StringConstraints

from execution.sandbox import Script
from execution.sql_worker import MAX_INPUT_TABLES
from financial_core.data import MarketDataStore
from research_tools import RESEARCH_REGISTRY, ToolResult
from research_tools.contracts import StrictModel
from research_tools.datasets import Preparation, Symbol
from research_tools.registry import Identifier, Scalar, ToolFailure

from .python_study import execute_python
from .sql_study import execute_sql
from .studies import Studies


StudyID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
ArtifactID = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

CATEGORY_LABELS = {
    "data": "数据准备",
    "market": "市场行情",
    "visualization": "可视化绘图",
    "factor": "因子分析",
    "strategy": "策略回测",
    "robustness": "稳健性检验",
    "time_series": "时间序列",
    "machine_learning": "机器学习",
    "portfolio": "资产配置",
    "risk": "组合风险",
    "event": "事件研究",
}


class Search(StrictModel):
    """按代码或简称搜索本机沪深股票，最多 50 项。简称取最新记录。"""

    keyword: Nonempty = Field(max_length=80)


class Coverage(StrictModel):
    """查看本地行情覆盖范围。省略 symbol 查全库，指定如 600519.SH 查个股。"""

    symbol: Symbol | None = None


class Prepare(Preparation):
    """冻结股票池、日期闭区间和预热数据，返回新 study_id 与行情 dataset_id。"""


class Catalog(StrictModel):
    """列出注册工具，按关键词匹配工具名、类别、能力或中文说明。"""

    keyword: str = Field(default="", max_length=100)


class Description(StrictModel):
    """按注册名读取单个工具的输入 schema、版本、数据要求和产物类型。"""

    tool: Identifier


class Run(StrictModel):
    """执行注册工具。复用快照时传 study_id 和 inputs.dataset_id。省略 study_id 新建研究。"""

    tool: Identifier
    inputs: dict[str, Any]
    study_id: StudyID | None = None


class QuerySQL(StrictModel):
    """只读 DuckDB SELECT，支持 WITH 和 ? 参数。可查 prices、fundamentals、stock_names。

    在同一 study_id 下用 artifact_id 绑定 input_table，或用 artifact_ids 按顺序绑定
    input_1、input_2 等多张表。两者互斥。返回结果表 artifact_id。
    """

    sql: Nonempty = Field(max_length=16000)
    params: list[Scalar] = Field(default_factory=list, max_length=200)
    study_id: StudyID | None = None
    artifact_id: ArtifactID | None = None
    artifact_ids: list[ArtifactID] | None = Field(
        default=None,
        min_length=2,
        max_length=MAX_INPUT_TABLES,
    )
    preview_rows: int = Field(default=5, ge=0, le=20)


class RunPython(Script):
    """在无网 Docker 中分析本研究的一张表。source 定义 research(prices) 返回数值字典，可导出 CSV、PNG。tests 从 study 导入该函数，顶层执行小样本 assert。"""

    study_id: StudyID
    artifact_id: ArtifactID


class Page(StrictModel):
    """按 study_id 和表 ID 分页读明细。默认 20 行，可限定列，next_offset 为空即结束。"""

    study_id: StudyID
    artifact_id: ArtifactID
    columns: list[str] | None = Field(default=None, min_length=1, max_length=100)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)


class Figure(StrictModel):
    """返回本研究已生成的 PNG 图片。artifact_id 取自工具结果的 artifacts。"""

    study_id: StudyID
    artifact_id: ArtifactID


class Save(StrictModel):
    """将问题、结论、成功调用及证据保存为本地只读归档。保存后无法追加实验。"""

    study_id: StudyID
    title: Nonempty = Field(max_length=160, pattern=r"^[^\r\n]+$")
    question: Nonempty = Field(max_length=4000)
    conclusion: Nonempty = Field(max_length=16000)


class Open(StrictModel):
    """凭 study_id 重新查看归档与产物编号，可指定 task_id 读取某步完整结果。"""

    study_id: StudyID
    task_id: Identifier | None = None


COMMANDS: dict[str, type[StrictModel]] = {
    "search_stocks": Search,
    "inspect_data": Coverage,
    "prepare_dataset": Prepare,
    "list_tools": Catalog,
    "describe_tool": Description,
    "run_tool": Run,
    "query_sql": QuerySQL,
    "run_python": RunPython,
    "read_table": Page,
    "read_figure": Figure,
    "save_research": Save,
    "open_research": Open,
}


def _catalog(keyword: str) -> dict:
    """Filter metadata without sending every tool's validation schema.

    Args:
        keyword: Name, category, capability or Chinese description fragment.

    Returns:
        Count and compact name, category and description entries.
    """
    query = keyword.strip().casefold().replace("_", " ")
    matches = []
    for tool in RESEARCH_REGISTRY.catalog():
        entry = {key: tool[key] for key in ("name", "category", "description")}
        category = entry["category"]
        entry["category_label"] = CATEGORY_LABELS.get(category, category)
        terms = [*entry.values(), *tool["capabilities"]]
        if any(query in term.casefold().replace("_", " ") for term in terms):
            matches.append(entry)
    return {"count": len(matches), "tools": matches}


def _result(result: ToolResult) -> dict:
    """Expose convenient handles without altering the L2 record."""
    response = result.model_dump(mode="json")
    if result.status == "success":
        response["study_id"] = result.run_id
        if "dataset_id" in result.provenance:
            response["dataset_id"] = result.provenance["dataset_id"]
    return response


def _open(request: Open, studies: Studies) -> dict:
    """Return archived metadata or the selected full call.

    Args:
        request: Archive ID and optional task ID.
        studies: Store for the current connection.

    Returns:
        Report with compact step references or one complete measurement.
    """
    report = studies.open_report(request.study_id)
    if request.task_id is not None:
        for result in report.calls:
            if result.task_id == request.task_id:
                return _result(result)
        raise ValueError("此研究中没有对应的 task_id。")

    summary = report.model_dump(exclude={"calls"})
    summary["calls"] = [
        result.model_dump(include={"task_id", "tool", "summary", "artifacts"})
        for result in report.calls
    ]
    return summary


def _query(command: QuerySQL, studies: Studies) -> dict:
    """Return a short optional preview while keeping the complete verified table.

    Args:
        command: Statement, bindings, study reference and preview size.
        studies: Connection-local store.

    Returns:
        Successful SQL result and the handle used by read_table or run_python.
    """
    if command.artifact_id and command.artifact_ids:
        raise ValueError("单表用 artifact_id，多表用 artifact_ids，不能同时提供。")
    if (command.artifact_id or command.artifact_ids) and command.study_id is None:
        raise ValueError("引用研究表时必须指定对应的 study_id。")
    result = studies.run(
        command.study_id,
        "query_sql",
        command.model_dump(exclude={"study_id", "preview_rows"}, exclude_none=True),
        executor=execute_sql,
    )
    table_id = result.artifacts[0].id
    response = _result(result)
    response["artifact_id"] = table_id
    if command.preview_rows:
        page = studies.context(result.run_id).read_page(
            table_id,
            columns=None,
            offset=0,
            limit=command.preview_rows,
        )
        if len(json.dumps(page, ensure_ascii=False)) <= 12000:
            response["preview"] = page
        else:
            response["warnings"].append("预览过大，请使用 read_table 指定列和行数。")
    return response


def execute(command: StrictModel, studies: Studies) -> dict | bytes:
    """Route a validated operation, isolating both custom endpoints from run_tool.

    Args:
        command: Instance of an allowlisted command.
        studies: Per-connection study manager.

    Returns:
        JSON response or a verified PNG.
    """
    match command:
        case Search():
            return {"stocks": MarketDataStore().search(command.keyword)}
        case Coverage():
            return MarketDataStore().inspect(command.symbol)
        case Prepare():
            return _result(studies.run(None, "prepare_dataset", command.model_dump()))
        case Catalog():
            return _catalog(command.keyword)
        case Description():
            try:
                manifest = RESEARCH_REGISTRY[command.tool].describe()
            except ToolFailure as failure:
                raise ValueError(failure.error.message) from failure
            manifest.pop("output_schema")
            return manifest
        case Run():
            return _result(studies.run(command.study_id, command.tool, command.inputs))
        case QuerySQL():
            return _query(command, studies)
        case RunPython():
            result = studies.run(
                command.study_id,
                "run_python",
                command.model_dump(exclude={"study_id"}),
                executor=execute_python,
            )
            return _result(result)
        case Page():
            context = studies.context(command.study_id)
            return context.read_page(
                command.artifact_id,
                command.columns,
                command.offset,
                command.limit,
            )
        case Figure():
            context = studies.context(command.study_id)
            if context.refs.get(command.artifact_id, {}).get("format") != "png":
                raise ValueError("该图不属于本研究或格式错误。")
            content, _ = context.read_file(command.artifact_id)
            return content
        case Save():
            return studies.save(**command.model_dump())
        case Open():
            return _open(command, studies)
        case _:
            raise ValueError("不支持该 MCP 操作。")
