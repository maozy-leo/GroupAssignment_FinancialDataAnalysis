"""Bind ordered study tables to an isolated read-only DuckDB worker."""

from subprocess import TimeoutExpired

from execution.sandbox import IMAGE, ExecutionManager
from financial_core.data import DATABASE
from research_tools import Artifact, ToolRequest, ToolResult
from workspace.artifacts import ArtifactContext


def _snapshots(request: ToolRequest, context: ArtifactContext) -> bytes | list[bytes] | None:
    """Validate all grants before loading any Parquet inputs.

    Args:
        request: SQL request with a single handle or an ordered list of handles.
        context: The current study's verified artifact store.

    Returns:
        Single input bytes, multiple ordered inputs or None for a standalone query.
    """
    single = request.inputs.get("artifact_id")
    handles = [single] if single else request.inputs.get("artifact_ids")
    if not handles:
        return None
    for index, handle in enumerate(handles, start=1):
        if context.refs.get(handle, {}).get("format") != "parquet":
            name = "artifact_id" if single else f"input_{index}"
            raise ValueError(f"{name} 必须引用本研究已授权的 Parquet 表。")

    contents = [context.read_file(handle)[0] for handle in handles]
    return contents[0] if single else contents


def execute_sql(request: ToolRequest, context: ArtifactContext) -> ToolResult:
    """Freeze a complete SELECT result with provenance and a scoped reference.

    Args:
        request: Validated statement, scalar parameters and optional artifact IDs.
        context: Current study's authorized tables and content-addressed storage.

    Returns:
        Table dimensions, column names and the query_result reference.
    """
    inputs = request.inputs
    snapshot = _snapshots(request, context)

    if not DATABASE.is_file():
        raise ValueError("缺少只读行情库 database/market.duckdb。")
    before = DATABASE.stat()
    try:
        content = ExecutionManager().query(inputs["sql"], inputs["params"], snapshot)
    except (TimeoutError, TimeoutExpired) as error:
        raise ValueError("SQL 隔离执行超时，请缩小日期范围或简化查询。") from error
    except (RuntimeError, OSError) as error:
        raise ValueError(f"SQL 隔离执行失败，请检查 Docker 服务与 {IMAGE} 镜像。") from error
    after = DATABASE.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise ValueError("查询期间行情库发生更新，请等待同步结束后重新查询。")

    table_id = context.save_query_table(content)
    page = context.read_page(
        table_id,
        columns=None,
        offset=0,
        limit=1,
    )
    rows = page["total_rows"]
    columns = page["columns"]
    return ToolResult(
        **request.model_dump(exclude={"inputs"}),
        status="success",
        summary=f"只读 SQL 得到 {rows} 行、{len(columns)} 列，结果已保存在本研究中。",
        metrics={"n_rows": rows, "n_columns": len(columns)},
        artifacts=[Artifact(id=table_id, type="query_result", format="parquet")],
        provenance={
            "parameters": inputs,
            "columns": columns,
            "image": IMAGE,
            "source": "market.duckdb",
            "revision": f"{before.st_size}-{before.st_mtime_ns}",
        },
    )
