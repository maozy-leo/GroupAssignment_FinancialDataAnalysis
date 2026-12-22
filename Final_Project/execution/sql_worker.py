"""Execute a single analytical SELECT in a no-network, read-only Docker worker."""

import base64
import json
from pathlib import Path

import duckdb


MARKET = "/input/market.duckdb"
OUTPUT = Path("/work/query.parquet")
MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_BYTES = 8 * 1024**2
MAX_ROW_TEXT = 16 * 1024
MAX_INPUT_TABLES = 8
MARKET_TABLES = {"prices", "fundamentals", "stock_names"}
TABLE_NODES = {"BASE_TABLE", "EMPTY", "JOIN", "SUBQUERY", "EXPRESSION_LIST"}
SCALAR_TYPES = {
    "BOOLEAN", "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
    "FLOAT", "DOUBLE", "DECIMAL", "VARCHAR", "DATE", "TIME", "TIMESTAMP",
    "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "TIMESTAMP WITH TIME ZONE",
}


def _check_tree(node: object, tables: set[str]) -> None:
    """Allow only named relations, nested queries and local CTEs in the DuckDB AST.

    Args:
        node: One JSON node from the same DuckDB parser used for execution.
        tables: Permitted unqualified tables in the enclosing scope.

    Returns:
        None. Rejects external scans, table functions and introspection.
    """
    if isinstance(node, list):
        for item in node:
            _check_tree(item, tables)
        return
    if not isinstance(node, dict):
        return

    kind = node.get("type")
    if "sample" in node and "alias" in node and kind not in TABLE_NODES:
        raise ValueError("只允许查询行情表、授权表、子查询和 CTE，不支持表函数或外部扫描。")
    if kind == "BASE_TABLE":
        name = node["table_name"].casefold()
        schema = node["schema_name"].casefold()
        if node["catalog_name"] or schema not in {"", "main"} or name not in tables:
            raise ValueError("表名不在允许范围内，请使用行情表或已绑定的 input_table、input_1 等。")
        if schema and name not in MARKET_TABLES:
            raise ValueError("CTE 和研究结果表请使用不带 schema 的表名。")
    if kind == "RECURSIVE_CTE_NODE":
        raise ValueError("不支持递归 CTE。")

    function = node.get("function_name", "").casefold()
    if function.startswith(("duckdb_", "pragma_", "read_", "write_")) or function in {
        "query", "query_table", "current_setting", "getvariable", "getenv",
        "nextval", "currval", "setseed", "json_execute_serialized_sql",
    }:
        raise ValueError("不允许使用外部读写、动态查询或配置函数。")

    # Each CTE can refer to earlier entries. A CTE name must not legitimize
    # an unrelated base table in its own definition or an enclosing query.
    scope = tables.copy() if "cte_map" in node else tables
    for entry in node.get("cte_map", {}).get("map", []):
        _check_tree(entry["value"], scope)
        scope.add(entry["key"].casefold())
    for key, child in node.items():
        if key != "cte_map":
            _check_tree(child, scope)


def _validate(db: duckdb.DuckDBPyConnection, sql: str, tables: set[str]) -> None:
    """Require exactly one ordinary SELECT, including SELECT with a WITH clause.

    Args:
        db: Locked, read-only connection in the worker.
        sql: Untrusted statement text.
        tables: Allowed base relations.

    Returns:
        None after syntax and table checks.
    """
    statements = db.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("sql 只能包含一条 SELECT 或 WITH … SELECT。")

    tree = json.loads(db.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    if tree["error"] or len(tree["statements"]) != 1:
        raise ValueError("仅接受可解析的单条 SELECT 查询。")
    _check_tree(tree["statements"][0]["node"], tables)


def _read_output(db: duckdb.DuckDBPyConnection) -> bytes:
    """Bound both compressed size and the text expanded by a paged read.

    Args:
        db: Locked connection that wrote the fixed output path.

    Returns:
        Validated Parquet bytes with all original rows.
    """
    table = db.read_parquet(str(OUTPUT))
    if OUTPUT.stat().st_size > MAX_BYTES or table.count("*").fetchone()[0] > MAX_ROWS:
        raise ValueError("结果超过 100000 行或 8 MiB，请聚合、筛选或显式 LIMIT。")

    # Parquet can store repeated long strings just once. Project by position
    # so aliases chosen in user SQL never become part of an expression.
    sizes = [
        f"coalesce(strlen(#{index}), 0)"
        for index, dtype in enumerate(table.types, start=1)
        if str(dtype) == "VARCHAR"
    ]
    if sizes:
        largest = table.aggregate(f"max({' + '.join(sizes)})").fetchone()[0]
        if largest is not None and largest > MAX_ROW_TEXT:
            raise ValueError("单行文本合计超过 16 KiB，请截短文本列。")
    return OUTPUT.read_bytes()


def _bind_inputs(db: duckdb.DuckDBPyConnection) -> set[str]:
    """Bind verified files under server-owned table names before locking the reader.

    Args:
        db: Worker connection with access to the private input mount.

    Returns:
        Names of the available study tables, in addition to the market tables.
    """
    tables: set[str] = set()
    for index in range(MAX_INPUT_TABLES + 1):
        filename = "snapshot.parquet" if index == 0 else f"snapshot_{index}.parquet"
        path = Path("/input") / filename
        if not path.is_file():
            continue

        name = "input_table" if index == 0 else f"input_{index}"
        db.execute(f"CREATE TEMP TABLE {name} AS FROM read_parquet(?)", [str(path)])
        tables.add(name)
    return tables


def _query(sql: str, params: list[int | float | str | bool | None]) -> bytes:
    """Materialize a bounded query while retaining native column types.

    Args:
        sql: SQL with optional positional placeholders.
        params: Scalar values bound separately by DuckDB.

    Returns:
        Parquet bytes for the entire result, never a silently truncated prefix.
    """
    config = {
        "threads": "1",
        "memory_limit": "512MB",
        "max_temp_directory_size": "0B",
        "python_enable_replacements": "false",
        "autoinstall_known_extensions": "false",
        "autoload_known_extensions": "false",
        "allow_community_extensions": "false",
        "allow_persistent_secrets": "false",
    }
    with duckdb.connect(MARKET, read_only=True, config=config) as db:
        tables = MARKET_TABLES | _bind_inputs(db)

        # No user SQL is parsed before locking the connection. The only file
        # exception is the fixed output inside this container's disposable tmpfs.
        db.execute("SET allowed_paths = ?", [[str(OUTPUT)]])
        db.execute("SET enable_external_access = false")
        db.execute("SET lock_configuration = true")
        _validate(db, sql, tables)
        result = db.sql(sql, params=params or None).limit(MAX_ROWS + 1)
        if len(result.columns) > MAX_COLUMNS:
            raise ValueError(f"结果最多 {MAX_COLUMNS} 列，请缩小选择范围。")
        if any(str(dtype).split("(")[0] not in SCALAR_TYPES for dtype in result.types):
            raise ValueError("请将复杂类型转换为数字、日期、时间、布尔值或文本。")
        result.write_parquet(str(OUTPUT))
        return _read_output(db)


def main() -> None:
    """Run the fixed input file and send a bounded reply to the host.

    Returns:
        None. Emits a WorkerReply JSON envelope on standard output.
    """
    try:
        request = json.loads(Path("/input/query.json").read_bytes())
        encoded = base64.b64encode(_query(request["sql"], request["params"])).decode("ascii")
        reply = {"exit_code": 0, "log": "", "files": {"query.parquet": encoded}}
    except (ValueError, duckdb.Error, RecursionError) as error:
        message = str(error).partition("\n")[0][:400] or "SQL 执行失败"
        reply = {"exit_code": 1, "log": message, "files": {}}
    print(json.dumps(reply, ensure_ascii=False))
