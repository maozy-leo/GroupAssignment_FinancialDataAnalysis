"""Run the Quant Lab MCP server over local standard input and output."""

import base64
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from .api import COMMANDS, execute
from .studies import Studies


ARCHIVE = Path(__file__).resolve().parents[1] / "runtime" / "mcp"
SERVER = Server(
    "quant_lab",
    instructions=(
        "用 search_stocks、inspect_data 确认本机沪深股票与日期，list_tools、describe_tool 查工具。"
        "prepare_dataset 返回 study_id 和 dataset_id，run_tool 复用时传 study_id 和 inputs.dataset_id。"
        "现有工具不足时用 query_sql 自定义只读查询，可用 artifact_ids 联查同一研究的多张表。"
        "run_python 对授权表做隔离分析，两者需要本机 Docker。"
        "按需 read_table、read_figure。草稿仅限本连接，完成后 save_research 归档，"
        "凭 study_id 用 open_research 复查。不会联网、同步行情或调用其他模型。"
    ),
)


@SERVER.list_tools()
async def tools() -> list[types.Tool]:
    """Advertise only the bridge commands, with their strict argument schemas.

    Returns:
        Descriptions and effect hints for MCP discovery.
    """
    return [
        types.Tool(
            name=name,
            description=model.__doc__,
            inputSchema=model.model_json_schema(),
            annotations=types.ToolAnnotations(
                readOnlyHint=name not in {
                    "prepare_dataset", "run_tool", "query_sql", "run_python", "save_research",
                },
                destructiveHint=False,
                openWorldHint=False,
            ),
        )
        for name, model in COMMANDS.items()
    ]


def _response(payload: dict) -> types.CallToolResult:
    """Serve both structured and text clients without encoding images into JSON."""
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=payload.get("status") == "failed",
    )


def _call(name: str, arguments: dict, studies: Studies) -> types.CallToolResult:
    """Validate input and return structured errors without internal tracebacks.

    Args:
        name: Public MCP name.
        arguments: Incoming JSON object.
        studies: Study manager private to this connection.

    Returns:
        Structured JSON or a native image content block.
    """
    try:
        if name not in COMMANDS:
            raise ValueError("未知 MCP 操作，请查看工具列表。")
        command = COMMANDS[name].model_validate(arguments)
        output = execute(command, studies)
        if isinstance(output, bytes):
            image = types.ImageContent(
                type="image",
                mimeType="image/png",
                data=base64.b64encode(output).decode("ascii"),
            )
            return types.CallToolResult(content=[image])
        return _response(output)
    except ValidationError as failure:
        issue = failure.errors()[0]
        field = ".".join(map(str, issue["loc"])) or "arguments"
        message = f"{field} · {issue['msg']}"
    except (ValueError, FileNotFoundError) as failure:
        message = str(failure)
    except Exception:
        logging.exception("MCP command failed: %s", name)
        message = "本地研究操作失败，请检查服务器日志。"
    return _response({"status": "failed", "error": {"message": message}})


async def serve(studies: Studies) -> None:
    """Serve one stdio connection, serializing mutations while keeping RPC responsive.

    Args:
        studies: Connection-local scratch space and archive manager.

    Returns:
        None after the client closes its input stream.
    """
    lock = anyio.Lock()

    @SERVER.call_tool(validate_input=False)
    async def call(name: str, arguments: dict) -> types.CallToolResult:
        # Pydantic validates inside _call so every failure has the same wire format.
        async with lock:
            return await anyio.to_thread.run_sync(
                _call,
                name,
                arguments,
                studies,
            )

    async with stdio_server() as (reader, writer):
        await SERVER.run(reader, writer, SERVER.create_initialization_options())


def main() -> None:
    """Run locally and discard unpublished drafts when the connection closes.

    Returns:
        None. Only explicitly saved studies survive normal shutdown.
    """
    with TemporaryDirectory(prefix="quant-lab-") as temporary:
        anyio.run(serve, Studies(Path(temporary), ARCHIVE))


if __name__ == "__main__":
    main()
