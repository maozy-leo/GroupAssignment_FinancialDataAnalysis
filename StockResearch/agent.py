"""Online research planner. DeepSeek builds a typed graph through registered tool calls."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import APIError, OpenAI


class AgentError(RuntimeError):
    """An unsuccessful online planning session with an actionable explanation."""


@dataclass(frozen=True)
class Proposal:
    """Validated graph and public metadata about the agent decisions."""

    plan: dict
    trace: list[dict]
    model: str


def _connection() -> tuple[OpenAI, str]:
    """Read DeepSeek configuration without copying credentials into study records."""
    root = Path(__file__).resolve().parents[1]
    settings: dict = {}
    for path in (root.parent / ".env", root / ".env"):
        if path.is_file():
            settings.update(dotenv_values(path, interpolate=False))
    settings.update(os.environ)
    origin = (settings.get("OPENAI_BASE_URL") or "https://api.deepseek.com").rstrip("/")
    url = urlsplit(origin)
    if url.scheme != "https" or url.netloc != "api.deepseek.com" or url.path not in ("", "/v1"):
        raise AgentError("OPENAI_BASE_URL 应为 DeepSeek 官方 HTTPS 地址。")
    if not settings.get("OPENAI_API_KEY"):
        raise AgentError("请在环境变量或项目 .env 中设置 OPENAI_API_KEY。")
    return OpenAI(
        api_key=settings["OPENAI_API_KEY"],
        base_url=origin,
        timeout=75.0,
        max_retries=1,
    ), settings.get("DEEPSEEK_MODEL") or "deepseek-flash"


def _function(name: str, description: str, schema: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": schema},
    }


EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
TOOLS = [
    _function("inspect_snapshot", "查看所选股票池的实际覆盖、真实数据来源和研究窗口。", EMPTY),
    _function("inspect_parent", "读取本次修改所依据的实验计划、各策略的样本绩效。", EMPTY),
    _function(
        "inspect_artifact",
        "读取父实验指定节点结果表的末尾若干行，例如实际权重、成交、训练日期或因子检验。"
        "先用 inspect_parent 查表名。",
        {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "table": {"type": "string"},
                "rows": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["node_id", "table", "rows"],
            "additionalProperties": False,
        },
    ),
    _function(
        "describe_tools",
        "查询金融工具的连接类型、参数的 JSON Schema、技术约束。",
        {
            "type": "object",
            "properties": {"names": {"type": "array", "items": {"type": "string"}}},
            "required": ["names"],
            "additionalProperties": False,
        },
    ),
    _function(
        "propose_plan",
        "提交完整且可执行的研究图。校验失败时参考反馈修改并再次调用。",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "tool": {"type": "string"},
                            "inputs": {
                                "type": "object",
                                "additionalProperties": {"type": "string"},
                            },
                            "params": {"type": "object", "additionalProperties": True},
                        },
                        "required": ["id", "tool", "inputs", "params"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["name", "nodes"],
            "additionalProperties": False,
        },
    ),
    _function(
        "unsupported_request",
        "请求涉及缺失的数据或计算能力时说明具体缺口。",
        {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
    ),
]


def propose(
    prompt: str,
    context: dict,
    catalog: list[dict],
    validate: Callable[[dict], None],
    read_artifact: Callable[[str, str, int], dict] | None = None,
) -> Proposal:
    """Ask a live agent to construct or revise an experiment with typed tools.

    Args:
        prompt: User's research question or requested change.
        context: Pinned market coverage, dates, optional draft and observed parent study.
        catalog: Names, input ports, defaults and parameter schemas.
        validate: Engine validation extended with the selected research universe.
        read_artifact: Optional bounded table reader for the selected parent study.

    Returns:
        Validated graph plus ordered tool-call trace, suitable for replay and audit.

    Raises:
        AgentError: Missing credentials, unsupported request or exhausted planning budget.
    """
    if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 8000:
        raise AgentError("研究问题长度须为 1 至 8000 个字符。")
    client, model = _connection()
    by_name = {spec["name"]: spec for spec in catalog}
    brief = {
        "question": prompt,
        "current_plan": context.get("current_plan"),
        "tools": list(by_name),
        "universe": context["snapshot"]["symbols"],
        "start": context["start"],
        "end": context["end"],
    }
    messages: list[dict] = [
        {
            "role": "system",
            "content": "你是 A 股研究 Agent，把用户的可检验假设编译为实证研究图。用中文给图命名。"
            "先通过 describe_tools 查询所需工具的真实参数和端口。market 是隐式价格输入。"
            "一个结果可供多个下游节点复用，参数放 params，引用的节点名放 inputs。"
            "逐条处理用户明确提出的窗口、费用、调仓频率、模型、基准等条件。仅列适用于当前方法的参数。"
            "用上游自定义因子训练模型时用 learn。对排序或合成分数使用 alpha_mode=rank，"
            "直接解释年化预期收益才使用 annual_return。风险端口须为年化波动率。"
            "需要比较策略时构造同样本同成本的对照分支。需要修改现有研究时保留无关节点，"
            "可用 inspect_parent 查看已有结果，必要时 inspect_artifact 核验成交、权重或诊断。"
            "行业归属仅使用用户或数据源已提供的信息。研究结果由执行引擎计算。"
            "通过 propose_plan 提交，若校验失败请修正。确实无法满足的请求调用 unsupported_request。",
        },
        {"role": "user", "content": json.dumps(brief, ensure_ascii=False)},
    ]
    trace: list[dict] = []
    try:
        for _ in range(8):
            reply = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=4500,
                extra_body={"thinking": {"type": "disabled"}},
            )
            message = reply.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                messages.extend(
                    [
                        {"role": "assistant", "content": message.content or ""},
                        {
                            "role": "user",
                            "content": "请调用 propose_plan 或 unsupported_request 完成本次研究设计。",
                        },
                    ]
                )
                continue
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        call.model_dump(include={"id", "type", "function"}) for call in calls
                    ],
                }
            )
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments)
                    if not isinstance(args, dict):
                        raise ValueError("工具参数须为对象。")
                    if name == "propose_plan":
                        validate(args)
                        trace.append({"tool": name, "status": "ok", "nodes": len(args["nodes"])})
                        return Proposal(args, trace, model)
                    if name == "unsupported_request":
                        raise AgentError(
                            str(args.get("reason") or "目前的数据或工具无法满足该研究。")
                        )
                    if name == "inspect_snapshot":
                        output = context["snapshot"]
                    elif name == "inspect_parent":
                        output = context.get("parent") or {"message": "当前没有父实验。"}
                    elif name == "inspect_artifact":
                        if read_artifact is None:
                            raise ValueError("当前没有可读取的父实验。")
                        rows = args["rows"]
                        if type(rows) is not int or not 1 <= rows <= 12:
                            raise ValueError("rows 必须为 1 至 12 的整数。")
                        output = read_artifact(args["node_id"], args["table"], rows)
                    elif name == "describe_tools":
                        output = [by_name[key] for key in args.get("names", [])]
                    else:
                        raise ValueError("工具未注册。")
                    trace.append({"tool": name, "status": "ok", "arguments": args})
                except (TypeError, ValueError, KeyError) as error:
                    output = {"error": str(error)}
                    trace.append({"tool": name, "status": "invalid", "message": str(error)})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )
    except APIError as error:
        status = getattr(error, "status_code", None) or type(error).__name__
        raise AgentError(f"DeepSeek 请求失败（{status}）。请检查联网、额度和模型配置。") from None
    finally:
        client.close()
    raise AgentError("Agent 在本次调用预算内未能构造有效研究图。请调整研究问题后重试。")
