"""Generate and test a factor calculation independently of research planning."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from ..models.factor_code import TEMPLATE, check_factor_code


GUIDE = (
    "你负责把因子定义翻译成固定模板的函数体。返回 JSON 对象，包含 body 字符串；"
    "缺少输入或算子时返回 error 字符串，说明缺口。函数体从第 1 列开始，无 Markdown。"
    "模板中的 OHLC 为复权价，volume 为成交股数，amount 为成交额（元）。"
    "每个字段都是日期×股票的面板。可写最多 16 次单变量赋值和一条 return。"
    "可用 + - * / 和 < <= > >=，abs(x), log(x), rank(x)（同行截面百分位），"
    "clip(x,数值下限,数值上限), where(条件,x,y), corr(x,y,窗口)，"
    "lag/diff/ret/mean/std/ema/zscore/ts_min/ts_max/ts_sum(x,正整数窗口)。"
    "时序窗口仅使用当日和历史数据，长度不超过 756。禁止导入、属性访问及索引。"
    "最终输出中的除零、无穷和 NaN 均保存为缺失。定义要求分母为零时留空，可直接返回比值。"
    "运行器处理数据读取、对齐、缺值与结果发布。简单定义可只返回单行表达式。\n" + TEMPLATE
)


def generate_factor(
    client: OpenAI,
    model: str,
    definition: str,
) -> dict[str, Any]:
    """Translate a definition and give the factor author bounded feedback for repair.

    Args:
        client: Configured chat-completions client, owned by the calling session.
        model: Configured model identifier.
        definition: Natural language factor definition and requested windows.

    Returns:
        Validated research-node parameters and a diagnostic from deterministic test data.
    """
    messages = [{"role": "system", "content": GUIDE}, {"role": "user", "content": definition}]
    for _ in range(3):
        reply = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=1800,
            extra_body={"thinking": {"type": "disabled"}},
        )
        content = reply.choices[0].message.content or ""
        try:
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("应返回包含 body 的对象。")
            if result.get("error"):
                return {"error": str(result["error"])[:1000]}
            body = result.get("body")
            if not isinstance(body, str):
                raise ValueError("缺少 body 字符串。")
            count = check_factor_code(body)
            return {
                "tool": "factor_code",
                "inputs": {"prices": "market"},
                "params": {"body": body},
                "test": {"finite_sample_values": count, "prefix_invariance": True},
            }
        except ValueError as error:
            detail = str(error)
            messages.extend(
                [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"试算失败，请修正。{detail}"},
                ]
            )
    raise ValueError(f"因子代码三次试算未通过：{detail}")
