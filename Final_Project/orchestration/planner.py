"""Constrained planning with a local interpreter and optional DeepSeek suggestions."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from dotenv import dotenv_values
import pandas as pd
from pydantic import ValidationError
import requests

from financial_core.data import MarketDataStore, market_connection
from research_tools import Plan


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULTS = [{"fast": 20, "slow": 120}, {"fast": 10, "slow": 60}]
PROMPT = """你负责把中文金融研究问题翻译成研究表单。只输出 JSON 对象，只填用户要求改变的字段。
mode 取 baseline（持有）、backtest（单均线策略或公式）、compare（多组均线）、
predict（未来涨跌）、st_enter（全市场 ST 戴帽）、st_exit（全市场 ST 摘帽）。
symbol 仅用用户明确给出的股票代码或原始简称，不能编造。日期 start、end、oos_start 用 YYYY-MM-DD。
均线 variants 是 [{"fast":20,"slow":120}] 形式。费用 commission_bps、slippage_bps、sell_tax_bps 用基点。
预测 horizon 为交易日数，ST 窗口为 window。自定义择时只可写 formula 布尔表达式，限 close、volume、
mean(x,n)、lag(x,n)、ret(x,n)、vol(x,n)、四则运算、比较、and/or/not。禁止任何文件、命令或外部数据。
不提供个股买卖建议。无法支持的问题返回 {"unsupported":true}。"""


def _suggest(query: str, cutoff: str) -> dict | None:
    """Request a parameter patch without sending any observations or local files.

    Args:
        query: Explicit user research question.
        cutoff: Last available local session for interpreting relative dates.

    Returns:
        A proposed patch or None if the provider is disabled or unavailable.
    """
    settings = {**dotenv_values(ENV_FILE), **os.environ}
    token = settings.get("DEEPSEEK_API_KEY")
    base = "https://api.deepseek.com"
    if not token:
        # A generic OpenAI key may belong to another provider.
        base = (settings.get("OPENAI_BASE_URL") or "").rstrip("/")
        token = settings.get("OPENAI_API_KEY")
    if not token or settings.get("RESEARCH_OFFLINE") == "1":
        return None
    if base not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
        return None

    body = {
        "model": settings.get("DEEPSEEK_MODEL") or "deepseek-flash",
        "messages": [
            {"role": "system", "content": f"{PROMPT}\n数据截止 {cutoff}"},
            {"role": "user", "content": query},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": 1000,
        "thinking": {"type": "disabled"},
    }
    try:
        response = requests.post(
            f"{base}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
            timeout=(4, 25),
            allow_redirects=False,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        proposal = json.loads(text)
    except (requests.RequestException, ValueError, IndexError, KeyError, TypeError):
        return None
    return proposal if isinstance(proposal, dict) else None


def _local(query: str, end: str) -> dict:
    """Read common Chinese date, stock, window and method expressions.

    Args:
        query: Research question without secrets.
        end: Available data cutoff as an ISO date.

    Returns:
        An editable parameter patch. Unsupported requests fail explicitly.
    """
    patch: dict = {}
    code = re.search(r"(?<!\d)(\d{6}(?:\.(?:SH|SZ))?)(?!\d)", query.upper())
    if code:
        patch["symbol"] = code[1]
    else:
        with_names = re.sub(r"[\s，、。]", "", query)
        with market_connection() as connection:
            matches = connection.execute(
                "SELECT DISTINCT stock_name FROM stock_names WHERE length(stock_name)>=3 "
                "AND contains(?, stock_name) ORDER BY length(stock_name) DESC",
                [with_names],
            ).fetchall()
        if matches:
            patch["symbol"] = matches[0][0]

    dates = re.findall(r"\d{4}-\d{2}-\d{2}", query)
    if dates:
        patch["start"] = dates[0]
    if len(dates) >= 2:
        patch["end"] = dates[1]
    if match := re.search(r"近([一二两三四五]|[0-9]+)年", query):
        digits = "一二三四五"
        token = match[1].replace("两", "二")
        years = int(token) if token.isdigit() else digits.index(token) + 1
        if not 1 <= years <= 100:
            raise ValueError("近几年应为 1 至 100 的整数")
        patch["start"] = (pd.Timestamp(end) - pd.DateOffset(years=years)).date().isoformat()
        patch["end"] = end

    pairs = re.findall(r"(?<!\d)(\d{1,3})\s*[/／]\s*(\d{1,4})(?!\d)", query)
    if "摘帽" in query or "戴帽" in query:
        patch["mode"] = "st_exit" if "摘帽" in query else "st_enter"
        if days := re.search(r"(\d+)\s*(?:个)?(?:交易)?[日天]", query):
            patch["window"] = int(days[1])
    elif "预测" in query:
        patch["mode"] = "predict"
        if horizon := re.search(r"(\d+)\s*(?:个)?(?:交易)?[日天]", query):
            patch["horizon"] = int(horizon[1])
    elif pairs or "均线" in query or "回测" in query:
        patch["mode"] = "compare" if len(pairs) > 1 or "对比" in query else "backtest"
        if pairs:
            patch["variants"] = [{"fast": int(a), "slow": int(b)} for a, b in pairs]
    elif any(word in query for word in ("基准", "表现", "持有", "收益", "波动", "回撤")):
        patch["mode"] = "baseline"

    for label, name in (
        ("滑点", "slippage_bps"),
        ("佣金", "commission_bps"),
        ("(?:卖出税费|印花税)", "sell_tax_bps"),
    ):
        pattern = label + r"\s*(?:改为|改成|调整到|调整为|设为|为)?\s*(\d+(?:\.\d+)?)\s*(?:bp|个?基点)"
        if cost := re.search(pattern, query, re.I):
            patch[name] = float(cost[1])
    if not patch:
        raise ValueError("无法识别研究请求，请填写具体标的、研究方法或手动设置参数")
    return patch


def _resolve_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if re.fullmatch(r"\d{6}\.(?:SH|SZ)", symbol):
        return symbol
    rows = MarketDataStore().search(symbol)
    exact = [row for row in rows if symbol in (row["symbol"][:6], row["name"].upper())]
    if len(exact or rows) != 1:
        raise ValueError(f"无法唯一识别证券 {symbol}，请使用带交易所的沪深股票代码")
    return (exact or rows)[0]["symbol"]


def normalize(params: dict) -> Plan:
    """Fill missing dates and validate a user-edited plan without invoking a model.

    Args:
        params: The form or CLI parameters, with fees in basis points.

    Returns:
        A typed plan using the same explicit defaults on all surfaces.
    """
    values = dict(params)
    mode = values.get("mode")
    if not isinstance(mode, str):
        raise ValueError("请指定研究方法 mode")
    if not values.get("end"):
        values["end"] = MarketDataStore().inspect()["end"]
    if not values.get("start"):
        if not isinstance(values["end"], str):
            raise ValueError("截止日 end 应为 YYYY-MM-DD")
        values["start"] = (pd.Timestamp(values["end"]) - pd.DateOffset(years=2)).date().isoformat()
    if mode not in {"st_enter", "st_exit"}:
        if not isinstance(values.get("symbol"), str) or not values["symbol"].strip():
            raise ValueError("请指定唯一的沪深股票代码或证券简称")
        values["symbol"] = _resolve_symbol(values["symbol"])
    else:
        values.pop("symbol", None)
    if mode in {"backtest", "compare"} and not values.get("formula"):
        values.setdefault("variants", DEFAULTS[:1] if mode == "backtest" else DEFAULTS)

    try:
        return Plan.model_validate(values)
    except ValidationError as error:
        issue = error.errors()[0]
        field = ".".join(str(key) for key in issue["loc"])
        raise ValueError(f"请核对参数 {field} · {issue['msg']}") from None


def propose(query: str, defaults: dict) -> Plan:
    """Interpret a query, preserving form settings not overridden by the user.

    Args:
        query: Explicit planning request.
        defaults: Visible form values or the parent run's settings.

    Returns:
        Validated proposed parameters for inspection before execution.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError("研究问题应包含 1 至 2000 个字符")
    cutoff = str(MarketDataStore().inspect()["end"])
    proposal = _suggest(query, cutoff)
    if proposal and proposal.get("unsupported"):
        raise ValueError("当前工具不支持该问题，请选择可用方法")
    patch = proposal or _local(query, cutoff)
    settings = {**defaults, **patch, "plan_mode": "DeepSeek" if proposal else "本地规则"}
    if "mode" in patch and patch["mode"] != defaults.get("mode"):
        for name in ("variants", "formula", "oos_start"):
            if name not in patch:
                settings.pop(name, None)
    if "variants" in patch and "formula" not in patch:
        settings.pop("formula", None)
    if settings.get("formula"):
        settings.pop("variants", None)
    return normalize(settings)
