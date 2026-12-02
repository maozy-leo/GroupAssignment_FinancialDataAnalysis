"""Run an isolated BaoStock query with one reconnect for an expired provider session."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic


class ProviderError(ValueError):
    """An incomplete provider request that must not be published."""


def _is_expired(detail: str) -> bool:
    """Match the explicit provider session error independently of other SDK log lines."""
    return bool(re.search(r"(?<!\d)10001001(?!\d)|用户未登录|会话已失效", detail))


def fetch_baostock(module: str, request: dict, timeout: float) -> dict:
    """Run a market or factor request in a fresh SDK process, within a total time limit.

    Args:
        module: BaoStock worker module, either baostock_feed or factor_feed.
        request: Fully specified symbols, inclusive dates and optional factor fields.
        timeout: Maximum wall time in seconds, shared by both attempts.

    Returns:
        The complete JSON object returned by the successful worker.

    Raises:
        ProviderError: The source times out, returns invalid data, or fails after reconnection.
    """
    if module not in {"baostock_feed", "factor_feed"}:
        raise ValueError(f"未知 BaoStock 请求类型 {module!r}。")
    name = "行情" if module == "baostock_feed" else "因子"
    payload = json.dumps(request)
    deadline = monotonic() + timeout
    for attempt in range(2):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        try:
            result = subprocess.run(
                [sys.executable, "-m", f"StockResearch.{module}"],
                cwd=Path(__file__).resolve().parents[1],
                input=payload,
                text=True,
                capture_output=True,
                timeout=remaining,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ProviderError(f"BaoStock {name}下载超时，请重新获取。") from error
        if result.returncode == 0:
            try:
                data = json.loads(result.stdout)
            except json.JSONDecodeError as error:
                raise ProviderError(f"BaoStock {name}返回的数据不能解码。") from error
            if not isinstance(data, dict):
                raise ProviderError(f"BaoStock {name}响应应为一个完整对象。")
            return data
        lines = result.stderr.strip().splitlines()
        detail = lines[-1] if lines else f"exit {result.returncode}"
        if attempt or not _is_expired(detail):
            raise ProviderError(f"BaoStock {name}下载失败：{detail}")
        # Restart the entire read-only request. Partial rows from the first process are discarded.
    raise ProviderError(f"BaoStock {name}下载超时，请重新获取。")
