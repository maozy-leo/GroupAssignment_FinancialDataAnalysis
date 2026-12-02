"""Run an isolated BaoStock query with one reconnect for an expired provider session."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic


_LOCK_PATH = Path("/tmp") / f"stockresearch-baostock-{os.getuid()}.lock"
_LOCK_FD_ENV = "STOCKRESEARCH_BAOSTOCK_LOCK_FD"


class ProviderError(ValueError):
    """An incomplete provider request that must not be published."""


@contextmanager
def provider_session_lock() -> Iterator[int]:
    """Serialize SDK logins across local jobs, GUI sessions and direct worker runs.

    Yields:
        Descriptor for the exclusive lock. Subprocess workers inherit the same
        open file description so a parent crash cannot release their active slot.
    """
    inherited = os.environ.get(_LOCK_FD_ENV, "")
    if inherited.isdecimal():
        descriptor = int(inherited)
        try:
            is_shared = os.path.samestat(os.fstat(descriptor), _LOCK_PATH.stat())
        except OSError:
            is_shared = False
        if is_shared:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield descriptor
            return

    descriptor = os.open(_LOCK_PATH, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield descriptor
    finally:
        os.close(descriptor)


def _is_expired(detail: str) -> bool:
    """Match the explicit provider session error independently of other SDK log lines."""
    if re.search(r"100010(?:05|06|11)|黑名单|并发限制", detail):
        return False
    return bool(re.search(r"(?<!\d)10001001(?!\d)|用户未登录|会话已失效", detail))


def fetch_baostock(module: str, request: dict, timeout: float) -> dict:
    """Run a market or factor request in a fresh SDK process, within a total time limit.

    Args:
        module: BaoStock worker module, either baostock_feed or factor_feed.
        request: Fully specified symbols, inclusive dates and optional factor fields.
        timeout: Network worker wall time in seconds after the shared provider slot
            becomes available, shared by both attempts.

    Returns:
        The complete JSON object returned by the successful worker.

    Raises:
        ProviderError: The source times out, returns invalid data, or fails after reconnection.
    """
    if module not in {"baostock_feed", "factor_feed"}:
        raise ValueError(f"未知 BaoStock 请求类型 {module!r}。")
    with provider_session_lock() as descriptor:
        return _run_worker(
            module,
            request,
            timeout,
            descriptor,
        )


def _run_worker(
    module: str,
    request: dict,
    timeout: float,
    descriptor: int,
) -> dict:
    """Run one bounded query and its possible session reconnect under the caller's slot.

    Args:
        module: Validated provider worker module name.
        request: JSON query to pass to the worker.
        timeout: Combined execution budget in seconds.
        descriptor: Open parent lock inherited by the isolated child process.

    Returns:
        The complete JSON response from a successful worker.
    """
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
                pass_fds=(descriptor,),
                env={**os.environ, _LOCK_FD_ENV: str(descriptor)},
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
