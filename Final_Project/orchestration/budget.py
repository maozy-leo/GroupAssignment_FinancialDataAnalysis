"""Per-exchange resource accounting shared by concurrent research roles."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
import os
from threading import Lock
from time import monotonic
from typing import Self


class BudgetExceeded(ValueError):
    """No further work may start on this exchange."""


@dataclass(frozen=True)
class Limits:
    """Soft time/token thresholds and hard admission limits for new work."""

    rounds: int = 6
    calls: int = 32
    tasks: int = 48
    tokens: int = 180_000
    elapsed_seconds: int = 600


    @classmethod
    def configured(cls, settings: dict | None = None) -> Self:
        """Read positive integer limits, keeping defaults for absent values.

        Args:
            settings: Merged environment and project configuration.

        Returns:
            Resource limits for one exchange.
        """
        settings = os.environ if settings is None else settings
        values = {}
        for key, default in asdict(cls()).items():
            name = f"RESEARCH_MAX_{key.upper()}"
            try:
                value = int(settings.get(name, default))
                if value < 1:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"{name} 必须为正整数") from None
            values[key] = value
        return cls(**values)


class Budget:
    """Admit work atomically and count provider receipts even on invalid output."""

    def __init__(self, limits: Limits, cancelled: Callable[[], bool]) -> None:
        self.limits = limits
        self.cancelled = cancelled
        self.started = monotonic()
        self.lock = Lock()
        self.counts = dict.fromkeys(("rounds", "calls", "tasks", "tokens"), 0)


    def usage(self) -> dict:
        """Snapshot usage without leaking prompts or credentials.

        Returns:
            Counts plus elapsed wall time in seconds.
        """
        with self.lock:
            return {**self.counts, "elapsed_seconds": round(monotonic() - self.started, 2)}


    def admit(self, **increments: int) -> None:
        """Check cancellation and budget before scheduling calls, rounds or tasks.

        Args:
            **increments: Work units about to start, or none for a checkpoint.

        Returns:
            None. In-flight computations can complete after a soft threshold.
        """
        if self.cancelled():
            raise CancelledError
        with self.lock:
            if monotonic() - self.started >= self.limits.elapsed_seconds:
                raise BudgetExceeded("已达到本次研究时间上限")
            if self.counts["tokens"] >= self.limits.tokens:
                raise BudgetExceeded("已达到本次研究 Token 上限")
            labels = {"tasks": "计算任务", "rounds": "研究轮次", "calls": "模型调用"}
            for key, amount in increments.items():
                if self.counts[key] + amount > getattr(self.limits, key):
                    raise BudgetExceeded(f"已达到本次研究的{labels[key]}上限")
            for key, amount in increments.items():
                self.counts[key] += amount


    def charge(self, tokens: int) -> None:
        with self.lock:
            self.counts["tokens"] += tokens
