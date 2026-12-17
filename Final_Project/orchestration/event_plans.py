"""Bind explicitly authorized full-market events to a fixed sequence of L2 capabilities."""

from __future__ import annotations

import re

from pydantic import Field

from financial_core.event_detection import EventType
from research_tools.contracts import StrictModel


_PATTERNS = {
    "st_enter": r"戴帽|进入\s*ST",
    "st_exit": r"摘帽|退出\s*ST",
    "suspend_resume": r"复牌",
    "limit_up": r"涨停(?!价)|涨跌停(?!价)",
    "limit_down": r"跌停(?!价)",
    "extreme_move_pos": r"极端(?:上涨|涨跌|暴涨)",
    "extreme_move_neg": r"极端(?:下跌|涨跌|暴跌)",
}
EVENT_LABELS = {
    "st_enter": "ST 戴帽",
    "st_exit": "ST 摘帽",
    "suspend_resume": "复牌",
    "limit_up": "涨停",
    "limit_down": "跌停",
    "extreme_move_pos": "极端上涨",
    "extreme_move_neg": "极端下跌",
}
POOL_LABELS = {"non_st": "非 ST 对照", "still_st": "持续 ST 对照", "clean": "同业对照"}
EVENT_INPUTS = {
    "get_event_features": "events",
    "match_controls": "event_features",
    "matched_event_study": "matches",
    "summarize_event_windows": "observations",
    "estimate_matched_did": "matches",
}


class EventPlan(StrictModel):
    """User-specified event families and optional matched analysis parameters."""

    kinds: list[EventType] = Field(min_length=1, max_length=7)
    matched: bool = False
    still_st: bool = False
    compare_pools: bool = False
    did: bool = False
    neighbors: int | None = Field(default=None, ge=1, le=10)
    sample_limit: int = Field(default=500, ge=1, le=5000)
    placebo: bool = False


def event_options(text: str, previous: dict | None = None) -> EventPlan | None:
    """Recognize market-wide events or an explicit revision of an existing study.

    Args:
        text: User message including any requested match or DID specification.
        previous: Serialized event design, only for a follow-up in this thread.

    Returns:
        A typed design or None when no whole-market event is requested.
    """
    kinds = [key for key, pattern in _PATTERNS.items() if re.search(pattern, text, re.I)]
    if not kinds and not previous:
        return None
    settings = dict(previous or {})
    if kinds and settings.get("kinds") != kinds:
        settings = {"kinds": kinds}
    if re.search("匹配|倾向得分|PSM|DID|双重差分|安慰剂|平行趋势", text, re.I):
        settings["matched"] = True
    if re.search("双重差分|DID", text, re.I):
        settings["did"] = not bool(re.search(r"不(?:用|做|要)\s*(?:DID|双重差分)", text, re.I))
    if "安慰剂" in text:
        settings["placebo"] = True
    non_st = bool(re.search(r"非\s*ST", text, re.I))
    if re.search(r"(?:仍|持续|保持)\s*(?:为)?\s*ST", text, re.I):
        settings.update(still_st=True, compare_pools=non_st, matched=True)
    elif non_st and "对照" in text:
        settings.update(still_st=False, compare_pools=False, matched=True)
    if match := re.search(r"1\s*[:：比∶]\s*(\d+)", text):
        settings.update(neighbors=int(match[1]), matched=True)
    if sample := re.search(r"(?:抽取|抽样|最多|上限)\s*(\d+)\s*(?:个|起|条)?", text):
        settings["sample_limit"] = int(sample[1])
    if settings.get("still_st") and settings["kinds"] != ["st_exit"]:
        raise ValueError("仍 ST 对照仅适用于单独的摘帽研究")
    return EventPlan.model_validate(settings)


def event_steps(
    plan: EventPlan,
    window: int,
    horizons: list[int] | None = None,
) -> list[tuple[str, dict]]:
    """Expand a market grant into ordered atomic calls without artifact IDs.

    Args:
        plan: Explicit event design validated by the planner.
        window: Maximum post-event trading day inclusive.
        horizons: Optional additional horizons on the same sample.

    Returns:
        Tool names and parameters. ToolAgent attaches the current task's
        references and observation cutoff at execution time.
    """
    steps: list[tuple[str, dict]] = []
    windows = [[0, day] for day in (horizons or [window])]
    if [0, 0] not in windows:
        windows.append([0, 0])
    windows.extend([1, day] for day in (horizons or [window]) if day)
    if plan.placebo:
        windows.append([-40, -20])

    for kind in plan.kinds:
        is_st = kind in {"st_enter", "st_exit"}
        if is_st and not plan.matched:
            direction = "exit" if kind == "st_exit" else "enter"
            steps.append(("event_study", {"direction": direction}))
            if horizons:
                steps.append(("summarize_event_windows", {"windows": windows}))
            continue

        steps.append(("detect_events", {
            "event_type": kind,
            "max_events": plan.sample_limit,
            "min_post": max(window, 20 if plan.still_st else 0),
            "seed": 20261218 if kind == "limit_down" else 20261217,
        }))
        pools = ["non_st" if is_st else "clean"]
        if plan.still_st:
            pools = ["non_st", "still_st"] if plan.compare_pools else ["still_st"]
        for pool in pools:
            steps.extend([
                ("get_event_features", {"control_pool": pool}),
                ("match_controls", {
                    "method": "propensity" if is_st else "nearest",
                    "k": plan.neighbors or (1 if pool == "still_st" else 3),
                }),
                ("matched_event_study", {
                    "first_day": -40 if plan.placebo else -10,
                    "last_day": window,
                }),
                ("summarize_event_windows", {"windows": windows}),
            ])
            if plan.did:
                steps.append(("estimate_matched_did", {"last_day": window}))
    return steps
