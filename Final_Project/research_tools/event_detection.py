"""Registered tools for price limits, event dates and candidate controls."""

from pydantic import Field

from financial_core import data, event_detection

from .contracts import StrictModel
from .datasets import Day, Reference, Selection, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


LIMIT_WARNING = (
    "涨跌停按课程板块、ST 和日期规则近似计算，使用复权因子修正前收。"
    "未覆盖上市初期等特殊交易规则，收盘触板不代表盘中可成交。"
)


@RESEARCH_REGISTRY.register(
    "market",
    ("price_limits",),
    requires=("prices", "trading_calendar"),
)
def price_limits(params: Selection, call: Experiment) -> str:
    """按板块、ST 和日期推算涨跌停价，识别收盘涨跌停及一字板。

    Args:
        params: Authorized market slice or a bounded universe and period.
        call: Experiment receiving estimated daily levels and counts.

    Returns:
        Number of limit closes across the scoring period.
    """
    sample = select(params, call, warmup=1)
    before = sample.prices["date"].lt(sample.start)
    require_samples(int(before.any()), 1, "预热交易日")
    levels = event_detection.price_limits(sample.prices, sample.start, sample.end)
    call.tables["price_limits"] = levels
    call.metrics.update({
        "n_rows": len(levels),
        "n_limit_up": int(levels.at_limit_up.sum()),
        "n_limit_down": int(levels.at_limit_down.sum()),
        "n_one_price": int(levels.one_price_limit.sum()),
        "n_unavailable": int(levels.limit_up.isna().sum()),
    })
    call.warnings.append(LIMIT_WARNING)
    if call.metrics["n_unavailable"]:
        call.warnings.append("缺少前收、复权因子或板块规则时限价留空，相关记录不计入触板数。")
    return (
        f"共 {len(levels)} 个证券交易日，收盘涨停 {call.metrics['n_limit_up']} 次，"
        f"跌停 {call.metrics['n_limit_down']} 次"
    )


class EventDetectionRequest(StrictModel):
    """One event family and the last permitted date of follow-up."""

    start: Day
    end: Day
    event_type: event_detection.EventType
    min_pre: int = Field(default=250, ge=0, le=2000)
    min_post: int = Field(default=60, ge=0, le=2000)
    max_events: int = Field(
        default=event_detection.MAX_EVENTS,
        ge=1,
        le=event_detection.MAX_EVENTS,
    )
    seed: int = Field(default=20261217, ge=0, le=2**32 - 1)


def _record_source(call: Experiment, revision: str) -> None:
    """Ensure the local source did not change during this computation."""
    if str(data.DATABASE.stat().st_mtime_ns) != revision:
        raise ValueError("读取过程中行情库发生更新，请重新检测事件")
    call.provenance.update(source="market.duckdb", revision=revision)


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "events"),
    requires=("prices", "trading_calendar"),
)
def detect_events(params: EventDetectionRequest, call: Experiment) -> str:
    """从全市场检测 ST 戴帽摘帽、复牌、涨跌停或极端涨跌事件，按种子限量抽样。

    Args:
        params: Event family, date bounds, coverage requirements and sampling.
        call: Experiment receiving the filtered event table and coverage counts.

    Returns:
        Number of eligible and sampled events for the requested family.
    """
    revision = str(data.DATABASE.stat().st_mtime_ns)
    rules = event_detection.Detection(**params.model_dump(exclude={"start", "end"}))
    call.collect(event_detection.detect_events(params.start, params.end, rules))
    _record_source(call, revision)
    call.tables["events"]["revision"] = revision
    call.warnings.append(
        "事件前后观察数按个股记录计，预热可早于 start，随访截止 end。"
        "要求后续观察会排除部分退市和尾部事件，结果仅作历史描述。"
    )
    if params.event_type in {"st_enter", "st_exit"}:
        call.warnings.append("按相邻两条日线的 ST 切换且当日可交易识别，事件日可能晚于公告。")
    elif params.event_type == "suspend_resume":
        call.warnings.append("取连续停牌至少 5 个观测后的复牌日，剔除当日 ST 状态变化。")
    else:
        call.warnings.append(LIMIT_WARNING)
        if params.event_type in {"limit_up", "limit_down"}:
            call.warnings.append("同股同类涨跌停相隔至少 20 个观测，间隔从上次保留的事件计。")
        else:
            call.warnings.append("极端涨跌按当日复权收益绝对值至少 15% 定义，剔除触板及一字板。")
    if call.metrics["sampled"]:
        call.warnings.append(f"候选数超过 max_events，按 seed={params.seed} 无放回抽样。")
    return (
        f"{params.event_type} 共 {call.metrics['n_eligible']} 个合格事件，"
        f"保留 {call.metrics['n_events']} 个"
    )


class EventFeatureRequest(Reference):
    """A detected event reference and the intended comparison population."""

    control_pool: event_detection.ControlPool = "non_st"
    min_pre: int = Field(default=250, ge=0, le=2000)


@RESEARCH_REGISTRY.register(
    "event",
    ("event_features",),
    requires=("events", "prices", "fundamentals"),
)
def get_event_features(params: EventFeatureRequest, call: Experiment) -> str:
    """提取事件前市值、估值、收益、波动和换手，构建同日同行业候选对照。

    Args:
        params: Authorized event table and candidate eligibility criteria.
        call: Experiment receiving one treated row and any eligible controls per event.

    Returns:
        Size of the event panel before missing-value exclusions or matching.
    """
    events = call.read(params.artifact_id, {"event_id", "event_date", "symbol"})
    revision = str(data.DATABASE.stat().st_mtime_ns)
    if "revision" in events and not events["revision"].eq(revision).all():
        raise ValueError("事件检测后行情库发生更新，请重新检测事件")
    features = event_detection.get_event_features(events, params.control_pool, params.min_pre)
    _record_source(call, revision)
    features["revision"] = revision
    call.tables["event_features"] = features
    call.provenance["artifact_id"] = params.artifact_id
    call.metrics.update({
        "n_events": len(events),
        "n_candidate_controls": len(features) - len(events),
        "n_without_controls": int(features.groupby("event_id").size().eq(1).sum()),
    })
    call.warnings.append(
        "匹配特征仅取 feature_date 之前的观测，复牌股回溯到停牌之前。"
        "行业按事件日确定。估值与行业缺少可靠的披露时刻，匹配前仍需检查缺失值。"
    )
    if params.control_pool == "still_st":
        call.warnings.append("仍 ST 对照要求事件日起连续 21 个观测为 ST，事后筛选不可用作交易信号。")
    if params.control_pool == "clean":
        call.warnings.append("对照剔除当日复牌、触板、一字板或绝对收益至少 15% 的股票。")
    return f"{len(events)} 个事件，匹配前有 {len(features) - len(events)} 条候选对照"
