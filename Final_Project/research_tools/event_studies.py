"""Industry benchmarks, matched events and treatment diagnostics."""

from __future__ import annotations

from typing import Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from financial_core import data, did_diagnostics
from financial_core.data import date_range
from financial_core.econometrics import matched_panel_did
from financial_core.events import EVENT_KEYS, event_diagnostics, study_st, summarize_windows
from financial_core.matched_events import MATCH_COLUMNS, matched_paths
from financial_core.visualization import plot_event_curve

from .contracts import StrictModel
from .datasets import Day, Reference, Selection, Universe, select
from .registry import Experiment, Identifier, RESEARCH_REGISTRY


class EventRequest(StrictModel):
    """Market-wide ST status transitions with an industry benchmark."""

    start: Day
    end: Day
    direction: Literal["enter", "exit"] = "enter"
    window: int = Field(default=20, ge=0, le=60)


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "events", "curve", "observations", "candidates"),
    requires=("prices", "industry", "is_st"),
)
def event_study(params: EventRequest, call: Experiment) -> str:
    """分析沪深股票 ST 戴帽或摘帽后的同期行业调整收益。

    Args:
        params: Direction, inclusive sample dates and follow-up window.
        call: Experiment receiving the event paths and sample exclusions.

    Returns:
        Brief description of the event-study design.
    """
    call.collect(study_st(**params.model_dump()))
    call.provenance["source"] = "market.duckdb"
    call.warnings.append("同期行业调整为描述性对照，不能识别事件的因果效应。")
    direction = "戴帽" if params.direction == "enter" else "摘帽"
    return f"ST {direction}后 [0,{params.window}] 的行业调整收益"


class WindowRequest(Reference):
    """Inclusive relative trading-day intervals for one event population."""

    windows: list[list[int]] = Field(min_length=1, max_length=20)


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "window_summary", "event_cars"),
    requires=("observations",),
)
def summarize_event_windows(params: WindowRequest, call: Experiment) -> str:
    """在相同事件样本上比较多窗口累计异常收益，按事件股聚类。

    Args:
        params: Reference to one daily event table and inclusive day pairs.
        call: Experiment receiving per-event CARs and window statistics.

    Returns:
        Description of the common sample used across windows.
    """
    observations = call.read(params.artifact_id, {"event_date", "symbol", "relative_day", "ar"})
    call.collect(summarize_windows(observations, params.windows))
    for row in call.tables["window_summary"].itertuples():
        call.metrics[f"{row.window}_mean_car"] = row.mean_car
        call.metrics[f"{row.window}_cluster_se"] = row.cluster_se
    call.provenance["artifact_id"] = params.artifact_id
    call.warnings.append(
        "仅保留所有请求窗口均完整的事件。按事件股聚类未控制同期冲击或跨股复用对照，"
        "窗口差异只作描述性比较。"
    )
    return f"已用 {call.metrics['n_events']} 个共同事件比较 {len(params.windows)} 个窗口"


class DidRequest(StrictModel):
    """A prepared panel or a return panel derived from an authorized quote table."""

    dataset_id: Identifier
    outcome: Identifier = "outcome"
    treated: Identifier = "treated"
    post: Identifier = "post"
    treated_symbols: Universe | None = None
    intervention_date: Day | None = None


    @model_validator(mode="after")
    def check_treatment(self) -> Self:
        """Accept either a prebuilt DID panel or a complete intervention specification."""
        if bool(self.treated_symbols) != bool(self.intervention_date):
            raise ValueError("treated_symbols 与 intervention_date 需成对提供")
        if self.treated_symbols and len(set(self.treated_symbols)) != len(self.treated_symbols):
            raise ValueError("treated_symbols 不能包含重复证券")
        if self.intervention_date:
            date_range(self.intervention_date, self.intervention_date)
            if (self.outcome, self.treated, self.post) != ("outcome", "treated", "post"):
                raise ValueError("从行情构造 DID 时请使用默认列名")
        return self


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "did_panel", "did_daily", "did_cells", "did_plot", "did_permutations"),
    requires=("panel_or_prices",),
    capabilities=("pretrend_test", "time_placebo", "daily_gap_hac", "label_permutation"),
)
def estimate_did(params: DidRequest, call: Experiment) -> str:
    """估计双重差分，检验干预前趋势、时间安慰剂及同规模分组标签置换，绘制日均收益差。

    Args:
        params: Outcome and indicator names, or treated symbols and cutoff.
        call: Experiment receiving the panel and robust 2×2 estimates.

    Returns:
        Description of the estimated treatment interaction.
    """
    if params.treated_symbols:
        matrix = select(Selection(dataset_id=params.dataset_id), call).returns(call)
        if not set(params.treated_symbols) < set(matrix.columns):
            raise ValueError("treated_symbols 必须是股票池的非空真子集")
        panel = matrix.stack().reset_index(name="outcome")
        panel["treated"] = panel["symbol"].isin(params.treated_symbols).astype(int)
        panel["post"] = panel["date"].ge(pd.Timestamp(params.intervention_date)).astype(int)
        call.tables["did_panel"] = panel
    else:
        names = {params.outcome, params.treated, params.post}
        panel = call.read(params.dataset_id, names)
        call.provenance["dataset_id"] = params.dataset_id

    tables = did_diagnostics.diagnose_did(
        panel,
        params.outcome,
        params.treated,
        params.post,
    )
    call.collect(tables)
    call.warnings.append(
        "分组与干预日期由研究者指定，未控制行业、公司规模、样本选择和同期冲击，"
        "模拟双重差分不能确立因果关系。"
    )
    if "did_daily" not in tables:
        call.warnings.append(
            "HC1 未校正序列相关。趋势和安慰剂检验要求两组逐日平衡、干预日一致，"
            "且干预前至少 4 日、干预后至少 2 日。当前仅提供四格均值与交互项。"
        )
        return "已估计双重差分并复核四格均值"

    call.images["did_plot"] = did_diagnostics.plot_did(tables["did_daily"])
    call.provenance.update({
        "gap": "treated minus control, daily equal weights",
        "inference": "Newey-West, Bartlett weights, n/(n-2) correction, two-sided normal",
        "placebo_split": "pre-intervention sessions only, second half starts at floor(n/2)",
    })
    call.warnings.append(
        f"股票日 HC1 未校正同日共振和序列相关。日均组间差的 Newey-West HAC 标准误"
        f"考虑至多 {call.metrics['hac_lags']} 个交易日的序列相关。"
        "前趋势斜率以每交易日计，时间安慰剂只使用干预前样本。"
        "检验不显著也不能证明平行趋势成立。"
    )
    if "did_permutations" in tables:
        call.warnings.append(
            f"处理组 {call.metrics['n_treated']} 只、对照组 {call.metrics['n_control']} 只。"
            "穷举同规模标签置换，含实际分组，以绝对估计值至少同样大的比例作双侧描述性参照。"
            "处理并非随机分配，不能将该比例解释为因果检验的 p 值。"
        )
        return "已复核双重差分、前趋势、时间安慰剂及同规模分组标签置换"
    if "n_treated" in call.metrics:
        call.warnings.append(f"分组组合数超过 {did_diagnostics.MAX_LABELINGS}，未执行标签置换。")
    return "已核对双重差分与四格均值，并检验干预前线性趋势和前期中点时间安慰剂"


class MatchedRequest(Reference):
    """Fixed-control event sample bounded by the declared observation cutoff."""

    end: Day
    first_day: int = Field(default=-10, ge=-60, le=0)
    last_day: int = Field(default=20, ge=0, le=60)


class MatchedDidRequest(MatchedRequest):
    """Daily stock and calendar fixed effects with treated-stock clusters."""

    first_day: int = Field(default=-1, ge=-60, le=-1)


def _matched_rows(
    params: MatchedRequest,
    call: Experiment,
    by_member: bool,
) -> pd.DataFrame:
    """Read one authorized control design and reject a mid-query price revision.

    Args:
        params: Granted match table and trading-day range.
        call: Invocation recording the market version and design reference.
        by_member: Retain separate individual observations for panel estimation.

    Returns:
        Long returns [events or members × sessions, fields].
    """
    matches = call.read(params.artifact_id, MATCH_COLUMNS)
    if matches.empty:
        raise ValueError("没有可用的匹配事件，请检查候选对照和卡尺。")
    revision = data.DATABASE.stat().st_mtime_ns
    if "revision" in matches and not matches.revision.eq(str(revision)).all():
        raise ValueError("事件检测后行情库发生更新，请重新执行匹配")
    if "as_of" in matches and pd.to_datetime(matches.as_of).ne(pd.Timestamp(params.end)).any():
        raise ValueError("end 需与事件检测时的 as_of 相同，避免样本使用截止日以后的信息")
    rows = matched_paths(
        matches,
        params.end,
        params.first_day,
        params.last_day,
        by_member=by_member,
    )
    if data.DATABASE.stat().st_mtime_ns != revision:
        raise ValueError("读取期间行情有更新，请重新运行事件研究")
    call.provenance.update(source="market.duckdb", revision=str(revision))
    return rows


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "observations", "curve", "pretrend", "event_plot"),
    requires=("matches", "prices", "trading_calendar"),
    capabilities=("dynamic_event_study", "pretrend_wald"),
)
def matched_event_study(params: MatchedRequest, call: Experiment) -> str:
    """按固定匹配对照重算逐日异常收益、累计路径与事件前联合检验。

    Args:
        params: Matched members and inclusive market-session boundaries.
        call: Experiment receiving the daily paths, exclusions and diagnostics.

    Returns:
        Scope of the matched comparison, with limitations in warnings.
    """
    rows = _matched_rows(params, call, False)
    diagnostics = event_diagnostics(rows)
    curve = diagnostics["curve"]
    metrics = {
        "n_candidates": len(rows[EVENT_KEYS].drop_duplicates()),
        "n_events": int(curve.n_events.iat[0]),
        "event_day_ar": float(curve.loc[curve.relative_day.eq(0), "mean_ar"].iat[0]),
        "mean_car": float(curve.mean_car.iat[-1]),
        **diagnostics["pretrend"].to_dict("records")[0],
    }
    call.collect({"metrics": pd.DataFrame([metrics]), "observations": rows, **diagnostics})
    call.images["event_plot"] = plot_event_curve(curve)
    call.warnings.append(
        "逐日曲线只用全路径完整事件。每个事件的对照等权，事件间等权。"
        "前趋势检验比较可用的 -10 至 -2 日与 -1 日，停牌或聚类过少时可能无法识别。"
        "匹配不能消除同期冲击、样本选择或事件定义带来的偏差。"
    )
    return f"匹配事件逐日表现与 [0,{params.last_day}] 累计异常收益"


@RESEARCH_REGISTRY.register(
    "event",
    ("metrics", "matched_panel"),
    requires=("matches", "prices", "trading_calendar"),
    capabilities=("weighted_twfe", "clustered_did"),
)
def estimate_matched_did(params: MatchedDidRequest, call: Experiment) -> str:
    """估计匹配样本的股票与日期双向固定效应 DID，标准误按处理股聚类。

    Args:
        params: Reference to one match design and the relative window.
        call: Experiment receiving the estimation rows and daily DID.

    Returns:
        Method and coefficient units for this event panel.
    """
    panel = _matched_rows(params, call, True)
    observed = panel.dropna(subset=["outcome"]).reset_index(drop=True)
    metrics = matched_panel_did(observed)
    metrics["missing_rows"] = len(panel) - len(observed)
    call.collect({"metrics": metrics, "matched_panel": observed})
    call.warnings.append(
        "处理股权重为 1，每个对照权重为 1/k，剔除缺收益的成员日。系数为日收益差，"
        "不能与累计异常收益直接比较。前趋势、停牌和处理选择可能影响识别。"
    )
    return f"匹配样本 [{params.first_day},{params.last_day}] 双向固定效应 DID（日收益）"
