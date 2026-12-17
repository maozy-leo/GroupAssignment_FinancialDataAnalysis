#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extra E event-study analysis agents (@tool): suspend / limit / extreme.

These five tools reuse the generic event-study core in
agents.analysis_agents._st_event_study_impl (event layer AR/ATT, event-study,
two-way FE DID, volume/turnover), but replace the ST-specific
agent/params/conclusion/risk layer with event-group-specific text.

No result numbers are hard-coded in the metrics: every metric is recomputed by
the shared core from events_file + matched_file + market.duckdb.  The default
files are t31 extra_events/extra_matched products; default metrics align with
e_analysis/results/extra_results.json for the corresponding group.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

try:  # package import
    from .analysis_agents import (
        ToolInputError,
        _get_core_data,
        _resolve_input_path,
        _st_event_study_impl,
        compute_event_study_metrics,
    )
    from .tool_runtime import error_json, resolve_db_path, to_json, tool
except ImportError:  # plain script from agents/
    from analysis_agents import (  # type: ignore
        ToolInputError,
        _get_core_data,
        _resolve_input_path,
        _st_event_study_impl,
        compute_event_study_metrics,
    )
    from tool_runtime import error_json, resolve_db_path, to_json, tool  # type: ignore


LAST_ELAPSED_SECONDS: float | None = None

_STUDY_GROUPS: dict[str, dict[str, Any]] = {
    "suspend_resume": {
        "tool_name": "suspend_resume_study",
        "label": "停牌复牌",
        "events": "e_analysis/data/extra_events_suspend_resume.csv",
        "matched": "e_analysis/data/extra_matched_suspend_resume.csv",
        "event_group": "suspend_resume",
        "event_definition": (
            "停牌复牌：T=连续停牌≥5 个交易行后首个 tradable=true 交易日（T-1 tradable=false）；"
            "n_pre≥250、n_post≥60；排除 T 日特别处理状态切换；记录停牌长度与 T-1/T-2；"
            "最终事件 828（停牌长度 5–75；T-1/T-2 全部不可交易）。"
        ),
        "event_time_definition": (
            "τ=0 为停牌后首个可交易日 T；T-1 为停牌日；不是停牌开始日、复牌公告日或特别处理公告日；"
            "事件前特征取停牌前最后可交易日之前/停牌前参考行。"
        ),
        "identification": (
            "事件研究/描述性关联：停牌复牌含停牌原因不可观测、T-1/T-2 停牌、复牌跳变与停牌期间信息缺失；"
            "不能解释为无条件因果效应。"
        ),
        "after_smd": 0.247420,
        "after_smd_rounded": 0.247,
        "full_final": 828,
        "matching_sample": 828,
        "matched_events": 825,
        "control_rows": 2470,
        "matched_rows": 3295,
        "matching_sample_seed": None,
        "coverage": 0.996377,
    },
    "limit_up": {
        "tool_name": "limit_up_study",
        "label": "涨停",
        "events": "e_analysis/data/extra_events_limit_up.csv",
        "matched": "e_analysis/data/extra_matched_limit_up.csv",
        "event_group": "limit_up",
        "event_definition": (
            "涨停：T 日收盘触及涨停价（与 detect_events 同口径板块/特别处理/日期规则，容差 0.005）；"
            "同股票同类型 20 个交易行内只保留第一次；n_pre≥250、n_post≥60、T 可交易；"
            "一字板（one_price_limit）另标记；最终事件 46,060（one_price 1,813）。"
        ),
        "event_time_definition": (
            "τ=0 为收盘触及涨停的交易日 T；T 日收益被涨停价截断，不能当作连续可交易收益；"
            "不是公告日。"
        ),
        "identification": (
            "涨停为内生/技术性事件：T 日收益由涨停价机械截断；匹配样本的后续窗口仍可能有事件定义/选择效应；"
            "只作事件研究/描述性关联，不能写成因果效应。"
        ),
        "after_smd": 0.100418,
        "after_smd_rounded": 0.100,
        "full_final": 46060,
        "matching_sample": 5000,
        "matched_events": 4974,
        "control_rows": 14870,
        "matched_rows": 19844,
        "matching_sample_seed": 20261217,
        "coverage": 0.10799,
    },
    "limit_down": {
        "tool_name": "limit_down_study",
        "label": "跌停",
        "events": "e_analysis/data/extra_events_limit_down.csv",
        "matched": "e_analysis/data/extra_matched_limit_down.csv",
        "event_group": "limit_down",
        "event_definition": (
            "跌停：T 日收盘触及跌停价（与 detect_events 同口径板块/特别处理/日期规则，容差 0.005）；"
            "同股票同类型 20 个交易行内只保留第一次；n_pre≥250、n_post≥60、T 可交易；"
            "一字板（one_price_limit）另标记；最终事件 19,569（one_price 1,145）。"
        ),
        "event_time_definition": (
            "τ=0 为收盘触及跌停的交易日 T；T 日收益被跌停价截断，不能当作连续可交易收益；"
            "不是公告日。"
        ),
        "identification": (
            "跌停为内生/技术性事件：T 日收益由跌停价机械截断；匹配样本的后续窗口仍可能有事件定义/选择效应；"
            "只作事件研究/描述性关联，不能写成因果效应。"
        ),
        "after_smd": 0.245174,
        "after_smd_rounded": 0.245,
        "full_final": 19569,
        "matching_sample": 5000,
        "matched_events": 4956,
        "control_rows": 14779,
        "matched_rows": 19735,
        "matching_sample_seed": 20261218,
        "coverage": 0.253258,
    },
    "extreme_move_pos": {
        "tool_name": "extreme_up_study",
        "label": "极端上涨",
        "events": "e_analysis/data/extra_events_extreme_move_pos.csv",
        "matched": "e_analysis/data/extra_matched_extreme_move_pos.csv",
        "event_group": "extreme_move_pos",
        "event_definition": (
            "极端上涨：T 日 |adj_close 日收益|≥15% 且收益为正；T 可交易；排除 T 日涨跌停/一字板；"
            "n_pre≥250、n_post≥60；按正/负方向分开；最终事件 4,864。"
        ),
        "event_time_definition": (
            "τ=0 为 |adj_close 日收益|≥15% 的交易日本身 T；事件定义使用 T 日收益，存在定义内生性。"
        ),
        "identification": (
            "极端上涨是定义内生/技术性事件：T 日收益直接决定事件入选，且已排除涨跌停/一字板；"
            "只作事件研究/描述性关联，不能解释为外生冲击的因果效应。"
        ),
        "after_smd": 0.177708,
        "after_smd_rounded": 0.178,
        "full_final": 4864,
        "matching_sample": 4864,
        "matched_events": 4851,
        "control_rows": 14547,
        "matched_rows": 19398,
        "matching_sample_seed": None,
        "coverage": 0.997327,
    },
    "extreme_move_neg": {
        "tool_name": "extreme_down_study",
        "label": "极端下跌",
        "events": "e_analysis/data/extra_events_extreme_move_neg.csv",
        "matched": "e_analysis/data/extra_matched_extreme_move_neg.csv",
        "event_group": "extreme_move_neg",
        "event_definition": (
            "极端下跌：T 日 |adj_close 日收益|≥15% 且收益为负；T 可交易；排除 T 日涨跌停/一字板；"
            "n_pre≥250、n_post≥60；按正/负方向分开；最终事件 2,587。"
        ),
        "event_time_definition": (
            "τ=0 为 |adj_close 日收益|≥15% 的交易日本身 T；事件定义使用 T 日收益，存在定义内生性。"
        ),
        "identification": (
            "极端下跌是定义内生/技术性事件：T 日收益直接决定事件入选，且已排除涨跌停/一字板；"
            "只作事件研究/描述性关联，不能解释为外生冲击的因果效应。"
        ),
        "after_smd": 0.221344,
        "after_smd_rounded": 0.221,
        "full_final": 2587,
        "matching_sample": 2587,
        "matched_events": 2569,
        "control_rows": 7677,
        "matched_rows": 10246,
        "matching_sample_seed": None,
        "coverage": 0.993042,
    },
}

# The five required public names; also keeps registry order deterministic.
TOOL_GROUP_ORDER = ["suspend_resume", "limit_up", "limit_down", "extreme_move_pos", "extreme_move_neg"]


def _win_label(window: tuple[int, int]) -> str:
    lo, hi = int(window[0]), int(window[1])
    return f"[{lo:+d},{hi:+d}]".replace("+", "")


def _fmt_pct(x: Any, nd: int = 3) -> str:
    return f"{float(x) * 100:+.{nd}f}%"


def _fmt_p(x: Any) -> str:
    p = float(x)
    if p == 0:
        return "<1e-300"
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def _add_extra_metric_aliases(metrics: dict[str, Any], window: tuple[int, int],
                              weighting: str, include_volume: bool) -> None:
    """Add extra_results-compatible volume aliases for inv_k.

    extra_results.json writes log_vol_0_p{hi}/log_turn_0_p{hi} for the primary
    inv_k specification; the shared core writes log_vol_0_p{hi}_inv_k.  Both are
    retained; aliases only copy the shared core's computed values.
    """
    if weighting != "inv_k" or not include_volume:
        return
    hi = int(window[1])
    for stem in ("log_vol", "log_turn"):
        src = f"{stem}_0_p{hi}_inv_k"
        if src not in metrics:
            continue
        for suffix in ("", "_se", "_t", "_p", "_n_events", "_n_controls", "_n_obs"):
            if src + suffix in metrics:
                metrics[f"{stem}_0_p{hi}{suffix}"] = metrics[src + suffix]


def _extra_params(group: str, base_params: dict[str, Any], tool_name: str) -> dict[str, Any]:
    cfg = _STUDY_GROUPS[group]
    p = dict(base_params)
    p["event_group"] = cfg["event_group"]
    p["event_definition"] = cfg["event_definition"]
    p["event_time_definition"] = cfg["event_time_definition"]
    p["identification"] = cfg["identification"]
    p["matching_note"] = (
        f"t31 默认匹配样本：final events {cfg['full_final']}，matching sample "
        f"{cfg['matching_sample']}，matched {cfg['matched_events']} events / {cfg['control_rows']} controls / "
        f"{cfg['matched_rows']} rows；after max|SMD|={cfg['after_smd']:.6f}"
        f"（约 {cfg['after_smd_rounded']:.3f}）；只匹配 4 个特征，pe/pb 仅诊断；"
        + (
            f"固定 seed {cfg['matching_sample_seed']} 的 5,000 事件子样本，"
            f"全量覆盖率 {cfg['coverage'] * 100:.2f}%；全量 event 表保留。"
            if cfg["matching_sample_seed"] is not None
            else "使用全部 final event 进行匹配。"
        )
    )
    p["engine"] = (
        "agents.analysis_agents._st_event_study_impl（通用事件层/事件研究/DID/量能核心）"
        " + e_analysis/scripts/did_estimate.py（只读 compile/exec）"
    )
    p["agent_note"] = (
        f"agent={tool_name}；补充事件层；默认参数按事件组复用通用核心，"
        f"默认 metrics 对应 e_analysis/results/extra_results.json 的 metrics.{cfg['event_group']}；"
        "不是特别处理状态切换事件。"
    )
    p["metrics_key_note"] = (
        "att_car_20 / _se / _t / _p 为当前请求 window 的 ATT；默认 window=(-1,20) 时同时有 "
        "att_car_m1_p20；DID 用 did_*；weighting=inv_k 时另加 log_vol_0_p{hi} / log_turn_0_p{hi} "
        "别名以对齐 extra_results.json（核心键仍保留 log_vol_0_p{hi}_inv_k）。"
    )
    return p


def _extra_conclusion(metrics: dict[str, Any], group: str, window: tuple[int, int],
                      weighting: str, include_did: bool, include_volume: bool) -> str:
    cfg = _STUDY_GROUPS[group]
    win = _win_label(window)
    parts = [
        f"在匹配样本内（{int(metrics['n_events'])} 个事件、{int(metrics['n_controls'])} 个对照、"
        f"{int(metrics['n_symbols'])} 个被处理股票聚类；weighting={weighting}），"
        f"{cfg['label']}事件在窗口 {win} 的匹配超额收益 ATT = "
        f"{_fmt_pct(metrics['att_car_20'])}（SE={_fmt_pct(metrics['att_car_20_se'])}，"
        f"t={float(metrics['att_car_20_t']):.2f}，p={_fmt_p(metrics['att_car_20_p'])}）。"
    ]
    if include_did:
        parts.append(
            f"双向 FE DID（股票 FE + 日历日期 FE，post=τ≥0）为 "
            f"{float(metrics['did_coef']) * 100:+.3f}%/日（SE={float(metrics['did_se']) * 100:.3f}%，"
            f"t={float(metrics['did_t']):.2f}，p={_fmt_p(metrics['did_p'])}，N={int(metrics['did_n_obs'])}）。"
        )
    if include_volume:
        hi = int(window[1])
        vkey = f"log_vol_0_p{hi}_{weighting}"
        tkey = f"log_turn_0_p{hi}_{weighting}"
        if vkey in metrics and tkey in metrics:
            parts.append(
                f"异常 log 成交量/换手（[0,{hi}]）为 "
                f"{float(metrics[vkey]):+.3f} / {float(metrics[tkey]):+.3f}"
                f"（t={float(metrics[vkey + '_t']):.2f} / {float(metrics[tkey + '_t']):.2f}）。"
            )
    if group == "suspend_resume":
        parts.append(
            "停牌复牌 T-1/T-2 均处于停牌，T 为复牌首日；窗口收益含复牌跳变、停牌期间信息缺失与停牌原因不可观测，"
            "只能作事件研究/描述性关联，不能写成无条件因果效应。"
        )
    elif group in ("limit_up", "limit_down"):
        parts.append(
            "涨跌停 T 日收益被限价截断，且触板本身是技术性/内生事件；窗口内结果含机械限价效应与后续反转，"
            "只能作事件研究/描述性关联，不能写成无条件因果效应。"
        )
    else:
        parts.append(
            "极端波动事件定义直接使用 T 日收益且已排除涨跌停/一字板；T 日结果存在定义内生性，"
            "只能作事件研究/描述性关联，不能写成外生冲击的因果效应。"
        )
    return "".join(parts)


def _extra_risk(metrics: dict[str, Any], group: str, window: tuple[int, int],
                weighting: str, include_did: bool, include_volume: bool) -> list[str]:
    cfg = _STUDY_GROUPS[group]
    hi = int(window[1])
    # Every tool carries the full supplementary-event matching caveats.
    all_smd = (
        f"默认匹配样本 after max|SMD|：停牌复牌 {_STUDY_GROUPS['suspend_resume']['after_smd']:.6f}"
        f"（≈0.247）、涨停 {_STUDY_GROUPS['limit_up']['after_smd']:.6f}（≈0.100）、"
        f"跌停 {_STUDY_GROUPS['limit_down']['after_smd']:.6f}（≈0.245）、"
        f"极端上涨 {_STUDY_GROUPS['extreme_move_pos']['after_smd']:.6f}（≈0.178）、"
        f"极端下跌 {_STUDY_GROUPS['extreme_move_neg']['after_smd']:.6f}（≈0.221）；"
        "本组为匹配后原始 SMD，不能声称达到 0.1 平衡目标。"
    )
    risks = [
        (
            "匹配仅使用 log_mktcap/ret_60/vol_60/turnover_20 四个事件前特征的 1:3 最近邻，"
            "无 propensity score、无 caliper；pe/pb 只作诊断；跨事件对照复用、事件日期/行业聚集；"
            "残余选择与不可观测混杂不能排除。"
        ),
        all_smd,
        (
            "limit_up/limit_down 全量 final 事件分别为 46,060/19,569，仅匹配固定 seed 的 5,000 事件子样本"
            "（limit_up 覆盖 10.80%、limit_down 覆盖 25.33%；seed 20261217/20261218），"
            "全量 event 表保留；suspend_resume/extreme_move 使用全量 final event 表。"
        ),
        (
            "T 日机械/内生：涨停/跌停 T 日收益被限价截断；extreme_move 的事件定义直接使用 T 日收益；"
            "suspend_resume 有 T-1/T-2 停牌、复牌跳变及停牌原因不可观测；"
            "T 日及短窗口的异常收益含机械/定义效应。"
        ),
        (
            "补充事件只作事件研究/描述性关联，不是“同一套 PSM+DID”的强因果结论，"
            "不能写成无条件因果效应，也不能与既有主研究的 ATT 直接比较绝对大小。"
        ),
    ]
    if group == "suspend_resume":
        risks.append(
            "本组停牌复牌：停牌原因、停牌期间信息与复牌冲击不可观测；T-1/T-2 全部 tradable=false，"
            "停牌日收益记 0；停牌长度 5–75，长停牌事件尤其异质。"
        )
    elif group in ("limit_up", "limit_down"):
        risks.append(
            f"本组 {cfg['label']}：T 日收益被{cfg['label']}价截断，one-price 一字板（涨停 1,813、跌停 1,145）"
            "与连续触板聚集仍在；后续窗口可能反转，不能把 [0,+k] 当连续可交易收益。"
        )
    else:
        risks.append(
            f"本组 {cfg['label']}：事件定义本身内生（按 T 日收益阈值入选），已排除 T 日涨跌停/一字板；"
            "极端事件常与后续反转、波动聚集和流动性变化同时出现。"
        )
    if include_did:
        risks.append(
            "DID 为股票 FE + 日历日期 FE、post=τ≥0；当 window 的 lo=0 时以 τ=-1 为基准日（见 params.did_window）；"
            "T 日限价截断、停牌零收益和事件日期聚集使结构性假设在补充事件上更强，DID 只作补充。"
        )
    if include_volume:
        risks.append(
            f"量能按事件前 [-60,-11] 基准的 log 比率、pooled 1%/99%缩尾后在 [0,{hi}] 取有效日均值；"
            "与特别处理/涨跌停制度、复牌和极端交易相关，不能单独作为因果证据。"
        )
    risks.append(
        "补充事件只使用 4 个可观测匹配特征；SMD/覆盖率只描述事件层匹配，不消除不可观测混杂；"
        "本工具默认复现 t31/t32 默认文件组合，若传入自定义文件，匹配事实仍为默认样本背景。"
    )
    return risks


def _validate_extra_window(window: Any) -> tuple[int, int]:
    """Validate the extra-event window; unlike the ST main tool, also allow lo>0.

    [1,+20]/[1,+5] are useful for excluding the mechanically-defined T day.
    The underlying event-study core supports them; this layer additionally
    permits them while retaining the same clear error messages for bad input.
    """
    if not isinstance(window, (tuple, list, np.ndarray)):
        raise ToolInputError(
            f"window 必须是长度为 2 的整数序列 (lo, hi)，例如 (-1, 20)；当前为 {window!r}"
        )
    if len(window) != 2:
        raise ToolInputError(f"window 长度必须为 2（当前长度 {len(window)}）：{window!r}")
    vals = []
    for v in [window[0], window[1]]:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ToolInputError(f"window 的两个元素必须是整数；当前为 {window!r}")
        vals.append(int(v))
    lo, hi = vals
    if lo > hi:
        raise ToolInputError(f"window 需满足 lo <= hi；当前为 ({lo}, {hi})")
    if lo < -60 or hi > 60:
        raise ToolInputError(f"window 超出允许范围 [-60, 60]：当前为 ({lo}, {hi})")
    if lo > 0:
        # Positive lo is an extra-event-only extension: exclude T and any negative days.
        return lo, hi
    if hi < 0:
        raise ToolInputError(f"window 需满足 lo <= 0 <= hi（须包含事件日 τ=0）；当前为 ({lo}, {hi})")
    return lo, hi


def _run_extra_study(group: str, events_file: str, matched_file: str, window: Any,
                     weighting: Any, include_did: Any, include_volume: Any) -> str:
    cfg = _STUDY_GROUPS[group]
    global LAST_ELAPSED_SECONDS
    t0 = time.perf_counter()
    try:
        lo, hi = _validate_extra_window(window)
        if lo > 0:
            # Validate all inputs/flags through the shared tool with a safe surrogate
            # window, then recompute the requested window with the shared pure core.
            # This supports [1,+20] (exclude T) without changing st_event_study.
            base_json = _st_event_study_impl(
                events_file=events_file, matched_file=matched_file, window=(0, hi),
                weighting=weighting, include_did=include_did, include_volume=include_volume,
            )
            out = json.loads(base_json)
            if not isinstance(out, dict) or "metrics" not in out:
                raise ToolInputError(f"{cfg['tool_name']} 核心返回格式异常")
            matched_path = _resolve_input_path(matched_file, "matched_file")
            data = _get_core_data(resolve_db_path(), matched_path)
            metrics = compute_event_study_metrics(
                data, window=(lo, hi), weighting=weighting,
                include_did=bool(include_did), include_volume=bool(include_volume),
            )
            out["metrics"] = metrics
            out["params"]["window"] = [lo, hi]
            # did_window is [-1,hi] for any window with lo>=0; volume_window is [0,hi].
        else:
            base_json = _st_event_study_impl(
                events_file=events_file, matched_file=matched_file, window=(lo, hi),
                weighting=weighting, include_did=include_did, include_volume=include_volume,
            )
            out = json.loads(base_json)
            if not isinstance(out, dict) or "metrics" not in out:
                raise ToolInputError(f"{cfg['tool_name']} 核心返回格式异常")
            metrics = out["metrics"]
        _add_extra_metric_aliases(metrics, (lo, hi), weighting, bool(include_volume))
        # Check finiteness after adding aliases (the core already checked its own metrics).
        for k, v in metrics.items():
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float)):
                raise ValueError(f"metrics[{k}] 不是数值：{type(v).__name__}")
            if isinstance(v, float) and not np.isfinite(v):
                raise ValueError(f"metrics[{k}] 不是有限数值：{v!r}")
        out["agent"] = cfg["tool_name"]
        out["params"] = _extra_params(group, out.get("params", {}), cfg["tool_name"])
        out["conclusion"] = _extra_conclusion(
            metrics, group, (lo, hi), weighting, bool(include_did), bool(include_volume)
        )
        out["risk"] = _extra_risk(
            metrics, group, (lo, hi), weighting, bool(include_did), bool(include_volume)
        )
        # Preserve strict 7-field order.
        payload = {
            "agent": out["agent"],
            "as_of": out["as_of"],
            "universe": out["universe"],
            "params": out["params"],
            "metrics": metrics,
            "conclusion": out["conclusion"],
            "risk": out["risk"],
        }
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return to_json(payload)
    except ToolInputError as exc:
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(str(exc))
    except Exception as exc:  # never raise raw exceptions from an @tool
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(f"{cfg['tool_name']} 运行失败：{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Public @tool functions (same interface as st_event_study)
# ---------------------------------------------------------------------------
@tool
def suspend_resume_study(
    events_file: str = "e_analysis/data/extra_events_suspend_resume.csv",
    matched_file: str = "e_analysis/data/extra_matched_suspend_resume.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在匹配样本上估计停牌复牌事件的匹配超额收益、事件研究、双向 FE DID 与量能。

    Args:
        events_file: 停牌复牌事件表 CSV（默认 t31 的 extra_events_suspend_resume.csv），
            需含 event_id、symbol、event_date；与 matched_file 事件日/代码/行业一致。
        matched_file: 匹配样本 CSV（默认 t31 的 extra_matched_suspend_resume.csv），
            需含通用事件研究工具要求的匹配键与事件层样本列。
        window: 事件时间窗口 (lo, hi)，默认 (-1, 20)，范围 [-60,60]；支持 lo>0（如 [1,+20]）以排除 T 日。
        weighting: "inv_k"（默认）或 "equal"。
        include_did: 是否计算股票 FE + 日历日期 FE 双向 DID（post=τ≥0；默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（[0,hi]；默认 True，要求 hi>=4）。
    Returns:
        JSON 字符串，严格 7 字段 agent/as_of/universe/params/metrics/conclusion/risk；
        agent="suspend_resume_study"；metric 由通用事件层核心重算，默认参数对齐
        extra_results.json 的 suspend_resume 组；失败返回 {"error": "可读原因"}。
    """
    return _run_extra_study("suspend_resume", events_file, matched_file, window,
                            weighting, include_did, include_volume)


@tool
def limit_up_study(
    events_file: str = "e_analysis/data/extra_events_limit_up.csv",
    matched_file: str = "e_analysis/data/extra_matched_limit_up.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在匹配样本上估计涨停事件的匹配超额收益、事件研究、双向 FE DID 与量能。

    Args:
        events_file: 涨停事件表 CSV（默认 t31 的 extra_events_limit_up.csv）；
            需含 event_id、symbol、event_date；与 matched_file 对齐。
        matched_file: 匹配样本 CSV（默认 extra_matched_limit_up.csv）；T 日收益受涨停价截断。
        window: 事件时间窗口 (lo, hi)，默认 (-1, 20)，范围 [-60,60]；支持 lo>0（如 [1,+20]）以排除 T 日。
        weighting: "inv_k"（默认）或 "equal"。
        include_did: 是否计算股票 FE + 日历日期 FE 双向 DID（默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（默认 True，要求 hi>=4）。
    Returns:
        JSON 字符串，严格 7 字段；agent="limit_up_study"；默认指标对齐
        extra_results.json 的 limit_up 组；失败返回 {"error": "可读原因"}。
    """
    return _run_extra_study("limit_up", events_file, matched_file, window,
                            weighting, include_did, include_volume)


@tool
def limit_down_study(
    events_file: str = "e_analysis/data/extra_events_limit_down.csv",
    matched_file: str = "e_analysis/data/extra_matched_limit_down.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在匹配样本上估计跌停事件的匹配超额收益、事件研究、双向 FE DID 与量能。

    Args:
        events_file: 跌停事件表 CSV（默认 t31 的 extra_events_limit_down.csv）；
            需含 event_id、symbol、event_date；与 matched_file 对齐。
        matched_file: 匹配样本 CSV（默认 extra_matched_limit_down.csv）；T 日收益受跌停价截断。
        window: 事件时间窗口 (lo, hi)，默认 (-1, 20)，范围 [-60,60]；支持 lo>0（如 [1,+20]）以排除 T 日。
        weighting: "inv_k"（默认）或 "equal"。
        include_did: 是否计算股票 FE + 日历日期 FE 双向 DID（默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（默认 True，要求 hi>=4）。
    Returns:
        JSON 字符串，严格 7 字段；agent="limit_down_study"；默认指标对齐
        extra_results.json 的 limit_down 组；失败返回 {"error": "可读原因"}。
    """
    return _run_extra_study("limit_down", events_file, matched_file, window,
                            weighting, include_did, include_volume)


@tool
def extreme_up_study(
    events_file: str = "e_analysis/data/extra_events_extreme_move_pos.csv",
    matched_file: str = "e_analysis/data/extra_matched_extreme_move_pos.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在匹配样本上估计极端上涨事件的匹配超额收益、事件研究、双向 FE DID 与量能。

    Args:
        events_file: 极端上涨事件表 CSV（默认 t31 的 extra_events_extreme_move_pos.csv）；
            需含 event_id、symbol、event_date；与 matched_file 对齐。
        matched_file: 匹配样本 CSV（默认 extra_matched_extreme_move_pos.csv）。
        window: 事件时间窗口 (lo, hi)，默认 (-1, 20)，范围 [-60,60]；支持 lo>0（如 [1,+20]）以排除 T 日。
        weighting: "inv_k"（默认）或 "equal"。
        include_did: 是否计算股票 FE + 日历日期 FE 双向 DID（默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（默认 True，要求 hi>=4）。
    Returns:
        JSON 字符串，严格 7 字段；agent="extreme_up_study"；默认指标对齐
        extra_results.json 的 extreme_move_pos 组；失败返回 {"error": "可读原因"}。
    """
    return _run_extra_study("extreme_move_pos", events_file, matched_file, window,
                            weighting, include_did, include_volume)


@tool
def extreme_down_study(
    events_file: str = "e_analysis/data/extra_events_extreme_move_neg.csv",
    matched_file: str = "e_analysis/data/extra_matched_extreme_move_neg.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在匹配样本上估计极端下跌事件的匹配超额收益、事件研究、双向 FE DID 与量能。

    Args:
        events_file: 极端下跌事件表 CSV（默认 t31 的 extra_events_extreme_move_neg.csv）；
            需含 event_id、symbol、event_date；与 matched_file 对齐。
        matched_file: 匹配样本 CSV（默认 extra_matched_extreme_move_neg.csv）。
        window: 事件时间窗口 (lo, hi)，默认 (-1, 20)，范围 [-60,60]；支持 lo>0（如 [1,+20]）以排除 T 日。
        weighting: "inv_k"（默认）或 "equal"。
        include_did: 是否计算股票 FE + 日历日期 FE 双向 DID（默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（默认 True，要求 hi>=4）。
    Returns:
        JSON 字符串，严格 7 字段；agent="extreme_down_study"；默认指标对齐
        extra_results.json 的 extreme_move_neg 组；失败返回 {"error": "可读原因"}。
    """
    return _run_extra_study("extreme_move_neg", events_file, matched_file, window,
                            weighting, include_did, include_volume)


__all__ = [
    "suspend_resume_study",
    "limit_up_study",
    "limit_down_study",
    "extreme_up_study",
    "extreme_down_study",
    "TOOL_GROUP_ORDER",
]
