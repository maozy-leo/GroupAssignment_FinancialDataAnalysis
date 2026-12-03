"""Build reproducible standalone factor backtests from the same skill used by the agent."""

from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from ..market import _normalized_symbols
from ..skills import compose_skill

if TYPE_CHECKING:
    from ..service import ResearchService


def warmup_start(service: ResearchService, start: str) -> str:
    """Return the first calendar date requested for price and factor warm-up.

    Args:
        service: Workspace supplying the earliest available history date.
        start: Evaluation start in ISO date format.

    Returns:
        The evaluation start minus 150 calendar days, bounded by local history.
    """
    first = service.warehouse_status().get("start") or start
    return max(first, (date.fromisoformat(start) - timedelta(days=150)).isoformat())


def sector_pools(service: ResearchService, start: str, end: str) -> dict:
    """Build start-date industry baskets with verified local price coverage.

    Args:
        service: Workspace providing a dated universe, classifications and history.
        start: Inclusive evaluation start in ISO format.
        end: Inclusive evaluation end in ISO format.

    Returns:
        Classification vintage, evaluation date, and expected versus covered members
        of each industry. Stocks delisted during evaluation retain their membership.
    """
    if not start or not end or start >= end:
        raise ValueError("请先设置有效的评估起止日期。")
    history = service.hub.sector_history(start, start)
    day = service.hub.day(start).get("date")
    if not day or history.empty:
        raise ValueError("评估起点尚无可核验的历史行业分类或交易日。")
    sessions = service.hub.sessions(start, end)
    if not sessions:
        raise ValueError("评估区间内没有已核实的交易日。")
    active = set(service.hub.symbols(day)["symbol"])
    members = history.loc[history.symbol.isin(active) & history.industry.fillna("").ne("")]
    coverage = service.hub.completed_symbols(
        warmup_start(service, start),
        end,
        limit=max(len(service.universe()), 1),
    )
    covered = {item["symbol"] for item in coverage["items"]}
    if sessions[0] != day:
        # On a holiday start a stock may have delisted on the preceding session.
        # Retain it in the vintage denominator, but require an evaluation-period bar.
        covered.intersection_update(service.hub.symbols(sessions[0])["symbol"])
    pools = {}
    for industry, rows in members.groupby("industry", sort=True):
        expected = set(rows.symbol)
        pools[industry] = {"expected": len(expected), "symbols": sorted(expected & covered)}
    return {
        "start": start,
        "end": end,
        "member_date": day,
        "vintage": str(history.as_of.max())[:10],
        "pools": pools,
    }


def build_plan(factor_key: str, revision: str | None, options: dict) -> tuple[dict, dict]:
    """Bind a catalog factor to the selection, diagnostics and execution skill.

    Args:
        factor_key: Qualified library key, such as baostock.pb_mrq.
        revision: Optional immutable factor library revision.
        options: Typed factor-backtest skill parameter overrides.

    Returns:
        Executable research graph and version metadata for its source skill.
    """
    if not isinstance(factor_key, str) or "." not in factor_key:
        raise ValueError("请选择带有来源名称的因子。")
    provider, name = factor_key.split(".", 1)
    factor = {"provider": provider, "name": name}
    if revision is not None:
        factor["library_revision"] = revision
    fragment = compose_skill(
        "factor-backtest",
        "test",
        {"factor": "input_factor"},
        options,
    )
    source = {
        "id": "input_factor",
        "tool": "factor",
        "inputs": {"prices": "market"},
        "params": factor,
    }
    plan = {"name": f"{factor_key} · 单因子选股回测", "nodes": [source, *fragment["nodes"]]}
    return plan, {key: fragment[key] for key in ("skill", "version", "sha256")}


def backtest_scope(
    service: ResearchService, request: dict
) -> tuple[list[str], str | None, str, str]:
    """Resolve an evaluation window and its frozen or explicitly selected universe.

    Args:
        service: Workspace with immutable price snapshots.
        request: ISO start/end and either snapshot_id or a list of symbols.

    Returns:
        Resolved symbols, optional snapshot ID and inclusive evaluation dates.
    """
    start, end = request.get("start"), request.get("end")
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except (TypeError, ValueError) as error:
        raise ValueError("起止日期应为 YYYY-MM-DD。") from error
    if start != first.isoformat() or end != last.isoformat():
        raise ValueError("起止日期应为 YYYY-MM-DD。")
    if first >= last or last > date.today():
        raise ValueError("回测起点须早于终点，终点不可晚于今天。")
    snapshot_id = request.get("snapshot_id")
    if snapshot_id:
        if not isinstance(snapshot_id, str):
            raise ValueError("snapshot_id 须为字符串。")
        if request.get("symbols"):
            raise ValueError("请选择已固定的行情快照或本地股票池中的一种。")
        scope = service.snapshot(snapshot_id)
        if start < scope["requested_start"] or end > scope["requested_end"]:
            raise ValueError("回测区间超出行情快照。")
        symbols = scope["symbols"]
    else:
        symbols = _normalized_symbols(request.get("symbols", []))
    return symbols, snapshot_id, start, end


def validate_request(service: ResearchService, request: dict) -> dict[str, Any]:
    """Check the local data scope and executable options before queuing a run.

    Args:
        service: Local workspace containing the research and factor catalogs.
        request: Factor, evaluation dates, symbols or snapshot, plus skill options.

    Returns:
        Normalized JSON payload, with fixed symbols and calendar bounds.
    """
    fields = {"factor_key", "library_revision", "start", "end", "symbols", "snapshot_id", "options"}
    if not isinstance(request, dict) or set(request) - fields:
        raise ValueError("回测参数包含未知字段。")
    key = request.get("factor_key")
    if key not in {item["factor_key"] for item in service.factor_catalog()}:
        raise ValueError(f"因子目录中找不到 {key!r}。")
    revision = request.get("library_revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("因子版本应为字符串。")
    revision = revision or None
    if revision:
        service.factors.library.describe(key, revision)
    symbols, snapshot_id, start, end = backtest_scope(service, request)
    if len(symbols) < 2:
        raise ValueError("截面因子回测至少需要两只股票。")

    options = request.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("回测选项应为参数对象。")
    options = {
        "top_k": min(3, len(symbols)),
        "groups": min(5, len(symbols)),
        "frequency": "daily",
        "horizon": 1,
        **options,
    }
    plan, _ = build_plan(key, revision, options)
    service.validate(plan)
    if options["top_k"] > len(symbols) or options["groups"] > len(symbols):
        raise ValueError(f"选股数与分组数均应在当前 {len(symbols)} 只股票以内。")
    return {
        "factor_key": key,
        "library_revision": revision,
        "start": start,
        "end": end,
        "symbols": [] if snapshot_id else symbols,
        "snapshot_id": snapshot_id,
        "options": options,
    }


def run_factor_backtest(service: ResearchService, request: dict) -> dict:
    """Run a fully local factor experiment and publish its ordinary research artifacts.

    Args:
        service: Workspace for local history, factor releases and immutable experiment runs.
        request: Payload accepted by validate_request.

    Returns:
        Run ID and source market and skill versions used by the backtest.
    """
    params = validate_request(service, request)
    plan, skill = build_plan(params["factor_key"], params["library_revision"], params["options"])
    start, end = params["start"], params["end"]
    snapshot_id = params["snapshot_id"]
    if not snapshot_id:
        warmup = warmup_start(service, start)
        snapshot_id = service.warehouse_subset(params["symbols"], warmup, end)

    run_id = service.run(
        plan,
        snapshot_id,
        start,
        end,
        _origin={"source": "factor_backtest", "skill": skill, "request": params},
    )
    return {
        "run_id": run_id,
        "snapshot_id": snapshot_id,
        "skill": skill,
        "factor_key": params["factor_key"],
    }
