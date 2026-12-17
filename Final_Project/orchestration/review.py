"""Independent evidence checks and a source-bound Chinese research report."""

import math

import numpy as np
import pandas as pd

from research_tools import Node, Plan, Tables, compile_plan


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"审查未通过 · {message}")


def _match(actual: object, expected: object, name: str) -> None:
    """Reject incomplete or materially inconsistent numeric evidence."""
    values = np.asarray(actual, dtype=float)
    reference = np.asarray(expected, dtype=float)
    _require(values.shape == reference.shape, f"{name} 维度不一致")
    _require(np.isfinite(values).all(), f"{name} 含非有限值")
    consistent = np.allclose(
        values,
        reference,
        atol=1e-10,
        rtol=1e-9,
    )
    _require(consistent, f"{name} 复算不一致")


def _review_signal(node: Node, prices: pd.DataFrame, results: dict[str, Tables]) -> None:
    """Check that recorded targets use only the supplied close-date evidence.

    Args:
        node: MA strategy definition or external signal invocation.
        prices: Input history including the initial warmup.
        results: Source signals and downstream ledger by task.

    Returns:
        None. Reject a target mismatch even if the ledger balances.
    """
    rows = results[node.task_id]["equity"]
    if node.variant:
        close = prices.set_index("date")["adj_close"]
        fast = close.rolling(node.variant.fast).mean()
        slow = close.rolling(node.variant.slow).mean()
        signal = fast.gt(slow).astype(float).where(slow.notna())
    else:
        signal = results["signal"]["signal"].set_index("date")["value"]
    _match(rows["target"], signal.loc[rows["signal_date"]], "决策日信号")


def _review_equity(
    plan: Plan, prices: pd.DataFrame, tables: Tables
) -> None:
    """Check every valuation date and independently compound the marked returns.

    Args:
        plan: Immutable requested study.
        prices: Input snapshot [sessions, fields] including prehistory.
        tables: Output ledger and one-row summary.

    Returns:
        None. Inconsistent prices, dates or performance block the report.
    """
    rows = tables["equity"]
    metrics = tables["metrics"].iloc[0]
    quotes = prices.set_index("date")
    selected = quotes.loc[plan.start : plan.end]
    _require(rows["symbol"].eq(plan.symbol).all(), "账本标的和计划不一致")
    _require(pd.DatetimeIndex(rows["date"]).equals(selected.index), "评分交易日不一致")
    marks = quotes["adj_close"].where(quotes["tradable"]).ffill()
    marks = marks.fillna(quotes["adj_close"].iloc[0])
    asset = marks.pct_change().fillna(0).loc[selected.index].to_numpy()
    if plan.mode == "baseline":
        daily = rows["daily_return"]
        _match(daily, asset, "标的日收益")
    else:
        daily = rows["strategy_return"]
        _match(rows["asset_return"], asset, "行情收益")
        _review_execution(plan, quotes, tables)

    nav = (1 + daily).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    _match(rows["equity"], nav, "每日净值")
    _match(rows["drawdown"], drawdown, "逐日回撤")
    _match(metrics["total_return"], nav.iloc[-1] - 1, "累计收益")
    _match(metrics["max_drawdown"], drawdown.min(), "最大回撤")
    _match(metrics["n_days"], len(rows), "评分天数")


def _review_execution(plan: Plan, quotes: pd.DataFrame, tables: Tables) -> None:
    """Independently check decision timing, changes in exposure, charges and splits.

    Args:
        plan: Cost assumptions and requested sample split.
        quotes: Snapshot [sessions, fields] indexed by date.
        tables: Strategy ledger, trade records and metrics.

    Returns:
        None. Failures raise ValueError.
    """
    rows = tables["equity"]
    metrics = tables["metrics"].iloc[0]
    decisions = quotes.index.to_series().shift().loc[rows["date"]]
    _require(pd.DatetimeIndex(rows["signal_date"]).equals(pd.DatetimeIndex(decisions)), "信号未滞后")
    active = quotes.loc[rows["date"], "tradable"].reset_index(drop=True)
    held = rows["target"].where(active).ffill().fillna(0)
    _match(rows["position"], held, "停牌日持仓")
    delta = held - held.shift(fill_value=0)
    _match(rows["delta"], delta, "仓位变化")
    _match(rows["commission"], delta.abs() * plan.commission_bps / 10000, "佣金")
    _match(rows["slippage"], delta.abs() * plan.slippage_bps / 10000, "滑点")
    _match(rows["sell_tax"], (-delta).clip(lower=0) * plan.sell_tax_bps / 10000, "卖出税费")
    fees = rows["commission"] + rows["slippage"] + rows["sell_tax"]
    _match(rows["cost"], fees, "交易成本")
    _match(metrics["cost_total"], fees.sum(), "累计成本率")
    _match(rows["strategy_return"], held * rows["asset_return"] - fees, "净收益")
    trades = rows.loc[delta.ne(0)].reset_index(drop=True)
    _require(tables["trades"].equals(trades), "交易明细和账本不一致")
    _match(metrics["n_trades"], len(trades), "交易次数")

    first_entry = active & active.cumsum().eq(1)
    entry_cost = (plan.commission_bps + plan.slippage_bps) / 10000
    net = (1 + rows["asset_return"] - first_entry * entry_cost).cumprod()
    _match(rows["net_buy_hold_equity"], net, "计费基准净值")
    _match(metrics["net_buy_hold_total_return"], net.iloc[-1] - 1, "计费基准收益")

    split = (
        pd.Timestamp(plan.oos_start)
        if plan.oos_start
        else rows["date"].iloc[round(len(rows) * 0.7)]
    )
    oos = rows["date"].ge(split)
    _require(0 < int(oos.sum()) < len(rows), "无有效样本内外切分")
    _require(rows["segment"].eq(np.where(oos, "OOS", "IS")).all(), "样本分段不一致")
    tail = rows.loc[oos, "strategy_return"]
    _match(metrics["oos_days"], len(tail), "样本外天数")
    nav = (1 + tail).cumprod()
    _match(metrics["oos_max_drawdown"], (nav / nav.cummax().clip(lower=1) - 1).min(), "样本外回撤")
    if tail.std() * math.sqrt(252) > 1e-10:
        sharpe = (tail.mean() - plan.annual_risk_free_rate / 252) / tail.std() * math.sqrt(252)
        _match(metrics["oos_sharpe"], sharpe, "样本外 Sharpe")
    else:
        _require(pd.isna(metrics["oos_sharpe"]), "无波动或单日样本的 Sharpe 应为空")


def _review_prediction(plan: Plan, prices: pd.DataFrame, tables: Tables) -> str:
    """Reconstruct label horizons and the out-of-sample classification scores.

    Args:
        plan: Forecast horizon and permitted date range.
        prices: Full snapshot [sessions, fields] including training observations.
        tables: Fold metadata, test predictions and one-row summary.

    Returns:
        A description of the verified test sample.
    """
    folds = tables["folds"]
    rows = tables["predictions"]
    metrics = tables["metrics"].iloc[0]
    _require(folds["train_label_end"].lt(folds["test_start_date"]).all(), "训练标签越过测试边界")
    _require(rows["date"].is_unique and rows["date"].ge(plan.start).all(), "预测日期错误")
    _require(rows["proba_up"].between(0, 1).all(), "预测概率越界")
    _require(rows["label_date"].le(plan.end).all(), "标签超出截止日")
    quotes = prices.set_index("date")["adj_close"]
    maturity = quotes.index.to_series().shift(-plan.horizon)
    _require(
        maturity.loc[rows["date"]].tolist() == rows["label_date"].tolist(),
        "预测期与标签实现日不一致",
    )
    target = quotes.loc[rows["label_date"]].to_numpy() > quotes.loc[rows["date"]].to_numpy()
    _match(rows["y_true"], target, "预测标签")
    _match(metrics["n_samples"], len(rows), "测试样本数")
    _match(metrics["n_folds"], len(folds), "验证折数")
    for fold in folds.itertuples():
        dates = rows.loc[rows["fold"].eq(fold.fold), "date"]
        _require(
            len(dates) == fold.n_test
            and dates.min() == fold.test_start_date
            and dates.max() == fold.test_end_date
            and maturity.at[fold.train_end_date] == fold.train_label_end,
            "训练和测试折明细不一致",
        )
    pred = rows["proba_up"].ge(0.5).to_numpy()
    _match(metrics["accuracy"], (pred == target).mean(), "准确率")
    _match(metrics["baseline_accuracy"], rows["baseline_pred"].eq(target).mean(), "基准准确率")
    denominator = pred.sum() + target.sum()
    _match(metrics["f1"], 2 * (pred & target).sum() / denominator if denominator else 0, "F1")
    if target.all() or not target.any():
        _require(pd.isna(metrics["auc"]), "单类样本 AUC 应为空")
    else:
        ranks = rows["proba_up"].rank()
        auc = 0.5 + (ranks[target].mean() - ranks[~target].mean()) / len(rows)
        _match(metrics["auc"], auc, "AUC")
    return f"核对 {len(folds)} 折的训练标签截止日和 {len(rows)} 条测试预测。"


def _review_event(plan: Plan, tables: Tables) -> str:
    """Check peer evidence and rebuild event-level and average abnormal returns.

    Args:
        plan: ST direction, allowed dates and event window.
        tables: Candidate, observation, event, curve and metric tables.

    Returns:
        A summary of the verified complete windows.
    """
    rows = tables["observations"]
    events = tables["events"]
    candidates = tables["candidates"]
    metrics = tables["metrics"].iloc[0]
    keys = ["event_date", "symbol"]
    accepted = candidates.loc[candidates["included"]].set_index(keys).index
    index = events.set_index(keys).index
    _require(index.is_unique and index.equals(accepted), "纳入的事件与候选样本不一致")
    _require(rows["peer_count"].gt(0).all(), "缺少非 ST 对照")
    _require(
        rows["event_date"].ge(plan.start).all() and rows["date"].le(plan.end).all(),
        "事件越界",
    )
    _require(rows["date"].ge(rows["event_date"]).all(), "事件日期逆序")
    grouped = rows.groupby(keys)
    _match(grouped.cumcount(), rows["relative_day"], "事件相对日")
    _require(grouped.size().eq(plan.window + 1).all(), "事件观察窗不完整")
    _match(rows["ar"], rows["stock_return"] - rows["peer_return"], "异常收益")
    _match(rows["car"], grouped["ar"].cumsum(), "累计异常收益")
    _match(events["car"], grouped["ar"].sum().reindex(index), "事件收益")
    _match(tables["curve"]["mean_car"], rows.groupby("relative_day")["car"].mean(), "事件路径")
    _match(metrics["n_events"], len(events), "事件数")
    _match(metrics["n_candidates"], len(candidates), "候选事件数")
    _match(metrics["mean_car"], events["car"].mean(), "平均累计异常收益")
    return f"核对 {len(events)} 个完整事件及 {len(rows)} 条同业对照记录。"


def review(plan: Plan, results: dict[str, Tables]) -> list[str]:
    """Verify complete study evidence before allowing a report.

    Args:
        plan: Validated study plan with all financial assumptions.
        results: Tables indexed by task identifier and output name.

    Returns:
        Chinese descriptions of passed checks.

    Raises:
        ValueError: Missing artifacts, invalid timing or inconsistent numbers.
    """
    try:
        nodes = compile_plan(plan)
        for node in nodes:
            tables = results[node.task_id]
            if "metrics" in tables:
                _require(len(tables["metrics"]) == 1, "每个计算节点须有一行指标")
        if plan.mode.startswith("st_"):
            return [_review_event(plan, results["event"])]
        prices = results["data"]["prices"]
        if plan.mode == "predict":
            return [_review_prediction(plan, prices, results["predict"])]

        if plan.mode == "baseline":
            _review_equity(plan, prices, results["baseline"])
            return ["按行情逐日复算基准收益、净值和最大回撤。"]
        ledgers = []
        for node in nodes:
            if node.tool.startswith("strategy."):
                _review_equity(plan, prices, results[node.task_id])
                _review_signal(node, prices, results)
                ledgers.append(node.task_id)
        _require(bool(ledgers), "缺少净值表")
        first = results[ledgers[0]]["equity"]
        split = first.loc[first["segment"].eq("OOS"), "date"].iloc[0]
        if plan.mode == "compare":
            comparison = results["compare"]["comparison"]
            _require(
                comparison["variant"].is_unique and set(comparison["variant"]) == set(ledgers),
                "对照组缺失或重复",
            )
            for name in ledgers:
                expected = results[name]["metrics"].iloc[0]
                row = comparison.loc[comparison["variant"].eq(name)].iloc[0]
                consistent = all(
                    (pd.isna(row[key]) and pd.isna(value)) or row[key] == value
                    for key, value in expected.items()
                )
                _require(consistent, "比较表指标不一致")
        return [
            f"核对 {len(ledgers)} 组账本，评分区间 {first.date.min().date()} 至 "
            f"{first.date.max().date()}，样本外始于 {split.date()}。",
            "已复算信号执行日期、交易成本、净值、回撤和样本外 Sharpe。",
        ]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"审查未通过 · 证据字段缺失或错误 {error}") from error


def _number(value: float | None) -> str:
    return "未定义" if value is None else f"{value:.3f}"


def _conclusions(plan: Plan, tasks: dict) -> tuple[list[str], str]:
    """Describe verified results with explicit metric references and risk bounds.

    Args:
        plan: Study scope and assumptions.
        tasks: Execution summaries indexed by task ID.

    Returns:
        Markdown results and the method-specific limitations.
    """
    if plan.mode.startswith("st_"):
        metrics = tasks["event"]["metrics"]
        kind = "戴帽" if plan.mode == "st_enter" else "摘帽"
        return [
            f"ST {kind}事件候选 {metrics['n_candidates']:.0f} 个，完整窗口 "
            f"{metrics['n_events']:.0f} 个。事件日至后续第 {plan.window} 个交易日，"
            f"相对同行业可交易非 ST 股票的平均累计异常收益为 **{metrics['mean_car']:.2%}**。",
            "证据见 `event/metrics` 的 `mean_car`、`n_events` 和 `n_candidates`，"
            "逐日记录见 `event/observations`。",
        ], "仅描述样本差异。完整窗口筛选与行业对照可能引入偏差，无法据此确定因果关系。"
    if plan.mode == "baseline":
        metrics = tasks["baseline"]["metrics"]
        return [
            f"{metrics['n_days']:.0f} 个交易日的累计收益为 **{metrics['total_return']:.2%}**，"
            f"最大回撤为 {metrics['max_drawdown']:.2%}。",
            "证据见 `baseline/metrics` 的 `total_return`、`max_drawdown` 和 `n_days`。",
        ], "基准使用前复权价格，未扣除交易成本。停牌期间按此前有效报价估值。"
    if plan.mode == "predict":
        metrics = tasks["predict"]["metrics"]
        difference = metrics["accuracy"] - metrics["baseline_accuracy"]
        return [
            f"预测未来 {plan.horizon} 个交易日方向，测试准确率 **{metrics['accuracy']:.2%}**，"
            f"较训练集多数类基准相差 {difference * 100:+.2f} 个百分点。"
            f"AUC {_number(metrics['auc'])}，F1 {_number(metrics['f1'])}。",
            "证据见 `predict/metrics` 的 `accuracy`、`baseline_accuracy`、`auc` 和 `f1`。"
            "训练截止日见 `predict/folds`。",
        ], "多日标签可能重叠。分类表现未计交易成本，最新预测尚未实现。"

    lines = [
        f"单边佣金 {plan.commission_bps:g}、单边滑点 {plan.slippage_bps:g}、"
        f"卖出税费 {plan.sell_tax_bps:g}，均以基点计。"
    ]
    for task_id, task in tasks.items():
        metrics = task["metrics"]
        if "oos_sharpe" not in metrics:
            continue
        difference = metrics["total_return"] - metrics["net_buy_hold_total_return"]
        lines.append(
            f"**{task_id}** 扣费累计收益 {metrics['total_return']:.2%}，"
            f"较同期同费率买入持有相差 {difference * 100:+.2f} 个百分点。"
            f"样本外 Sharpe {_number(metrics['oos_sharpe'])}，"
            f"样本外最大回撤 {metrics['oos_max_drawdown']:.2%}。来源 `{task_id}/metrics`。"
        )
    lines.append(
        "累计收益差取 `total_return` 减 `net_buy_hold_total_return`，"
        "样本外指标取 `oos_sharpe` 和 `oos_max_drawdown`。零波动或不足两日时 Sharpe 未定义。"
    )
    return lines, "按上一交易日信号计入下一日收盘收益，未模拟实际开盘价、涨跌停和冲击成本。"


def report(record: dict) -> str:
    """Render a reviewed run without model-generated numbers or fresh market reads.

    Args:
        record: Serialized study containing task metrics, review and snapshot.

    Returns:
        Chinese Markdown, suitable for display and standalone export.
    """
    _require(bool(record["review"]), "缺少核验结果")
    plan = Plan.model_validate(record["params"])
    subject = "沪深 ST 事件" if plan.mode.startswith("st_") else plan.symbol
    conclusions, risk = _conclusions(plan, record["tasks"])
    snapshot = record.get("snapshot") or {}
    lines = [
        f"### {subject} 研究报告",
        f"请求区间 {plan.start} 至 {plan.end} · {record['plan_mode']}规划 · 本地模板报告",
        *conclusions,
        "#### 核验与局限",
        *record["review"],
        risk + " 历史样本不保证未来表现。",
        "#### 复核依据",
        f"实验 `{record['run_id']}` · 数据源 `database/market.duckdb`。",
    ]
    if snapshot.get("sha256"):
        lines.append(
            f"证据切片 {snapshot['start']} 至 {snapshot['end']}，{snapshot['rows']} 行。"
            f"内容指纹前缀 `{snapshot['sha256'][:16]}`。"
        )
    if plan.formula:
        lines.append(f"信号表达式 `{plan.formula}`")
    return "\n\n".join(lines)
