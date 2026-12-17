"""Read-only, source-bound follow-ups on saved observations."""

from collections.abc import Callable

import pandas as pd

from financial_core.performance import drawdown, performance


def _equity_answer(rows: pd.DataFrame, question: str, rate: float) -> str:
    """Describe evidence from a daily ledger without rerunning a strategy.

    Args:
        rows: Daily equity observations [sessions, ledger fields].
        question: User question about turnover, costs, return or drawdown.
        rate: Annual risk-free rate in decimal units for strategy Sharpe.

    Returns:
        A short Chinese statement with the relevant period or date.
    """
    if "样本外" in question:
        if "segment" not in rows:
            raise ValueError("该研究没有样本内外切分")
        rows = rows.loc[rows["segment"] == "OOS"].copy()
        rows["equity"] = (1 + rows["strategy_return"]).cumprod()
        rows["drawdown"] = drawdown(rows["equity"])

    answers: list[str] = []
    if "夏普" in question or "sharpe" in question.lower():
        if "strategy_return" not in rows:
            raise ValueError("请选择策略回测或均线比较来核对 Sharpe")
        sharpe = performance(rows["strategy_return"], rate)["sharpe"]
        if sharpe is not None:
            answers.append(f"Sharpe 为 {sharpe:.3f}。")
        else:
            answers.append("样本不足或波动为零，Sharpe 未定义。")
    if "回撤" in question:
        worst = rows.loc[rows["drawdown"].idxmin()]
        position = f"，当日仓位 {worst.position:.0%}" if "position" in rows else ""
        answers.append(
            f"最大回撤为 {worst.drawdown:.2%}，首次达到日 {worst.date:%Y-%m-%d}{position}。"
        )
    costs = ("费用", "成本", "交易次数", "交易了", "调仓", "滑点", "佣金", "手续费")
    if any(word in question for word in costs):
        if "cost" not in rows:
            raise ValueError("持有基准没有逐笔成交记录")
        count = int(rows["delta"].ne(0).sum())
        answers.append(
            f"调仓 {count} 次，逐日费用率合计 {rows['cost'].sum():.3%}，"
            f"其中佣金 {rows['commission'].sum():.3%}、卖出税费 {rows['sell_tax'].sum():.3%}、"
            f"滑点 {rows['slippage'].sum():.3%}。"
        )
    if "收益" in question:
        answers.append(f"区间累计收益 {rows['equity'].iloc[-1] - 1:.2%}。")
    if not answers:
        raise ValueError("可核对最大回撤、收益、策略夏普、交易次数或成本。调整参数请另行运行。")
    return "".join(answers)


def answer_from_tables(
    record: dict,
    question: str,
    read: Callable[[dict], pd.DataFrame],
) -> str:
    """Answer from immutable task artifacts only.

    Args:
        record: A completed research run.
        question: Local follow-up, never sent to a model.
        read: Reader that verifies each manifest checksum.

    Returns:
        Plain text with explicit artifact references.
    """
    if record["status"] != "succeeded" or not isinstance(question, str) or not question.strip():
        raise ValueError("请选择已完成的研究并输入核对问题")
    lines: list[str] = []
    for key, task in record["tasks"].items():
        files = task["artifacts"]
        if "equity" in files:
            label = "样本外" if "样本外" in question else "全期"
            rate = record["params"]["annual_risk_free_rate"]
            text = _equity_answer(read(files["equity"]), question, rate)
            lines.append(f"{key}/equity · {label} · {text}")
        elif key == "predict":
            if "概率" in question:
                latest = read(files["latest"]).iloc[0]
                lines.append(
                    f"predict/latest · {latest.date:%Y-%m-%d} 预测未来 "
                    f"{int(latest.horizon)} 个交易日上涨概率 {latest.proba_up:.2%}，"
                    "截至该实验最后一日尚无已实现标签。"
                )
                continue
            terms = ("准确", "auc", "测试", "样本", "基准", "表现")
            if not any(term in question.lower() for term in terms):
                raise ValueError("可核对最新上涨概率、测试样本量、AUC 或准确率。")
            row = read(files["metrics"]).iloc[0]
            auc = "未定义" if pd.isna(row.auc) else f"{row.auc:.3f}"
            lines.append(
                f"predict/metrics · {int(row.n_samples)} 个测试样本，AUC {auc}，"
                f"准确率 {row.accuracy:.2%}，基准准确率 {row.baseline_accuracy:.2%}。"
            )
        elif key == "event":
            if not any(term in question.lower() for term in ("事件", "样本", "car", "收益", "表现")):
                raise ValueError("可核对事件数量、末次事件日和平均累计异常收益。")
            events = read(files["events"])
            lines.append(
                f"event/events · 完整事件 {len(events)} 个，平均 CAR {events['car'].mean():.2%}，"
                f"最后事件日 {events['event_date'].max():%Y-%m-%d}。"
            )
    return "\n".join(lines)
