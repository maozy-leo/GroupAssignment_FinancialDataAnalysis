"""Long-only next-opening equity account with raw RMB fills and corporate-action carry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _round_order(quantity: float, holding: float, symbol: str) -> float:
    """Round an order to exchange lot size, allowing full disposal of a remainder."""
    if quantity < 0 and -quantity >= holding - 1e-7:
        return -holding
    size = abs(quantity)
    if symbol.startswith("688"):
        amount = np.floor(size) if size >= 200 else 0.0
    else:
        amount = 100 * np.floor(size / 100)
    return float(np.sign(quantity) * amount)


def _limit(symbol: str, day: pd.Timestamp, is_st: bool) -> float:
    if symbol.startswith("688") or (
        symbol.startswith(("300", "301", "302")) and day >= pd.Timestamp("2020-08-24")
    ):
        return 0.20
    return 0.05 if is_st and day < pd.Timestamp("2026-07-06") else 0.10


def _shape_field(
    bars: pd.DataFrame,
    field_name: str,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    return bars.pivot(index="date", columns="symbol", values=field_name).reindex_like(prices)


@dataclass
class ExecutionMarket:
    """Raw session matrices [dates, symbols], all aligned to the research close panel."""

    open: np.ndarray
    close_mark: np.ndarray
    prior_mark: np.ndarray
    preclose: np.ndarray
    tradable: np.ndarray
    is_st: np.ndarray
    capacity: np.ndarray
    adjustment: np.ndarray
    seasoned: np.ndarray
    has_bar: np.ndarray

    @classmethod
    def from_bars(cls, prices: pd.DataFrame, bars: pd.DataFrame) -> ExecutionMarket:
        """Align raw execution fields and lag volume used for opening-order capacity.

        Args:
            prices: QFQ closes [sessions, symbols] used only for alignment.
            bars: Long-form vendor bars including raw OHLC and adj_factor.

        Returns:
            Session arrays ready for the accounting engine.
        """
        required = {
            "date",
            "symbol",
            "open",
            "close",
            "preclose",
            "tradable",
            "is_st",
            "volume",
            "adj_factor",
        }
        if not required.issubset(bars):
            raise ValueError(f"股票成交需要原始日线字段 {sorted(required - set(bars))}。")
        raw = bars.copy()
        raw["date"] = pd.to_datetime(raw["date"])
        fields = {name: _shape_field(raw, name, prices) for name in required - {"date", "symbol"}}
        close = fields["close"].where(fields["close"] > 0)
        previous = close.ffill().shift(1)
        preclose = fields["preclose"].where(fields["preclose"] > 0)
        # The ex-rights reference is announced before trading. Reinvest the
        # correction at this reference, independent of today's closing prices.
        adjustment = previous.div(preclose).where((previous - preclose).abs() >= 0.005, 1).fillna(1)
        return cls(
            open=fields["open"].to_numpy(dtype=float),
            close_mark=close.combine_first(preclose).ffill().fillna(0).to_numpy(),
            prior_mark=previous.div(adjustment).fillna(0).to_numpy(),
            preclose=fields["preclose"].to_numpy(dtype=float),
            tradable=fields["tradable"].eq(True).to_numpy(dtype=bool),
            is_st=fields["is_st"].eq(True).to_numpy(dtype=bool),
            capacity=fields["volume"].shift(1).fillna(0).clip(lower=0).to_numpy(),
            adjustment=adjustment.to_numpy(),
            seasoned=close.notna().cumsum().shift(1).fillna(0).ge(5).to_numpy(),
            has_bar=_shape_field(raw.assign(has_bar=True), "has_bar", prices).eq(True).to_numpy(),
        )


@dataclass
class Account:
    """Self-financing cash account; quantities are corporate-action equivalent shares."""

    symbols: list[str]
    params: dict
    cash: float = field(init=False)
    shares: np.ndarray = field(init=False)
    trades: list[tuple] = field(default_factory=list)
    orders: list[tuple] = field(default_factory=list)
    actions: list[tuple] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cash = float(self.params["initial_capital"])
        self.shares = np.zeros(len(self.symbols))

    def carry_entitlements(
        self,
        day: pd.Timestamp,
        market: ExecutionMarket,
        index: int,
    ) -> None:
        """Reinvest ex-rights value at the reference price, keeping integral shares."""
        for j in np.flatnonzero((market.adjustment[index] != 1) & (self.shares > 0)):
            original = self.shares[j]
            ratio = market.adjustment[index, j]
            equivalent = original * ratio
            shares = np.floor(equivalent + 1e-9)
            remainder = max(0.0, equivalent - shares) * market.preclose[index, j]
            self.cash += remainder
            self.shares[j] = shares
            self.actions.append(
                (
                    day,
                    self.symbols[j],
                    ratio,
                    original,
                    shares,
                    remainder,
                    market.preclose[index, j],
                )
            )

    def _costs(
        self,
        quantity: float,
        price: float,
        day: pd.Timestamp,
    ) -> tuple[float, ...]:
        notional = abs(quantity * price)
        if notional == 0:
            return (0.0,) * 4
        p = self.params
        commission = max(p["minimum_commission"], notional * p["commission_bps"] / 10000)
        stamp = 0.0005 if day >= pd.Timestamp("2023-08-28") else 0.001
        tax = notional * stamp if quantity < 0 and p["stamp_tax"] else 0.0
        return (
            commission,
            tax,
            notional * p["other_fee_bps"] / 10000,
            notional * p["slippage_bps"] / 10000,
        )

    def rebalance(
        self,
        day: pd.Timestamp,
        signal_date: pd.Timestamp,
        weights: np.ndarray,
        market: ExecutionMarket,
        index: int,
    ) -> tuple[float, float]:
        """Execute one distinct opening batch, selling before buying.

        Args:
            day: Execution session.
            signal_date: Preceding signal session.
            weights: Long-only target weights [symbols].
            market: Raw execution inputs.
            index: Row of the current market session.

        Returns:
            Absolute traded notional and all-in execution costs in RMB.
        """
        opening = market.open[index]
        reference = np.where(
            np.isfinite(opening) & (opening > 0), opening, market.prior_mark[index]
        )
        equity = self.cash + self.shares @ reference
        desired = np.divide(
            weights * equity,
            reference,
            out=np.zeros_like(weights),
            where=reference > 0,
        )
        order = desired - self.shares
        size = np.zeros_like(order)
        reasons = ["filled"] * len(order)
        for j, symbol in enumerate(self.symbols):
            px, preclose = opening[j], market.preclose[index, j]
            if not market.tradable[index, j] or not np.isfinite(px) or px <= 0:
                reasons[j] = "suspended_or_missing"
                continue
            if not market.seasoned[index, j] or not np.isfinite(preclose) or preclose <= 0:
                reasons[j] = "insufficient_quote_history"
                continue
            band = _limit(symbol, day, market.is_st[index, j])
            upper = np.floor(preclose * (1 + band) * 100 + 0.50000001) / 100
            lower = np.floor(preclose * (1 - band) * 100 + 0.50000001) / 100
            if (order[j] > 0 and px >= upper - 1e-7) or (order[j] < 0 and px <= lower + 1e-7):
                reasons[j] = "opening_price_limit"
                continue
            limit = market.capacity[index, j] * self.params["max_participation"]
            clipped = np.sign(order[j]) * min(abs(order[j]), limit)
            size[j] = _round_order(clipped, self.shares[j], symbol)
            if abs(order[j]) > limit:
                reasons[j] = "volume_capacity"
            elif abs(size[j] - order[j]) > 1e-6:
                reasons[j] = "lot_rounding"

        absolute, costs = 0.0, 0.0

        def fill(j: int, quantity: float) -> None:
            nonlocal absolute, costs
            if abs(quantity) < 1e-9:
                return
            px = opening[j]
            commission, tax, other, slip = self._costs(quantity, px, day)
            fee = commission + tax + other + slip
            self.cash -= quantity * px + fee
            self.shares[j] += quantity
            absolute += abs(quantity * px)
            costs += fee
            self.trades.append(
                (
                    day,
                    signal_date,
                    self.symbols[j],
                    quantity,
                    px,
                    fee,
                    commission,
                    tax,
                    other,
                    slip,
                )
            )

        for j in np.flatnonzero(size < 0):
            if self.cash + abs(size[j] * opening[j]) >= sum(self._costs(size[j], opening[j], day)):
                fill(j, size[j])
            else:
                size[j] = 0
                reasons[j] = "cash_for_minimum_fee"
        buys = np.flatnonzero(size > 0)
        planned_cost = sum(
            size[j] * opening[j] + sum(self._costs(size[j], opening[j], day)) for j in buys
        )
        if planned_cost > self.cash and len(buys):
            # Reserve a minimum fee for each order, then round down proportionately.
            # Small commissions can otherwise create an accidentally leveraged last fill.
            ratio = (
                max(0.0, self.cash - len(buys) * self.params["minimum_commission"]) / planned_cost
            )
            for j in buys:
                size[j] = _round_order(size[j] * ratio, self.shares[j], self.symbols[j])
                reasons[j] = "cash_and_lot"
        for j in buys:
            if (
                size[j] * opening[j] + sum(self._costs(size[j], opening[j], day))
                <= self.cash + 1e-7
            ):
                fill(j, size[j])
            else:
                size[j] = 0
                reasons[j] = "cash"
        for j in range(len(order)):
            if abs(order[j]) > 1e-7:
                self.orders.append(
                    (day, signal_date, self.symbols[j], order[j], size[j], reasons[j])
                )
        if self.cash < -1e-5 or self.shares.min() < -1e-7:
            raise RuntimeError("成交后出现负现金或卖空仓位。")
        return absolute, costs


def performance(nav: pd.DataFrame, annual_rate: float) -> dict[str, float]:
    """Calculate net outcomes from a single daily ledger.

    Args:
        nav: Ledger with one row per valuation and an initial unit NAV.
        annual_rate: Annual effective cash benchmark for excess-return metrics.

    Returns:
        One set of numeric metrics. Undefined ratios are omitted.
    """
    elapsed = max(1, (nav["date"].iloc[-1] - nav["date"].iloc[0]).days)
    final = nav["nav"].iloc[-1]
    ret = nav["net_return"]
    cagr = float(final ** (365.25 / elapsed) - 1)
    vol = float(ret.std() * np.sqrt(252))
    dd = float(nav["drawdown"].min())
    result = {
        "total_return": final - 1,
        "cagr": cagr,
        "annual_volatility": vol,
        "max_drawdown": dd,
        "total_turnover": nav["turnover"].sum(),
        "total_cost": nav["cost"].sum(),
        "sessions": len(nav),
    }
    if vol > 1e-12:
        result["sharpe"] = float((ret.mean() - np.expm1(np.log1p(annual_rate) / 252)) * 252 / vol)
    if dd < -1e-12:
        result["calmar"] = cagr / -dd
    return result


def backtest(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    market: ExecutionMarket,
    start: str,
    params: dict,
) -> dict[str, pd.DataFrame]:
    """Run a long-only opening-auction ledger using each target at the next session.

    Args:
        prices: Warmup-inclusive daily adjusted close grid [sessions, symbols].
        targets: Target weights [decision closes, symbols] from a portfolio node.
        market: Raw prices, corporate-action factors and trading constraints.
        start: First permitted evaluation date.
        params: Initial RMB capital, lot/capacity and itemized fee assumptions.

    Returns:
        NAV, positions, trades, submitted orders, drawdowns and scalar metrics.
    """
    account = Account(list(prices.columns), params)
    previous = peak = params["initial_capital"]
    nav_records = []
    holdings = []
    for index in range(prices.index.searchsorted(pd.Timestamp(start)), len(prices)):
        day = prices.index[index]
        unpriced = np.flatnonzero((account.shares > 0) & ~market.has_bar[index])
        if len(unpriced):
            missing = ", ".join(account.symbols[j] for j in unpriced)
            raise ValueError(
                f"{day.date()} 持仓股票 {missing} 缺少当日行情记录，无法估值。"
                "请补充停牌记录或退市、终止结算数据。"
            )
        account.carry_entitlements(day, market, index)
        amount = cost = 0.0
        if index > 0 and prices.index[index - 1] in targets.index:
            signal_date = prices.index[index - 1]
            amount, cost = account.rebalance(
                day,
                signal_date,
                targets.loc[signal_date, prices.columns].to_numpy(),
                market,
                index,
            )
        values = account.shares * market.close_mark[index]
        wealth = account.cash + values.sum()
        peak = max(peak, wealth)
        nav_records.append(
            (
                day,
                wealth / params["initial_capital"],
                wealth / previous - 1,
                wealth / peak - 1,
                amount / previous,
                cost,
                account.cash / wealth,
                account.cash,
                wealth,
            )
        )
        holdings.extend(
            (day, symbol, values[j] / wealth, values[j], account.shares[j])
            for j, symbol in enumerate(account.symbols)
        )
        previous = wealth
    nav = pd.DataFrame(
        nav_records,
        columns=[
            "date",
            "nav",
            "net_return",
            "drawdown",
            "turnover",
            "cost",
            "cash_weight",
            "cash",
            "equity",
        ],
    )
    trades = pd.DataFrame(
        account.trades,
        columns=[
            "date",
            "signal_date",
            "symbol",
            "quantity",
            "price",
            "fee",
            "commission",
            "stamp_tax",
            "other_fee",
            "slippage",
        ],
    )
    return {
        "nav": nav,
        "positions": pd.DataFrame(
            holdings, columns=["date", "symbol", "weight", "market_value", "quantity"]
        ),
        "orders": pd.DataFrame(
            account.orders,
            columns=[
                "date",
                "signal_date",
                "symbol",
                "requested_quantity",
                "filled_quantity",
                "reason",
            ],
        ),
        "corporate_actions": pd.DataFrame(
            account.actions,
            columns=[
                "date",
                "symbol",
                "reference_ratio",
                "prior_quantity",
                "quantity",
                "cash_in_lieu",
                "reference_price",
            ],
        ),
        "trades": trades,
        "metrics": pd.DataFrame([performance(nav, params["risk_free_rate"])]),
    }
