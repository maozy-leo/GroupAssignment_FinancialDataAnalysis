"""Read as-of market, industry and security observations from the project DuckDB."""

from __future__ import annotations

import duckdb
import pandas as pd


# Both the daily snapshot and historical plots use the last valid traded close.
RETURN_SQL = """
    CASE WHEN tradable AND adj_close > 0 AND previous_close > 0
         THEN round(adj_close / previous_close - 1, 10) END
"""
PRIOR_WINDOW = """
    last_value(CASE WHEN tradable AND adj_close > 0 THEN adj_close END IGNORE NULLS)
    OVER (PARTITION BY symbol ORDER BY date
          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
"""
DAILY = f"""
    WITH prior AS (
        SELECT symbol, arg_max(adj_close, date) AS previous_close
        FROM prices WHERE date < $day AND tradable AND adj_close > 0 GROUP BY symbol
    ), daily AS (
        SELECT p.*, coalesce(f.industry, '未分类') AS industry,
               f.total_market_cap, {RETURN_SQL} AS change
        FROM prices p LEFT JOIN fundamentals f USING (date, symbol)
        LEFT JOIN prior USING (symbol) WHERE date = $day
    )
"""
STOCK_MAP_LIMIT = 80
SORT_ORDERS = {"amount": "amount DESC", "gainers": "change DESC", "losers": "change ASC"}

# Half-open bands adjacent to zero exclude unchanged observations.
BANDS = (
    ("≤ −5%", "change <= -.05"),
    ("−5% 至 −2%", "change > -.05 AND change <= -.02"),
    ("−2% 至 0", "change > -.02 AND change < 0"),
    ("平盘", "change = 0"),
    ("0 至 2%", "change > 0 AND change < .02"),
    ("2% 至 5%", "change >= .02 AND change < .05"),
    ("≥ 5%", "change >= .05"),
)
BAND_COUNTS = ", ".join(
    f"count(*) FILTER (WHERE {condition}) AS band_{index}"
    for index, (_, condition) in enumerate(BANDS)
)


class MarketReader:
    """Run parameterized queries within one short-lived, read-only connection."""

    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self.connection = connection
        # Existing databases acquire the persistent directory on their next sync.
        if "stock_names" not in {name for (name,) in connection.execute("SHOW TABLES").fetchall()}:
            connection.execute("""
                CREATE TEMP VIEW stock_names AS
                SELECT NULL::VARCHAR AS symbol, NULL::VARCHAR AS stock_name WHERE false
            """)

    def sessions(self) -> list[str]:
        """Return available ISO trading dates, newest first."""
        rows = self.connection.execute(
            "SELECT DISTINCT date FROM prices ORDER BY date DESC"
        ).fetchall()
        return [day.isoformat() for (day,) in rows]

    def overview(self, day: str) -> pd.DataFrame:
        """Aggregate the market and its industries for one session.

        Args:
            day: ISO date of the cross section.

        Returns:
            One market row (null industry) followed by one row per industry.
            Returns are fractions and amounts are yuan.
        """
        return self.connection.execute(
            DAILY + f"""
            SELECT industry, count(*) AS members, count(change) AS observed,
                   sum(amount) AS amount, avg(change) AS mean_return,
                   median(change) AS median_return,
                   count(*) FILTER (WHERE change > 0) AS advancing,
                   count(*) FILTER (WHERE change < 0) AS declining,
                   count(*) FILTER (WHERE change = 0) AS flat,
                   count(*) FILTER (WHERE NOT tradable) AS suspended,
                   {BAND_COUNTS}
            FROM daily GROUP BY GROUPING SETS ((), (industry))
            ORDER BY grouping(industry) DESC, mean_return DESC NULLS LAST, industry
            """,
            {"day": day},
        ).df()

    def map_stocks(
        self,
        day: str,
        industry: str,
        order: str,
        search: str,
    ) -> pd.DataFrame:
        """Select a bounded stock map from all eligible quotes on one date.

        Args:
            day: ISO trading date.
            industry: Exact industry name, or empty for the whole market.
            order: Ranking key in SORT_ORDERS.
            search: Literal, case-insensitive substring of a stock code or display name.

        Returns:
            At most STOCK_MAP_LIMIT rows with turnover in yuan, fractional returns,
            and the eligible count and turnover before limiting the sample.
        """
        if order not in SORT_ORDERS:
            raise ValueError(f"Expected order in {tuple(SORT_ORDERS)}, got {order!r}")
        return self.connection.execute(
            DAILY + f"""
            SELECT symbol, stock_name, industry, change, amount, count(*) OVER () AS eligible,
                   sum(amount) OVER () AS eligible_amount
            FROM daily LEFT JOIN stock_names USING (symbol) WHERE change IS NOT NULL AND amount > 0
              AND ($scope = '' OR industry = $scope)
              AND (contains(symbol, upper($search)) OR contains(upper(stock_name), upper($search)))
            ORDER BY {SORT_ORDERS[order]}, symbol LIMIT {STOCK_MAP_LIMIT}
            """,
            {"day": day, "scope": industry, "search": search.strip()},
        ).df()

    def constituents(self, day: str, industry: str) -> pd.DataFrame:
        """Read as-of members and their daily quote and capitalization.

        Args:
            day: ISO trading date.
            industry: Stored industry label or 未分类.

        Returns:
            One row per member, initially sorted by turnover in yuan.
        """
        return self.connection.execute(
            DAILY + """
            SELECT symbol, stock_name, close, change, amount, total_market_cap, tradable, is_st
            FROM daily LEFT JOIN stock_names USING (symbol)
            WHERE industry = $industry ORDER BY amount DESC NULLS LAST, symbol
            """,
            {"day": day, "industry": industry},
        ).df()

    def industry_history(
        self,
        industry: str,
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """Compute daily equal-weight returns using membership on each session.

        Args:
            industry: Industry label or 未分类.
            start: Inclusive first ISO trading date.
            end: Inclusive last ISO trading date.

        Returns:
            One row per market date with return, member counts and turnover in yuan.
            Unobserved sessions have a null return.
        """
        # Seed the window with one older quote per symbol. Filtering historical
        # prices by industry before computing prior closes would lose reclassifications.
        return self.connection.execute(
            f"""
            WITH membership AS (
                SELECT p.date, p.symbol FROM prices p LEFT JOIN fundamentals f USING (date, symbol)
                WHERE date BETWEEN $start AND $end AND coalesce(industry, '未分类') = $industry
            ), universe AS (SELECT DISTINCT symbol FROM membership),
            quotes AS (
                SELECT symbol, max(date) AS date, arg_max(adj_close, date) AS adj_close,
                       true AS tradable, NULL::DOUBLE AS amount
                FROM prices SEMI JOIN universe USING (symbol)
                WHERE date < $start AND tradable AND adj_close > 0 GROUP BY symbol
                UNION ALL
                SELECT symbol, date, adj_close, tradable, amount
                FROM prices SEMI JOIN universe USING (symbol) WHERE date BETWEEN $start AND $end
            ), history AS (SELECT *, {PRIOR_WINDOW} AS previous_close FROM quotes),
            observations AS (
                SELECT date, amount, {RETURN_SQL} AS change
                FROM history JOIN membership USING (date, symbol)
            ), daily AS (
                SELECT date, avg(change) AS change, sum(amount) AS amount,
                       count(*) AS members, count(change) AS observed
                FROM observations GROUP BY date
            )
            SELECT date, change, amount, coalesce(members, 0) AS members,
                   coalesce(observed, 0) AS observed
            FROM (SELECT DISTINCT date FROM prices WHERE date BETWEEN $start AND $end)
            LEFT JOIN daily USING (date) ORDER BY date
            """,
            {"industry": industry, "start": start, "end": end},
        ).df()

    def stock_options(self, day: str) -> dict[str, str]:
        """Build searchable display labels for a single session's stock selector.

        Args:
            day: ISO trading date determining which codes are selectable.

        Returns:
            Mapping from stable stock code to latest known name and code.
            Codes without a recorded name are still selectable.
        """
        rows = self.connection.execute(
            """SELECT symbol, stock_name FROM prices LEFT JOIN stock_names USING (symbol)
               WHERE date = ? ORDER BY symbol""",
            [day],
        ).fetchall()
        return {symbol: f"{name} · {symbol}" if name else symbol for symbol, name in rows}

    def stock(
        self,
        symbol: str,
        start: str | None,
        end: str,
    ) -> pd.DataFrame:
        """Join stock bars and dated fundamentals, retaining suspensions and nulls.

        Args:
            symbol: Exchange-suffixed stock code.
            start: First ISO date, or None for the full history through end.
            end: Last ISO date to display.

        Returns:
            One row per stock session in ascending order, prices in yuan and returns as fractions.
        """
        return self.connection.execute(
            f"""
            WITH history AS (
                SELECT *, {PRIOR_WINDOW} AS previous_close FROM prices
                WHERE symbol = $symbol AND date <= $end
            )
            SELECT h.*, f.* EXCLUDE (date, symbol), {RETURN_SQL} AS change
            FROM history h LEFT JOIN fundamentals f USING (date, symbol)
            WHERE date >= coalesce(CAST($start AS DATE), DATE '-infinity') ORDER BY date
            """,
            {"symbol": symbol, "start": start, "end": end},
        ).df()
