# 个股日频数据库

`market.duckdb` 包含两张物理表，主键均为 `(date, symbol)`。每个交易日以沪深普通 A 股行情中的股票为样本，保留停牌记录。两表可直接按主键连接。

| 表 | 字段 | DuckDB 类型 | 含义和单位 |
|---|---|---|---|
| 两表 | date | DATE | 上海交易日 |
| 两表 | symbol | VARCHAR | 带交易所后缀的股票代码，如 600000.SH |
| prices | open, high, low, close | DOUBLE | 未复权开、高、低、收，人民币元/股 |
| prices | adj_open, adj_high, adj_low, adj_close | DOUBLE | 对应的前复权开、高、低、收，元/股 |
| prices | adj_factor | DOUBLE | 未复权价乘此因子得到前复权价 |
| prices | volume | BIGINT | 全天成交股数 |
| prices | amount | DOUBLE | 全天成交额，人民币元 |
| prices | tradable, is_st | BOOLEAN | 当日可交易标记、ST 风险警示标记 |
| fundamentals | pe_ttm | DOUBLE | 滚动市盈率，倍 |
| fundamentals | pb_mrq | DOUBLE | 最近报告期市净率，倍 |
| fundamentals | ps_ttm | DOUBLE | 滚动市销率，倍 |
| fundamentals | pcf_ncf_ttm | DOUBLE | 按滚动净现金流量计算的市现率，倍 |
| fundamentals | total_market_cap | DOUBLE | 总市值，人民币元 |
| fundamentals | circulating_a_market_cap | DOUBLE | 已上市流通 A 股市值，人民币元 |
| fundamentals | industry | VARCHAR | 当日或此前最近一期 BaoStock 行业快照中的行业名称 |

## 来源和缺失值

历史行情和估值取自 StockResearch 冻结仓库，后续交易日来自每日市场截面。历史结束日以冻结仓库为准，后续复权价格沿用 DataHub 的除权衔接计算。市值优先保留东方财富日频原值，缺少该股票日原始记录时，以有效且已公开的股本公告股数乘当日未复权收盘价补充。缺失值为 SQL NULL。行业分类按当时可用的整期快照匹配，未分类股票留空。

## 同步与读取


使用 Python 3.11，在仓库根目录安装独立依赖并执行：

```bash
python -m pip install -r Final_Project/requirements.txt
python Final_Project/data/sync_market.py
```

脚本检查收盘交易日，复用本地已有源数据，按需联网补充。每次从源库重新合并全量数据，在同一事务内替换两张表，因此历史修订也能进入结果。同步期间请关闭其他进程中打开的目标数据库连接。

```python
import duckdb

with duckdb.connect("Final_Project/database/market.duckdb", read_only=True) as db:
    prices = db.execute(
        """
        SELECT date, symbol, adj_close, pe_ttm, total_market_cap, industry
        FROM prices JOIN fundamentals USING (date, symbol)
        WHERE symbol = ? AND date >= ?
        ORDER BY date
        """,
        ["600000.SH", "2026-12-01"],
    ).df()
```
