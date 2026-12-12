# 个股日频数据库

`market.duckdb` 包含两张日频表 `prices`、`fundamentals`，主键均为 `(date, symbol)`。每个交易日以沪深普通 A 股行情中的股票为样本，保留停牌记录。两张日频表可直接按主键连接。

证券简称单独存放在 `stock_names(symbol VARCHAR PRIMARY KEY, stock_name VARCHAR NOT NULL)`，按 `symbol` 左连接行情。全量清单来自 BaoStock 证券基本资料，包含退市股票。逐日同步时，在同一事务中使用当日在市清单更新证券简称。回看历史时名称显示最近收录的简称，行情、ST 标记及行业归属仍取所选交易日。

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

## 数据中心与同步

使用 Python 3.11。从仓库根目录运行：

```bash
cd Final_Project
python -m pip install -r requirements.txt
python -m data_center.app
```

在浏览器打开 [行情数据中心](http://127.0.0.1:8050/)。市场、行业、个股共用交易日，页面默认跟随最新入库日期，选定历史日期后，跳转和刷新均保留该日期。可用 `--port` 指定端口，用 `--database` 指定已有的项目数据库。

总览中的行业和股票热力图以面积表示成交额，以颜色表示日涨跌幅，红涨绿跌，固定色阶为 ±5%。方块中的简称随可用空间缩放，悬停可查看完整分类或证券名称、代码和实际数值。点击行业后，下方股票图只显示该行业；点击股票可打开同日个股详情。股票图支持按名称或代码查找，并在筛选范围内按成交额、涨幅或跌幅选取最多 80 只股票。

右上角的“同步当日数据”在后台执行 `data_center/sync_market.py`。脚本根据上海收盘时间和交易日历，从已有历史数据末尾补齐已收盘交易日，逐日以事务同时更新两张表。同步开始时页面会等待当前查询结束，随后暂停新的查询；同步结束后显示结果并重读数据库。如果中途失败，再次同步会从已入库日期继续。

也可以在 `Final_Project/` 目录单独运行：

```bash
python data_center/sync_market.py
```

已有数据库首次同步时会补建简称表。也可单独运行 `python data_center/sync_market.py --names-only` 刷新完整简称清单。

市场和行业的涨跌幅使用当日复权收盘价相对该股票上一次有效交易收盘价的变化。停牌或缺少前值的记录不计入收益统计。行业按逐日分类对有效收益等权，图中累计收益包含所选区间首日收益。空行业单列为“未分类”，指标缺失时保留空值。

## 只读查询

以下示例从仓库根目录运行。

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
