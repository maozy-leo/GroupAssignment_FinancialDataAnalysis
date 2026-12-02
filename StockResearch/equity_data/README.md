# 每日股本、市值与数据校验

本模块使用数据中心的历史上市清单和交易日历，覆盖沪深普通 A 股。原始日频、退市公司股本披露和第三方核验快照存于当前工作区的 `equity_data/equity.duckdb`。研究库与日线回填各自使用短时写锁，网络请求在事务外执行。

## 数据与可用时间

| 研究字段 | 单位 | 东方财富日频原字段 |
| --- | --- | --- |
| `total_shares` | 股 | TOTAL_SHARES，总股本，可能含其他上市股份类别 |
| `circulating_a_shares` | 股 | FREE_SHARES_A，已上市流通 A 股，包含可流通的大股东持股 |
| `total_market_cap` | 元人民币 | TOTAL_MARKET_CAP，本地按供应商口径保留原值 |
| `circulating_a_market_cap` | 元人民币 | NOTLIMITED_MARKETCAP_A |
| `source_close` | 元/股 | CLOSE_PRICE，不复权收盘价 |
| `source_pb` | 倍 | PB_MRQ |

原始分区取自东方财富 `RPT_VALUEANALYSIS_DET`，逐日核对供应商声明的总行数、分页、股票唯一性和当日上市清单。`fetched_at` 记录本地读取时间。历史回填反映当前供应商数据库所提供的历史观测，其首次发布时间及后来修订的历史版本无法复原。股本口径为已上市流通 A 股，自由流通股是另一种定义。总市值按 A 股价格口径展示，跨市场上市公司的各市场分别定价结果可能不同。[东方财富沪深 A 股数据](https://data.eastmoney.com/gzfx/)

`basis=published` 只读日频原值。`basis=with_disclosures` 对原表缺行的退市公司查找 `RPT_F10_EH_EQUITY` 的总股本与已上市 A 股。区间同时受原股上市日期、变动生效日与公告日约束。系统从公告次日使用数据，在下一次生效但尚无已公开观测的区间保留空档。同日同口径值冲突时保留 NULL。市值优先使用本地 BaoStock 不复权收盘价乘对应股数。缺价时查询已归档的腾讯真实历史不复权日 K 线，仅使用日期严格匹配的 day 收盘值；双源均缺价时只返回股本。原表优先，新增日线可自动补足推导市值。逐行返回 `observation_basis`、`notice_date`、`effective_date`、`source_document` 和 `price_source`。补充计算只在已实际尝试且有日频记录的交易日启用。[东方财富股本结构](https://aif10.eastmoney.com/capitalstockstructure) · [BaoStock 数据](https://baostock.com/)

## 同步与续传

```bash
python -m StockResearch.equity_data backfill --start 2020-01-01 --end 2026-12-02
python -m StockResearch.equity_data disclosures
python -m StockResearch.equity_data gap-prices --start 2020-01-01 --end 2026-12-02
python -m StockResearch.equity_data baostock-prices --start 2020-01-01 --end 2026-12-02
python -m StockResearch.equity_data status
python -m StockResearch.equity_data coverage --start 2020-01-01 --end 2026-12-02
python -m StockResearch.equity_data sync --end 2026-12-02
python -m StockResearch.equity_data audit --end 2026-12-02
```

所有命令接受 `--workspace 路径`。中断后重跑相同的 backfill 会跳过已发布日。空响应不记为成功，重新执行会重取。指定 `--retry-partial` 可重取已有缺行的分区，只追加新出现的股票。单日 `sync` 也可重取缺行的分区。普通网络错误进行有限退避重试，供应商返回 401、403、429 或腾讯 WAF 页面时停止。baostock-prices 使用原有共享登录锁，只请求已有股本但缺少真实收盘价的连续股票日，成功窗口按批次持久化。默认每组 SDK 查询约 5 秒后主动让出共享锁，CLI 可用 `--lease-seconds 20` 调整，范围为 2 至 30 秒。数据中心的“同步最新交易日”同时保存可用的独立腾讯收盘快照，逐股确认行情日期与 15:00 之后的时间戳。此前未归档的历史腾讯快照留空。

## 查询协议

| 调用 | 用途 |
| --- | --- |
| `GET /api/v1/equity-data/schema` | 字段定义、单位与行排序 |
| `GET /api/v1/equity-data/status` | 实际写入日、目标日、剩余日、已取日期缺行和补充披露数 |
| `GET /api/v1/equity-data/coverage?start=2020-01-02&end=2026-12-02` | 按日期区间核算原始可用数、公告补充数、剩余缺口和双价格来源交集。数据中心可点击核算全段。 |
| `GET /api/v1/equity-data/observations?start=2020-01-01&end=2026-12-02&symbol=000005.SZ&basis=with_disclosures&limit=100&offset=0` | 按日期和代码分页，重复 symbol 可选多股；单日可使用 date |
| `GET /api/v1/equity-data/export.csv?symbol=000005.SZ&start=2020-01-01&end=2026-12-02&basis=with_disclosures` | 单股完整历史 CSV，包含股本、市值、估值及来源标识 |
| `POST /api/v1/equity-data/audits` | JSON 请求体 `{"date":"2026-12-02"}`，新建可追溯的本地校验 |
| `GET /api/v1/equity-data/audits?date=2026-12-02` | 读取所选日最近一次保存的校验 |
| `GET /api/v1/equity-data/audits/<id>?status=difference&limit=50` | 分页读取差异及原始两方数值，亦可选择 missing_observed、missing_reference 或 missing_both |

Python 接口 `EquityStore(workspace).observations(start,end,symbols)` 返回原始日频 DataFrame。`CapitalResearch(store).page(start,end,symbols,basis,limit,offset)` 返回同 HTTP 字段的分页，最多 1,000 行。历史原表的缺口按当日实际上市清单统计。读跨日回填中的分页数据时，应先检查 `backfill.pending_sessions`，追加数据会改变页偏移。

## 核验口径

- BaoStock 与东方财富直接核对收盘价、PB。换手率复核使用 BaoStock 的成交股数及东方财富的流通 A 股，单位为百分点。
- 腾讯收盘快照与东方财富直接核对总股本、流通 A 股及对应市值。股数按股取精确值。腾讯市值以亿元计、保留两位小数，对照时保留 50 万元的取整容差。[腾讯行情](https://gu.qq.com/sh600036)
- 东方财富内部另检验两种市值与股数乘收盘价的恒等关系。每条规则区分匹配、差异和不可比，停牌导致缺失的换手率留空。不可比和差异记录连同容差、两方观测、股票和审计时间一并保存。源间不一致时各自的原始值照常保留。
