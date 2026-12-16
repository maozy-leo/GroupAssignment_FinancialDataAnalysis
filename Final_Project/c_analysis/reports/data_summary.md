# C 选题：数据说明

| 项 | 内容 |
|---|---|
| 标的 | 510050.SH（华夏上证50ETF（50ETF）） |
| 数据状态 | 真实（课程真实数据快照，前复权日线） |
| 来源 | 课程作业数据 hw3_data/etf_510050_daily.csv（附 source_README.md） |
| 原始文件 | `data/etf_510050_daily.csv` |
| 清洗文件 | `data/price_510050.csv` |
| 区间 / 行数 | 2024-01-02 ~ 2026-10-26 / 679 |
| 字段 | date, symbol, open, high, low, close, adj_close, volume, amount, tradable, topic |

## 清洗口径

- 原始数据列：日期、开盘、最高、最低、收盘、成交量、成交额；
- `adj_close` 取 `close`；课程 README 说明该 ETF 日线为前复权行情；
- `tradable` 设为 True；`symbol` 设为 `510050.SH`；
- 删除日期缺失、按日期去重、按日期升序；
- 无空值、无非正收盘价。

## 来源说明

原始文件随课程作业数据提供，配套 `source_README.md` 写明：该文件是 50ETF 日线的**真实数据快照**（2024-01-02 ~ 2026-10-26，679 个交易日，前复权）。本文件夹复制了该原始文件与说明，未修改原文件。
