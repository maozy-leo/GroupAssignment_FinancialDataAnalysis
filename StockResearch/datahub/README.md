# 增量行情与历史行业

`DataHub(runtime_directory)` 同时读取 `warehouse/market.duckdb` 的冻结历史与 `datahub/daily.duckdb` 的逐日收盘截面。两者重叠时，每个股票交易日返回一行，完整历史分区优先。历史回填和增量更新共享 BaoStock 的单连接锁。

```bash
python -m StockResearch.datahub sync
python -m StockResearch.datahub status
python -m StockResearch.datahub coverage --date 2026-12-02
python -m StockResearch.datahub sectors --date 2023-06-30
python -m StockResearch.datahub sector-history --start 2020-01-01 --date 2026-12-02 --background
python -m StockResearch.datahub sector-audit --start 2020-01-01 --date 2026-12-02
```

每日更新先核对交易日历，再调用 BaoStock 全 A 股日 K 接口，按沪深普通股代码筛选，与同日 `query_all_stock` 的成分和交易状态逐股核对。完整截面、成员和除权事件在同一个事务内写入。尚未发布的交易日返回 `awaiting_publication`，再次运行可续传。停牌交易日保留报价与状态，成交额及股数为零。[供应商按日更新协议](https://baostock.com/mainContent?file=DailyUpdates.md)

历史仓库固定前复权价格。新交易日继承每只股票既有的价格尺度。遇除权日，使用当日官方前收与上一日原收的比例衔接。由此得到的收盘收益等于当天原收除以官方前收减一。只有日截面的新股票以本地首个收盘日的原价起算。原始成交价格、日事件和研究快照使用的版本分别留存。[BaoStock 复权口径](https://baostock.com/mainContent?file=factorInfo.md)

`factors(symbols, start, end)` 返回每股每日的 24 个字段。日截面直接提供五项估值或换手，单日日 K 实体特征可以从同日开收计算。冻结数据提供已预热的历史因子。跨冻结期的衍生值按证券完整历史或可核实的新股上市历史续算，以历史分区及截至观测日的逐日数据摘要作缓存校验。历史不足、停牌或无定义的值保留为空。`factor_coverage(as_of)` 返回每列实际可用数。

`sectors(as_of)` 选择截至给定日期已查询核实的最近一次行业快照。`sector_history(start, end)` 还提供区间起点及之前最近的可用版本。`as_of` 是向供应商查询的时点，`date` 是供应商返回的行业更新日。没有可用历史观测的区间为空。请求范围内的逐月归档保留每期完整成员，可重复运行。

`bars(None, start, end)` 读取全市场可用行情，传股票列表可以限定内存。`day(as_of)` 给出当日应有、实有及已分类股票数。`publish_subset(market, symbols, start, end)` 逐日检查上市覆盖后发布研究快照，并固定该次使用的因子观测及数据来源。

独立行业归档在同一目标区间复用已保存的分类，每期完成后更新 `sector-history.json`。完成时按期复算内容指纹，写入 `sector-audit.json`。运行中可用 `status` 查看已完成期数和退避状态。
