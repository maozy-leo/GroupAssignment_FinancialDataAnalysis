# 本地因子库

工作区里的 `factor_library.duckdb` 保存定义、研究发布、版本成员和新增指标观测。每次发布都返回一个不可变的 `fl_…` 版本。定义版本描述公式，数据版本同时固定数据来源、股票分区和数值。因此，同一公式在供应商修订后仍能重放旧的研究发布。

## 内置公式和数据

- BaoStock 提供日频市盈率、市净率、市销率、市现率与换手率，保留原始单位。[BaoStock 日线字段](https://baostock.com/mainContent?file=DailyUpdates.md)
- Qlib Alpha158 提供 KMID 和 5、10、20、30、60 日的 ROC、MA、STD。ROC 采用历史价格除以当前价格，均线和标准差同样除以当前价格。[Qlib 公式](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/data/loader.py)
- ta 提供 RSI14、MFI14、布林带相对位置、EMA20 和 Williams %R14。后两项按股票完整历史调用 ta 0.11.0 计算，停牌和预热缺失留空。[ta 实现](https://github.com/bukosabino/ta/tree/0.11.0/ta)

同步在开始时固定当时已完成的股票清单。原有 24 列直接读取已落盘的仓库分区，并在读取时核对来源指纹。新增指标按股票分批生成不可变分区。后续同步复用已有分区。数据中心同时展示最新交易日的应有股票数、实际行情数与每个因子的非空数。

```bash
python -m StockResearch.factor_library sync --key ta.ema20 --key qlib.roc20
python -m StockResearch.factor_library release-history
python -m StockResearch.factor_library revisions --key ta.ema20
python -m StockResearch.factor_library query --key ta.ema20 --symbol 600036.SH --start 2026-11-01
```

`release-history` 等待正在运行的整仓回填，逐股核验日线和因子后，一次性发布包含全部历史股票的 24 个版本。若回填未通过审计，命令返回错误，已有发布继续可读。

## 自定义因子

`Definition` 要求提供 `factor_key`、`version`、`label`、`description`、`formula`、`unit`、`source` 和 `availability`，可附 `source_url`。自定义键使用 `research.*`。定义内容改变需要新的定义版本。

`FactorLibrary.publish(definition, observations, lineage)` 将整个输入作为一个完整发布。每行提供 `date`、`symbol`、`value`、`available_at`。股票代码采用 `600036.SH` 或 `000333.SZ`，数值为可空双精度浮点，可用时间必须带时区。相同定义、来源和观测的重复写入返回相同数据版本。

DuckDB 的 `factor_definitions` 视图可直接按说明检索，例如 `SELECT factor_key, version, description FROM factor_definitions WHERE description LIKE '%动量%'`。

需要增量更新时传入 `base_revision`。新观测按日期与股票替换父版本对应位置，未提交的股票和日期沿用父版本。并发更新只允许从当前版本推进，旧版本仍可读取。相同写入可以重试。

已完成研究实验中的信号节点可在数据中心直接发布，或调用下列接口。库会记录实验、节点公式、市场版本、输入因子版本、代码指纹和库版本。

```python
from StockResearch.service import ResearchService

service = ResearchService()
library = service.factors.library
release = library.import_run(service, run_id, node_id, definition)
rows = library.query(
    definition.factor_key,
    start="2026-11-01",
    end="2026-11-30",
    symbols=["600036.SH"],
    revision=release["revision"],
    as_of="2026-11-15T23:59:00+08:00",
)
```

## 查询和研究复用

观测日期描述数据所属交易日，`available_at` 描述观察者何时能使用它。历史收盘计算采用上海交易日 23:59 形成决策的研究约定，次日可执行。供应商财务字段是下载时可见的历史版本，每行的约定可用时间不能证明当时已发布同样的估值。

`query` 接受股票、日期、版本、可用时间、分页大小和偏移，返回原始观测日期和可用时间。图研究和独立回测都支持 `factor` 节点的 `library_revision` 参数。研究引擎把滞后发布的数值对齐至第一个可用的交易日决策时点，并保存行情对齐后的 `factor_snapshot_id`。

HTTP 接口位于 `/api/v1/factor-library`。

| 方法与路径 | 内容 |
|---|---|
| GET / | 定义目录，可传 `q` 按因子键、名称或说明检索 |
| POST /definitions | 登记一个自定义定义 |
| POST /publish | 提交 definition、observations、lineage 和可选 base_revision |
| POST /import-run | 提交 run_id、node_id 和 definition |
| POST /sync | 选择 keys、可选 symbols 与 batch_size，返回 HTTP 202 和后台任务 ID。用 `GET /api/v1/jobs/{id}` 获取进度与发布版本 |
| GET /revisions/{key} | 查看已发布版本 |
| GET /observations/{key} | 按 start、end、symbol、revision、as_of、limit、offset 检索 |
| GET /latest/{key} | 可选 date、symbol、as_of、limit。读取最近可见交易日逐股实测值，行情增量支持尚未完成历史下载的股票 |
| GET /coverage | 用可选 date、key 核对实测覆盖 |
