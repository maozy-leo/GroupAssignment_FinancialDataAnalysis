# 本地数据与研究协议

行情页、研究工作台和独立回测共用一个工作区。HTTP 路径以 `/api/v1` 开头，请求正文为 JSON。日期使用上海交易所当地日期 `YYYY-MM-DD`，时间戳需要时区，代码使用 `600036.SH` 或 `000858.SZ`。当前股票范围为沪深普通 A 股，包含历史退市股票和期间新上市股票。

## 工作区和标识

| 工作区相对路径 | 内容与标识 |
| --- | --- |
| `warehouse/market.duckdb`、`warehouse/universe.json` | 冻结区间内的上市范围、交易日、原始与前复权日线、24 个日频因子。每只股票的行情、因子和完成标记一并提交。 |
| `datahub/daily.duckdb` | 新交易日的股票截面、当天证券与交易状态、权益事件、交易日历和带历史有效日期的行业成分。完整截面按日提交。 |
| `factor_library.duckdb` | 因子定义、说明、不可变发布版本 `fl_…`、分区来源、观测值的实际可用时点。历史仓已有的因子通过带指纹的分区复用。 |
| `market.duckdb`、`factors.duckdb` | 某次研究使用的不可变行情切片 `bs_…` 和与其对齐的因子输入 `fac_…`。 |
| `experiments.sqlite3`、`experiments/<run_id>/results.duckdb` | 研究会话、展开的执行图、实现指纹、运行清单、各节点的信号、持仓、成交、净值和诊断表。 |
| `jobs.sqlite3`、`market_briefs/` | 同步与回测任务的状态记录，以及独立行情 Agent 根据特定行情证据生成的简报。 |

同一 `(date, symbol)` 只返回一行。区间内已有的历史分区提供前复权基准，后续截面用除权日官方昨收衔接。股票价格为人民币元/股，`volume` 为股数，`amount` 为人民币元。交易状态、风险警示标志和空值原样保留。截面未齐、行业未分类和滚动因子未预热分别报告。[行情与行业口径](datahub/README.md)

## 读取、同步和执行

| 方法与路由 | 主要参数和结果 |
| --- | --- |
| `GET /datahub/status` | `latest.expected/observed/complete` 描述最近一日截面；`warehouse.complete/total/failed` 描述历史分区，`warehouse.state` 表示下载、等待或最终审计状态。 |
| `POST /datahub/sync` | 检查上海收盘时间、供应商交易日历和数据发布时间，补齐缺少的收盘截面及行业。同步最新收盘时附带股本市值及校验来源状态。已发布相同截面可重复点击。 |
| `GET /datahub/calendar` | `start,end`，返回交易日列表。 |
| `GET /datahub/days/<date>/bars` | 可重复传 `symbol`，支持 `limit,offset`。返回指定日期的原始和前复权日线、字段、单位与覆盖。 |
| `GET /datahub/stocks` | `date,q,industry,limit,offset`。按历史日的上市范围和已归档行业选择股票，返回匹配总数、下一页偏移以及每只股票的行情/历史就绪标志。可传 `historical_partitions_only=true`。 |
| `GET /datahub/industries` | `date`、可选的多个 `symbol` 和分页，按历史查询日取当时可用的最近版本。返回的 `as_of` 是查询时点，`date` 是分类的来源有效日。 |
| `POST /warehouse/snapshots` | `symbols,start,end`。验证上市区间内所需观测后，从本地发布固定的研究切片。 |
| `GET /market/overview`、`/market/stocks/<symbol>`、`/market/industries/<name>` | 按 `date` 返回市场概览、个股日线或按当时成分计算的行业等权指数。后两项支持 `sessions`。行业序列逐日标注成分和观测覆盖。 |
| `GET /market/brief`、`POST /market/brief` | 均使用查询参数 `?date=YYYY-MM-DD`。GET 读缓存，POST 让独立 Agent 用指定日的结构化证据生成简报。 |
| `GET /market/stock-map` | 参数 `date,industry,search,order`。返回指定范围中可绘图股票、排序范围与覆盖，点击股票进入日线。 |
| `GET /equity-data/status`、`GET /equity-data/observations` | 股本日频归档进度。查询传 `date` 或 `start,end`，支持重复 `symbol`、分页。`basis` 可选 `published` 或 `with_disclosures`。返回值附带单位、来源和股本口径。 |
| `GET /equity-data/coverage` | 传 `start,end`。按已核查交易日统计两种股本、两种市值的原表数、有效公告补充数、缺口及原价来源重合数。 |
| `GET /equity-data/export.csv` | 单股带来源的日序列 CSV。传 `symbol,start,end`，可选 `basis`。 |
| `POST /equity-data/audits`、`GET /equity-data/audits`、`GET /equity-data/audits/<audit_id>` | 提交或读取指定交易日审计，明细保留每条规则的两方数值、容差与差异。 |
| `POST /news/refresh`、`GET /news/reports`、`GET /news/reports/<id>` | 按 `symbol,days,sources` 提交一次真实检索并获取持久任务 ID。查询可回看市场或个股的不可变简报与引用。 |
| `POST /news/reports/<id>/factors` | 传 `metric` 为 `balance` 或 `events`，从同口径的有效个股归档发布带说明和实际观测时间的因子版本。 |
| 研究 Agent 的 `read_local_capital` 与 `read_archived_news` | 前者按股票、交易日和口径读取股本市值。后者仅返回指定带时区截止时点之前已生成的舆情与来源。查询受研究截止时间和行数约束。 |
| `GET /skills`、`GET /skills/<name>`、`POST /skills/<name>/compose` | 发现和组合技能。向研究会话发消息时可传 `selected_skills`，空列表交由 Agent 选择。 |
| `POST /backtests/factors` | 提交因子键、可选发布版本、区间、股票清单或已有行情切片，以及方向、频率、费用等选项。 |
| `POST /backtests/portfolios` | 提交组合配置、可选择时公式与交易费用，返回策略与等权基准的回测任务。 |
| `GET /jobs/<id>` | 当日行情同步、因子库同步和独立回测均先返回 HTTP 202 与任务 ID。轮询 `status`，完成时读 `result`，失败时读 `error`。 |

下面的请求从本地股票历史构建市净率回测。返回任务完成后，使用 `result.run_id` 打开 `/results?run=<run_id>`。同一股票池、同一费用假设的等权对照会随策略一起执行。

```bash
curl -sS http://127.0.0.1:8050/api/v1/backtests/factors \
  -H 'Content-Type: application/json' \
  -d '{"factor_key":"baostock.pb_mrq","symbols":["600036.SH","600519.SH","000858.SZ"],"start":"2024-01-01","end":"2024-12-31","options":{"direction":"ascending","frequency":"monthly","top_k":2,"groups":3}}'
```

## 日频组合与择时

`POST /api/v1/backtests/portfolios` 接受以下请求。也可以用 `snapshot_id` 指定已有行情版本，此时省略 `symbols` 和 `warmup_start`。直接调用 Python 时使用 `StockResearch.backtesting.portfolio.run_portfolio_backtest(service, request)`。

```json
{
  "symbols": ["000001.SZ", "000002.SZ", "000063.SZ"],
  "start": "2024-01-02",
  "end": "2024-06-28",
  "warmup_start": "2023-09-01",
  "allocation": {"method": "min_variance", "lookback": 60, "max_weight": 0.5, "frequency": "daily"},
  "signals": {"timing": "close > mean(close, 20)"},
  "execution": {"commission_bps": 2.5, "minimum_commission": 5, "slippage_bps": 5}
}
```

配置器先在调仓日收盘计算目标，再保留择时信号为正的持仓，剩余预算持现。信号缺失时对应股票的目标权重为零。策略与等权基准均在次日开盘按相同费用和成交约束撮合。可选的 `signals.alpha` 为组合配置提供收益观点。完整参数见 `GET /api/v1/catalog` 中的 `allocate`、`expression` 和 `backtest`。结果中的 `portfolio.weights` 为择时前权重，启用择时后可在 `timed.weights` 查看实际提交的目标。

因子检验按信号日的分数冻结组别，相同分数归入同一组。分组收益是组内有实际远期收益的股票的费前均值，`members` 记录入组数，`observations` 记录实现收益的股票数。多日持有期可以重叠。累计 Rank IC 是有效截面 Rank IC 的算术累加，按收益实现日绘图。

## 自定义因子代码

研究代理调用 `generate_factor`，将定义交给因子代理。因子代理生成固定模板的函数体，例如：

```python
momentum = ret(close, 20)
relative_volume = volume / mean(volume, 10)
return rank(momentum) * relative_volume
```

模板对齐同一快照中的复权开高低收、成交量（股）与成交额（元）。函数体支持局部赋值、算术、比较和登记的时序及截面算子。运行器解释经过检查的语法树，并比较完整样本与截短样本的历史输出。试算失败会向因子代理返回诊断，最多生成三次。通过后，`factor_code` 节点把函数体随研究图保存，产出可发布的 `signals` 表。试算检验数据形状、有效值和时点一致性，预测能力由真实行情回测评估。

## 从研究信号发布可复用的因子

1. 在数据中心选择已完成的实验与信号节点，填写名称和说明。也可向 `POST /factor-library/import-run` 提交 `run_id,node_id,definition`。系统记录输入数据、代码、节点和研究实验的来源。
2. 外部研究程序可向 `POST /factor-library/publish` 传入 `definition,observations,lineage`。自定义键使用 `research.*`，定义要求 `factor_key, version, label, description, formula, unit, source, availability`，可加 `source_url`。每条观测包括 `date, symbol, value, available_at`。传 `base_revision` 可基于已发布版本更新。
3. 在 `GET /factor-library/revisions/<key>` 选择一次发布，用 `GET /factor-library/observations/<key>` 按 `revision,as_of,symbol,start,end` 检索。研究图的 `factor` 节点和独立回测均接受 `library_revision`。发布更新后，固定旧版本的实验仍读取原值。
4. 开源因子用 `POST /factor-library/sync` 提交 `{"keys":["qlib.roc20","ta.ema20"]}`。可用 `GET /factor-library?q=动量` 按说明检索，SQL 视图 `factor_definitions` 也直接提供 `description` 字段。本次发布固定开始同步时已具备完整历史的股票。后续回填更多股票后可再次同步并获得新版本。查看当天数值与覆盖可用 `/factor-library/latest/<key>` 和 `/factor-library/coverage`。

观测所属日和可用时点分别存储。历史收盘信号按上海当地 23:59 的研究约定进入次日交易决策。外部因子的可用时点来自发布者，跨日或休市期间发布的数值会推迟进入决策面板。供应商历史修订和因子预热条件见[因子数据协议](factor_library/README.md)。

## 扩展研究计算

发布新因子使用上面的定义与观测协议。把已有计算组合成研究方法时，在 `skills/<name>/` 提供 `SKILL.md` 与 `recipe.json`。确需新的基础计算时，在模型、组合或回测目录实现工具，并在 `research_schema.py` 登记端口和参数、在 `engine.py` 接入执行。研究台和独立回测调用同一套金融计算。[技能包接口](skills/README.md) · [执行图与可复现性](DESIGN.md)
