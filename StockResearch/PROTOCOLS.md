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
| `GET /jobs/<id>` | 当日行情同步、因子库同步和独立回测均先返回 HTTP 202 与任务 ID。轮询 `status`，完成时读 `result`，失败时读 `error`。 |

下面的请求从本地股票历史构建市净率回测。返回任务完成后，使用 `result.run_id` 打开 `/results?run=<run_id>`。同一股票池、同一费用假设的等权对照会随策略一起执行。

```bash
curl -sS http://127.0.0.1:8050/api/v1/backtests/factors \
  -H 'Content-Type: application/json' \
  -d '{"factor_key":"baostock.pb_mrq","symbols":["600036.SH","600519.SH","000858.SZ"],"start":"2024-01-01","end":"2024-12-31","options":{"direction":"ascending","frequency":"monthly","top_k":2,"groups":3}}'
```

## 从研究信号发布可复用的因子

1. 在数据中心选择已完成的实验与信号节点，填写名称和说明。也可向 `POST /factor-library/import-run` 提交 `run_id,node_id,definition`。系统记录输入数据、代码、节点和研究实验的来源。
2. 外部研究程序可向 `POST /factor-library/publish` 传入 `definition,observations,lineage`。自定义键使用 `research.*`，定义要求 `factor_key, version, label, description, formula, unit, source, availability`，可加 `source_url`。每条观测包括 `date, symbol, value, available_at`。传 `base_revision` 可基于已发布版本更新。
3. 在 `GET /factor-library/revisions/<key>` 选择一次发布，用 `GET /factor-library/observations/<key>` 按 `revision,as_of,symbol,start,end` 检索。研究图的 `factor` 节点和独立回测均接受 `library_revision`。发布更新后，固定旧版本的实验仍读取原值。
4. 开源因子用 `POST /factor-library/sync` 提交 `{"keys":["qlib.roc20","ta.ema20"]}`。可用 `GET /factor-library?q=动量` 按说明检索，SQL 视图 `factor_definitions` 也直接提供 `description` 字段。本次发布固定开始同步时已具备完整历史的股票。后续回填更多股票后可再次同步并获得新版本。查看当天数值与覆盖可用 `/factor-library/latest/<key>` 和 `/factor-library/coverage`。

观测所属日和可用时点分别存储。历史收盘信号按上海当地 23:59 的研究约定进入次日交易决策。外部因子的可用时点来自发布者，跨日或休市期间发布的数值会推迟进入决策面板。供应商历史修订和因子预热条件见[因子数据协议](factor_library/README.md)。

## 扩展研究计算

发布新因子使用上面的定义与观测协议。把已有计算组合成研究方法时，在 `skills/<name>/` 提供 `SKILL.md` 与 `recipe.json`。确需新的基础计算时，在模型、组合或回测目录实现工具，并在 `research_schema.py` 登记端口和参数、在 `engine.py` 接入执行。研究台和独立回测调用同一套金融计算。[技能包接口](skills/README.md) · [执行图与可复现性](DESIGN.md)
