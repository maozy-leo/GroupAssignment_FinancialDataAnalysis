# Quant Lab 系统设计

研究员可以在同一份沪深 A 股日线快照上问「哪些预测改善了扣费后收益」，让 Agent 设计实验，然后沿着信号、目标权重、实际成交和净值逐层检查。一次实验由行情版本、评估区间、带类型的研究图和执行实现共同定义。替换预测模型、提高交易成本或增加对照组都会生成可独立追溯的实验。

## 系统结构

```mermaid
flowchart LR
  B[BaoStock] --> W[(历史日线和24个因子)]
  B --> I[(每日全市场、交易日历和行业快照)]
  W --> H[DataHub]
  I --> H
  H --> P[行情页]
  P --> A[市场简报 Agent]
  H --> R[研究工作台与数据中心]
  R --> F[(版本化因子库)]
  F --> G[研究图]
  R --> D[研究 Agent]
  D --> K[技能库]
  K --> G
  H --> S[(固定行情切片)]
  S --> E[计算与交易执行]
  G --> E
  L[独立因子回测] --> G
  E --> T[(实验结果)]
  T -->|发布信号| F
```

| 模块 | 实现与职责 |
| --- | --- |
| 日线、交易日历与行业 | [datahub/](datahub/)、[warehouse.py](storage/warehouse.py) 统一访问历史分区与逐日收盘截面，生成固定版本的研究切片。 |
| 因子与研究输入 | [factor_library/](factor_library/)、[factor_inputs.py](research/factor_inputs.py) 保存定义、说明、数据版本和可用时点，将发布的因子对齐到研究股票池。 |
| 研究工作台 | [workspace/](workspace/) 管理模型规划、证据查询、修订和后台作业。 |
| 方法与执行 | [skills/](skills/) 声明可组合的研究方法。[models/](models/)、[portfolio/](portfolio/) 和 [backtesting/](backtesting/) 实现预测、权重和成交。[engine.py](research/engine.py) 校验与执行节点。 |
| 行情与简报 | [market_view/](market_view/) 从可用日线和当时已知的行业成员计算市场宽度、涨跌分布与行业等权日线。简报 Agent 使用独立的提示、输出协议与缓存。 |
| 展示与外部调用 | [interface/](interface/) 与各模块的页面共用 [ResearchService](service.py)。[统一接口](PROTOCOLS.md) 列出 HTTP 路由和存储语义。 |

`feeds/` 负责 BaoStock 会话、日线、行业与股票历史名录适配。`storage/` 负责持久化、历史下载与核验。`research/` 负责图协议、因子绑定与执行。应用入口为 `app.py`、`cli.py` 和 `service.py`。早期 Python 导入与后台下载命令通过 `_compat/` 懒加载原接口。

### 行情、股本与舆情如何联动

- 行情页把选定交易日的行业和股票成交额映射到矩形面积，涨跌幅映射到统一色标。逐层选取行业、成分股和个股日线，也可跳到该股的最新舆情。历史行情与最新新闻各自显示日期。
- 独立收盘编辑器仅解释该日可核对的价格、交易额、行业和覆盖范围，逐句绑定证据。舆情编辑器调用有时间窗口的公开检索工具，对真实新闻去重、筛选、分类和引述。两类简报分别缓存，记录口径和版本。
- 股本模块按日原子入库，校验结果另行存储。研究读取日频原值或带公告标记的补充值，字段保留来源与单位。数据中心可查看跨供应商差异和同源恒等式检验。
- 舆情的模型、来源和查询窗口共同确定研究指标版本。个股报道情绪和重要事件计数经主动发布后可成为因子输入，沿用原有因子组合与回测协议。[舆情设计与限制](newsroom/README.md)

## 行情协议与版本

`StockMarket.refresh(symbols, start, end)` 接受形如 `600036.SH`、`000858.SZ` 的普通 A 股代码和含两端的 ISO 日期，联网核对 BaoStock 的证券类型、上市区间、交易日历和行情。工作台优先从本地股票库选择证券、获取所需历史。指定快照时按其固定成分回放。独立进程隔离提供方 SDK 的连接状态。长区间按日历年分段，每次完整读取分页，网络或校验失败会终止发布。原始与前复权两套查询使用相同股票与日期。字段口径见 [BaoStock 日线接口说明](https://baostock.com/mainContent?file=DailyUpdates.md)。

| `bars(snapshot_id)` 字段 | 口径 |
| --- | --- |
| `date, symbol` | 上海交易日与规范股票代码，快照内唯一 |
| `open, high, low, close, preclose` | 未复权日线及提供方昨收参考价，单位为元/股 |
| `adj_open, adj_high, adj_low, adj_close` | 提供方前复权日线，四个价格都校验与原始价格之比 |
| `adj_factor` | 当日复权收盘价除以原始收盘价，同一快照内用于连接两套价格 |
| `volume, amount` | 成交股数、成交金额（人民币元） |
| `tradable, is_st` | 当日交易状态及风险警示标记 |

`prices(snapshot_id)` 返回前复权收盘价矩阵，行是升序且无时区的上海交易日，列是股票。股票上市前留空，停牌保留提供方估值与交易标记。数据层使用上海当地 15:00 收盘边界。当天全市场尚未发布时，记录可用截止日和未发布日。已上市股票缺少历史交易日、同一交易日原始与复权数据错位或停牌仍有成交时，快照校验失败。

用于实验重放的行情切片存于 `runtime/market.duckdb`。`snapshots` 存版本清单，`listings` 存版本内证券信息，`sessions` 存发布的交易日，`bars` 以 `(snapshot_id, date, symbol)` 为主键，`downloads` 记录每次成功获取的时间及有无复用版本。规范化请求、日历、证券信息与行情共同计算 SHA-256，`bs_` 加指纹前 24 位组成版本 ID。完整校验完成后一次事务写入。重复获取相同内容会复用版本，源数据修订会形成新版本。`describe(snapshot_id)` 可读完整指纹、来源、SDK 版本、请求和实际日期、逐股覆盖、停牌和缺失统计。`snapshots()` 按首次发布时间倒序返回。

固定版本能重放采集到的行情。BaoStock 前复权价格可能随权益事件或事后修订改变，采集日早于或等于决策日的历史逐版档案需要从采集开始持续积累。自选股票池也会引入幸存者和选样偏差。计算全市场统计时，使用选定日期的上市范围，并同时展示应有数和已取得数。

## 研究会话与技能组合

会话保存每轮研究问题、助手答复、引用的观测、待执行方案、数据范围和历次实验。生成方案时，Agent 查看研究技能与金融工具，按需查询因子定义或父实验产物。方案由研究目标、假设、分步说明和经过验证的可执行图组成。确认执行后，服务根据市场请求查找版本，缺少时在线获取所需区间（含预热）与股票，再绑定因子快照。成功后从真实产物生成结果摘要。结果追问可以按日期或指标排序查阅限定行数的真实数据，答复中的 E 编号对应具体实验、节点、表和观测行。只有确认执行新方案才会产生新账本。

每个 [技能包](skills/) 有独立的 `SKILL.md` 和 `recipe.json`。配方描述输入绑定、参数 Schema、节点和输出；Python 编译器展开节点并做命名隔离。Agent 可以使用多个片段或直接组合工具。研究灵活性来自选择、参数与连接；因子变换、组合求解、撮合及费用计算共用固定函数。会话保存加载的技能版本、指纹、模型和调用记录，实验保存展开后的节点、市场与逐项因子版本。[技能编译器](skills/registry.py) · [会话协调](workspace/studio.py)

系统从执行图推导原始因子的偏好方向，核对用户声明与图中的变换、权重符号和排序方向。可解释的方向会直接显示在方案上；非线性模型的原始因子方向通常无法确定。

每个会话的写操作持有独立文件锁，工作进程异常退出后自动释放。计划与结果有独立修订号；重复执行同一版会话返回已完成实验。执行前持久化预分配的实验 ID，因此进程在结果提交后中断时可以恢复会话与账本关联。

## 外部因子协议

`FactorStore` 管理独立 DuckDB 中的因子快照与逐日逐股值，键包含不可变版本、因子名、日期和股票。远端数值检查行情对齐，公式因子与原生库在给定行情版本计算。执行时逻辑输入 `factor(provider, name)` 可以显式指定因子版本，如省略则复用相符版本或按需获取。同股票池的派生实验优先继承父实验已有因子，锁定后续样本检验复用全部原绑定。[因子接口与定义](FACTORS.md)

## 研究图与金融工具

研究图包含 `name` 和 `nodes`。节点有唯一的 `id`、工具名 `tool`、端口到上游节点 ID 的映射 `inputs` 和可选参数 `params`。保留输入 `market` 指当前快照。参数由 JSON Schema 约束，执行时补齐登记的默认值。重复节点、类型不兼容、未知输入、未知参数和循环依赖都会返回可修正的错误。客户端可通过 `catalog()` 读取当前支持的参数、范围和缺省值。下面这张可以直接执行的图把输入到结果的路径保留在每一条边上。

```json
{
  "name": "预测波动约束下的动量配置",
  "nodes": [
    {"id": "alpha", "tool": "expression", "inputs": {"prices": "market"}, "params": {"formula": "rank(ret(close, 60))"}},
    {"id": "risk", "tool": "signal", "inputs": {"prices": "market"}, "params": {"method": "ewma", "window": 30}},
    {"id": "target", "tool": "allocate", "inputs": {"prices": "market", "alpha": "alpha", "risk": "risk"}, "params": {"method": "mean_variance", "alpha_mode": "rank", "frequency": "weekly", "max_weight": 0.35}},
    {"id": "ledger", "tool": "backtest", "inputs": {"prices": "market", "weights": "target"}, "params": {"slippage_bps": 5}}
  ]
}
```

| 工具 | 可组合的计算与主要产物 |
| --- | --- |
| `factor` | 按研究行情与版本载入已有或按需获取的因子面板，支持后续组合、模型与评估 |
| `expression` | 在复权收盘与成交量上使用滚动收益、均值、波动、相关、滞后、截面排名和条件表达式。表达式按受限语法解析，未来位移与任意 Python 调用不在语法内。输出逐日逐股信号 |
| `signal` | 动量、反转、趋势、AR(1)、滚动波动、EWMA、GARCH(1,1)、CAPM 和逐股岭回归。CAPM 使用所选股票当日等权收益估计滚动 beta，由设定的年无风险收益与市场风险溢价生成预期收益，并输出个股暴露。GARCH 在历史窗口的平稳候选参数中比较准似然，生成年化波动和拟合记录 |
| `transform`、`combine` | 对当日截面执行排名、标准化、截尾、反号或加权组合。信号可同时流向模型、诊断和多个组合 |
| `learn` | 从一至四个上游信号接收特征。岭回归或梯度提升树按时间滚动训练，输出年化预测、训练窗口和特征系数或重要性 |
| `optimize_factors` | 用已经到期的截面 Rank IC 均值与收缩协方差优化 2 至 4 个因子权重；保留调权记录、每期估计样本与标签到期日，再将合成信号交给选股、组合或回测 |
| `evaluate` | 将信号与随后实现的收益对齐，计算截面 Rank IC、分组收益及覆盖。结果类型是诊断表，只用于检验 |
| `allocate` | 接收行情，可选预期收益与条件波动。支持等权、Top-K、均值方差、最小方差、风险平价及最大 Sharpe，输出逐期目标权重、风险贡献、最后一期协方差与有效前沿 |
| `strategy` | 根据上游分数对股票排序，在可选的择时条件满足时持仓，按等权或正分数比例形成目标；所有股票不满足时可以全部持有现金 |
| `backtest` | 将目标权重转换为下一交易日开盘的委托与成交，输出净值、回撤、换手、现金、持仓、逐笔费用、权益调整和未成交原因 |
| `compare` | 同一实验内对齐两份账本，输出相对净值、主动收益、跟踪误差以及可估计的 beta、信息比率等 |

收益预测与波动预测可分别接入配置节点的 `alpha` 和 `risk`。两者的端口都传日期 × 股票的数值面板，经济含义由研究者和 Agent 按模型检查。配置时 `alpha_mode=rank` 将横截面名次映射为预期收益，`annual_return` 直接使用年化收益。波动输入应为正的年化标准差。因子组合前需统一方向与量纲。将同一波动率预测同时送到多条组合分支，便能在一致的风险假设下比较不同收益模型。

## 研究时间线、成交与验证

1. 收盘日 $t$ 只能读取截至当天的价格和成交量。研究窗口开始前已有行情可供滚动预热。监督模型按标签到期日限制训练集，并记录训练日期、最后一个标签的到期日和预测范围。
2. 配置节点在每个调仓时点估计预期收益 $\mu_t$ 与年化协方差 $\Sigma_t$。均值方差目标为 $\max_w\ w^\top\mu_t-\tfrac{\lambda}{2}w^\top\Sigma_t w$。相关矩阵、条件波动和对角收缩共同形成风险估计，之后应用单股上限、总敞口、目标波动和调仓预算。有效前沿对应记录中的估计时点及模型输入。
3. 下一交易日以未复权开盘价估算成交。交易账户先卖后买，结合现金、股票交易单位、停牌、涨跌停近似和上一日成交量参与率约束，分别记佣金、最低佣金、滑点、其他费用与卖方印花税。计划权重和收盘实际权重可分别检查。净值按当日现金加股票收盘估值计算。
4. 净值可与同股票池、同成本的等权账本比较。实验派生可保留父实验和计划，仅调整一项假设。`sweep` 支持在相同窗口尝试多个单参数取值。锁定后续样本检验使用原研究图和行情版本，其起点须晚于父实验评估期末。研究者可在首次试验前预留后段日期，避免反复试验后把看过的时间段当作独立检验。

每日开盘成交与成交量上限是研究假设。日线无法重建集合竞价委托簿、排队或个股公告触发的特殊安排。权益事件按上次原始收盘与当日除权参考价的比率折算整数股，余款计入现金；每次折算都有记录。精确核对现金红利到账日、红利税、配股认购及真实股份数量需要权益事件明细。CAPM 的股票池等权代理会随所选股票变化，解读 beta 或截距时须一并说明基准。

## Agent 与接口

用户提交研究问题、`snapshot_id`、评估起止日，还可提供当前草稿与父实验。DeepSeek 通过 function calling 查询快照摘要（`inspect_snapshot`）、父实验（`inspect_parent`）、父实验具体产物（`inspect_artifact`，如权重或成交的末尾几行）和工具定义（`describe_tools`），提交 `propose_plan`。本地校验失败会把错误送回同一轮研究对话，可修改后再次提交。数据或能力缺口可通过 `unsupported_request` 返回。每次提案保存模型标识和调用轨迹。指标、权重、持仓和收益均来自运行后的节点产物。

本地 HTTP JSON 共用前缀 `/api/v1`。行情同步、因子同步与独立回测返回可查询的后台任务 ID。日期为 `YYYY-MM-DD`，POST 请求使用 `Content-Type: application/json`。

| 方法和资源 | 请求 | 返回 |
| --- | --- | --- |
| `GET /catalog` | 无 | 工具、端口、参数 JSON Schema |
| `GET /snapshots`、`GET /snapshots/<id>` | 版本可选 | 清单列表或单份快照清单 |
| `POST /snapshots` | `symbols, start, end` | `201` 和 `snapshot_id` |
| `POST /plans` | `prompt, snapshot_id, start, end`，可选 `current_plan, parent_run_id` | 可编辑研究图 |
| `POST /runs` | `plan, snapshot_id, start, end`，可选 `parent_run_id` | `201` 和 `run_id` |
| `GET /runs`、`GET /runs/<id>` | 列表可传 `limit` | 实验列表或执行清单 |
| `GET /runs/<id>/tables/<node>/<table>` | 可传 `limit, offset` | `columns, total, offset, rows`，例如某账本的 `orders` |
| `POST /runs/<id>/holdout` | `start, end` | `201` 和后段检验的子实验 ID |

运行元数据进入 `runtime/experiments.sqlite3`，包含行情、图和实现指纹、计算库版本、父实验、提案、执行日志与状态。结果表先写临时 DuckDB，完成后发布到 `runtime/experiments/<run_id>/results.duckdb`。以 `run_id + node_id + table_name` 定位表，可追溯上游输入。失败运行保留原因。清单同时保留补齐默认值的节点参数。跨实验直接比较要求相同的行情版本、评估窗口、计算实现和核心依赖。锁定样本外检验也会核对计算实现与依赖，以便确认后段延续了同一研究定义。

### 会话和因子资源

| 方法与资源 | 作用 |
| --- | --- |
| `GET /skills` | 获取技能简介、使用的工具、版本和指纹 |
| `GET /sessions`、`POST /sessions` | 列出最近会话或新建会话，新增时可传 `title`、用于继续研究的 `run_id` |
| `GET /sessions/<id>` | 读取对话、方案、技能、证据引用、历次实验与修订号 |
| `POST /sessions/<id>/messages` | 必填 `prompt`；可选 `selected_skills,snapshot_id,start,end` 及指定版本映射 `factor_pins`（因子名 → 因子快照 ID）。返回澄清、方案或结果答复 |
| `POST /sessions/<id>/execute` | 获取输入并执行最新方案；重复提交已完成的修订返回原运行 |
| `GET /factors/catalog` | 开源提供方、因子名、来源链接与单位 |
| `GET /factors/snapshots`、`POST /factors/snapshots` | 查询时可用 `snapshot_id` 过滤；发布时传 `snapshot_id,provider,names` |
| `GET /factors/snapshots/<id>` | 读取来源、内容指纹、覆盖与缺失情况 |
| `GET /factors/snapshots/<id>/values` | 传 `key` 和可选的 `limit,offset`，读取日期 × 股票值 |

## 前端研究路径

研究台从一个问题开始。待执行的方案与已经产生的结果在同一会话中区分展示，可以修改、执行、核查和追问。历史入口可恢复会话或从某次实验继续研究。数据中心提供股票行情和因子查询；组合和账本明细允许从结果深入到个股、权重、交易与费用。HTTP 和 CLI 支持同样的研究流程。

## 开源架构参考

- Qlib 的配置工作流将数据、模型训练、回测和评估串在同一次研究中。本系统据此以可保存的研究图描述实验，并通过类型化边把预测传给配置与检验。[Microsoft Qlib 工作流](https://github.com/microsoft/qlib#auto-quant-research-workflow) · [Qlib 实验记录实现](https://github.com/microsoft/qlib/blob/main/qlib/workflow/record_temp.py)
- LEAN 的 Algorithm Framework 将 Alpha、Portfolio、Risk 与 Execution 组织成独立组件。本系统把目标权重与实际账户设为不同产物，使成交限制和费用对绩效的影响可以独立检查。[QuantConnect LEAN Algorithm Framework](https://github.com/QuantConnect/Lean/blob/master/Algorithm/QCAlgorithm.Framework.cs)
- FinRobot 把金融领域工具、工作流与 Agent 编排放在同一平台。本系统采用工具发现、上下文查询和校验反馈的交互方式，以数据库中的计算结果支持下一轮问题。[FinRobot 项目架构](https://github.com/AI4Finance-Foundation/FinRobot)
