# Quant Lab · A 股量化研究

在研究台直接提问。Quant Lab 会把问题整理成一份可修改的方案，读取需要的行情和因子，执行后保留净值、持仓、成交以及逐股信号。每次修改形成一个新的实验版本，同一会话可以回看原来的结果。

![Quant Lab 研究工作台](demo/QuantLab研究工作台.png)

## 工作区入口

| 页面 | 可以做什么 |
| --- | --- |
| [市场行情](http://127.0.0.1:8050/market) | 按日期浏览行业和股票涨跌热力图。从行业钻取成分股、日线和该股舆情。市场简报由独立 Agent 根据当日数据生成，并保留证据与覆盖数。 |
| [舆情中心](http://127.0.0.1:8050/news) | 检索市场新闻、个股报道与公告，阅读带出处和时间的要点，可将已观测的个股情绪与事件指标发布到因子库。 |
| [数据中心](http://127.0.0.1:8050/data) | 同步收盘行情，查看历史回填进度。按交易日看价量截面，按股票看历史曲线。在因子库按版本查看截面或多股时序。 |
| [研究工作台](http://127.0.0.1:8050/) 与 [技能库](http://127.0.0.1:8050/skills) | 可手选多个技能，也可交给 Agent 选择。模型输出可连接因子诊断、组合配置和撮合，执行后可以追问具体持仓或成交。 |
| [因子回测](http://127.0.0.1:8050/backtest) | 从内置或研究因子选定版本，设定股票池、调仓频率和成本，对照等权基准，查看净值、成交、累计 Rank IC 与分组收益。 |

[组合与择时](http://127.0.0.1:8050/backtest?mode=portfolio) 支持日频组合优化、逐股择时和成本一致的等权对照。自定义因子由因子代理编写函数体，试算后进入研究图。[因子模板及回测接口](PROTOCOLS.md)

完整历史回填以每只证券为单位，当日更新以全市场交易日截面为单位。数据中心分别显示两者的实际覆盖数。[统一数据与任务协议](PROTOCOLS.md)

## 开始一次研究

1. **提出问题。** 例如「从 2022 年至 2024 年，用低市净率与 20 日动量选股票，每月选三只，与相同成本的等权组合比较」。也可以直接指定沪深股票代码。
2. **检查方案。** 页面列出股票池、研究区间、关键假设和步骤。可以先追问「动量方向怎么处理」，或要求「单只股票最多占 25%」。调整到满意后点击执行。
3. **查看结果。** 执行器复用相符的行情和因子版本。缺少数据时会按方案获取。结果显示实际覆盖区间、扣费后的收益、回撤和对照，可继续查看组合权重、个股成交与因子值。
4. **继续迭代。** 在同一会话问「最大回撤发生在哪天，当时持有哪些股票」，或「其余不变，把选股数改成四只」。前者可引用已有结果表回答，后者生成下一版待执行方案。历史研究也可以作为新会话的起点。

## 本地运行

从仓库根目录使用 Python 3.11。已有上层虚拟环境时可直接激活 `source ../.venv/bin/activate`。新环境执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r StockResearch/requirements.txt
python -m StockResearch.app --port 8050
```

打开 [Quant Lab](http://127.0.0.1:8050)。仓库根目录或其上一级目录的 `.env` 支持 `OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_API_KEY` 和可选的 `DEEPSEEK_MODEL`。系统环境变量优先。模型运行于 DeepSeek，发问时服务端发送这次会话所需的上下文；询问已完成实验时，Agent 可以读取所选实验中有关的结果行。[配置示例](.env.example)

## 数据、技能与执行

| 入口 | 研究用途 |
| --- | --- |
| 开源因子库 | BaoStock 提供五项逐日估值或换手观测。16 个 Qlib Alpha158 特征按公开定义计算，三项技术指标使用 `ta` 原生实现。查询目录可查看单位、方向和来源。[因子口径](FACTORS.md) |
| 研究技能 | 每个技能包包含一份 `SKILL.md` 和一份版本化配方。Agent 发现技能、选择参数并组合节点，可以替换单一因子或模型。[技能目录](skills/) |
| 固定量化模块 | 时序估计、滚动监督学习、因子计算、滚动因子权重优化、受限股票组合优化、次日开盘成交和绩效计算由 Python 代码执行。目标权重和实际持仓分别保存。[计算方法](METHODOLOGY.md) |
| 外部客户端 | 会话、因子和实验可通过本地 HTTP JSON 或命令行访问，前端和外部工具使用同一个服务。[接口与设计](DESIGN.md) |

默认工作区为 `StockResearch/runtime/`。历史行情和当日全市场截面由 `DataHub` 统一读取。研究使用的行情切片、逐项因子版本和实验结果独立归档。可用 `STOCK_RESEARCH_HOME` 指定 Web 服务工作区。各文件及其协议见[存储与接口](PROTOCOLS.md)。

## 沪深全市场日线仓库

独立仓库位于 `StockResearch/runtime/warehouse/market.duckdb`。股票清单覆盖区间内曾上市的沪深普通 A 股，包含新股与已退市证券，按代码实际生效日期与交易日历确定应有行数。清单范围见同目录的 `universe.json`。每个股票交易日对应一条 `bars` 行情和一条 `daily_factors` 宽表记录。24 个因子包括 5 项 BaoStock 观测、16 项 Qlib 特征和 3 项技术指标。停牌、缺失、指标无定义及预热期使用 SQL `NULL`。[因子定义与单位](FACTORS.md)

从项目根目录运行。首次建立仓库时先生成指定日期范围的清单并初始化。已有仓库断点续传时直接运行 `sync`。仓库保存原始成交价格，并用 BaoStock 公布的复权事件计算前复权 OHLC。缺少先行事件的日期区间直接获取供应商前复权日线。

```bash
python -m StockResearch.universe --start 2020-01-01 --end 2026-12-02 --output StockResearch/runtime/warehouse/universe.json
python -m StockResearch.warehouse_access init
python -m StockResearch.warehouse_access sync
python -m StockResearch.warehouse_access status
python -m StockResearch.warehouse_access audit --require-complete
```

长时间导入可运行 `python -m StockResearch.warehouse_backfill`。它会等待正在写入的批次队列完成，接手续传并对暂时的网络故障退避重试。完成后逐股核对实表，将覆盖范围、因子缺失数与异常原因写入 `runtime/warehouse/audit.json`，审计通过后以状态码 0 退出。

`sync` 默认单工作线程，所有本地 BaoStock 请求共用一把跨进程连接锁。每批行情、因子与完成标记同时提交，重启后跳过已完成的股票并重试失败标的。`status` 可在下载期间查询已入库行数和失败原因。`audit --require-complete` 核对清单、各股预期交易日、两表唯一键与因子有效值，未通过时返回非零退出码。加 `--per-symbol` 可查看逐股明细。

服务运行后，`GET /api/v1/warehouse/status` 返回进度。`POST /api/v1/warehouse/snapshots` 接受 `{"symbols":["600036.SH"],"start":"2024-01-01","end":"2024-12-31"}` 并返回研究快照 ID。通过该快照读取因子可沿用仓库全历史的预热结果。Python 研究脚本也可调用 `MarketWarehouse.read(symbols, start, end, table="bars")` 或指定 `table="daily_factors"` 仅读取选定区间。[仓库接口](storage/warehouse.py)

## 股本、市值与新闻

股本库独立保存在 `runtime/equity_data/equity.duckdb`。原始日频字段含总股本、流通 A 股股本（股）、总市值与流通 A 股市值（元）。按历史在市名单核算覆盖。数据中心在股票指标中按交易日和股票读取股本与市值。退市证券的部分缺口可用已生效、已公告股本补充。推导市值随行标记价格和公告来源。日频原表可用以下命令断点续传，起止日期取本地已归档的交易日历。

```bash
python -m StockResearch.equity_data backfill --start 2020-01-02 --end 2026-12-02
python -m StockResearch.equity_data status
```

当前市场简报使用当日行情及覆盖率。舆情中心提供综合要闻与个股新闻，按发布时间排序，查询结果在内存中缓存五分钟。历史归档接口仅供已有工作流使用。[舆情接口、因子定义与时间口径](newsroom/README.md)

## 命令行示例

```bash
python -m StockResearch.cli new --title '低估值与动量'
python -m StockResearch.cli ask SESSION_ID '在 2024 年对招商银行、贵州茅台、五粮液做低市净率组合，按月选两股，与等权比较'
python -m StockResearch.cli execute SESSION_ID
python -m StockResearch.cli ask SESSION_ID '引用成交或绩效记录，解释策略与基准的差异'
python -m StockResearch.cli session SESSION_ID

python -m StockResearch.cli factor-catalog
python -m StockResearch.cli fetch-factors --snapshot SNAPSHOT_ID --provider baostock pb_mrq pe_ttm
python -m StockResearch.cli skills
python -m StockResearch.cli holdout RUN_ID --start 2025-01-02 --end 2026-12-02
python -m StockResearch.cli export RUN_ID NODE_ID nav nav.csv
```

## 验证与研究边界

```bash
python -m unittest discover -s StockResearch/tests -v
```

测试覆盖股票行情、因子版本、估值和费用、未来数据截断、滚动训练、技能组合、研究会话与前端交互。真实市场集成测试会在没有合适快照时报告跳过。可从数据中心获取八股股票池 2020 至 2026 年的行情以运行完整测试。

当前支持沪深 A 股日线。自选股票池会带来选样和存续偏差。供应商历史数据可能被修订；内容指纹固定了本次取得的数值，更早时点能看到哪些历史版本取决于当时留存的快照。开盘成交与权益事件采用日线近似。跨实验比较时应核对股票池、评价区间、费率和因子快照。

外部智能体可使用 [Quant Lab 研究技能](agent-skills/quant-lab-research/SKILL.md) 直接编排研究图，或从终端调用已配置的模型。
