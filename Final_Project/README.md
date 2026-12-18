# quant lab · 金融研究工作台

[工具清单](docs/工具清单.md) · [工具协议](docs/工具协议.md) · [数据协议](docs/数据协议.md) · [接入 Codex](#接入-codex) · [系统设计](#系统设计) · [研究案例](#研究案例)

quant lab 用本机沪深股票日线和基本面数据做可复查的金融研究。输入问题后，工作台给出结论、计算口径、审查意见和对应的表与图。Python 和 Notebook 可直接调用同一套 46 个工具，自行组合实验。

## 快速开始

| 要做的事 | 从哪里开始 | 所需条件 |
|---|---|---|
| 阅读已执行的分析 | [12 本 Notebook 和 6 份 Agent 记录](#研究案例) | 直接在 GitHub 浏览 |
| 复算案例 | [离线复算](#离线复算) | 01–03 使用随附 CSV，04–12 需要本机行情库 |
| 访问行情、发起或追问研究 | [本机行情中心](http://127.0.0.1:8050/) · [智能研究](http://127.0.0.1:8050/?view=research) | 启动服务，准备行情库。DeepSeek 可选 |
| 用 Python 取数、优化组合、读取权重表 | [可执行示例](docs/工具协议.md#直接调用) | 本机行情库，无需启动网页或配置模型 |
| 让 Codex 直接查询、分析和保存报告 | [本地 MCP 与 Skill](#接入-codex) | 本机 Codex、项目 Python 环境和行情库 |

从仓库根目录创建 Python 3.11 环境。后续命令均在 `Final_Project/` 下执行。

```bash
cd Final_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python research.py --catalog
```

将已有行情库放在 `database/market.duckdb`。该文件不随仓库分发。研究只读本机行情，手动同步的来源、步骤与限制见[数据协议](docs/数据协议.md)。

```bash
python -m data_center.app
```

也可以用命令行发起研究。网页和命令行共享对话。用 `--conversations` 查找会话编号，追问时把下例的 `CONVERSATION_ID` 替换为该编号。

```bash
python research.py --chat "600519.SH，2021-01-01 至 2026-12-11，样本外从 2024-01-01，用 504 日滚动窗口比较 AR(5) 和零收益预测的 RMSE。"
python research.py --conversations
python research.py --conversation CONVERSATION_ID --chat "把窗口改为 252 日，比较两次结果。"
```

**模型设置**　无密钥时使用本地规划与报告。需要在线研究时，在网页「模型设置」输入 DeepSeek 密钥和模型名，或按 [.env.example](.env.example) 设置环境变量或本地 `.env`。网页设置仅在当前浏览器会话的服务端内存中有效，优先于本机配置，不影响命令行。设置 `RESEARCH_OFFLINE=1` 可关闭在线模型调用。

在线模式会向 DeepSeek 发送问题、相关对话与计划、必要的工具说明、结果摘要及待审查的脚本。行情明细和大表保存在本机。服务面向单机使用，同一工作区的访问者可以查看历史会话。

## 接入 Codex

Codex 通过[本地 MCP 服务](quant_lab_mcp/)调用同一套 46 个工具。已有工具无法覆盖研究问题时，可用 `query_sql` 做只读查询，再用 `run_python` 对结果表做自定义分析。服务由 Codex 通过标准输入输出启动，无需开放端口、运行网页或配置 DeepSeek。返回的指标、选读的行和图片会进入 Codex 对话。12 个接口和组合示例见[工具协议](docs/工具协议.md#codex-接口)。

**1. 安装依赖。** 在 `Final_Project/` 下激活 Python 3.11 虚拟环境，运行以下命令。最后两行分别输出配置中需要的解释器路径和工作目录。

```bash
python -m pip install -r quant_lab_mcp/requirements.txt
python -c "import sys, mcp, research_tools; print(sys.executable)"
pwd
```

**2. 注册服务。** 在 `~/.codex/config.toml` 添加或更新以下配置。将 `command` 和 `cwd` 替换为上一步的两个绝对路径。若只希望当前受信任项目使用，可写入项目的 `.codex/config.toml`。详见 [Codex MCP 配置](https://developers.openai.com/codex/mcp/)。

```toml
[mcp_servers.quant_lab]
command = "/absolute/path/to/.venv/bin/python"
args = ["-m", "quant_lab_mcp"]
cwd = "/absolute/path/to/Final_Project"
startup_timeout_sec = 30
tool_timeout_sec = 180

[mcp_servers.quant_lab.env]
RESEARCH_OFFLINE = "1"
MPLBACKEND = "Agg"
```

**3. 安装 Skill。** 在 Codex 中发送以下指令，安装 [quant-lab-research](https://github.com/maozy-leo/codex-skills/tree/main/skills/quant-lab-research)。已有安装请同步最新版本。

```text
$skill-installer 请从 https://github.com/maozy-leo/codex-skills/tree/main/skills/quant-lab-research 安装 quant-lab-research
```

**4. 启用自定义计算（可选）。** `query_sql` 与 `run_python` 需要启动本机 Docker 并[构建研究镜像](#自定义计算)。升级旧版本时需重建镜像。已有 `quant_lab` 配置可以沿用。内置工具无需 Docker。

**5. 验证。** 重启客户端，打开新对话。可在 MCP 设置中确认 `quant_lab` 已启用，或用 `codex mcp get quant_lab` 检查启动配置。前两个示例使用内置功能，最后一个同时验证 SQL 和 Python。

```text
用 $quant-lab-research 列出时间序列工具，查询招商银行的本地行情覆盖日期。
用 $quant-lab-research 研究招商银行 2021-01-01 至 2026-12-11 的收益与波动率。样本外从 2024-01-01 起，用 504 日滚动窗口比较 AR(5) 和零收益，再比较 GARCH、EWMA 与历史方差，核验后保存报告。
用 $quant-lab-research 的 query_sql 计算招商银行 2025 年每个可交易日的复权开盘至收盘收益，用 run_python 统计严格上涨的比例。用含平盘的合成样本测试，再用 SQL 复核。
```

如果能查工具却无法取数，检查 `database/market.duckdb` 是否位于 `cwd` 下。MCP 研究由 Codex 负责复核，不经过网页工作流的 Reviewer 或 Verifier。保存的报告、调用参数及证据位于 `runtime/mcp/<study_id>/`，与网页会话分开，本地归档不进入 Git。

## 系统设计

```mermaid
flowchart TD
    UI[网页或命令行] --> Chat[ChatService]
    Chat --> Plan[Research 与 Planner]
    Plan --> Tasks[Data 与 Tool]
    Tasks --> Registry[研究工具注册中心]
    Notebook[Python 或 Notebook] --> Registry
    Client[Codex 与研究 Skill] --> MCP[本地 MCP 服务]
    MCP --> Registry
    MCP -->|query_sql| SQL[只读 DuckDB 快照]
    MCP -->|run_python| Script[单表 Python 测试与计算]
    SQL --> Evidence
    Script --> Evidence
    Registry --> Core[金融计算库]
    Core --> DB[(只读行情库)]
    Registry --> Evidence[指标、表、图及来源]
    Tasks -->|缺少合适的工具组合| Custom[Code 与 Verifier 分别在 Docker 执行]
    Custom --> Evidence
    Evidence -->|对话任务| Review[本地复核与 Reviewer]
    Review -->|补充或修正| Plan
    Review -->|通过| Report[Report 生成报告]
    Evidence -->|直接调用| Python[返回 ToolResult]
    Evidence -->|MCP 调用| Archive[按需读表、读图与归档]
```

### 分层与职责

| 层 | 主要入口 | 负责的工作 |
|---|---|---|
| 数据与计算 L1 | [financial_core](financial_core/) · [MarketDataStore](financial_core/data.py) | 读取日线、对齐交易日、构造信号，执行回测、统计估计和优化。算法接收明确的样本和参数，返回可复算的明细。 |
| 研究工具 L2 | [research_tools](research_tools/) · [注册中心](research_tools/registry.py) | 描述能力和输入结构，校验参数与数据引用，调用 L1，统一发布指标、表、图和警告。 |
| 研究编排 | [ChatService](orchestration/chat.py) · [调度器](orchestration/scheduler.py) | 网页用 `submit` 提交后台任务，命令行用 `run` 等待结果。两者共用计划、预算、审查和会话存储。 |
| 证据存储 | [会话](workspace/conversations.py) · [文件](workspace/artifacts.py) | SQLite 记录任务、版本、参数、审查及报告。Parquet、PNG 等文件按 SHA-256 存放，读取时检查归属与内容。 |
| 离线实验 | [Study](notebooks/offline.py) | 直接调用 L2。由研究者指定步骤、核验和展示结果。内存中的表和图只在当前实例有效，运行不会新增对话。 |
| Codex | [接口](quant_lab_mcp/api.py) · [研究归档](quant_lab_mcp/studies.py) | 每项研究单独管理已授权的表和图。注册工具和两种自定义计算共用研究编号与证据存储。封存后可凭编号跨连接复查。 |

### 一次研究怎样执行

以 [12　调仓频率与费用](notebooks/records/12_rolling_allocation.md) 为例，研究问题是调整调仓间隔或费率后，三种配置方法的样本外表现如何变化。

1. **明确比较条件。** Research 区分直接计算、实验和历史追问。[Planner](orchestration/design.py) 把股票池、日期、费用、对照与验收要求写成任务图。案例固定八只股票，以每 21 日调仓、单边 10 bp 为基准，分别改变间隔和费率。
2. **冻结共同输入。** [Data](orchestration/operators.py) 用 `prepare_dataset` 取数，`inspect_dataset` 检查覆盖和缺失。预热记录只供构造信号。三个情景复用同一份行情，减少行情更新或样本差异对比较的影响。
3. **执行工具。** Tool 匹配单项或组合工具。每个情景调用 `rolling_allocation`，分别保留优化组合与等权对照的权重、逐日费用和净值。首个持有日为 $T$ 时，估计数据截至 $T-2$ 收盘，$T-1$ 收盘成交，从 $T$ 起记费后收益。
4. **复核证据。** [本地核验](orchestration/market_validation.py) 从明细复算样本边界、权重限制、交易成本和净收益。[Reviewer](orchestration/assessment.py) 再判断证据是否覆盖问题。对其他任务，核验项包括预测标签何时可用、事件窗口是否完整、分组是否一致。
5. **形成结论。** Report 从通过审查的任务中选取指标，本地程序按来源填入数字和单位。用户可展开「研究过程」检查各项任务、下载明细和 Markdown 报告。后续建议由用户发送后才执行。

### 调度、反馈与复查

一次提问产生一个 `run_id`。[研究循环](orchestration/cycle.py) 记录每轮假设、待完成要求、证据编号与审查意见。审查可要求补充实验、修正假设或排除错误结果后重做。否定原假设也能通过审查。证据不足或预算耗尽时会说明未完成项。

- **依赖与并发。** 每轮最多 16 个任务，开始前检查重复编号、缺失依赖和环。每个任务只获授上游引用，最多同时运行三个就绪任务。失败会阻断依赖它的任务，独立分支可继续。同一会话一次运行一条请求，取消在任务边界生效。
- **预算。** [默认在线预算](orchestration/budget.py) 为 6 轮、32 次模型调用、48 个任务。累计 18 万 token 或 600 秒后停止启动新操作，已经发出的请求仍可返回。离线模式用本地规则规划，最多补充一次实验。
- **追问与归档。** 改参数会创建新运行。股票池、日期和预热条件兼容时可复用行情，也可要求重新取数。汇总按研究序号引用本会话中已通过的结果，先核验文件再生成报告。备份时一并保存 `runtime/research/runs.sqlite3` 和 `objects/`。删除对话会清理该会话及其独占文件。

### 自定义计算

网页工作流的自定义 Python 和 Codex 的 SQL、Python 接口共用[研究镜像](execution/Dockerfile)。启动本机 Docker，在 `Final_Project/` 运行以下命令。修改计算库、工具或容器代码后需重建镜像。

```bash
docker build -f execution/Dockerfile -t financial-research-worker:1 .
```

[执行器](execution/sandbox.py) 禁用容器外部网络，以非特权用户运行。根文件系统和输入挂载只读，工作区在内存中。每个容器限单核、1 GiB 内存、45 秒。Docker 不可用时停止自定义计算。

- **SQL**　[查询程序](execution/sql_worker.py) 只读打开行情库的临时快照，可同时联查当前研究的 1 至 8 张授权表，例如将预测、训练折和实际价格对齐。由 DuckDB 解析并检查语句和表名，禁用外部访问与扩展自动加载，仅向固定的临时位置导出结果。
- **Python**　Codex 或网页的 [Code](orchestration/coding.py) 提供 `research(prices)` 和测试。只挂载程序、测试和一张授权表。先运行断言，再在新容器中执行正式计算。脚本看不到行情库和其他研究。Codex 可将 SQL 结果、冻结行情或上一步的明细直接交给脚本。

网页工作流另由 [Verifier](orchestration/independent.py) 根据问题、方法和字段独立编程，无法读取原程序及其测量值。复算的指标名和整数必须一致，浮点值按相对容差 $10^{-7}$、绝对容差 $10^{-10}$ 比较。两个角色可能使用同一模型，方法偏差仍可能重复。实验代码需经人工审核才能注册为稳定工具。

## 研究案例

每本 Notebook 都保存了执行结果。07–12 的记录含原问题、实际参数、核验和结果表。记录中的「研究对话」链接需要运行本机工作台，并保有相应会话和文件。

| 离线 Notebook | 比较内容 | Agent 记录 |
|---|---|---|
| [01　50ETF 双均线](notebooks/01_etf_strategy.ipynb) | 双均线与买入持有的样本内外表现 | — |
| [02　参数与成本](notebooks/02_strategy_robustness.ipynb) | 参数网格、统一评分起点与费用敏感性 | — |
| [03　五日方向预测](notebooks/03_etf_prediction.ipynb) | 逐折平均 AUC 与合并 AUC | — |
| [04　ST 戴帽](notebooks/04_st_entry.ipynb) | 匹配、多窗口异常收益、前趋势和安慰剂 | — |
| [05　ST 摘帽](notebooks/05_st_exit.ipynb) | 行业基线、非 ST 与持续 ST 对照 | — |
| [06　复牌与极端行情](notebooks/06_market_events.ipynb) | 复牌、涨跌停及极端涨跌，比较含与不含事件日的收益 | — |
| [07　贵州茅台收益与波动率](notebooks/07_return_volatility.ipynb) | AR 与零收益基准，三种方差预测与 VaR 覆盖 | [结果与核验](notebooks/records/07_return_volatility.md) |
| [08　工行与农行](notebooks/08_bank_cointegration.ipynb) | 双向协整检验与样本外误差修正 | [结果与核验](notebooks/records/08_bank_cointegration.md) |
| [09　贵州茅台上涨概率](notebooks/09_tree_calibration.ipynb) | 分类器对照、概率校准与留样成本 | [结果与核验](notebooks/records/09_tree_calibration.md) |
| [10　宁德时代量价特征](notebooks/10_tree_ablation.ipynb) | GBDT 分组消融，比较次日和十日预测 | [结果与核验](notebooks/records/10_tree_ablation.md) |
| [11　八股组合有效前沿](notebooks/11_constrained_frontier.ipynb) | 单股与分组限仓下，收益门槛如何影响最低波动 | [结果与核验](notebooks/records/11_constrained_frontier.md) |
| [12　滚动配置](notebooks/12_rolling_allocation.ipynb) | 均值方差、最小方差和等权的调仓频率与费用 | [结果与核验](notebooks/records/12_rolling_allocation.md) |

### 离线复算

```bash
python -m pip install -r notebooks/requirements.txt
python -m jupyter lab notebooks
```

选用上述 Python 环境，从第一格运行整本。01–03 使用[随附的 50ETF 行情](notebooks/inputs/etf_510050_daily.csv)，共 679 个交易日。04–12 需要本机行情和预热记录，当前数据更新可能改变结果。06 每类最多抽取 5,000 起事件，内存有限时可先减小 `sample_limit` 检查流程。改变抽样后应按新样本解释结果。

07–12 与对应 Agent 使用相同股票池、日期及工具参数。归档时已核对 6 次取数和 18 次分析，381 个指标字段一致，63 份表经 DuckDB 统一类型后逐格相同，15 张工具图的 SHA-256 一致。固定股票池存在事后选样风险，样本内优化结果仅描述所选历史区间。
