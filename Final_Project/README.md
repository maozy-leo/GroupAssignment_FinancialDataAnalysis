# quant lab · 面向沪深 A 股的金融数据分析与多智能体研究平台

[项目报告](项目报告.md) · [下载行情库](#行情数据库下载) · [演示与截图](#演示与截图) · [评估与复现](#评估与复现) · [工具清单](docs/工具清单.md) · [工具协议](docs/工具协议.md) · [数据协议](docs/数据协议.md)

在 Dash 看板、命令行或 Codex 中用自然语言提问，平台会从本地 DuckDB 读取行情与基本面数据。八个智能体角色负责拆解问题、调度工具、独立复算和审查，最后生成带图表和结果表的研究报告。在线、离线和 Codex MCP 三种模式都能调用全部 46 个工具，涵盖七类研究任务。

| 研究方向 | 可以回答的问题 |
|---|---|
| 选题 C · 策略回测与机器学习预测 | 交易成本加倍后，双均线策略表现如何？随机森林的涨跌概率经校准后是否更准确？ |
| 选题 E · 事件研究、倾向得分匹配与双重差分 | 股票被 ST 后相对同行业表现如何？用倾向得分匹配对照组后，两组的前后变化相差多少？ |
| 扩展 B · 约束组合优化与滚动配置 | 在单股和行业权重受限时，哪种组合对交易成本更敏感？ |
| 扩展 D · 时间序列分析 | 自回归预测能否优于零收益基准？如何检验波动率变化和序列协整？ |

## 1. 准备环境与数据

### 行情数据库下载

**[从北京大学网盘下载 market.duckdb](https://disk.pku.edu.cn/link/AA8AA80D2429644532A1E7D23BFB5BB84A)** · 取件码 `ppaF` · 链接有效期至 `2027-01-21 22:45`

1. 克隆仓库，或从 GitHub 的 **Code → Download ZIP** 下载并解压。
2. 打开网盘链接，输入取件码，下载 `market.duckdb`。Git 仓库和 ZIP 均不含该文件。
3. 将文件放入 [`database/`](database/)。从仓库根目录看，文件路径应为 `Final_Project/database/market.duckdb`。

报告和录屏使用的快照覆盖 **2020-01-02 至 2026-12-21**，共 **1,689 个交易日、5,455 只沪深 A 股**。复现实验时直接使用该快照，无需点击「同步当日数据」。

### 安装依赖

使用 Python 3.11，为期末项目单独创建虚拟环境。选择对应系统的一组命令，从仓库根目录开始执行。后续命令均在 `Final_Project/` 下运行。

**macOS / Linux**

```bash
cd Final_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
cd Final_Project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

重新打开终端后，进入 `Final_Project/` 并再次激活虚拟环境。若沿用课程目录已有的 Python 3.11 环境，可在 `Final_Project/` 下执行 `source ../../.venv/bin/activate`，跳过新建环境的步骤。

运行 `python research.py --catalog` 可查看全部 46 个工具和参数格式，这一步无需数据库。

### 核对快照

以下命令以只读方式检查数据表、行情起止日期和行数。

```bash
python -c "import duckdb; db = duckdb.connect('database/market.duckdb', read_only=True); print(db.sql('SHOW TABLES')); print(db.sql('SELECT min(date), max(date), count(*) FROM prices'))"
```

应看到 `prices`、`fundamentals` 和 `stock_names` 三张表。报告快照的 `prices` 应有 8,079,914 行，起止日期与上方一致。字段和样本冻结规则见[数据协议](docs/数据协议.md)。

如需更新行情，可在网页点击「同步当日数据」，或先停止看板并关闭其他数据库连接，再运行 `python data_center/sync_market.py`。两种方式都需要已有的历史库和网络连接，增量同步会改变快照。

## 2. 启动看板

**首次运行建议选择离线模式**，无需密钥或 Docker。即使已配置 DeepSeek，以下命令也会禁用在线调用。

**macOS / Linux**

```bash
RESEARCH_OFFLINE=1 python -m data_center.app
```

**Windows PowerShell**

```powershell
$env:RESEARCH_OFFLINE = "1"
python -m data_center.app
```

PowerShell 会在当前终端保留离线设置。切换在线模式前，先停止看板并运行 `Remove-Item Env:RESEARCH_OFFLINE`，再按第 3 节配置。

### 试跑一次回测

1. 打开 [市场总览](http://127.0.0.1:8050/)，可切换交易日、查看行业行情和个股详情。
2. 进入 [智能研究](http://127.0.0.1:8050/?view=research)，粘贴下面的问题并点击「发送」。也可按 ⌘ / Ctrl + Enter。
3. 看到「本地规划」和「已完成」后，核对收益与交易成本，向下查看净值图、研究过程和审查意见。点击「下载完整报告」可导出 Markdown。

```text
请回测贵州茅台（600519.SH）2024-01-01 至 2025-12-31 的 20/60 双均线策略，对比买入持有，并检验交易成本加倍的影响。
```

[看这次操作](demo/offline-ma.mp4) · [其他输入示例](eval/eval_cases.csv)

按 Ctrl + C 停止服务。若端口被占用，在启动命令末尾加 `--port 8051`，并把网址中的端口改为 `8051`。智能研究固定读取项目下的数据库，`--database` 另指定的库仅供行情浏览。

## 3. 配置在线模式

首次配置时将 [`.env.example`](.env.example) 复制为 `.env`。已有 `.env` 时直接编辑，保留自己的密钥。

```bash
test -f .env || cp .env.example .env
```

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

```dotenv
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_API_KEY=
DEEPSEEK_MODEL=deepseek-flash
RESEARCH_OFFLINE=0
```

| 字段 | 填法 |
|---|---|
| `OPENAI_BASE_URL` | 保留示例地址，也支持 `https://api.deepseek.com/v1`。 |
| `OPENAI_API_KEY` | 在等号后填写自己的 DeepSeek 密钥。若同时配置了 `DEEPSEEK_API_KEY`，后者优先。 |
| `DEEPSEEK_MODEL` | 填写账户可用的模型名，默认 `deepseek-flash`。 |
| `RESEARCH_OFFLINE` | `0` 允许在线调用，缺少可用配置时走本地规划。`1` 强制离线。 |
| `RESEARCH_MAX_*` | 轮次、调用数、任务数、Token 和耗时上限。可保留示例中的正整数。 |

同名系统环境变量优先于 `.env`。停止上一节的服务，使用以下命令启动。

```bash
python -m data_center.app
```

也可在页顶「模型设置」输入密钥和模型名，点击「保存」。该设置只在当前浏览器会话与本次服务运行期间生效，不影响命令行。强制离线时须先解除离线开关。使用[在线示例](demo/online-ar.mp4)提问，在「研究过程」查看模型调用次数。如果在线请求失败，可检查密钥、模型名和网络，或用第 2 节命令重启后重发内置分析问题。

请勿提交 `.env`。在线模式会向 DeepSeek 发送问题、相关上下文、工具说明、结果摘要和必要的待审脚本。日行情库保存在本机。工作台适合个人本机运行，同一工作区的访问者可查看已有对话。

## 4. 命令行研究

无需运行网页。命令行与看板共用本机对话。以下示例使用 Bash，去掉 `RESEARCH_OFFLINE=1` 前缀即可按配置选择模式。在 PowerShell 中如需离线运行，先执行 `$env:RESEARCH_OFFLINE = "1"`，再执行示例中从 `python` 开始的部分。

```bash
RESEARCH_OFFLINE=1 python research.py --chat "分析 600036.SH 在 2024-01-01 至 2025-12-31 的历史表现"
python research.py --conversations
```

继续提问时，把下方的 `CONVERSATION_ID` 换成上一步返回的对话编号。

```bash
RESEARCH_OFFLINE=1 python research.py --conversation CONVERSATION_ID --chat "最大回撤发生在哪一天？"
```

只需计算结果且不希望写入对话时，可在 Python 中使用 [`MemoryContext` 示例](docs/工具协议.md#直接调用)。

## 接入 Codex

使用已登录的 Codex 客户端接入本地 `quant_lab` MCP 服务。12 个接口支持查询行情、调用 46 个研究工具和读取结果明细。无需启动 Dash，也无需 DeepSeek 密钥。

```bash
python -m pip install -r quant_lab_mcp/requirements.txt
python -c "import sys, mcp, research_tools; print(sys.executable)"
pwd
```

在 `~/.codex/config.toml` 中添加或更新以下段落。将 `command` 和 `cwd` 分别换成上面两条命令打印的绝对路径，保留引号。

```toml
[mcp_servers.quant_lab]
command = "/absolute/path/to/Final_Project/.venv/bin/python"
args = ["-m", "quant_lab_mcp"]
cwd = "/absolute/path/to/Final_Project"
startup_timeout_sec = 30
tool_timeout_sec = 180

[mcp_servers.quant_lab.env]
RESEARCH_OFFLINE = "1"
MPLBACKEND = "Agg"
```

重启客户端后在新对话中输入下方问题。若使用 CLI，可先用 `codex mcp get quant_lab` 核对路径。可选安装 [quant-lab-research 技能](https://github.com/maozy-leo/codex-skills/tree/main/skills/quant-lab-research)辅助选择工具。

```text
只用 quant_lab MCP，查询招商银行的行情覆盖区间。用 2021-01-01 至 2025-12-31 的数据预测未来 5 日涨跌，预热 300 日，用随机森林比较全量训练、留样和校准的 Brier 分数。每折留 100 个标签校准，种子 42，不存档。
```

[校准演示](demo/codex-cal.mp4) · [组合演示](demo/codex-roll.mp4) · [MCP 接口与参数](docs/工具协议.md#codex-接口)

## 自定义计算

仅在使用网页自定义 Python 或 MCP 的 `query_sql`、`run_python` 时启动本机 Docker 并构建镜像。修改容器内计算代码后需重新构建。六个演示任务均可使用内置工具完成。

```bash
docker build -f execution/Dockerfile -t financial-research-worker:1 .
```

## 演示与截图

以下 6 段录屏可直接查看，无需下载行情库。复现时，离线和在线模式使用同一个看板，Codex 通过本机 MCP 服务调用工具。

| 模式 | 运行条件 | 操作录屏 |
|---|---|---|
| 离线 | 本地规则规划，无需密钥 | [茅台双均线与交易成本](demo/offline-ma.mp4) · [招行五日涨跌预测](demo/offline-lr.mp4) |
| 在线 | DeepSeek 负责规划与审查，本地 Python 计算指标 | [茅台 AR 与零收益预测](demo/online-ar.mp4) · [ST 戴帽与同业对照](demo/online-st.mp4) |
| Codex MCP | 按[接入说明](#接入-codex)配置本地服务 | [四股滚动配置与费用比较](demo/codex-roll.mp4) · [随机森林概率校准](demo/codex-cal.mp4) |

**看板截图**　[市场总览与行业热力图](demo/01_market_overview.png) · [离线研究报告](demo/02_research_offline_report.png) · [净值图与审查意见](demo/03_research_chart_review.png) · [无效代码提示](demo/04_error_handling.png) · [模型设置](demo/05_model_settings.png)

## 评估与复现

[项目报告](项目报告.md)第六章和 `main` 分支的 `eval/` 目录记录了两轮不同的评估。查找用例时，请按对应版本的编号核对。

| 评估 | 覆盖范围 | 结果与明细 |
|---|---|---|
| 报告第六章 · 离线自动化测试 | 9 条研究用例、4 条异常输入，覆盖基线、C、E、B、D | [13 条用例全部通过](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/blob/3d08a45b5277017b46aa5d2aafd896addf011627/Final_Project/eval/eval_report.md) · [80 项数字核验一致](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/blob/3d08a45b5277017b46aa5d2aafd896addf011627/Final_Project/eval/number_check.md) |
| 主分支 · Dash 与 Codex 实测 | 7 条正常任务、3 条无效输入，覆盖三种运行模式 | [10 条用例及完整提问](eval/eval_cases.csv) · [实测结果与复算示例](eval/eval_report.md) |

**复现报告第六章**时，在 `Final_Project/` 下新建 `eval_offline/`，将评估版本 `3d08a45` 的 [run_eval.py](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/blob/3d08a45b5277017b46aa5d2aafd896addf011627/Final_Project/eval/run_eval.py) 和 [eval_cases.csv](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/blob/3d08a45b5277017b46aa5d2aafd896addf011627/Final_Project/eval/eval_cases.csv) 通过 GitHub 的 **Download raw file** 保存到该目录，保留原文件名。完成第 1 节的环境和数据库配置后，在 `Final_Project/` 下运行以下命令。

```bash
python eval_offline/run_eval.py
```

脚本默认离线运行，每次重建 `runtime/eval_workspace/`，并在 `eval_offline/` 中生成 `eval_report.md`、`number_check.md` 和 `eval_results.json`。主分支 `eval/` 中的实测记录会保留。

## 目录结构

```text
Final_Project/
├── data_center/        Dash 看板、行情查询与同步
├── database/           单独下载的 market.duckdb
├── financial_core/     金融计算、回测与统计方法
├── research_tools/     工具注册、参数校验与结果协议
├── orchestration/      研究规划、调度、审查与报告
├── execution/          Docker 镜像和隔离执行器
├── workspace/          会话与文件存储代码
├── quant_lab_mcp/      Codex 接口与附加依赖
├── runtime/            运行时生成的本地文件，Git 忽略
├── demo/               6 段操作录屏与 5 张 Dash 截图
├── eval/               主分支的 10 条实测用例与复算记录
├── docs/               工具清单、工具协议、数据协议
├── research.py         命令行入口
├── requirements.txt    看板及计算依赖
├── .env.example        本地配置模板
├── 项目报告.md
└── README.md
```
