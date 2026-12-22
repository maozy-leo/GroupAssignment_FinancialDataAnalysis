# quant lab · 金融研究工作台

[项目报告](项目报告.md) · [六段操作录屏](demo/) · [评估结果](eval/eval_report.md) · [工具清单](docs/工具清单.md) · [工具协议](docs/工具协议.md) · [数据协议](docs/数据协议.md)

使用沪深 A 股历史行情做回测、预测、事件研究或组合分析。**第一次运行建议先启动离线看板**。有 DeepSeek 密钥后可切换在线模式，使用 Codex 则单独配置 MCP。

## 1. 准备环境与数据

在仓库根目录执行以下命令，后续步骤都在 `Final_Project/` 下完成。使用 Python 3.11，依赖与上层 Assignment 1 分开安装。

```bash
cd Final_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python research.py --catalog
```

最后一条命令打印工具目录和参数格式，无需数据库。重新打开终端时，进入 `Final_Project/` 并再次激活环境。若沿用课程目录已有的 Python 3.11 环境，可在 `Final_Project/` 下执行 `source ../../.venv/bin/activate`，跳过新建环境的步骤。

**运行研究前**，将项目配套的历史库放在 [`database/market.duckdb`](database/)。这是本地缓存的真实日线与基本面，未使用模拟数据。数据库不随 Git 分发，单独克隆仓库后需要向小组获取该文件。可在本机用以下命令检查表和覆盖日期。

```bash
python -c "import duckdb; db = duckdb.connect('database/market.duckdb', read_only=True); print(db.sql('SHOW TABLES')); print(db.sql('SELECT min(date), max(date), count(*) FROM prices'))"
```

应看到 `prices`、`fundamentals`、`stock_names`。网页的「同步当日数据」和 `python data_center/sync_market.py` 只能联网增量更新已有历史库。使用命令行同步前先停止看板并关闭其他数据库连接。录屏使用截至 2026-12-21 的快照，复现时无需同步。

## 2. 启动看板

**离线运行**无需密钥或 Docker，以下命令在已有密钥时也会禁用 DeepSeek。

```bash
RESEARCH_OFFLINE=1 python -m data_center.app
```

1. 打开 [市场总览](http://127.0.0.1:8050/)，可切换交易日、查看行业行情和个股详情。
2. 进入 [智能研究](http://127.0.0.1:8050/?view=research)，粘贴下面的问题并点击「发送」。也可按 ⌘ / Ctrl + Enter。
3. 看到「本地规划」和「已完成」后，核对收益与交易成本，向下查看净值图、研究过程和审查意见。点击「下载完整报告」可导出 Markdown。

```text
请回测贵州茅台（600519.SH）2024-01-01 至 2025-12-31 的 20/60 双均线策略，对比买入持有，并检验交易成本加倍的影响。
```

[看这次操作](demo/offline-ma.mp4) · [其他输入示例](eval/eval_cases.csv)

按 Ctrl + C 停止服务。若端口被占用，在启动命令末尾加 `--port 8051`，并把网址中的端口改为 `8051`。智能研究固定读取项目下的数据库，`--database` 另指定的库仅供行情浏览。

## 3. 配置在线模式

首次配置时复制 [`.env.example`](.env.example)。已有 `.env` 时直接编辑，保留自己的密钥。

```bash
test -f .env || cp .env.example .env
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

无需运行网页。命令行与看板共用本机对话，去掉首行的 `RESEARCH_OFFLINE=1` 即可按配置选择模式。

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

使用已登录的 Codex 客户端和本地 `quant_lab` MCP 服务。无需启动 Dash，也无需 DeepSeek 密钥。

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

## 目录结构

```text
Final_Project/
├── data_center/        Dash 看板、行情查询与同步
├── database/           本机 market.duckdb
├── financial_core/     金融计算、回测与统计方法
├── research_tools/     工具注册、参数校验与结果协议
├── orchestration/      研究规划、调度、审查与报告
├── execution/          Docker 镜像和隔离执行器
├── workspace/          会话与文件存储代码
├── quant_lab_mcp/      Codex 接口与附加依赖
├── runtime/            运行时生成的本地文件，Git 忽略
├── demo/               在线、离线、Codex 操作录屏
├── eval/               本次实测用例、指标核验与局限
├── docs/               工具清单、工具协议、数据协议
├── research.py         命令行入口
├── requirements.txt    看板及计算依赖
├── .env.example        本地配置模板
├── 项目报告.md
└── README.md
```
