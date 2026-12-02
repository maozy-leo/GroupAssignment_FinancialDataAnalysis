# 量化研究工作台

> 课程版本归档。当前股票研究系统见[衡序研究工作台](../StockResearch/README.md)。

同一份行情快照可以用来估计组合权重、训练方向模型、预测波动和模拟成交。默认实验覆盖五股组合、50ETF 时序策略、沪深 300 波动区间，以及逐次加入优化、波动约束和方向信号的股债配置。四个入口共用运行服务、回测账本和报告协议。[系统设计](../docs/期末量化研究Agent系统设计.md) · [实证结果](项目报告.md)

## 启动看板

以下命令在**仓库根目录**执行，使用 Python 3.11。课程机器可以直接激活上层的虚拟环境。

```bash
source ../.venv/bin/activate
python -m FinalProject.app_dash
```

在新环境中，先执行以下安装步骤，再运行同一条启动命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r FinalProject/requirements.txt
```

打开[本地工作台](http://127.0.0.1:8050)。首次启动会使用真实缓存离线运行一组五股实验。选择任务、标的、区间和参数后点击「运行研究」。点击净值曲线可查看该日持仓，选择结果表可核查成交、权重或预测明细。在「研究报告」确认当前版本后可以下载 Markdown 和 CSV。通过运行记录可以重新打开历史结果。若本机端口已占用，可传入 `--port 8051`。

![五股研究结果](demo/研究工作台.png)

## 运行预设

| 任务名 | 研究对象和方法 | 对照与输出 |
| --- | --- | --- |
| `portfolio_comparison` | 五只股票周线、滚动均值–方差优化、CAPM | 等权对最大夏普，输出有效前沿、风险贡献、交易和净值 |
| `strategy_backtest` | 50ETF 双均线与滚动分类，支持逻辑回归和浅层决策树 | 买入持有、双均线和概率择时的含费绩效，输出样本外 AUC/F1 |
| `volatility_forecast` | 沪深 300 或 50ETF 的 ADF、KPSS、ACF、GARCH | 与滚动波动区间比较覆盖率、宽度和越界日期 |
| `combined_allocation` | 50ETF 与政金债 ETF 的周度调仓 | 固定 60/40、最大夏普、波动约束、方向信号四组逐层比较 |

```bash
python -m FinalProject.cli --task combined_allocation --confirm --report /tmp/股债实验.md
python -m FinalProject.cli --list-tools
python -m FinalProject.cli --request /path/to/request.json
```

第三条命令接收使用者保存的结构化请求。可以先运行 `python -c 'import json; from FinalProject.contracts import preset; print(json.dumps(preset("portfolio_comparison"), ensure_ascii=False, indent=2))'` 获取完整示例。默认使用快照 `course_and_assignment1_v1`，指标中的收益、波动和权重均以小数表示，费用参数以单边基点表示。

C 任务的高级参数中，`classifier` 可选择 `logistic` 或 `decision_tree`。在同一区间分别运行两次，可以按同样的训练窗口、成交时点与成本比较两种分类模型。

## DeepSeek 和离线运行

「离线模板」在本机完成分析和报告。使用 DeepSeek 时，在看板选择 DeepSeek 并点击「解析问题」，核对自动填写的参数后提交。模型编排报告摘要并选择已有指标，系统从计算结果填入数值，验证失败时切回模板。界面和日志分别显示两步的实际模式。[联网报告样本](demo/DeepSeek报告.md)

在仓库根目录的 `.env` 设置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`，可选 `DEEPSEEK_MODEL`。也支持上一级课程目录的 `.env`。环境变量优先于仓库配置，仓库配置优先于课程配置。示例中地址使用标准 HTTPS 字符串。请在本地填写自己的密钥。[配置示例](.env.example)

```bash
python -m FinalProject.cli --task portfolio_comparison --llm --query '比较五股最大夏普与等权，单只权重上限30%' --confirm
```

默认模型为 `deepseek-flash`。联网解析发送用户输入及可选研究参数，报告发送研究问题、核验后的结论与指标。接口采用 DeepSeek 的 JSON 输出协议。[官方接口说明](https://api-docs.deepseek.com/guides/json_mode/)

## 数据与重建

随仓库提供的 [DuckDB 快照](group_finance.duckdb) 可直接离线启动。五股和 50ETF 来自课程真实缓存；沪深 300、政金债 ETF 和中国国债利率来自 [Assignment 1 数据库](../Assignment1/data/数据说明.md)。实证截止日按所选资产的共同覆盖计算。模拟快照 `simulated_v1` 使用课程示例数据，推荐用 D 任务的 `000300.SH` 验证，界面和报告会标识模拟来源。

复核导入时，`--course-dir` 指向含有“课程真实缓存_2026”和“示例数据_2026”的期末作业目录。下面的命令在临时位置重建：

```bash
python -m FinalProject.data.ingest --database /tmp/group_finance_rebuilt.duckdb --course-dir ../Assignments/Group_Final_Assignment --assignment-db Assignment1/data/data.duckdb
```

`MarketRepository` 负责快照查数、对齐与来源审计。`fetch_or_cache_closes` 可复用组内 `utils/findata_lib.py` 做外部日线查询，失败时读取已有缓存。需要补装在线数据源依赖时，使用仓库根目录的 `requirements.txt`。已发布快照记录源文件哈希，研究任务锁定输入，在线查询另行返回结果。

## 从 Python 直接调用工具

`list_financial_tools()` 提供各工具的名称、版本及 JSON 输入 Schema。`ToolContext` 保存当前请求和已登记的表格。下例用已有数据查询 50ETF 的双均线信号：

```python
from FinalProject.agents.tools import ToolContext, execute_tool
from FinalProject.contracts import preset
from FinalProject.data import MarketRepository

request = preset("strategy_backtest")
prices = MarketRepository().prices(
    request["instruments"],
    request["frequency"],
    request["end"],
    request["snapshot_id"],
)
context = ToolContext(request, {"prices": prices})
signals = execute_tool(
    "generate_rule_signals",
    {"prices_artifact_id": "prices"},
    context,
)
weights = execute_tool(
    "build_target_weights",
    {"signals_artifact_id": signals["artifacts"][0]["artifact_id"]},
    context,
)
backtest = execute_tool(
    "run_backtest",
    {
        "prices_artifact_id": "prices",
        "targets_artifact_id": weights["artifacts"][0]["artifact_id"],
        "strategy_id": "dual_ma",
    },
    context,
)
print(backtest["metrics"])
```

除了看板预设，工具接口还支持对收益面板进行横截面因子检验，并对国债利率水平做 ARIMA(1,1,0) 与随机游走的滚动样本外比较。利率输入为按观测日期索引的十进制收益率表，调用 `forecast_series` 时指定 `model_family="rate_levels"` 和 `series_artifact_id`。具体参数可用 `--list-tools` 查询。

## 验收与复现

```bash
python -m unittest discover -s FinalProject/tests -v
python -m FinalProject.eval.evaluate
```

[演示 Notebook](演示.ipynb)可按顺序运行，覆盖数据读取、组合分析、查看明细与确认报告。[验收报告](eval/eval_report.md)汇总四条预设与错误场景，[数值抽查](eval/number_check.md)从账本或预测表独立复算七项数值。[项目报告](项目报告.md)列出方法、样本区间、实际结果和分工登记栏。

运行状态保存在 `FinalProject/runs/runs.sqlite3`，CSV 按运行 ID 分目录保存。CLI 和看板可用 `--runs` 指定其他目录。单个执行服务以后台工作线程处理本地研究，提交标识控制重复请求，报告版本绑定确认动作。不同参数的研究会得到独立结果。
