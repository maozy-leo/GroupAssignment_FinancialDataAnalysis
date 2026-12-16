# c_analysis/ —— C 选题分析工作区

本文件夹是 C 选题（量化策略与机器学习）的分析部分，按 E 选题 `e_analysis/` 的方式分为
`scripts / data / results / reports / figures`。项目级的 `agents/` 与 `requirements.txt`
位于上一级项目根（例如 `Final_Project/` 或独立项目 `C_Analysis/`）。

- **选题**：C 量化策略与机器学习（专题 10、11）
- **标的**：510050.SH（华夏上证 50ETF）
- **数据**：课程真实数据快照（前复权），2024-01-02 ~ 2026-10-26，679 个交易日
- **数据状态**：真实数据（非模拟），来源见 `data/source_README.md`
- **当前状态**：可一键复现；独立复核 36 PASS / 0 FAIL（见 `reports/verify_report.md`）

---

## 目录结构

```text
Final_Project/                      # 项目根（或 C_Analysis/）
├── requirements.txt
├── agents/                         # 3 个 @tool 分析 Agent（与 e_analysis 同级）
│   └── analysis_agents_c.py
└── c_analysis/                     # ← 本文件夹（与 e_analysis 同级）
    ├── README.md
    ├── scripts/
    │   ├── c_core.py               # 计算核心（基线/双均线/ML/指标/数据读取）
    │   ├── build_data.py           # 原始 50ETF -> 清洗后的分析数据
    │   ├── run_baseline.py         # 基线结果
    │   ├── run_ma_backtest.py      # 双均线结果 + 净值/交易/IS-OOS 明细
    │   ├── run_ml_predict.py       # ML 结果 + 逐折指标/预测/特征
    │   ├── ma_param_sensitivity.py # 双均线参数网格
    │   ├── plot_figures.py         # 6 张图
    │   ├── verify_c_analysis.py    # 独立复核（写出 verify_report.md）
    │   ├── make_report.py          # 生成 reports/*.md
    │   ├── run_all.py              # 一键按顺序运行
    │   └── _common.py
    ├── data/
    │   ├── etf_510050_daily.csv    # 课程原始快照
    │   ├── price_510050.csv        # 清洗后数据（分析实际使用）
    │   ├── data_summary.json
    │   ├── source_README.md
    │   └── README.md
    ├── results/                    # JSON/CSV 结果
    ├── reports/                    # C_报告.md 及各摘要/复核报告
    └── figures/                    # 6 张 PNG
```

---

## 快速运行

从项目根目录（例如 `Final_Project`）运行：

```bash
python -m pip install -r requirements.txt
python c_analysis/scripts/run_all.py
```

或进入本文件夹：

```bash
cd c_analysis
python scripts/run_all.py
```

也可以按顺序单独运行：

```bash
python scripts/build_data.py
python scripts/run_baseline.py
python scripts/run_ma_backtest.py
python scripts/run_ml_predict.py
python scripts/ma_param_sensitivity.py
python scripts/plot_figures.py
python scripts/verify_c_analysis.py
python scripts/make_report.py
```

依赖：`duckdb`、`numpy`、`pandas`、`matplotlib`（见项目根的 `requirements.txt`）。

---

## 主要结果

| 项目 | 结果 |
|---|---|
| 50ETF 基线（2024-01-02~2026-10-26） | 累计收益 29.56%，年化波动 16.48%，最大回撤 -12.33% |
| 20/120 双均线（含成本） | CAGR 0.23%，年化波动 12.22%，Sharpe -0.084，最大回撤 -13.18%，Calmar 0.018 |
| 双均线样本内 → 样本外 Sharpe | **0.443 → -2.148**（样本外明显转负） |
| 双均线参数网格 | 25 组中仅 2 组样本外 Sharpe 为正；样本内最优 40/120 的样本外 Sharpe 为 -2.097 |
| 买入持有 | CAGR 9.56%，Sharpe 0.499 |
| ML 5 日方向预测（5 折 walk-forward） | AUC 0.626 ± 0.084，F1 0.489，准确率 0.478 |
| ML 简单基准 | 多数类准确率 0.511，全猜涨 F1 0.676 |
| 最新 5 日上涨概率（2026-10-26） | 55.8%（全样本重训，未经样本外验证） |

**结论**：

1. 20/120 双均线在这段样本上效果不佳，且**样本内正、样本外大幅转负**，存在过拟合/不稳健风险；
2. 参数网格进一步显示样本内排序无法稳定复现到样本外；
3. ML 的 AUC 略高于 0.5，但阈值 0.5 下 F1/准确率低于简单基准，**不能直接作为交易信号**。

详细分析见 `reports/C_报告.md`。

---

## 分析 Agents

项目根 `agents/analysis_agents_c.py` 暴露 3 个 `@tool` 函数：

```python
# 在项目根目录运行（例如 Final_Project）
from agents.analysis_agents_c import baseline_market, ma_backtest, ml_predict

baseline_market()          # 区间收益/年化波动/最大回撤
ma_backtest()              # 20/120 双均线，含成本与 IS/OOS
ml_predict()               # 5 日涨跌方向，walk-forward AUC/F1
```

所有函数返回 7 个必需字段，并附带 `topic: C`：

```json
{
  "topic": "C",
  "agent": "...",
  "as_of": "2026-10-26",
  "universe": ["510050.SH"],
  "params": {},
  "metrics": {},
  "conclusion": "...",
  "risk": ["..."]
}
```

- 默认数据：`data/price_510050.csv`；
- 可用 `csv_path=...` 指定其他 CSV；
- 本地无数据时回退读取 DuckDB 的 `prices` 表（可用环境变量 `MARKET_DB` 指定）；
- 核心计算在 `scripts/c_core.py`，Agent 只做包装；计算逻辑与结果文件完全可复算。

## 位置约定与 E 共存

- 本文件夹与 E 的 `e_analysis/` 同级，C 的 Agent 文件在上一级的 `agents/analysis_agents_c.py`；
- **不要覆盖** `agents/analysis_agents.py`（E）、`agents/data_agent.py`、`agents/tool_runtime.py`；
- 需要调用 C 的 Agent 时显式：

```python
from agents.analysis_agents_c import baseline_market, ma_backtest, ml_predict
```

- 原项目的 `agents/__init__.py` 保持不动（未自动导入 C）；如果希望流程自动注册 C，需要由流程负责人追加导入；
- 当前相对路径约定：`c_analysis/scripts/c_core.py` 与 `agents/analysis_agents_c.py` 位于同一项目根下；
  如果移动位置，需要同步修改 `analysis_agents_c.py` 的 `_SCRIPTS_DIR`。

---

## 复现与验证

- `verify_c_analysis.py` 做 36 项独立检查：基线/双均线指标独立复算、防前视检查、
  净值/回撤一致性、ML 特征截断重算、标签时点、CV 的 purge gap、逐折 AUC/F1 复算等；
- 结果：**36 PASS / 0 FAIL**，详见 `reports/verify_report.md`；
- 数字均来自 `results/*.json`，`reports/C_报告.md` 由脚本自动生成。

---

## 说明

- 本文件夹中的 50ETF 数据来自课程真实数据快照（`hw3_data`），原始文件与说明已复制到 `data/`；
- 20/120 是题目示例参数，不是在全样本上优化得到的；
- 数据只到 2026-10-26，样本期约 2.7 年，所有结论都受短样本限制；
- C 部分不修改 E 的 `e_analysis/` 与 `agents/analysis_agents.py`。
