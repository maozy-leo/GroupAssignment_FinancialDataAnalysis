# 金融研究系统的执行过程

[工作台](../README.md) · [研究界面](研究界面.md) · [计算库](../financial_core/README.md) · [工具协议](工具协议.md)

## 分层与角色

~~~mermaid
flowchart TD
    U[对话或命令行] --> R[Research Agent]
    R --> P[Planner Agent]
    P --> D[Data Agent]
    P --> T[Tool Agent]
    T -->|无合适工具组合| C[Code Agent]
    D --> L2[Tool Registry 和 Research Tools]
    T --> L2
    C --> W[独立 Docker Worker]
    W --> L1[Financial Core]
    L2 --> L1
    L1 --> M[(本地只读行情)]
    L2 --> A[指标、表、图片与版本]
    W --> A
    R --> V[Reviewer Agent]
    A --> V
    V -->|补充任务| P
    V -->|通过| B[Report Agent]
    B --> R
~~~

[ChatService](../orchestration/chat.py) 是对话入口。角色共享一个可替换的 [Model](../orchestration/model.py) 适配器。模型只给出经过 Pydantic 校验的结构化决策。数据授权、任务状态、金融计算和数值校验由本地代码控制。离线运行使用确定性规划、路由与报告。

| 角色 | 职责与权限 |
|---|---|
| Research Agent | 管理当前会话、澄清、追问、运行与审查预算。可从已完成的研究取证，禁止引用其他会话。 |
| [Planner Agent](../orchestration/design.py) | 确定研究目标、样本、区间、策略参数、费用与依赖。分行业对照按行业拆分数据和研究任务。 |
| [Data Agent](../orchestration/operators.py) | 通过数据工具定位股票池，准备带评分标记的行情并检查表结构。符合条件时复用已冻结的输入。 |
| Tool Agent | 检索 L2 能力，优先调用匹配工具，其次组合多个工具。预测用样本外明细再次评估。定制方法可按模型决策组合最多六步。 |
| [Code Agent](../orchestration/coding.py) | 检索 L1 函数和 L2 目录，查看数据结构，产生脚本和独立测试。在容器中执行，失败时可根据诊断修正一次。 |
| [Reviewer Agent](../orchestration/assessment.py) | 校验文件内容、净值和信号时序，逐组比较收益。预测和事件研究复用已有独立复算逻辑。可拒绝报告或要求补做实验。 |
| Report Agent | 汇集已核验的指标、证据编号、方法和警告。可选模型负责解释，指标表来自本地工具。 |

## 任务图和反馈

一次对话消息对应一个 `run_id`，内含最多两轮研究。每轮建立独立无环图，最多 16 个任务。开始运行前拒绝重复 ID、未知依赖、环和缺失数据依赖。每个节点只获得祖先任务的引用。状态依次为 `PENDING`、`READY`、`RUNNING`、`SUCCEEDED`。失败任务标为 `FAILED`，其下游转为 `BLOCKED`，其他独立分支可完成。用户取消时未完成任务标为 `CANCELLED`。

[调度器](../orchestration/scheduler.py) 同时运行最多三个就绪节点，主线程统一保存状态。同一会话一次只能提交一条研究请求，后台允许两个会话同时运行。取消在任务边界生效。已开始的模型调用或底层计算可能需等待返回。若工作进程退出，重新打开工作区会将失去进程的对话标为失败。

例如“回测 600519.SH 双均线，考虑成本翻倍”会先核验原策略账本。离线审查识别到缺少交易摩擦检验，可通过 Planner 追加成本实验。第二轮使用新的任务编号，第一轮保留。数据不足时会显示工具的错误码与建议，系统不会擅自扩大评分期或减少用户指定窗口。

## 隔离执行

从项目目录构建 [Dockerfile](../execution/Dockerfile)。[ExecutionManager](../execution/sandbox.py) 先检查 Python 语法和测试断言，再创建任务专用输入目录。Docker 只使用已经构建的本地镜像，缺少环境时返回错误。表单中的受限量价表达式仍由数值指令解释器处理。

| 约束 | 实现 |
|---|---|
| 代码与数据 | 只读 `/input/study.py`、`checks.py` 和 `prices.parquet`。镜像内安装只读 L1、L2。宿主数据库、研究目录和模型凭证均未挂载。 |
| 执行权限 | UID/GID 65534，禁用外部网络，移除全部 Linux capabilities，禁止提升权限，根文件系统只读。 |
| 资源 | 单核、1 GiB 内存、64 进程、64 MiB 临时工作区。测试与正式执行分别限时 45 秒。超时清理本任务容器。 |
| 输出 | `result.json` 必须包含有限数值组成的 `metrics`。另可返回 PNG、CSV、JSON。合计最多 12 个文件、8 MiB。以独立引用保存脚本、测试和日志。 |

`experimental` 记录每次代码尝试。通过测试和独立审查后，`candidate` 清单指向最终脚本、测试、输出协议与意见，供人工检查。正式工具由维护者审阅后提取通用逻辑、增加输入模型和回归测试，再通过 [注册中心](../research_tools/registry.py) 注册为 `stable`。模型无权改写注册中心。该实现面向单机研究，未提供多租户权限管理或自动发布服务。

## 研究记忆和文件

- [SQLite](../workspace/conversations.py) 按会话和运行保存提问、研究计划、每轮任务、工具版本、参数、指标、审查意见和报告。对话恢复时只加载当前会话的记忆。新建会话会清空研究上下文。
- [产物存储](../workspace/artifacts.py) 以 SHA-256 标识不可变文件。大表为 Parquet，图表为 PNG。会话路由先检查引用归属，再校验内容。不同实验可共享内容相同的物理文件。
- 兼容的行情切片可以复用。增大预热、改变股票池或评分区间会生成新切片。明确要求“重新取数”会重新查询。行情库本身只保留当前版本，历史复查依赖已保存切片。
- 追问可以引用“第一次研究”或最近一次审查通过的研究。回撤日期从归档净值直接计算。其他解释使用已保存摘要。改变研究参数会生成新运行，原结果不会被覆盖。
- 旧表单使用 [ResearchService](../orchestration/service.py) 和单独的实验索引，见[迁移说明](复用与迁移.md)。所有持久化结果都在 `runtime/research/`，清理前请备份。
