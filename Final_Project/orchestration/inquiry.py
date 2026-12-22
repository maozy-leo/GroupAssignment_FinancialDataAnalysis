"""Model-led questions, experimental decisions and independent evidence review."""

from __future__ import annotations

from fractions import Fraction
import re
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationInfo, field_validator, model_validator

from research_tools import RESEARCH_REGISTRY
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .assessment import ReviewerAgent, summaries
from .design import FACTOR_GROUPS
from .independent import verify_custom
from .model import Model


Text = Annotated[str, Field(min_length=1, max_length=700)]


class Proposal(StrictModel):
    """User deliverables and the first executable step for the current round."""

    mode: Literal["calculation", "study"]
    requirements: list[Text] = Field(min_length=1, max_length=24)
    hypothesis: str = Field(default="", max_length=700)
    falsifier: str = Field(default="", max_length=700)
    rationale: Text
    experiment: Text
    followup: Literal["none", "conditional", "counterexample"] = "none"


    @model_validator(mode="after")
    def check_intent(self) -> Self:
        """Ensure calculations stay descriptive and experiments have a decision rule.

        Returns:
            The validated proposal, with a nonempty, distinct checklist.
        """
        self.requirements = [item.strip() for item in self.requirements]
        if not all(self.requirements) or len(set(self.requirements)) != len(self.requirements):
            raise ValueError("研究要求不能为空或重复")
        if self.mode == "study":
            if not self.hypothesis.strip() or not self.falsifier.strip():
                raise ValueError("检验假设时应说明假设与判定依据")
        elif self.followup != "none" or self.hypothesis or self.falsifier:
            raise ValueError("直接计算只需要指标和核对口径")
        return self


class Direction(StrictModel):
    """Choose between archived evidence, new research and a request for input."""

    action: Literal["study", "answer", "summary", "clarify", "stop"]
    references: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list, max_length=32)
    message: str = Field(default="", max_length=500)
    proposal: Proposal | None = None


    @field_validator("message", mode="before")
    @classmethod
    def ignore_draft_answer(cls, value: object, info: ValidationInfo) -> object:
        """Discard unsolicited answers before validating the routing decision.

        Args:
            value: Untrusted message returned by the routing model.
            info: Previously validated action and study references.

        Returns:
            Empty text for evidence-based answers, otherwise the original message.
        """
        if info.data.get("action") in {"answer", "summary"}:
            return ""
        return value


    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Require a proposal before spending experimental resources.

        Returns:
            The checked research direction.
        """
        if self.action == "study" and self.proposal is None:
            raise ValueError("缺少计算或实验计划")
        if self.action in {"clarify", "stop"} and not self.message.strip():
            raise ValueError("缺少终止或澄清理由")
        return self


class Verdict(StrictModel):
    """Independent methodological review with traceable citations."""

    decision: Literal["accept", "continue", "revise", "repair", "stop"]
    review: Text
    evidence: list[str] = Field(max_length=48)
    fulfilled: list[Annotated[int, Field(ge=1)]] = Field(max_length=24)
    unresolved: list[Text] = Field(max_length=8)
    next_experiment: str = Field(default="", max_length=700)


    @model_validator(mode="after")
    def actionable(self) -> Self:
        if self.decision in {"continue", "revise", "repair"} and not self.next_experiment.strip():
            raise ValueError("继续研究必须给出独立验证方案")
        return self


def direct(model: Model, question: str, history: list[dict]) -> Direction:
    """Identify the user's requested deliverables and first calculation or test.

    Args:
        model: Exchange-scoped transport.
        question: User request including any previous clarification.
        history: Reviewed designs and questions from the same thread.

    Returns:
        Selected research mode with optional prior study numbers.
    """
    instruction = (
        "判断用户目标。已有证据足以回答的追问用 answer，汇总已完成研究用 summary，"
        "这两种情况只返回 action 和 references，后续会读取实测证据作答，此处禁止撰写答案。"
        "references 只填明确引用的研究序号，默认最近一项，汇总默认全部。"
        "修改条件、新问题或需要重新计算时 action 用 study，proposal 必填。"
        "requirements 列出用户要求交付的指标、比较、图表或文件，保留条件约束，不遗漏或附加任务。"
        "直接取数、计算指标或描述统计选 mode=calculation，不设假设，hypothesis、falsifier 留空，"
        "followup 为 none。experiment 写计算口径和所需输出。"
        "检验假设、条件实验或比较方案用 mode=study，必须同时填非空的 hypothesis 和 falsifier，"
        "即使沿用历史实验或仅修改参数，也须写出本轮可证伪假设和判断标准，不得省略。"
        "rationale 说明方法依据，允许否定或不确定结论。"
        "用户只要求描述或比较时，以实际测量和方向为判据，不附加统计显著性、额外输出或未要求的检验。"
        "只提取用户实际要求，方法选择交给规划员。策略间比较默认只比较指定策略，"
        "成本敏感性只改变成本，不附加最差时段或额外基准。"
        "普通组合风险分析默认度量历史波动、回撤和尾部风险，仅明确要求归因时才分解贡献。"
        "仅要求风险归因时只分解波动、各股风险贡献和占比，不添加回撤和尾部风险。"
        "对用户已完整定义的实验，experiment 原样保留该阶段的计算要求，"
        "只用用户要求的指标证伪，不另设基准、图表种类、识别方案或数值门槛。"
        "明确要求的独立子问题按原定义分别研究，"
        "不可把其他子任务的分组或信号强加给独立对照，风险贡献与收益来源不可混淆。"
        f"{FACTOR_GROUPS}"
        "开放课题先选能区分主要假设的实验，再依实际证据决定追加何种检验，"
        "若用户指定只有达到某条件才能执行下阶段，followup 选 conditional，首轮只安排前置测量，"
        "falsifier 写清触发条件。区分检验研究假设与决定是否继续的门槛。"
        "仅当用户要求无条件追加由审查员选择的反例时，followup 选 counterexample，首轮只能做基准，"
        "禁止提前决定反例方法。其他情况 followup 选 none，明确指定的平行实验可以一起做。"
        "沿用上一研究时保留未改条件。可用本地沪深行情、指定股票或银行/科技/医药抽样，"
        "以及全市场 ST 戴帽摘帽、复牌、涨跌停、极端涨跌的匹配事件研究、DID 和数据覆盖查询。"
        "全市场事件无需逐只股票代码。默认近两年。缺少必要标的可 clarify，"
        "不猜证券代码，不承诺不存在的数据。message 仅用于澄清或说明无法研究的原因。"
        "只输出纯文本字段，不含 Markdown、链接和交易建议。"
    )
    context = {"question": question, "history": history}
    choice = model.decide(
        "Research",
        instruction,
        context,
        Direction,
    )
    if not choice:
        correction = (
            "上次未获得有效决策。请重新判断，不要回答问题。action=study 必须有 proposal，"
            "mode=study 必填 hypothesis 和 falsifier，mode=calculation 时两者必须为空字符串。"
            "requirements 不得重复。answer 和 summary 只给 action、references。"
        )
        choice = model.decide(
            "Research",
            instruction,
            {**context, "correction": correction},
            Direction,
        )
    if not choice:
        raise ValueError("未获得有效研究决策，请检查 DeepSeek 配置或稍后重试")
    return choice


def redirect(model: Model, state: dict) -> Proposal:
    """Revise the hypothesis or plan in light of evidence and counterexamples.

    Args:
        model: Budgeted research model.
        state: Authorized history with failed rounds marked.

    Returns:
        New experimental intent without changing the user mandate.
    """
    prompt = (
        "根据最后的审查意见和既有结果决定下一步。action 仅选 study 或 stop。"
        "continue 时为未解决问题提出有区分力的新实验，revise 时提出替代假设并说明证据依据，"
        "repair 时纠正上轮错误并完整重做该轮，不能沿用被排除的结果。"
        "遵循审查员独立提出的检验和原始用户约束。不要重复已完成实验、追逐显著性、"
        "擅自引入数值阈值或将方向性比较升级为统计显著性检验。不要"
        "扩大样本或更换评价口径。没有可行检验时 stop，message 说明原因。"
        "action=study 时 proposal 必填，沿用原 mode 和 requirements。mode=study 时必须给出"
        "非空 hypothesis 和 falsifier，修复实现时沿用原假设和判据。"
        "mode=calculation 时 hypothesis、falsifier 填空字符串，followup 填 none，"
        "仅修正计算或补足缺失的交付项。只写下一轮实验，followup 按剩余任务填写，单次检验用 none。"
    )
    choice = model.decide(
        "Research",
        prompt,
        state,
        Direction,
    )
    if not choice or choice.action not in {"study", "stop"}:
        # Only a valid prior review can request a new experiment. Narrow the
        # recovery schema to that experiment, without inventing an approval.
        revision = model.decide(
            "Research",
            "保留 mode 和 requirements。依据 next_experiment 规划下一步，calculation 无需假设，"
            "study 写明假设及判据。不要追加其他实验。",
            state,
            Proposal,
        )
        if revision is None:
            raise ValueError("未获得有效的下一轮研究决策")
        return revision
    if choice.action == "stop" or choice.proposal is None:
        raise ValueError(choice.message)
    return choice.proposal


def _verify_programs(
    model: Model,
    reply: dict,
    context: ArtifactContext,
    question: str,
) -> None:
    """Recompute each new custom study, retaining audit files even on mismatch.

    Args:
        model: Independent verifier transport.
        reply: Eligible tasks and shared artifact index.
        context: Current exchange grants.
        question: Original experimental specification.

    Returns:
        None. Failed verification prevents approval.
    """
    known = {ref["id"] for ref in reply["artifacts"]}
    for task in reply["tasks"]:
        for result in task["results"]:
            if result["tool"] != "execute_python":
                continue
            try:
                note = verify_custom(
                    model,
                    task,
                    result,
                    context,
                    question,
                )
                if note not in reply["review"]:
                    reply["review"].append(note)
            finally:
                for ref in result["artifacts"]:
                    if ref["id"] not in known:
                        reply["artifacts"].append({**ref, "task_id": result["task_id"]})
                        known.add(ref["id"])


def allocation_trigger(question: str, evidence: list[dict]) -> dict | None:
    """Evaluate an explicit upper threshold on the largest single-stock risk share.

    Args:
        question: Original user condition for a minimum-variance comparison.
        evidence: Locally verified measurements from all eligible rounds.

    Returns:
        Unrounded measurement, threshold and required next action, or None
        when no single applicable comparison can be identified.
    """
    if "最小方差" not in question or any(item["tool"] == "evaluate_allocation" for item in evidence):
        return None
    matches = re.findall(
        r"(?:若|如果|当|仅在)(?:风险贡献最高的单股占比|最高单股风险贡献占比|最大风险贡献占比)"
        r"\s*(?:超过|高于|大于|>)\s*(\d+\s*[/／]\s*\d+|\d+(?:\.\d+)?\s*[%％]|0\.\d+)"
        r"(?=\s*(?:[，,。；;]|则|时|才|$))",
        question,
    )
    shares = [
        item["metrics"]["largest_risk_share"] for item in evidence
        if item["tool"] == "risk_attribution" and "largest_risk_share" in item["metrics"]
    ]
    if len(matches) != 1 or len(shares) != 1:
        return None
    token = re.sub(r"\s+", "", matches[0]).replace("／", "/").replace("％", "%")
    try:
        limit = Fraction(token.rstrip("%")) / (100 if token.endswith("%") else 1)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("风险贡献阈值无效") from error
    if not 0 <= limit <= 1:
        raise ValueError("风险贡献阈值应在 0% 至 100% 之间")
    return {
        "largest_risk_share": shares[0],
        "threshold": float(limit),
        "requires_allocation": shares[0] > float(limit),
    }


def challenge(
    model: Model,
    reply: dict,
    context: ArtifactContext,
    state: dict,
) -> Verdict:
    """Run local checks, independent replication and an adversarial method review.

    Args:
        model: Exchange-scoped transport.
        reply: Current reply filtered to eligible experiments.
        context: Read grants and run-bound file publisher.
        state: Goal, hypotheses and previous decisions without secret settings.

    Returns:
        A verdict citing actual results from this exchange.
    """
    scripts = ReviewerAgent.inspect(reply, context)
    if scripts:
        _verify_programs(
            model,
            reply,
            context,
            state["goal"],
        )

    evidence = summaries(reply["tasks"])
    has_comparison = any("checked_comparison" in item for item in evidence)
    ids = {item["task_id"] for item in evidence}
    current = {
        item["task_id"] for task in reply["tasks"]
        if task["round"] == len(state["rounds"]) and task["objective"] != "prepare"
        for item in task["results"]
    }
    followup = state["rounds"][-1].get("followup", "none")
    prompt = (
        "独立审查全部研究，主动寻找反例、替代解释、样本偏差、时间泄漏、口径偏差与缺失证据。"
        "逐一核对 requirements 与原问题，不遗漏用户明确要求的交付项。fulfilled 填截至本轮"
        "已有证据满足的要求序号列表，从 1 开始，未触发的条件项按已核对完成处理并说明原因。"
        "仅在所有要求均已核对通过时 accept，不能把计划中的实验当成结果。"
        "calculation 只核对样本、口径、数值与交付项，满足后结束，无需假设、反例或额外实验。"
        "任务目标和测试通过本身不构成实证证据。核对实际 parameters、指标、脚本与本地检查。"
        "evidence 中的 plots 列出该任务已生成并经本地校验的 PNG 图表类型。"
        "根据它核对画图要求，不要求另设绘图任务，不推断未看到的图像细节。"
        "用户允许预热时核对滚动计算没有提前截断历史。只有实际比较的情景可用于推断，"
        "缺少无成本对照不能分离信号与交易成本的影响。"
        "区分假设被否定和实验错误。充分回答原问题时 accept，允许否定或不确定结论。"
        "缺少关键检验时 continue 并独立设计有区分力的新实验，若需要替代假设用 revise，"
        "最后一轮实现错误才用 repair 并给出完整重做要求。无法解决时 stop。"
        "next_experiment 给出可执行检验和判定标准，禁止调整参数追逐结果。"
        "用户指定先后阶段时不得跳过后续检验，不要为了增加轮次重复验证。"
        "若明确限于指定指标或导出文件，只需核对其计算与交付，即使假设被否定也须结束。"
        "禁止为此追加显著性、优化、成本或其他未经要求的实验。"
        "审查以用户原问题为准，区分研究员提出的假设和用户要求，不把研究假设归于用户，"
        "不将模型假设里额外添加的非必要内容当作缺失证据。"
        "追问对照可使用 prior_evidence 中已审查的历史结果，不得再运行历史任务。"
        "evidence 只能从 allowed_ids 逐字复制完整字符串，保留轮次前缀，"
        "至少引用一个 current_ids 中的实证任务。不要引用 design 中的短名称或工具名。"
        "方法只报告系数时不得推断系数是否显著。树模型 Brier 与 ECE 越低越好，"
        "以各项 evidence.checked_comparison 的未舍入比较为准，"
        "区分校准效果和留样代价、总体误差与逐折表现。不得将费后收益差理解为波动率差。"
        "不可擅加阈值，不得把观察差异解释为统计显著。review 用不含数字的简短定性文字说明"
        "实际证据如何回答问题，unresolved 列出剩余局限，禁止自行估算。"
        "以纯文本作答，不含链接、Markdown 或交易建议。"
    )
    if has_comparison:
        prompt += (
            "本轮有本机逐项计算的 checked_comparison。报告员会直接展示这些对比。"
            "你的 review 只核对实际执行的方法、样本边界和交付完整性，"
            "不要复述任何数值、排名、增减方向或模型优劣。unresolved 仅填方法局限。"
        )
    if followup == "counterexample":
        prompt += (
            "用户无条件要求在基准之后由你独立选择一个反例实验。本轮不能 accept。"
            "根据实际证据给出最小可执行的反例检验，返回 continue 并填写 next_experiment。"
        )
    else:
        prompt += (
            "对于有条件的后续任务，先核对原问题中的触发条件与实测值。未触发时任务已经完成，"
            "必须返回 decision=accept，next_experiment 为空，review 说明未触发的依据。"
            "只有已触发且缺少后续研究时才返回 continue，next_experiment 必须填写待执行方案。"
        )
    payload = {
        **state,
        "allowed_ids": sorted(ids),
        "current_ids": sorted(current),
        "requirement_numbers": dict(enumerate(state["requirements"], 1)),
        "evidence": evidence,
        "scripts": scripts,
        "checks": reply["review"],
    }
    if followup == "counterexample":
        payload["available_methods"] = [item["description"] for item in RESEARCH_REGISTRY.catalog()]
    trigger = allocation_trigger(state["goal"], evidence)
    if trigger is not None:
        payload["trigger"] = trigger
        prompt += (
            "本机已对未舍入的最大风险贡献占比做严格大于比较，以 trigger 为准。"
            "requires_allocation 为 true 须继续最小方差对照，不能提前通过。"
            "为 false 时不得追加该对照。"
        )
    required = set(range(1, len(state["requirements"]) + 1))
    # Retry inconsistent branch decisions against the same verified snapshot
    # before asking the scheduler to run any new computations.
    for _ in range(3 if trigger is not None else 2):
        verdict = model.decide(
            "Reviewer",
            prompt,
            payload,
            Verdict,
        )
        if verdict and followup == "counterexample" and verdict.decision == "accept":
            payload["correction"] = "用户明确要求追加反例检验，请写出下一轮待执行方法。"
            continue
        if verdict:
            if trigger is not None and verdict.decision not in {"repair", "stop"}:
                if trigger["requires_allocation"] and verdict.decision == "accept":
                    payload["correction"] = "实测占比已超过门槛，必须继续尚未执行的最小方差检验。"
                    continue
                if not trigger["requires_allocation"] and verdict.decision != "accept":
                    payload["correction"] = "实测占比未超过门槛，禁止执行第二阶段。"
                    continue
            covered = set(verdict.fulfilled)
            if len(covered) != len(verdict.fulfilled) or not covered <= required:
                payload["correction"] = "fulfilled 只填写从 1 开始的要求序号，不得越界或重复。"
                continue
            if verdict.decision == "accept" and covered != required:
                payload["correction"] = (
                    f"请逐项核对未覆盖的要求 {sorted(required - covered)}。"
                    "如条件未触发，所有依赖该条件的子项都视为核对完成，"
                    f"通过时 fulfilled 应包含 {sorted(required)}。实际缺少交付项时不得通过。"
                )
                continue
            if state["mode"] == "calculation" and (
                verdict.decision == "revise" or verdict.decision == "continue" and covered == required
            ):
                payload["correction"] = "直接计算无需修正假设或追加实验。只补足缺失的交付项。"
                continue
        if verdict and set(verdict.evidence) <= ids and (
            verdict.decision in {"repair", "stop"} or current.intersection(verdict.evidence)
        ):
            return verdict
        payload["correction"] = (
            f"请严格按格式输出。evidence 至少包含 {sorted(current)} 中的一项，"
            f"只能选 {sorted(ids)}。followup 条件已触发且待检验时须给出 next_experiment。"
        )
    raise ValueError("独立审查未返回有效证据引用或决策")
