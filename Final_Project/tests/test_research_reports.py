"""Offline presentation checks using only recorded tool contracts."""

from __future__ import annotations

from unittest import TestCase
from unittest.mock import Mock

from orchestration.assessment import ReportAgent
from orchestration.design import Scope


def _result(tool: str, metrics: dict, **parameters: object) -> dict:
    """Construct the display fields of a successful, already reviewed result.

    Args:
        tool: Registered tool name.
        metrics: Scalar evidence returned by the tool.
        **parameters: Recorded experiment settings.

    Returns:
        Serialized result fields consumed by the report.
    """
    return {
        "task_id": "r1.study",
        "tool": tool,
        "status": "success",
        "metrics": metrics,
        "summary": "核验完成",
        "warnings": [],
        "artifacts": [],
        "provenance": {"parameters": parameters},
    }


def _render(*results: dict, industry: str | None = None) -> str:
    """Render one reviewed task offline, with no optional model interpretation.

    Args:
        *results: Recorded calls sharing the same task ID.
        industry: Industry label for comparison rows.

    Returns:
        A complete report as Markdown.
    """
    task = {"objective": "study", "goal": "研究", "industry": industry, "results": list(results)}
    scope = Scope(
        universe=["600519.SH", "000858.SZ"],
        start="2023-01-03",
        end="2025-12-31",
        rebalance="weekly",
    )
    model = Mock()
    model.decide.return_value = None
    return ReportAgent(model).write("研究", scope, {"tasks": [task], "review": []})


class ResearchReportTests(TestCase):
    """Keep comparisons compact without dropping evidence or misleading precision."""

    def test_factor_rows_and_attribution(self) -> None:
        """Retain nine distinct horizon-factor rows in each table and both risk units."""
        fields = {
            "ic": 0.03,
            "rank_ic": 0.04,
            "n_days": 726,
            "group_1": 0.0001,
            "group_2": 0.0002,
            "group_3": 0.0003,
            "spread": 0.0002,
            "nw_lags": 6,
            "ic_nw_t": None,
        }
        horizons = [1, 5, 10]
        metrics = {
            f"{factor}_{horizon}d_{key}": value
            for factor in ("momentum", "low_volatility", "composite")
            for horizon in horizons
            for key, value in fields.items()
        }
        factors = _result(
            "compare_factors",
            metrics,
            lookback=20,
            horizons=horizons,
            include_composite=True,
            groups=3,
        )
        risk = _result("risk_attribution", {
            "n_days": 727,
            "annual_volatility": 0.20,
            "largest_contributor": "600519.SH",
            "largest_risk_share": 0.60,
            "600519.SH_risk_share": 0.60,
            "600519.SH_risk_contribution": 0.12,
            "000858.SZ_risk_share": 0.40,
            "000858.SZ_risk_contribution": 0.08,
        })
        risk["provenance"].update({
            "portfolio_weights": {"600519.SH": 0.5, "000858.SZ": 0.5},
            "common_start": "2023-01-03",
            "common_end": "2025-12-31",
        })

        report = _render(factors, risk)
        self.assertNotIn("_1d_", report)
        for horizon in horizons:
            for label in ("动量", "低波动", "等权复合"):
                self.assertEqual(report.count(f"| {horizon} 日 | {label} |"), 2)
        self.assertIn("726 | 0.0300 | 0.0400 | 6 | 未定义", report)
        self.assertIn("分组毛收益", report)
        self.assertIn("600519.SH | 50.00% | 12.00% | 60.00%", report)
        self.assertIn("`compare_factors`", report)
        self.assertIn("`risk_attribution`", report)


    def test_rescoring_requires_a_matching_artifact_and_values(self) -> None:
        """Suppress only a verified duplicate of the same prediction artifact."""
        scores = {
            "n_samples": 722,
            "auc": 0.52,
            "f1": 0.3333,
            "baseline_f1": 0.27,
            "accuracy": 0.54,
            "baseline_accuracy": 0.51,
        }
        train = _result("train_predictor", {**scores, "n_folds": 5, "latest_proba_up": 0.51}, horizon=5)
        train["artifacts"] = [{"type": "predictions", "id": "predictions_a"}]
        check = _result("evaluate_predictor", scores, artifact_id="predictions_a")
        check["provenance"]["horizon"] = 5

        report = _render(train, check)
        self.assertEqual(report.count("0.3333"), 1)
        self.assertIn("明细复算", report)
        self.assertIn("`train_predictor`", report)
        self.assertIn("`evaluate_predictor`", report)
        check["provenance"]["parameters"]["artifact_id"] = "predictions_b"
        self.assertEqual(_render(train, check).count("0.3333"), 2)
        check["provenance"]["parameters"]["artifact_id"] = "predictions_a"
        check["metrics"]["auc"] = 0.49
        self.assertIn("0.4900", _render(train, check))


    def test_did_precision_and_placebo(self) -> None:
        """Report sub-basis-point daily slopes, both standard errors and permutations."""
        metrics = {
            "n_obs": 1454, "n_treated": 1, "n_control": 1, "pre_days": 359, "post_days": 368,
            "treated_pre": -0.0005, "treated_post": 0.0001,
            "control_pre": 0.0003, "control_post": 0.0013,
            "did": -0.0004, "std_error": 0.001, "p_value": 0.69,
            "did_hac_std_error": 0.0009, "did_hac_p_value": 0.65, "hac_lags": 5,
            "pretrend_slope": -4.2575e-6, "pretrend_std_error": 5.44e-6, "pretrend_p_value": 0.4339,
            "placebo_date": "2023-09-26", "placebo_did": -0.00045,
            "placebo_std_error": 0.00115, "placebo_p_value": 0.6967,
            "permutation_count": 2, "permutation_extreme_count": 2, "permutation_share": 1.0,
        }
        study = _result(
            "estimate_did",
            metrics,
            treated_symbols=["600519.SH"],
            intervention_date="2024-07-01",
        )

        report = _render(study)
        self.assertIn("基点/交易日", report)
        self.assertIn("-0.0426 | 0.0544 | 0.4339", report)
        self.assertIn("2023-09-26", report)
        self.assertIn("2 / 2", report)
        self.assertIn("HC1", report)
        self.assertIn("HAC", report)


    def test_frozen_weights_and_dates(self) -> None:
        """Distinguish the training window, held-out returns and both portfolios."""
        metrics = {
            "train_days": 484, "oos_days": 243, "n_symbols": 2, "max_weight": 0.60,
            "min_variance_total_return": 0.12, "min_variance_max_drawdown": -0.08,
            "min_variance_ann_vol": 0.13, "equal_weight_total_return": 0.10,
            "equal_weight_max_drawdown": -0.09, "equal_weight_ann_vol": 0.14,
            "600519.SH_risk_share": 0.50, "equal_weight_600519.SH_risk_share": 0.40,
            "000858.SZ_risk_share": 0.50, "equal_weight_000858.SZ_risk_share": 0.60,
        }
        study = _result("evaluate_allocation", metrics, max_weight=0.70)
        study["provenance"].update({
            "train_start": "2023-01-03", "train_end": "2024-12-31",
            "oos_start": "2025-01-02", "oos_end": "2025-12-31",
            "portfolio_weights": {"600519.SH": 0.60, "000858.SZ": 0.40},
        })

        report = _render(study)
        self.assertIn("训练期 2023-01-03 至 2024-12-31", report)
        self.assertIn("样本外 2025-01-02 至 2025-12-31", report)
        self.assertIn("单股上限 70.00%，实际最高权重 60.00%", report)
        self.assertIn("累计毛收益", report)
        self.assertIn("最小方差 | 12.00% | -8.00% | 13.00%", report)
        self.assertIn("600519.SH | 60.00% | 50.00% | 50.00% | 40.00%", report)
        self.assertNotIn("_risk_share", report)


    def test_cost_shock_uses_ordered_multipliers(self) -> None:
        """Keep paired returns and drawdowns and compute the signed high-low difference."""
        costs = _result("transaction_cost_test", {
            "cost_1.0x_total_return": 0.25,
            "cost_1.0x_max_drawdown": -0.20,
            "cost_2.0x_total_return": 0.18,
            "cost_2.0x_max_drawdown": -0.23,
        }, cost_multipliers=[2.0, 1.0])
        costs["provenance"]["strategy_label"] = "MA_8_35"
        report = _render(costs, industry="银行")
        self.assertIn("每周首个评分交易日调仓", report)
        self.assertIn("银行 | 8/35 双均线 | 25.00% / -20.00% | 18.00% / -23.00% | -7.00", report)
        self.assertIn("`r1.study` · `transaction_cost_test`", report)


    def test_synthesis_keeps_matching_forecasts_and_untrusted_numbers_separate(self) -> None:
        """Compare one forecast twice without conflating identical task IDs or accepting invented metrics."""
        scores = {
            "n_samples": 717,
            "n_folds": 5,
            "auc": 0.51,
            "f1": 0.23,
            "baseline_f1": 0.0,
            "accuracy": 0.55,
            "baseline_accuracy": 0.54,
            "latest_proba_up": 0.41,
        }
        prediction = _result("train_predictor", scores, horizon=10)
        prediction["provenance"]["dataset_id"] = "frozen-sample"
        scope = Scope(
            universe=["600519.SH"],
            start="2023-01-03",
            end="2025-12-31",
        )
        task = {"goal": "预测涨跌", "objective": "prediction", "results": [prediction]}
        sources = {
            number: {
                "run_id": f"study_{number}",
                "question": "预测未来十日涨跌",
                "design": {"scope": scope.model_dump()},
                "tasks": [task],
            }
            for number in (1, 2)
        }
        model = Mock()
        model.decide.return_value.text = "准确率为 99.9%。F1 对类别不均衡敏感。"
        report = ReportAgent(model).combine("汇总以上所有结果，生成完整报告", sources)
        self.assertIn("10 日预测的各次评分一致", report)
        self.assertNotIn("99.9%", report)
        self.assertIn("F1 对类别不均衡敏感。", report)
        for number in sources:
            self.assertIn(f"| 研究 {number} | 10 日 |", report)
            self.assertIn(f"研究 {number} · `study_{number}`", report)
