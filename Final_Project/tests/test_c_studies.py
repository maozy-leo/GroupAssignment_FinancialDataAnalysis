"""Registered strategy and forecasting checks against the offline 50ETF snapshot."""

import unittest

import pandas as pd

from financial_core.prediction import evaluate_predictions
from notebooks.offline import Study, etf_prices


class CourseStudiesTests(unittest.TestCase):
    """Exercise the same in-memory L2 requests as the C notebooks."""

    def setUp(self) -> None:
        """Prepare a fresh context so the tests never share artifact IDs."""
        prices = etf_prices()
        self.dates = prices.date.dt.strftime("%Y-%m-%d")
        self.lab = Study(prices)


    def test_strategy_segments_and_selection(self) -> None:
        """The grid must choose on in-sample Sharpe and retain the actual holdout loss."""
        settings = {
            "dataset_id": "prices",
            "start": self.dates.iloc[120],
            "end": self.dates.iloc[-1],
        }
        variants = [{"fast": fast, "slow": 120} for fast in [10, 20, 40]]
        grid = self.lab.run("parameter_sensitivity", **settings, variants=variants)
        rows = self.lab.table(grid, "comparison").set_index("variant")
        base = self.lab.run("backtest_strategy", **settings)
        self.assertAlmostEqual(base.metrics["is_sharpe"], 0.4434863363)
        self.assertAlmostEqual(base.metrics["oos_sharpe"], -2.1482560315)
        self.assertAlmostEqual(base.metrics["sharpe_decay"], -2.5917423678)
        for key in ["is_sharpe", "oos_sharpe", "sharpe_decay"]:
            self.assertAlmostEqual(rows.at["MA_20_120", key], base.metrics[key])

        self.assertEqual(grid.metrics["best_is_variant"], "MA_40_120")
        selected_score = rows.at["MA_40_120", "oos_sharpe"]
        self.assertAlmostEqual(grid.metrics["best_is_oos_sharpe"], selected_score)
        self.assertEqual(grid.metrics["positive_oos_variants"], 0)
        composite = self.lab.run("evaluate_strategy", **settings, variants=variants)
        self.assertEqual(grid.metrics["best_is_variant"], composite.metrics["best_is_variant"])
        self.assertAlmostEqual(composite.metrics["sharpe_decay"], base.metrics["sharpe_decay"])


    def test_undefined_holdout_sharpe(self) -> None:
        """A one-day holdout must not turn an undefined ratio into a zero or alter ranking."""
        result = self.lab.run(
            "parameter_sensitivity",
            dataset_id="prices",
            start=self.dates.iloc[120],
            end=self.dates.iloc[-1],
            oos_start=self.dates.iloc[-1],
        )
        rows = self.lab.table(result, "comparison")
        self.assertTrue(rows["sharpe_decay"].isna().all())
        self.assertIsNone(result.metrics["best_is_oos_sharpe"])
        self.assertEqual(result.metrics["valid_oos_variants"], 0)
        self.assertEqual(result.metrics["positive_oos_variants"], 0)


    def test_fold_mean_and_pooled_auc(self) -> None:
        """Reproduce the original five equal folds and independently rescore predictions."""
        model = self.lab.run(
            "train_predictor",
            dataset_id="prices",
            start=self.dates.iloc[275],
            end=self.dates.iloc[-5],
            horizon=5,
        )
        check = self.lab.run(
            "evaluate_predictor",
            artifact_id=self.lab.reference(model, "predictions"),
        )
        self.assertLessEqual(check.metrics.items(), model.metrics.items())
        self.assertEqual(check.metrics["n_samples"], 395)
        self.assertEqual(check.metrics["n_auc_folds"], 5)
        self.assertAlmostEqual(check.metrics["auc"], 0.4941863456)
        self.assertAlmostEqual(check.metrics["fold_mean_auc"], 0.6258178934)
        self.assertAlmostEqual(check.metrics["fold_std_auc"], 0.0837332427)
        self.assertAlmostEqual(check.metrics["fold_mean_f1"], 0.4885622443)


    def test_single_class_and_optional_fold(self) -> None:
        """Single-class folds still count for accuracy and legacy inputs stay pooled."""
        predictions = pd.DataFrame({
            "fold": [1, 1, 2, 2],
            "y_true": [1, 1, 0, 1],
            "proba_up": [0.1, 0.2, 0.3, 0.4],
            "baseline_pred": [0, 0, 1, 1],
        })
        scores = evaluate_predictions(predictions)
        self.assertEqual(scores["n_auc_folds"], 1)
        self.assertEqual(scores["fold_mean_auc"], 1.0)
        self.assertIsNone(scores["fold_std_auc"])
        self.assertAlmostEqual(scores["fold_mean_accuracy"], 0.25)
        pooled = evaluate_predictions(predictions.drop(columns="fold"))
        self.assertNotIn("fold_mean_auc", pooled)
        self.assertAlmostEqual(pooled["auc"], scores["auc"])
        with self.assertRaisesRegex(ValueError, "fold"):
            evaluate_predictions(predictions.assign(fold=[1, 1, 2, None]))
