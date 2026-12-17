"""Offline checks of the same tree studies that are exposed through the registry."""

import unittest

import numpy as np
import pandas as pd

from financial_core.prediction import predict
from notebooks.offline import Study, etf_prices


class TreeStudyTests(unittest.TestCase):
    """Use the frozen ETF snapshot. No database, network or API key is required."""

    def setUp(self) -> None:
        """Reserve the first 250 sessions strictly for feature warmup and training."""
        self.prices = etf_prices().head(420).copy()
        self.prices["is_evaluation"] = self.prices.index >= 250
        self.lab = Study(self.prices)
        self.settings = {"dataset_id": "prices", "n_estimators": 5, "horizon": 5}


    def test_forecasts_and_historical_control(self) -> None:
        """Check the four classifiers against the existing linear benchmark and labels."""
        result = self.lab.run("compare_tree_models", **self.settings)
        forecasts = self.lab.table(result, "tree_predictions")
        folds = self.lab.table(result, "tree_folds")
        self.assertTrue((folds.train_label_end < folds.test_start_date).all())
        self.assertTrue(forecasts.groupby("date").model.nunique().eq(4).all())
        self.assertFalse(forecasts.duplicated(["date", "model"]).any())
        self.assertEqual(result.metrics["n_samples"], 165)
        self.assertTrue(self.lab.image(result, "tree_plot").startswith(b"\x89PNG"))

        calendar = self.prices.set_index("date").adj_close
        label_dates = calendar.index.to_series().shift(-5)
        outcomes = calendar.shift(-5).gt(calendar).astype(int)
        self.assertTrue(forecasts.date.map(label_dates).eq(forecasts.label_date).all())
        self.assertTrue(forecasts.date.map(outcomes).eq(forecasts.y_true).all())

        # First twenty days have incomplete features. Future labels cannot set the base rate.
        for fold in folds.loc[folds.model.eq("logistic")].itertuples():
            eligible = label_dates.lt(fold.test_start_date)
            rate = outcomes[eligible].iloc[20:].mean()
            block = forecasts.loc[forecasts.fold.eq(fold.fold)]
            self.assertTrue(block.baseline_proba.eq(rate).all())

        dates = self.prices.date.dt.strftime("%Y-%m-%d")
        original = predict(self.prices, dates.iloc[250], dates.iloc[-1])
        linear = forecasts.loc[forecasts.model.eq("logistic")]
        np.testing.assert_allclose(linear.proba_up, original["predictions"].proba_up)


    def test_future_prices_cannot_change_past_forecasts(self) -> None:
        """Changing unobserved outcomes preserves predictions and training rates."""
        modified = self.prices.copy()
        modified.loc[260:, "adj_close"] *= 1.5
        other = Study(modified)
        histories = []
        for lab in (self.lab, other):
            result = lab.run("tree_probability_calibration", **self.settings)
            rows = lab.table(result, "tree_predictions")
            prior = rows.loc[rows.date < modified.date.iloc[260]]
            histories.append(prior[["model", "date", "proba_up", "baseline_proba"]])
        self.assertEqual(len(histories[0]), 30)
        pd.testing.assert_frame_equal(*histories)


    def test_calibration_purges_both_boundaries(self) -> None:
        """Audit reserved labels, Brier scores and count-weighted calibration errors."""
        result = self.lab.run("tree_probability_calibration", **self.settings)
        folds = self.lab.table(result, "tree_folds")
        self.assertTrue((folds.fit_label_end < folds.calibration_start).all())
        self.assertTrue((folds.calibration_label_end < folds.test_start_date).all())
        self.assertTrue(folds.n_calibration.eq(100).all())
        self.assertTrue((folds.n_train - folds.n_fit - folds.n_calibration).eq(5).all())

        bins = self.lab.table(result, "calibration_bins")
        forecasts = self.lab.table(result, "tree_predictions")
        for model, rows in forecasts.groupby("model"):
            loss = (rows.y_true - rows.proba_up).pow(2).mean()
            self.assertAlmostEqual(loss, result.metrics[f"{model}_brier"])
            subset = bins.loc[bins.model.eq(model)]
            gap = (subset.mean_probability - subset.up_rate).abs()
            self.assertEqual(subset["count"].sum(), len(rows))
            ece = np.average(gap, weights=subset["count"])
            self.assertAlmostEqual(ece, result.metrics[f"{model}_ece"])


    def test_grouped_ablation_refits_common_dates(self) -> None:
        """Ablations keep the full control, forecast dates and paired loss definition."""
        control = self.lab.run("compare_tree_models", models=["gbdt"], **self.settings)
        result = self.lab.run("tree_feature_ablation", model="gbdt", **self.settings)
        paired = self.lab.table(result, "tree_predictions")
        subset = self.lab.table(control, "tree_predictions")
        self.assertEqual(subset.model.unique().tolist(), ["gbdt"])
        self.assertTrue(paired.groupby("date").model.nunique().eq(4).all())
        np.testing.assert_allclose(subset.proba_up, paired.loc[paired.model.eq("full"), "proba_up"])

        rows = self.lab.table(result, "tree_folds")
        loss = rows.pivot(index="fold", columns="model", values="brier")
        for group in ["trend", "volume", "volatility"]:
            key = f"without_{group}"
            self.assertEqual(
                int(loss[key].gt(loss.full).sum()),
                result.metrics[f"{key}_worse_folds"],
            )
            delta = result.metrics[f"{key}_brier"] - control.metrics["gbdt_brier"]
            self.assertAlmostEqual(delta, result.metrics[f"{key}_delta_brier"])


    def test_single_class_and_probability_endpoint(self) -> None:
        """A monotonically rising history has zero loss and undefined ROC AUC."""
        lab = Study(self.prices.assign(adj_close=np.arange(len(self.prices)) + 1.0))
        result = lab.run("tree_probability_calibration", model="gbdt", **self.settings)
        self.assertIsNone(result.metrics["calibrated_auc"])
        self.assertIsNone(result.metrics["calibrated_fold_mean_auc"])
        self.assertEqual(result.metrics["calibrated_ece"], 0.0)
        self.assertEqual(result.metrics["raw_brier"], 0.0)
        self.assertTrue(lab.table(result, "calibration_bins")["bin"].eq(9).all())
        self.assertTrue(any("单类别" in warning for warning in result.warnings))


    def test_bad_model_or_sample_is_rejected(self) -> None:
        """Reject unsupported estimators, duplicates, insufficient history and panels."""
        for names in ([], ["knn"], ["gbdt", "gbdt"]):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "models"):
                self.lab.run("compare_tree_models", models=names, **self.settings)
        with self.assertRaisesRegex(ValueError, "样本"):
            self.lab.run("tree_probability_calibration", calibration_size=500, **self.settings)
        panel = pd.concat([self.prices, self.prices.assign(symbol="600519.SH")])
        with self.assertRaisesRegex(ValueError, "单只股票"):
            Study(panel).run("compare_tree_models", **self.settings)
