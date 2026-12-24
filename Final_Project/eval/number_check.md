# 报告数字保真抽查记录（Number Fidelity Check）

- **核验时间**：2026-12-21 19:17:20
- **运行模式**：离线无 Key 降级模式（RESEARCH_OFFLINE=1）
- **抽查指标总数**：80 项（任务书要求 ≥ 5 项）
- **正文原样命中数**：80 / 80（保真率 **100.00%**）

> 说明：系统采用「本地工具计算 + 本地程序直接填表（`orchestration/report_tables.py`）」架构，所有核心数字与涨跌方向均绑定底层复核产物，严禁大模型改写或编造数值。

| 用例 | 调用工具 | 指标键名 | 底层原始值 | 报告标准展示值 | 正文核验结果 | 是否保真 |
| --- | --- | --- | ---: | ---: | --- | :---: |
| E01 | `analyze_stock` | `total_return` | -0.14226 | -14.23% | -14.23% | ✅ 通过 |
| E01 | `analyze_stock` | `ann_vol` | 0.228912 | 22.89% | 22.89% | ✅ 通过 |
| E01 | `analyze_stock` | `max_drawdown` | -0.272812 | -27.28% | -27.28% | ✅ 通过 |
| E01 | `analyze_stock` | `n_days` | 485 | 485 | 485 | ✅ 通过 |
| E01 | `analyze_stock` | `cagr` | -0.0766371 | -7.66% | -7.66% | ✅ 通过 |
| E02 | `backtest_strategy` | `annual_return` | -0.0732518 | -7.33% | -7.33% | ✅ 通过 |
| E02 | `backtest_strategy` | `sharpe` | -0.6938 | -0.6938 | -0.6938 | ✅ 通过 |
| E02 | `backtest_strategy` | `max_drawdown` | -0.184023 | -18.40% | -18.40% | ✅ 通过 |
| E02 | `backtest_strategy` | `cost_total` | 0.01 | 1.00% | 1.00% | ✅ 通过 |
| E02 | `backtest_strategy` | `turnover_total` | 10 | 10.0000 | 10.0000 | ✅ 通过 |
| E02 | `backtest_strategy` | `n_days` | 485 | 485 | 485 | ✅ 通过 |
| E02 | `backtest_strategy` | `total_return` | -0.136197 | -13.62% | -13.62% | ✅ 通过 |
| E02 | `transaction_cost_test` | `comparison_n` | 3 | 3 | 3 | ✅ 通过 |
| E02 | `transaction_cost_test` | `comparison_min_return` | -0.153384 | -15.34% | -15.34% | ✅ 通过 |
| E02 | `transaction_cost_test` | `comparison_max_return` | -0.136197 | -13.62% | -13.62% | ✅ 通过 |
| E03 | `compare_strategies` | `comparison_n` | 2 | 2 | 2 | ✅ 通过 |
| E03 | `compare_strategies` | `comparison_min_return` | -0.00747205 | -0.75% | -0.75% | ✅ 通过 |
| E03 | `compare_strategies` | `comparison_max_return` | 0.196734 | 19.67% | 19.67% | ✅ 通过 |
| E03 | `parameter_sensitivity` | `comparison_n` | 2 | 2 | 2 | ✅ 通过 |
| E03 | `parameter_sensitivity` | `best_is_sharpe` | 0.530662 | 0.5307 | 0.5307 | ✅ 通过 |
| E03 | `parameter_sensitivity` | `best_is_oos_sharpe` | 0.48245 | 0.4825 | 0.4825 | ✅ 通过 |
| E03 | `parameter_sensitivity` | `comparison_min_return` | -0.00747205 | -0.75% | -0.75% | ✅ 通过 |
| E03 | `parameter_sensitivity` | `comparison_max_return` | 0.196734 | 19.67% | 19.67% | ✅ 通过 |
| E04 | `train_predictor` | `auc` | 0.500463 | 0.5005 | 0.5005 | ✅ 通过 |
| E04 | `train_predictor` | `f1` | 0.549618 | 0.5496 | 0.5496 | ✅ 通过 |
| E04 | `train_predictor` | `accuracy` | 0.510373 | 51.04% | 51.04% | ✅ 通过 |
| E04 | `train_predictor` | `n_folds` | 5 | 5 | 5 | ✅ 通过 |
| E04 | `train_predictor` | `baseline_f1` | 0.411552 | 0.4116 | 0.4116 | ✅ 通过 |
| E04 | `train_predictor` | `baseline_accuracy` | 0.492739 | 49.27% | 49.27% | ✅ 通过 |
| E04 | `evaluate_predictor` | `auc` | 0.500463 | 0.5005 | 0.5005 | ✅ 通过 |
| E04 | `evaluate_predictor` | `f1` | 0.549618 | 0.5496 | 0.5496 | ✅ 通过 |
| E04 | `evaluate_predictor` | `accuracy` | 0.510373 | 51.04% | 51.04% | ✅ 通过 |
| E04 | `evaluate_predictor` | `n_folds` | 5 | 5 | 5 | ✅ 通过 |
| E04 | `evaluate_predictor` | `baseline_f1` | 0.411552 | 0.4116 | 0.4116 | ✅ 通过 |
| E04 | `evaluate_predictor` | `baseline_accuracy` | 0.492739 | 49.27% | 49.27% | ✅ 通过 |
| E05 | `compare_tree_models` | `random_forest_auc` | 0.509837 | 0.5098 | 0.5098 | ✅ 通过 |
| E05 | `compare_tree_models` | `gbdt_auc` | 0.493934 | 0.4939 | 0.4939 | ✅ 通过 |
| E05 | `compare_tree_models` | `n_samples` | 1207 | 1207 | 1207 | ✅ 通过 |
| E05 | `compare_tree_models` | `n_folds` | 5 | 5 | 5 | ✅ 通过 |
| E05 | `tree_probability_calibration` | `calibrated_brier` | 0.255101 | 0.2551 | 0.2551 | ✅ 通过 |
| E05 | `tree_probability_calibration` | `calibrated_ece` | 0.0710566 | 0.0711 | 0.0711 | ✅ 通过 |
| E05 | `tree_probability_calibration` | `n_samples` | 1207 | 1207 | 1207 | ✅ 通过 |
| E05 | `tree_probability_calibration` | `n_folds` | 5 | 5 | 5 | ✅ 通过 |
| E06 | `event_study` | `n_events` | 278 | 278 | 278 | ✅ 通过 |
| E06 | `event_study` | `event_day_ar` | -0.0694604 | -6.95% | -6.95% | ✅ 通过 |
| E06 | `event_study` | `mean_car` | -0.251772 | -25.18% | -25.18% | ✅ 通过 |
| E06 | `event_study` | `n_candidates` | 283 | 283 | 283 | ✅ 通过 |
| E06 | `event_study` | `n_symbols` | 276 | 276 | 276 | ✅ 通过 |
| E07 | `detect_events` | `n_eligible` | 276 | 276 | 276 | ✅ 通过 |
| E07 | `detect_events` | `n_events` | 60 | 60 | 60 | ✅ 通过 |
| E07 | `get_event_features` | `n_events` | 60 | 60 | 60 | ✅ 通过 |
| E07 | `get_event_features` | `n_candidate_controls` | 11032 | 11032 | 11032 | ✅ 通过 |
| E07 | `match_controls` | `n_matched` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `match_controls` | `match_rate` | 0.716667 | 71.67% | 71.67% | ✅ 通过 |
| E07 | `match_controls` | `n_events` | 60 | 60 | 60 | ✅ 通过 |
| E07 | `match_controls` | `n_controls` | 81 | 81 | 81 | ✅ 通过 |
| E07 | `matched_event_study` | `mean_car` | -0.342217 | -34.22% | -34.22% | ✅ 通过 |
| E07 | `matched_event_study` | `n_candidates` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `matched_event_study` | `n_events` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `summarize_event_windows` | `n_candidates` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `summarize_event_windows` | `n_events` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `estimate_matched_did` | `did` | -0.0231236 | -2.31% | -2.31% | ✅ 通过 |
| E07 | `estimate_matched_did` | `cluster_se` | 0.00570991 | 0.57% | 0.57% | ✅ 通过 |
| E07 | `estimate_matched_did` | `n_obs` | 2728 | 2728 | 2728 | ✅ 通过 |
| E07 | `estimate_matched_did` | `n_symbols` | 43 | 43 | 43 | ✅ 通过 |
| E07 | `estimate_matched_did` | `missing_rows` | 0 | 0 | 0 | ✅ 通过 |
| E08 | `evaluate_allocation` | `min_variance_total_return` | 0.298271 | 29.83% | 29.83% | ✅ 通过 |
| E08 | `evaluate_allocation` | `equal_weight_total_return` | 0.418112 | 41.81% | 41.81% | ✅ 通过 |
| E08 | `evaluate_allocation` | `max_weight` | 0.4 | 40.00% | 40.00% | ✅ 通过 |
| E08 | `evaluate_allocation` | `train_days` | 359 | 359 | 359 | ✅ 通过 |
| E08 | `evaluate_allocation` | `oos_days` | 368 | 368 | 368 | ✅ 通过 |
| E09 | `diagnose_time_series` | `600519.SH_return_adf_p` | 0 | 0.0000 | 0.0000 | ✅ 通过 |
| E09 | `diagnose_time_series` | `600519.SH_arch_lm_p` | 3.39366e-10 | 3.394e-10 | 3.394e-10 | ✅ 通过 |
| E09 | `diagnose_time_series` | `n_symbols` | 1 | 1 | 1 | ✅ 通过 |
| E09 | `diagnose_time_series` | `train_days` | 727 | 727 | 727 | ✅ 通过 |
| E09 | `forecast_volatility` | `garch_qlike` | -7.70326 | -7.7033 | -7.7033 | ✅ 通过 |
| E09 | `forecast_volatility` | `ewma_qlike` | -7.71737 | -7.7174 | -7.7174 | ✅ 通过 |
| E09 | `forecast_volatility` | `garch_breach_rate` | 0.0371134 | 3.71% | 3.71% | ✅ 通过 |
| E09 | `forecast_volatility` | `oos_days` | 485 | 485 | 485 | ✅ 通过 |
| E09 | `forecast_volatility` | `window` | 504 | 504 | 504 | ✅ 通过 |
