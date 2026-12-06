# AutoGluon vs our models (Victor)

Same data and same split as `data_preparation.ipynb`: train = 2023 + 2024 (503,585 flights), test = 2025 (226,699 flights). Metric = ROC AUC on 2025.
All models re-run on the same machine with `compare_models_victor.py` (our 5 models give exactly the same AUCs as in the notebook).

| Model | AUC 2025 | vs XGBoost (95% CI, paired bootstrap) | Share late in top 10% flagged | Training time |
|---|---|---|---|---|
| **AutoGluon best_quality (30 min)** | **0.790** | **+0.005 [+0.005, +0.006]** | 78.3% | 30 min (+ slow prediction) |
| **AutoGluon medium_quality (10 min)** | **0.790** | **+0.005 [+0.004, +0.006]** | 78.3% | 10 min |
| XGBoost | 0.785 | — | 77.5% | 0.1 min |
| Random forest | 0.782 | -0.003 | 76.7% | 0.6 min |
| Gradient boosting | 0.782 | -0.003 | 77.1% | 1.7 min |
| Logistic regression | 0.774 | -0.011 | 75.6% | 0.1 min |
| Decision tree | 0.751 | -0.034 | 72.0% | 0.0 min |

**Verdict:** AutoGluon is better than XGBoost and the gain is statistically real (the 95% interval does not include 0), but it is small: +0.005 AUC, and +0.9 pt of late flights among the 10% flagged. best_quality brings nothing over medium_quality. The best single AutoGluon model is LightGBM (AUC 0.7905), so most of the gain comes from LightGBM + native handling of categories, not from stacking.

Most important variables (AutoGluon, permutation): prev_flight_late >> dep_hour > leg_of_day > origin_recent_late > dest_recent_late > Origin > Dest; weather comes far behind. Details in `results_victor/`.

Notes:
- The laptop had only ~3.6 GB of free RAM, so AutoGluon skipped its random forest / extra trees models; neural networks were not installed. It mainly used LightGBM, CatBoost and XGBoost.
- To reproduce: `run_victor.command` (macOS) creates a venv, installs AutoGluon and runs `compare_models_victor.py`; results go to `results_victor/`.
