# AutoGluon vs our models (Victor)

Same data and same split as `data_preparation.ipynb`: train = 2023 + 2024 (503,585 flights), test = 2025 (226,699 flights). Metric = ROC AUC on 2025.
All models re-run on the same machine with `compare_models_victor.py` (our 5 models give exactly the same AUCs as in the notebook).

| Model | AUC 2025 | vs XGBoost | Training time |
|---|---|---|---|
| **AutoGluon (medium_quality, 10 min)** | **0.790** | **+0.005** | 10 min |
| XGBoost | 0.785 | — | 0.1 min |
| Random forest | 0.782 | -0.003 | 0.6 min |
| Gradient boosting | 0.782 | -0.004 | 1.7 min |
| Logistic regression | 0.774 | -0.011 | 0.1 min |
| Decision tree | 0.751 | -0.034 | 0.0 min |

AutoGluon best_quality (30 min, bagging + stacking): run in progress, results to be added.

Notes:
- The laptop had only ~3.6 GB of free RAM, so AutoGluon skipped its random forest / extra trees models; neural networks were not installed. It mainly used LightGBM, CatBoost and XGBoost.
- To reproduce: `run_victor.command` (macOS) creates a venv, installs AutoGluon and runs `compare_models_victor.py`; results go to `results_victor/`.
