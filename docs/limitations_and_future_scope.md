# Limitations and Future Scope

## Current Limitations

1. **LLM API Availability & Latency:** Live LLM-guided reasoning requires a valid `GEMINI_API_KEY` and outbound network access. API latency counts directly against wall-clock budgets, which can handicap LLM-guided loops on very fast small datasets.
2. **Tabular Model Scope:** The initial allow-list focuses on interpretable classical scikit-learn models (`LogisticRegression`, `KNN`, `DecisionTree`, `RandomForest` and regression equivalents) to keep academic evaluation clear and reproducible. Gradient boosting libraries (`XGBoost`, `LightGBM`, `CatBoost`) are not yet registered.
3. **Diagnostic Hypotheses:** Overfitting, underfitting, and imbalance diagnostics rely on metric thresholds (e.g., train–CV gap) and are explicitly framed as hypotheses rather than causal proofs.
4. **Privacy Guarantees:** Data minimization strips raw dataset rows and secret keys in application code; this is a practical engineering control, **not** a formal cryptographic or zero-knowledge privacy proof.
5. **Single-Process SQLite Memory:** SQLite is ideal for single-user academic evaluation and reproducibility, not distributed multi-tenant workloads.
6. **Dataset Scale:** Very large datasets (>100k rows) will benefit from asynchronous workers, subsampling strategies, or incremental learners.

## Future Scope

- Run multi-seed live **Gemini API** benchmarks across larger mixed-type OpenML tabular benchmarks (e.g., Adult Income, Credit-G, Telco Churn) and compare against FLAML / auto-sklearn under strict wall-clock parity.
- Extend the allow-listed model registry with `HistGradientBoostingClassifier`, `ExtraTrees`, and `SVM` while keeping validator parameter bounds strict.
- Add controlled feature-selection and missing-value imputation strategy actions (strictly fold-safe) to the restricted action space.
- Support optional multi-objective optimization (balancing Macro-F1, inference latency, and model complexity).
- Add explainability reporting (fold-averaged permutation importance or SHAP summaries) using aggregate feature importance values safe for LLM reasoning.
- Add containerized deployment (`Dockerfile`) and automated CI (`pytest` + lint checks).
