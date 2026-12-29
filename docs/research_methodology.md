# Research Methodology

## Research Question

> *"Can an LLM-guided autonomous AutoML Agent select experiments more effectively than conventional optimization approaches under comparable computational budgets?"*

## Experimental Protocol

### Compared Methods

1. **Baseline ML (`LogisticRegression`):** Fixed default configuration inside a leak-free `ColumnTransformer + Pipeline`.
2. **Optuna-Only:** Tree-structured Parzen Estimator (TPE) searching jointly over model family, preprocessing scaler, imbalance strategy (when imbalanced), and hyperparameters under the exact same CV folds and budget caps.
3. **Proposed Autonomous Agent:** Closed-loop agent combining dataset perception, structured reasoning (Google Gemini API when `GEMINI_API_KEY` is provided, or explicitly logged deterministic fallback), planning, deterministic rule validation, tool execution, evidence-based observation, and SQLite experiment memory.

### Controlled Fairness Variables

- **Identical Train/Test Split:** Stratified 80/20 split using the same random seed per trial.
- **Identical Cross-Validation Folds:** Fixed 5-fold stratified CV inside `X_train_val`.
- **Identical Preprocessing Policy:** Median/most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` + scaler fitted strictly inside each training fold.
- **Identical Test-Set Lock:** `TestSetVault` evaluated exactly once after optimization finishes.
- **Matched Budgets:** Both methods capped by identical `max_model_fits` and `max_wall_clock_seconds` (including LLM API latency when Gemini is active).

### Datasets

- **Breast Cancer Wisconsin** (`sklearn.datasets.load_breast_cancer`) — binary classification.
- **Wine** (`sklearn.datasets.load_wine`) — 3-class classification.
- **Adult Income** (`OpenML adult v2`, deterministically stratified subsample) — mixed numerical/categorical imbalanced binary classification.

### Recorded Metrics

- Best Cross-Validation Macro-F1 (mean ± std across seeds)
- Final Untouched Test Macro-F1 and Accuracy
- Number of experiments executed
- Number of model fits consumed
- Total wall-clock runtime (seconds), including LLM latency
- LLM calls vs. deterministic fallback calls
- Invalid/rejected actions caught by the deterministic validator
- Repeated plans prevented
- Validation improvement over baseline

### Scientific Integrity Policy

- Zero fabricated metrics or synthetic substitutions under real dataset names.
- Transparent reporting when no Gemini API key is configured (runs are explicitly tagged `deterministic_fallback`).
- If Optuna-only outperforms or matches the Proposed Agent on a dataset, that outcome is reported directly with analysis of why.
