# Experimental Results

> **Run Transparency Note:** IMPORTANT: No GEMINI_API_KEY was configured during this benchmark run. Proposed Agent results reflect its transparent DETERMINISTIC FALLBACK policy (NOT live LLM reasoning). Re-run with GEMINI_API_KEY set to measure live LLM-guided performance.

**Protocol:** `5`-fold stratified CV | Fit budget: `45` | Wall-clock budget: `120s` | Seeds: `[42, 7, 123]` | Primary metric: `f1_macro`

## Aggregated Comparison (Mean ± Std)

| Dataset | Method | Seeds | Best CV F1 | Final Test F1 | Test Acc | Mean Fits | Mean Runtime (s) | LLM Calls | Fallback Calls | Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `breast_cancer_wisconsin` | Baseline ML (LogReg) | 3 | 0.9803±0.0040 | 0.9718±0.0076 | 0.9737 | 6.0 | 0.16 | 0.0 | 0.0 | `fixed_baseline` |
| `breast_cancer_wisconsin` | Optuna-Only | 3 | 0.9684±0.0060 | 0.9654±0.0041 | 0.9678 | 41.0 | 2.93 | 0.0 | 0.0 | `optuna_tpe` |
| `breast_cancer_wisconsin` | Proposed Agent (Fallback Mode) | 3 | 0.9810±0.0038 | 0.9687±0.0088 | 0.9708 | 36.0 | 1.83 | 0.0 | 5.3 | `deterministic_fallback` |
| `wine` | Baseline ML (LogReg) | 3 | 0.9744±0.0064 | 0.9809±0.0135 | 0.9815 | 6.0 | 0.13 | 0.0 | 0.0 | `fixed_baseline` |
| `wine` | Optuna-Only | 3 | 0.9792±0.0054 | 0.9809±0.0135 | 0.9815 | 41.0 | 2.23 | 0.0 | 0.0 | `optuna_tpe` |
| `wine` | Proposed Agent (Fallback Mode) | 3 | 0.9817±0.0026 | 0.9809±0.0135 | 0.9815 | 40.0 | 1.64 | 0.0 | 4.3 | `deterministic_fallback` |
| `adult_income` | Baseline ML (LogReg) | 3 | 0.7728±0.0081 | 0.7533±0.0227 | 0.8333 | 6.0 | 0.36 | 0.0 | 0.0 | `fixed_baseline` |
| `adult_income` | Optuna-Only | 3 | 0.7667±0.0068 | 0.7473±0.0288 | 0.8093 | 41.0 | 9.66 | 0.0 | 0.0 | `optuna_tpe` |
| `adult_income` | Proposed Agent (Fallback Mode) | 3 | 0.7760±0.0038 | 0.7427±0.0080 | 0.8260 | 38.0 | 3.97 | 0.0 | 5.7 | `deterministic_fallback` |

## Honest Interpretation

1. All methods shared identical train/test splits, fixed CV folds, leak-free preprocessing, and single untouched final test evaluation (`TestSetVault`).
2. Notice that the **deterministic fallback** mode evaluates the agent's closed-loop architecture (perception → heuristic reasoning → planning → rule-based validation → Optuna/sklearn tools → observation → SQLite memory) independently of LLM API latency.
3. When evaluating the core research question (*LLM-guided vs Optuna*), researchers must run `python scripts/run_benchmarks.py` with `GEMINI_API_KEY` configured so live LLM calls and API latency are directly included in the wall-clock comparison.
4. On small well-separated datasets such as Breast Cancer Wisconsin and Wine, fixed `LogisticRegression` and `Optuna-only` are already strong baselines; we report exact numbers without claiming unproven superiority.
