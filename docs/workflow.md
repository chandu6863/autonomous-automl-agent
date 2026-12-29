# Closed-Loop Agent Workflow

## Autonomous Lifecycle

```mermaid
flowchart LR
    Start(["CSV + Target"]) --> Perceive["PERCEIVE\nProfile dataset"]
    Perceive --> Baseline["BASELINE\nRun fixed baseline on CV"]
    Baseline --> Check{"Budget / Stop\nCondition?"}
    Check -- "No" --> Recall["Recall History\nfrom SQLite Memory"]
    Recall --> Reason["REASON\nGemini LLM or\nTransparent Fallback"]
    Reason --> Plan["PLAN\nBuild ExperimentPlan"]
    Plan --> Validate{"VALIDATE\nDeterministic\nSafety Rules"}
    Validate -- "Rejected" --> LogRej["Log Rejection &\nFeed Back"]
    LogRej --> Check
    Validate -- "Approved" --> IsStop{"Action ==\nSTOP?"}
    IsStop -- "Yes" --> Unlock
    IsStop -- "No" --> Act["ACT\nRun Approved Tool\n(sklearn / Optuna)"]
    Act --> Observe["OBSERVE\nMetrics, Hypotheses,\nAccept / Reject"]
    Observe --> Remember["REMEMBER\nPersist to SQLite"]
    Remember --> Check
    Check -- "Yes" --> Unlock["FINAL_EVALUATION\nUnlock TestSetVault ONCE"]
    Unlock --> Report["REPORT\nMarkdown, JSON, CSV,\nSafe .skops Artifact"]
```

## Action Space (Strictly Bounded)

1. `TRY_MODEL` — Evaluate an untried model family from the task-specific allow-list.
2. `TUNE_MODEL` — Run bounded Optuna TPE tuning on fixed CV folds (`n_trials` constrained by remaining fit budget).
3. `HANDLE_IMBALANCE` — Apply fold-safe imbalance handling (`class_weight_balanced` or `random_oversample`, classification only).
4. `SIMPLIFY_MODEL` — Reduce model complexity when evidence suggests overfitting (high train–CV gap).
5. `CHANGE_PREPROCESSING` — Switch numeric scaler (`standard`, `robust`, `minmax`, `none`) strictly inside training folds.
6. `STOP` — Terminate experimentation cleanly with recorded justification.
