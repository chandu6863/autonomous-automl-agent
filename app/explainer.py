"""Plain-English explanations translating ML and Agent jargon for team members & reviewers."""

from __future__ import annotations

from automl_agent.schemas import (
    ActionType,
    DatasetProfile,
    DecisionSource,
    ExperimentResult,
    ImbalanceStrategy,
    ObservationReport,
    PreprocessingStrategy,
    TaskType,
)

ACTION_INFO: dict[str, tuple[str, str]] = {
    ActionType.TRY_MODEL.value: (
        "Try a New Algorithm",
        "Tests a completely different machine learning model family to see if it fits the data better.",
    ),
    ActionType.TUNE_MODEL.value: (
        "Fine-Tune Settings",
        "Uses Optuna to automatically search better hyperparameters (knobs) for a promising model.",
    ),
    ActionType.HANDLE_IMBALANCE.value: (
        "Balance Uneven Classes",
        "Gives extra attention to rare target categories so the model stops favoring only the majority group.",
    ),
    ActionType.SIMPLIFY_MODEL.value: (
        "Simplify the Model",
        "Reduces model complexity (less memorization) when training score is much higher than test score.",
    ),
    ActionType.CHANGE_PREPROCESSING.value: (
        "Change Data Cleaning",
        "Switches how numbers are scaled (e.g., Robust scaling for extreme outliers) strictly inside each fold.",
    ),
    ActionType.STOP.value: (
        "Stop Experimenting",
        "Stops early because further trials are unlikely to improve accuracy or the budget is almost spent.",
    ),
}

MODEL_INFO: dict[str, tuple[str, str]] = {
    "logistic_regression": (
        "Logistic Regression",
        "A fast, classic linear classifier. Great first baseline and easy to interpret.",
    ),
    "knn": (
        "K-Nearest Neighbors (KNN)",
        "Predicts by looking at the most similar rows in the training data.",
    ),
    "decision_tree": (
        "Decision Tree",
        "Learns simple if/else rules. Powerful, but can memorize noise if too deep.",
    ),
    "random_forest": (
        "Random Forest",
        "Combines many decision trees voting together — usually accurate and robust.",
    ),
    "hist_gradient_boosting": (
        "Hist Gradient Boosting",
        "Fast histogram-based gradient boosting; strong accuracy on large tabular data.",
    ),
    "linear_regression": (
        "Linear Regression",
        "Fits a straight-line relationship to predict a continuous number.",
    ),
    "ridge": (
        "Ridge Regression",
        "Linear regression with gentle regularization to prevent overfitting.",
    ),
    "lasso": (
        "Lasso Regression",
        "Linear regression that can shrink unimportant features down to zero.",
    ),
    "decision_tree_regressor": (
        "Decision Tree Regressor",
        "Predicts numeric values using simple if/else splitting rules.",
    ),
    "random_forest_regressor": (
        "Random Forest Regressor",
        "Averages many decision trees to predict continuous numbers accurately.",
    ),
    "hist_gradient_boosting_regressor": (
        "Hist Gradient Boosting Regressor",
        "Fast histogram-based boosting for continuous numeric targets.",
    ),
}

PHASE_INFO: dict[str, tuple[str, str]] = {
    "IDLE": ("Waiting to Start", "Ready for you to upload a dataset and launch the agent."),
    "PERCEIVE": ("1. Looking at Your Data", "Measuring rows, columns, missing values, class balance, and potential leakage — without sending raw rows to any AI."),
    "BASELINE": ("2. Running First Try (Baseline)", "Training a simple starter model to create a benchmark score we will try to beat."),
    "REASON": ("3. Thinking About What to Do Next", "Reviewing dataset stats and past experiment scores to spot weaknesses and choose the smartest next step."),
    "PLAN": ("4. Building an Experiment Plan", "Turning the idea into a structured, safe action plan with estimated cost."),
    "VALIDATE": ("5. Safety Officer Check", "Independent rules check the plan (allowed model? valid settings? within budget? no code injection? test set locked?)."),
    "ACT": ("6. Running the Model in Python", "Training and cross-validating the approved model on your data folds."),
    "OBSERVE": ("7. Checking the Results", "Comparing the new score against the best model so far and checking for overfitting or instability."),
    "REMEMBER": ("8. Saving to Lab Notebook", "Recording the decision, safety verdict, and score inside SQLite memory so the agent never repeats failed tries."),
    "FINAL_EVALUATION": ("9. Final Exam on Unseen Data", "Unlocking the hidden TestSetVault ONCE to measure honest real-world performance of the winning model."),
    "REPORT": ("10. Writing Final Report", "Preparing downloadable reports, charts, and a safely packaged model file."),
    "COMPLETED": ("Finished!", "All steps completed cleanly and the winning model has been evaluated once on untouched test data."),
    "STOPPED": ("Stopped by User", "Stopped safely on request and wrapped up with the best model found so far."),
}

PREPROC_LABELS: dict[str, str] = {
    PreprocessingStrategy.STANDARD.value: "Standard Scaling (mean=0, std=1)",
    PreprocessingStrategy.ROBUST.value: "Robust Scaling (handles outliers)",
    PreprocessingStrategy.MINMAX.value: "Min-Max Scaling (0 to 1)",
    PreprocessingStrategy.NONE.value: "No Scaling (raw numbers)",
}

IMBALANCE_LABELS: dict[str, str] = {
    ImbalanceStrategy.NONE.value: "Standard (no rebalancing)",
    ImbalanceStrategy.CLASS_WEIGHT_BALANCED.value: "Balanced Class Weights",
    ImbalanceStrategy.RANDOM_OVERSAMPLE.value: "Oversample Rare Class (inside train folds)",
}

GLOSSARY_ITEMS: list[tuple[str, str]] = [
    ("Cross-Validation (CV Score)", "Instead of testing a model once, we split training data into 5 rotating chunks (folds) and average the score. It gives a much fairer picture of real performance."),
    ("Macro-F1 Score", "Our main score for classification (0% to 100%). It checks BOTH precision and recall equally for every class — so cheating by always guessing the big class fails."),
    ("Overfitting (Train–CV Gap)", "When a model scores 99% on data it memorized during study, but only 80% on practice tests. A big gap warns the agent to simplify the model."),
    ("Hidden Test Vault", "20% of your data is locked away like a sealed final exam paper. The agent CANNOT peek at it while choosing models — it is opened exactly ONCE at the end."),
    ("Safety Validator", "A strict rulebook written in Python that inspects every proposal before it runs. Even if an AI makes a mistake or invents an invalid model, the validator blocks it."),
    ("Real LLM vs. Fallback", "If a Gemini API key is set, Gemini suggests experiments. Without a key (or if the API fails), our transparent rule-based fallback takes over and clearly labels itself."),
    ("Model Fits", "How many times a model actually got trained. Comparing our agent vs Optuna under the same fit budget ensures a fair research test."),
    ("Safe Model (.skops)", "A safer file format than Python pickle for saving/downloading trained scikit-learn models, preventing unsafe arbitrary code loading."),
]


def friendly_action(action: ActionType | str) -> str:
    val = action.value if isinstance(action, ActionType) else str(action)
    return ACTION_INFO.get(val, (val, ""))[0]


def friendly_action_desc(action: ActionType | str) -> str:
    val = action.value if isinstance(action, ActionType) else str(action)
    return ACTION_INFO.get(val, (val, "Executes an approved ML experiment."))[1]


def friendly_model(model_name: str | None) -> str:
    if not model_name:
        return "None (Stop)"
    return MODEL_INFO.get(model_name, (model_name, ""))[0]


def friendly_model_desc(model_name: str | None) -> str:
    if not model_name:
        return "Ends the experiment loop."
    return MODEL_INFO.get(model_name, (model_name, "Allowed scikit-learn model."))[1]


def friendly_phase(phase: str) -> tuple[str, str]:
    return PHASE_INFO.get(phase, (phase, "Processing step..."))


def friendly_source_label(source: DecisionSource | str) -> tuple[str, str]:
    val = source.value if isinstance(source, DecisionSource) else str(source)
    if val == DecisionSource.LLM_GEMINI.value:
        return "AI Brain: Google Gemini", "Live structured reasoning from Gemini API"
    if val == DecisionSource.DETERMINISTIC_FALLBACK.value:
        return "Backup Rules (Not LLM)", "Transparent deterministic fallback — no Gemini API call was made"
    if val == DecisionSource.SYSTEM_BASELINE.value:
        return "Starter Baseline", "Standard fixed starting model for fair comparison"
    return "System Guard", "Automated system safety action"


def friendly_fallback_reason(reason: str | None) -> str:
    if not reason:
        return ""
    low = reason.lower()
    if "missing_api_key" in low:
        return "no API key"
    if "llm_provider_set_to_fallback" in low:
        return "backup mode selected"
    if "malformed" in low:
        return "unreadable AI reply"
    if "schema_validation" in low:
        return "invalid AI format"
    if "429" in low or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        return "rate limit / quota (429)"
    if "404" in low or "not_found" in low:
        return "model not found (404)"
    if "401" in low or "403" in low or "api_key_invalid" in low or "permission_denied" in low:
        return "invalid API key (401/403)"
    if "timeout" in low or "timed out" in low:
        return "API timeout"
    if "connection" in low or "getaddrinfo" in low or "name or service not known" in low:
        return "network offline"
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return "service busy (503)"
    if "api_error" in low:
        return "API error (see details)"
    return reason.replace("_", " ")[:40]


def is_error_fallback(reason: str | None) -> bool:
    """Return True when fallback occurred due to an API, network, or parsing error."""
    if not reason:
        return False
    low = reason.lower()
    return not (
        low.startswith("llm_provider_set_to_fallback")
        or low.startswith("missing_api_key")
    )


def format_score(score: float | None, task_type: TaskType | str = TaskType.CLASSIFICATION) -> str:
    if score is None:
        return "—"
    t = task_type.value if isinstance(task_type, TaskType) else str(task_type)
    if t == TaskType.CLASSIFICATION.value:
        return f"{score * 100:.2f}%"
    return f"{score:.4f}"


def summarize_dataset_plain_english(profile: DatasetProfile) -> str:
    task_word = (
        f"<strong>Category Prediction (Classification)</strong> with <strong>{profile.n_classes} classes</strong>"
        if profile.task_type == TaskType.CLASSIFICATION
        else "<strong>Number Prediction (Regression)</strong>"
    )
    missing_txt = (
        "no missing values"
        if profile.missing_total_cells == 0
        else f"<strong>{profile.missing_total_cells}</strong> missing cells ({profile.missing_rate_overall*100:.1f}%)"
    )
    dup_txt = (
        "no duplicate rows"
        if profile.duplicate_row_count == 0
        else f"<strong>{profile.duplicate_row_count}</strong> duplicate rows"
    )
    if profile.task_type == TaskType.CLASSIFICATION:
        imb_txt = (
            f"The target classes are <strong>imbalanced</strong> (largest class is {profile.imbalance_ratio:.1f}× bigger than smallest), so the agent will pay attention to rare classes."
            if profile.is_imbalanced and profile.imbalance_ratio
            else "The target classes are <strong>fairly balanced</strong>."
        )
    else:
        imb_txt = "Because this predicts a continuous number, the agent will track R² (higher is better) and prediction error (RMSE)."
    leak_txt = (
        f"It also spotted <strong>{len(profile.leakage_indicators)}</strong> quality/leakage warning(s) worth reviewing below."
        if profile.leakage_indicators
        else "No obvious data leakage red flags were detected."
    )
    return (
        f"Your dataset <strong>{profile.dataset_name}</strong> has <strong>{profile.n_rows:,} rows</strong> "
        f"and <strong>{profile.n_features} input features</strong> ({len(profile.numerical_features)} numeric, "
        f"{len(profile.categorical_features)} text/category). This looks like a {task_word}. "
        f"There are {missing_txt} and {dup_txt}. {imb_txt} {leak_txt}"
    )


def summarize_experiment_takeaway(
    exp: ExperimentResult,
    obs: ObservationReport,
    task_type: TaskType | str = TaskType.CLASSIFICATION,
) -> str:
    m_name = friendly_model(exp.model_name)
    score_txt = format_score(exp.cv_score, task_type)
    if exp.iteration == 0:
        return (
            f"First benchmark complete! <strong>{m_name}</strong> scored <strong>{score_txt}</strong> "
            "on practice cross-validation. This is the score the agent will now try to beat."
        )
    if obs.accepted:
        gain = f"+{obs.delta_vs_best * 100:.2f}%" if str(task_type) in ("classification", "TaskType.CLASSIFICATION") else f"+{obs.delta_vs_best:.4f}"
        return (
            f"<strong>New Best Model Kept!</strong> {m_name} achieved <strong>{score_txt}</strong> "
            f"({gain} better than the previous best), so the agent replaced the winner."
        )
    diff = f"{obs.delta_vs_best * 100:+.2f}%" if str(task_type) in ("classification", "TaskType.CLASSIFICATION") else f"{obs.delta_vs_best:+.4f}"
    return (
        f"<strong>Not Kept (Previous Best Still Wins).</strong> {m_name} scored <strong>{score_txt}</strong> "
        f"({diff} vs. incumbent best), which did not beat our minimum improvement rule."
    )
