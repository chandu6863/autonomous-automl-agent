"""Allowed model registry, strict parameter bounds, Optuna spaces, and simplification presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import optuna
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from automl_agent.schemas import ImbalanceStrategy, TaskType

LARGE_DATASET_KNN_ROW_LIMIT = 25_000


@dataclass(frozen=True)
class ParamSpec:
    param_type: str  # "int", "float", "str", "bool"
    min_value: float | None = None
    max_value: float | None = None
    choices: tuple[Any, ...] | None = None
    allow_none: bool = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    task_type: TaskType
    supports_class_weight: bool
    default_params: dict[str, Any]
    simplified_params: dict[str, Any]
    param_specs: dict[str, ParamSpec] = field(default_factory=dict)
    relative_cost: int = 1


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # ---------------- Classification ----------------
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        display_name="Logistic Regression",
        task_type=TaskType.CLASSIFICATION,
        supports_class_weight=True,
        default_params={"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        simplified_params={"C": 0.1, "max_iter": 1000, "solver": "lbfgs"},
        param_specs={
            "C": ParamSpec("float", min_value=1e-4, max_value=100.0),
            "max_iter": ParamSpec("int", min_value=100, max_value=5000),
            "solver": ParamSpec("str", choices=("lbfgs", "liblinear", "saga")),
            "class_weight": ParamSpec("str", choices=("balanced",), allow_none=True),
        },
        relative_cost=1,
    ),
    "knn": ModelSpec(
        name="knn",
        display_name="K-Nearest Neighbors",
        task_type=TaskType.CLASSIFICATION,
        supports_class_weight=False,
        default_params={"n_neighbors": 5, "weights": "uniform", "p": 2},
        simplified_params={"n_neighbors": 15, "weights": "uniform", "p": 2},
        param_specs={
            "n_neighbors": ParamSpec("int", min_value=1, max_value=50),
            "weights": ParamSpec("str", choices=("uniform", "distance")),
            "p": ParamSpec("int", min_value=1, max_value=2),
        },
        relative_cost=1,
    ),
    "decision_tree": ModelSpec(
        name="decision_tree",
        display_name="Decision Tree",
        task_type=TaskType.CLASSIFICATION,
        supports_class_weight=True,
        default_params={"max_depth": 8, "min_samples_split": 2, "min_samples_leaf": 1},
        simplified_params={"max_depth": 3, "min_samples_split": 10, "min_samples_leaf": 5},
        param_specs={
            "max_depth": ParamSpec("int", min_value=1, max_value=30, allow_none=True),
            "min_samples_split": ParamSpec("int", min_value=2, max_value=50),
            "min_samples_leaf": ParamSpec("int", min_value=1, max_value=30),
            "criterion": ParamSpec("str", choices=("gini", "entropy", "log_loss")),
            "class_weight": ParamSpec("str", choices=("balanced",), allow_none=True),
        },
        relative_cost=1,
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        display_name="Random Forest",
        task_type=TaskType.CLASSIFICATION,
        supports_class_weight=True,
        default_params={
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
        },
        simplified_params={
            "n_estimators": 80,
            "max_depth": 6,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
        },
        param_specs={
            "n_estimators": ParamSpec("int", min_value=10, max_value=300),
            "max_depth": ParamSpec("int", min_value=2, max_value=30, allow_none=True),
            "min_samples_split": ParamSpec("int", min_value=2, max_value=40),
            "min_samples_leaf": ParamSpec("int", min_value=1, max_value=25),
            "max_features": ParamSpec("str", choices=("sqrt", "log2"), allow_none=True),
            "class_weight": ParamSpec(
                "str", choices=("balanced", "balanced_subsample"), allow_none=True
            ),
        },
        relative_cost=3,
    ),
    "hist_gradient_boosting": ModelSpec(
        name="hist_gradient_boosting",
        display_name="Hist Gradient Boosting",
        task_type=TaskType.CLASSIFICATION,
        supports_class_weight=True,
        default_params={
            "learning_rate": 0.08,
            "max_iter": 150,
            "max_depth": 8,
            "min_samples_leaf": 20,
            "l2_regularization": 0.1,
        },
        simplified_params={
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_depth": 4,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
        },
        param_specs={
            "learning_rate": ParamSpec("float", min_value=0.005, max_value=0.5),
            "max_iter": ParamSpec("int", min_value=30, max_value=500),
            "max_depth": ParamSpec("int", min_value=2, max_value=20, allow_none=True),
            "min_samples_leaf": ParamSpec("int", min_value=5, max_value=100),
            "l2_regularization": ParamSpec("float", min_value=0.0, max_value=50.0),
            "class_weight": ParamSpec("str", choices=("balanced",), allow_none=True),
        },
        relative_cost=2,
    ),
    # ---------------- Regression ----------------
    "linear_regression": ModelSpec(
        name="linear_regression",
        display_name="Linear Regression",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={},
        simplified_params={},
        param_specs={},
        relative_cost=1,
    ),
    "ridge": ModelSpec(
        name="ridge",
        display_name="Ridge Regression",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={"alpha": 1.0},
        simplified_params={"alpha": 10.0},
        param_specs={
            "alpha": ParamSpec("float", min_value=1e-4, max_value=1000.0),
        },
        relative_cost=1,
    ),
    "lasso": ModelSpec(
        name="lasso",
        display_name="Lasso Regression",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={"alpha": 0.1, "max_iter": 3000},
        simplified_params={"alpha": 1.0, "max_iter": 3000},
        param_specs={
            "alpha": ParamSpec("float", min_value=1e-4, max_value=100.0),
            "max_iter": ParamSpec("int", min_value=500, max_value=10000),
        },
        relative_cost=1,
    ),
    "decision_tree_regressor": ModelSpec(
        name="decision_tree_regressor",
        display_name="Decision Tree Regressor",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={"max_depth": 8, "min_samples_split": 2, "min_samples_leaf": 1},
        simplified_params={"max_depth": 3, "min_samples_split": 10, "min_samples_leaf": 5},
        param_specs={
            "max_depth": ParamSpec("int", min_value=1, max_value=30, allow_none=True),
            "min_samples_split": ParamSpec("int", min_value=2, max_value=50),
            "min_samples_leaf": ParamSpec("int", min_value=1, max_value=30),
        },
        relative_cost=1,
    ),
    "random_forest_regressor": ModelSpec(
        name="random_forest_regressor",
        display_name="Random Forest Regressor",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
        },
        simplified_params={
            "n_estimators": 80,
            "max_depth": 6,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
        },
        param_specs={
            "n_estimators": ParamSpec("int", min_value=10, max_value=300),
            "max_depth": ParamSpec("int", min_value=2, max_value=30, allow_none=True),
            "min_samples_split": ParamSpec("int", min_value=2, max_value=40),
            "min_samples_leaf": ParamSpec("int", min_value=1, max_value=25),
            "max_features": ParamSpec("str", choices=("sqrt", "log2"), allow_none=True),
        },
        relative_cost=3,
    ),
    "hist_gradient_boosting_regressor": ModelSpec(
        name="hist_gradient_boosting_regressor",
        display_name="Hist Gradient Boosting Regressor",
        task_type=TaskType.REGRESSION,
        supports_class_weight=False,
        default_params={
            "learning_rate": 0.08,
            "max_iter": 150,
            "max_depth": 8,
            "min_samples_leaf": 20,
            "l2_regularization": 0.1,
        },
        simplified_params={
            "learning_rate": 0.05,
            "max_iter": 100,
            "max_depth": 4,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
        },
        param_specs={
            "learning_rate": ParamSpec("float", min_value=0.005, max_value=0.5),
            "max_iter": ParamSpec("int", min_value=30, max_value=500),
            "max_depth": ParamSpec("int", min_value=2, max_value=20, allow_none=True),
            "min_samples_leaf": ParamSpec("int", min_value=5, max_value=100),
            "l2_regularization": ParamSpec("float", min_value=0.0, max_value=50.0),
        },
        relative_cost=2,
    ),
}


def get_allowed_models(task_type: TaskType, n_rows: int | None = None) -> list[str]:
    models = [
        name for name, spec in MODEL_REGISTRY.items() if spec.task_type == task_type
    ]
    if n_rows is not None and n_rows > LARGE_DATASET_KNN_ROW_LIMIT:
        models = [m for m in models if m != "knn"]
    return models


def get_baseline_model_name(task_type: TaskType) -> str:
    return (
        "logistic_regression"
        if task_type == TaskType.CLASSIFICATION
        else "linear_regression"
    )


def build_estimator(
    model_name: str,
    params: dict[str, Any] | None = None,
    imbalance_strategy: ImbalanceStrategy = ImbalanceStrategy.NONE,
    random_seed: int = 42,
):
    """Instantiate an allow-listed sklearn estimator with validated parameters."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' is not in the allow-listed registry.")

    spec = MODEL_REGISTRY[model_name]
    merged: dict[str, Any] = dict(spec.default_params)
    if params:
        merged.update(params)

    if (
        imbalance_strategy == ImbalanceStrategy.CLASS_WEIGHT_BALANCED
        and spec.supports_class_weight
    ):
        merged["class_weight"] = "balanced"

    if model_name == "logistic_regression":
        return LogisticRegression(random_state=random_seed, **merged)
    if model_name == "knn":
        return KNeighborsClassifier(**merged)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=random_seed, **merged)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=random_seed, n_jobs=-1, **merged)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_seed, **merged)
    if model_name == "linear_regression":
        return LinearRegression(**merged)
    if model_name == "ridge":
        return Ridge(random_state=random_seed, **merged)
    if model_name == "lasso":
        return Lasso(random_state=random_seed, **merged)
    if model_name == "decision_tree_regressor":
        return DecisionTreeRegressor(random_state=random_seed, **merged)
    if model_name == "random_forest_regressor":
        return RandomForestRegressor(random_state=random_seed, n_jobs=-1, **merged)
    if model_name == "hist_gradient_boosting_regressor":
        return HistGradientBoostingRegressor(random_state=random_seed, **merged)

    raise ValueError(f"Unhandled model '{model_name}'.")


def suggest_optuna_params(
    trial: optuna.Trial,
    model_name: str,
    max_n_samples: int = 1000,
) -> dict[str, Any]:
    """Sample hyperparameters for a model family inside bounded safe ranges."""
    safe_k_max = max(3, min(25, max_n_samples // 5))

    if model_name == "logistic_regression":
        return {
            "C": trial.suggest_float("lr_C", 1e-3, 50.0, log=True),
            "solver": trial.suggest_categorical("lr_solver", ["lbfgs", "saga"]),
            "max_iter": 1000,
        }
    if model_name == "knn":
        return {
            "n_neighbors": trial.suggest_int("knn_n_neighbors", 1, safe_k_max),
            "weights": trial.suggest_categorical("knn_weights", ["uniform", "distance"]),
            "p": trial.suggest_int("knn_p", 1, 2),
        }
    if model_name == "decision_tree":
        return {
            "max_depth": trial.suggest_int("dt_max_depth", 2, 16),
            "min_samples_split": trial.suggest_int("dt_min_samples_split", 2, 25),
            "min_samples_leaf": trial.suggest_int("dt_min_samples_leaf", 1, 15),
            "criterion": trial.suggest_categorical("dt_criterion", ["gini", "entropy"]),
        }
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("rf_n_estimators", 50, 180, step=10),
            "max_depth": trial.suggest_int("rf_max_depth", 4, 16),
            "min_samples_split": trial.suggest_int("rf_min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("rf_max_features", ["sqrt", "log2"]),
        }
    if model_name == "hist_gradient_boosting":
        return {
            "learning_rate": trial.suggest_float("hgb_lr", 0.02, 0.25, log=True),
            "max_iter": trial.suggest_int("hgb_max_iter", 80, 260, step=20),
            "max_depth": trial.suggest_int("hgb_max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("hgb_min_leaf", 10, 50),
            "l2_regularization": trial.suggest_float("hgb_l2", 1e-3, 5.0, log=True),
        }
    if model_name == "linear_regression":
        return {}
    if model_name == "ridge":
        return {"alpha": trial.suggest_float("ridge_alpha", 1e-3, 100.0, log=True)}
    if model_name == "lasso":
        return {
            "alpha": trial.suggest_float("lasso_alpha", 1e-3, 10.0, log=True),
            "max_iter": 3000,
        }
    if model_name == "decision_tree_regressor":
        return {
            "max_depth": trial.suggest_int("dtr_max_depth", 2, 16),
            "min_samples_split": trial.suggest_int("dtr_min_samples_split", 2, 25),
            "min_samples_leaf": trial.suggest_int("dtr_min_samples_leaf", 1, 15),
        }
    if model_name == "random_forest_regressor":
        return {
            "n_estimators": trial.suggest_int("rfr_n_estimators", 50, 180, step=10),
            "max_depth": trial.suggest_int("rfr_max_depth", 4, 16),
            "min_samples_split": trial.suggest_int("rfr_min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("rfr_min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("rfr_max_features", ["sqrt", "log2"]),
        }
    if model_name == "hist_gradient_boosting_regressor":
        return {
            "learning_rate": trial.suggest_float("hgbr_lr", 0.02, 0.25, log=True),
            "max_iter": trial.suggest_int("hgbr_max_iter", 80, 260, step=20),
            "max_depth": trial.suggest_int("hgbr_max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("hgbr_min_leaf", 10, 50),
            "l2_regularization": trial.suggest_float("hgbr_l2", 1e-3, 5.0, log=True),
        }
    raise ValueError(f"Unsupported model for Optuna tuning: {model_name}")
