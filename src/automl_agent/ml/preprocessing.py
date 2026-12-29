"""Leak-free scikit-learn preprocessing pipelines fitted strictly inside training folds."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from automl_agent.schemas import PreprocessingStrategy
from automl_agent.security import MAX_ONEHOT_CATEGORIES


def _make_scaler(strategy: PreprocessingStrategy):
    if strategy == PreprocessingStrategy.STANDARD:
        return StandardScaler()
    if strategy == PreprocessingStrategy.ROBUST:
        return RobustScaler()
    if strategy == PreprocessingStrategy.MINMAX:
        return MinMaxScaler()
    return FunctionTransformer(validate=False)


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer to embed inside a sklearn Pipeline."""
    transformers = []

    if numerical_features:
        num_steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", _make_scaler(strategy)),
        ]
        transformers.append(("num", Pipeline(num_steps), numerical_features))

    if categorical_features:
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=MAX_ONEHOT_CATEGORIES,
                    sparse_output=False,
                ),
            ),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_features))

    if not transformers:
        raise ValueError("No valid numerical or categorical features supplied.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_full_pipeline(
    estimator,
    numerical_features: list[str],
    categorical_features: list[str],
    strategy: PreprocessingStrategy = PreprocessingStrategy.STANDARD,
) -> Pipeline:
    """Assemble preprocessing + estimator inside a single leak-free Pipeline."""
    preprocessor = build_preprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        strategy=strategy,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])
