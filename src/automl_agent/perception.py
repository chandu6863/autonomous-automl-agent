"""Perception Engine: privacy-minimized dataset profiling & task identification.

Computes aggregate statistical metadata using pandas and NumPy. Raw dataset
records are NEVER included in LLM-facing summaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from automl_agent.schemas import (
    DatasetProfile,
    FeatureProfile,
    LeakageIndicator,
    TaskType,
)
from automl_agent.security import (
    MAX_CLASSIFICATION_CLASSES,
    SecurityValidationError,
    compute_dataset_id,
    validate_dataframe_loaded,
)


def identify_task_type(
    y: pd.Series,
    task_override: TaskType | None = None,
) -> TaskType:
    """Identify whether a target column represents classification or regression."""
    if task_override is not None:
        return task_override

    non_null = y.dropna()
    if pd.api.types.is_bool_dtype(non_null):
        return TaskType.CLASSIFICATION
    if (
        pd.api.types.is_object_dtype(non_null)
        or isinstance(non_null.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(non_null)
    ):
        return TaskType.CLASSIFICATION

    n_unique = int(non_null.nunique())
    n_rows = max(len(non_null), 1)
    if pd.api.types.is_integer_dtype(non_null):
        if n_unique <= 20 and (n_unique <= 10 or (n_unique / n_rows) <= 0.05):
            return TaskType.CLASSIFICATION
        return TaskType.REGRESSION

    # Float target: only treat as classification if very few discrete integer-like values
    if pd.api.types.is_float_dtype(non_null):
        if n_unique <= 10 and np.all(np.isclose(non_null.to_numpy() % 1, 0)):
            return TaskType.CLASSIFICATION
        return TaskType.REGRESSION

    return TaskType.CLASSIFICATION


def _classify_feature_kind(
    series: pd.Series,
) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    if (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
    ):
        return "categorical"
    return "other"


def _compute_outlier_rate_iqr(series: pd.Series) -> float:
    clean = series.dropna().to_numpy(dtype=float)
    if len(clean) < 4:
        return 0.0
    q1, q3 = np.percentile(clean, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = np.sum((clean < lower) | (clean > upper))
    return float(outliers / len(clean))


class PerceptionEngine:
    """Analyses a tabular DataFrame and produces a typed DatasetProfile."""

    def __init__(
        self,
        imbalance_threshold_ratio: float = 1.5,
        high_cardinality_threshold: int = 20,
        high_corr_leakage_threshold: float = 0.95,
    ) -> None:
        self.imbalance_threshold_ratio = imbalance_threshold_ratio
        self.high_cardinality_threshold = high_cardinality_threshold
        self.high_corr_leakage_threshold = high_corr_leakage_threshold

    def profile(
        self,
        df: pd.DataFrame,
        target_column: str,
        dataset_name: str = "uploaded_dataset",
        task_override: TaskType | None = None,
        primary_metric: str | None = None,
    ) -> DatasetProfile:
        """Profile dataset characteristics and return aggregate DatasetProfile."""
        validate_dataframe_loaded(df, target_column)

        n_rows, n_cols = df.shape
        feature_cols = [c for c in df.columns if c != target_column]
        y = df[target_column]
        task_type = identify_task_type(y, task_override=task_override)

        if primary_metric is None:
            primary_metric = (
                "f1_macro" if task_type == TaskType.CLASSIFICATION else "r2"
            )

        numerical_features: list[str] = []
        categorical_features: list[str] = []
        high_cardinality_features: list[str] = []
        constant_features: list[str] = []
        feature_profiles: list[FeatureProfile] = []
        leakage_indicators: list[LeakageIndicator] = []

        # Sample deterministically for expensive stats on large datasets (>25k rows)
        # while keeping n_rows, n_cols, missing counts, and target counts exact.
        sample_limit = 25_000
        if n_rows > sample_limit:
            sample_df = df.sample(n=sample_limit, random_state=42)
            sample_scale = n_rows / sample_limit
        else:
            sample_df = df
            sample_scale = 1.0
        sample_n = len(sample_df)

        # Encode target numerically only internally for correlation leakage scan (on sample)
        y_sample = sample_df[target_column]
        y_numeric_for_leakage: pd.Series | None = None
        if pd.api.types.is_numeric_dtype(y_sample) or pd.api.types.is_bool_dtype(y_sample):
            y_numeric_for_leakage = y_sample.astype(float)
        elif task_type == TaskType.CLASSIFICATION and y_sample.dropna().nunique() == 2:
            codes, _ = pd.factorize(y_sample)
            y_numeric_for_leakage = pd.Series(
                np.where(y_sample.isna(), np.nan, codes.astype(float)), index=y_sample.index
            )

        target_lower = target_column.lower()

        for col in feature_cols:
            s = df[col]
            s_sample = sample_df[col]
            kind = _classify_feature_kind(s)
            missing_count = int(s.isna().sum())
            missing_rate = float(missing_count / max(n_rows, 1))
            sample_non_null = s_sample.dropna()
            n_unique_sample = int(sample_non_null.nunique())
            cardinality_ratio = float(n_unique_sample / max(len(sample_non_null), 1))
            is_constant = n_unique_sample <= 1 and (
                n_rows <= sample_limit or int(s.nunique(dropna=True)) <= 1
            )

            col_lower = col.lower()
            is_id_like = bool(
                sample_n >= 20
                and len(sample_non_null) > 0
                and n_unique_sample == len(sample_non_null)
                and (
                    "id" in col_lower.split("_")
                    or col_lower in {"id", "uuid", "guid", "index", "unnamed: 0"}
                    or kind in {"categorical", "other"}
                )
            )

            fp = FeatureProfile(
                name=col,
                dtype=str(s.dtype),
                kind=kind,  # type: ignore[arg-type]
                missing_count=missing_count,
                missing_rate=round(missing_rate, 6),
                n_unique=n_unique_sample,
                cardinality_ratio=round(cardinality_ratio, 6),
                is_constant=is_constant,
                is_id_like=is_id_like,
            )

            if kind in {"numerical", "boolean"}:
                numerical_features.append(col)
                clean = s_sample.astype(float).dropna()
                if not clean.empty:
                    fp.mean = float(clean.mean())
                    fp.std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
                    fp.min_value = float(clean.min())
                    fp.max_value = float(clean.max())
                    fp.median = float(clean.median())
                    fp.skewness = float(clean.skew()) if len(clean) > 2 else 0.0
                    fp.outlier_rate_iqr = round(_compute_outlier_rate_iqr(clean), 6)

                    # Leakage scan: direct Series.corr avoids DataFrame concat copies
                    if y_numeric_for_leakage is not None and fp.std > 0 and len(clean) >= 5:
                        corr = float(clean.corr(y_numeric_for_leakage))
                        if np.isfinite(corr) and abs(corr) >= self.high_corr_leakage_threshold:
                            leakage_indicators.append(
                                LeakageIndicator(
                                    feature_name=col,
                                    indicator_type="high_target_correlation",
                                    severity="high" if abs(corr) >= 0.99 else "medium",
                                    score=round(abs(corr), 4),
                                    description=(
                                        f"Feature '{col}' has |correlation|={abs(corr):.3f} "
                                        "with target (possible leakage or proxy feature)."
                                    ),
                                )
                            )
            elif kind == "categorical":
                categorical_features.append(col)
                if n_unique_sample > self.high_cardinality_threshold:
                    high_cardinality_features.append(col)

            if is_constant:
                constant_features.append(col)
                leakage_indicators.append(
                    LeakageIndicator(
                        feature_name=col,
                        indicator_type="constant_feature",
                        severity="low",
                        description=f"Feature '{col}' is constant (<=1 unique value).",
                    )
                )

            if is_id_like:
                leakage_indicators.append(
                    LeakageIndicator(
                        feature_name=col,
                        indicator_type="identifier_column",
                        severity="medium",
                        score=round(cardinality_ratio, 4),
                        description=(
                            f"Feature '{col}' appears identifier-like "
                            f"({n_unique_sample:,} unique values in {len(sample_non_null):,} sampled rows)."
                        ),
                    )
                )

            if (
                len(target_lower) >= 4
                and col_lower != target_lower
                and (target_lower in col_lower or col_lower in target_lower)
                and len(col_lower) >= 4
            ):
                leakage_indicators.append(
                    LeakageIndicator(
                        feature_name=col,
                        indicator_type="target_name_overlap",
                        severity="low",
                        description=(
                            f"Feature '{col}' shares naming overlap with target "
                            f"'{target_column}'; verify it is available at inference time."
                        ),
                    )
                )

            feature_profiles.append(fp)

        missing_total_cells = int(df.isna().sum().sum())
        missing_rate_overall = float(missing_total_cells / max(n_rows * n_cols, 1))
        sample_dup_count = int(sample_df.duplicated().sum())
        duplicate_row_rate = float(sample_dup_count / max(sample_n, 1))
        duplicate_row_count = int(round(sample_dup_count * sample_scale))

        if duplicate_row_count > 0:
            leakage_indicators.append(
                LeakageIndicator(
                    feature_name="__dataset__",
                    indicator_type="duplicate_rows",
                    severity="medium" if duplicate_row_rate > 0.05 else "low",
                    score=round(duplicate_row_rate, 4),
                    description=(
                        f"Dataset contains ~{duplicate_row_count:,} duplicate rows "
                        f"({duplicate_row_rate*100:.2f}%), which can inflate CV scores "
                        "if duplicates cross train/validation folds."
                    ),
                )
            )

        # Target distribution summary
        n_classes: int | None = None
        class_distribution: dict[str, int] | None = None
        class_proportions: dict[str, float] | None = None
        imbalance_ratio: float | None = None
        is_imbalanced = False
        target_mean = target_std = target_min = target_max = None

        if task_type == TaskType.CLASSIFICATION:
            y_non_null = y.dropna()
            n_unique_raw = int(y_non_null.nunique())
            if n_unique_raw > MAX_CLASSIFICATION_CLASSES:
                numeric_like = False
                if (
                    pd.api.types.is_object_dtype(y_non_null)
                    or pd.api.types.is_string_dtype(y_non_null)
                ):
                    parsed = pd.to_numeric(y_non_null.head(500), errors="coerce")
                    numeric_like = float(parsed.notna().mean()) >= 0.90
                hint = (
                    " This column looks numeric stored as text; convert it to a number for regression or pick a categorical label column."
                    if numeric_like
                    else " This looks like an ID, timestamp, free-text, or continuous column. Choose a category/label column (2–100 unique values) or switch Task to regression if numeric."
                )
                raise SecurityValidationError(
                    f"Target column '{target_column}' has {n_unique_raw:,} unique values across "
                    f"{len(y_non_null):,} rows, exceeding the classification limit of "
                    f"{MAX_CLASSIFICATION_CLASSES} classes (prevents multi-GB memory allocation)."
                    + hint
                )
            vc = y_non_null.astype(str).value_counts()
            n_classes = int(len(vc))
            class_distribution = {str(k): int(v) for k, v in vc.items()}
            total_valid = max(int(vc.sum()), 1)
            class_proportions = {
                str(k): round(float(v / total_valid), 6) for k, v in vc.items()
            }
            if len(vc) >= 2 and vc.min() > 0:
                imbalance_ratio = float(vc.max() / vc.min())
                is_imbalanced = imbalance_ratio >= self.imbalance_threshold_ratio
        else:
            try:
                y_clean = y.dropna().astype(float)
            except (ValueError, TypeError) as exc:
                raise SecurityValidationError(
                    f"Target column '{target_column}' cannot be used for regression because it contains non-numeric text values."
                ) from exc
            if not y_clean.empty:
                target_mean = float(y_clean.mean())
                target_std = float(y_clean.std(ddof=1)) if len(y_clean) > 1 else 0.0
                target_min = float(y_clean.min())
                target_max = float(y_clean.max())

        size_category: str
        if n_rows < 300:
            size_category = "tiny"
        elif n_rows < 2000:
            size_category = "small"
        elif n_rows < 20000:
            size_category = "medium"
        else:
            size_category = "large"

        estimated_memory_mb = float(
            sample_df.memory_usage(deep=True).sum() * sample_scale / (1024 * 1024)
        )
        dataset_id = compute_dataset_id(df, target_column, dataset_name)

        return DatasetProfile(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            target_column=target_column,
            task_type=task_type,
            n_rows=n_rows,
            n_cols=n_cols,
            n_features=len(feature_cols),
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            missing_total_cells=missing_total_cells,
            missing_rate_overall=round(missing_rate_overall, 6),
            duplicate_row_count=duplicate_row_count,
            duplicate_row_rate=round(duplicate_row_rate, 6),
            n_classes=n_classes,
            class_distribution=class_distribution,
            class_proportions=class_proportions,
            imbalance_ratio=round(imbalance_ratio, 4) if imbalance_ratio else None,
            is_imbalanced=is_imbalanced,
            target_mean=target_mean,
            target_std=target_std,
            target_min=target_min,
            target_max=target_max,
            size_category=size_category,  # type: ignore[arg-type]
            estimated_memory_mb=round(estimated_memory_mb, 4),
            high_cardinality_features=high_cardinality_features,
            constant_features=constant_features,
            leakage_indicators=leakage_indicators,
            features=feature_profiles,
            primary_metric=primary_metric,
        )
