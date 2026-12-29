"""Public tabular classification dataset loaders for reproducible benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine


@dataclass
class BenchmarkDataset:
    name: str
    df: pd.DataFrame
    target_column: str
    source: str
    notes: str = ""


def load_benchmark_datasets(
    include_adult: bool = True,
    adult_max_rows: int = 4000,
    random_seed: int = 42,
) -> list[BenchmarkDataset]:
    """Load public tabular classification datasets.

    Always includes Breast Cancer Wisconsin and Wine. Attempts to load Adult Income
    via OpenML (subsampled deterministically for fast repeatable B.Tech evaluation).
    If network access is unavailable for OpenML, skips Adult Income honestly without
    fabricating synthetic data under its name.
    """
    datasets: list[BenchmarkDataset] = []

    bc = load_breast_cancer(as_frame=True)
    datasets.append(
        BenchmarkDataset(
            name="breast_cancer_wisconsin",
            df=bc.frame.copy(),
            target_column="target",
            source="sklearn.datasets.load_breast_cancer",
        )
    )

    wine = load_wine(as_frame=True)
    datasets.append(
        BenchmarkDataset(
            name="wine",
            df=wine.frame.copy(),
            target_column="target",
            source="sklearn.datasets.load_wine",
        )
    )

    if include_adult:
        try:
            adult = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
            df_adult = adult.frame.copy()
            target_col = "class" if "class" in df_adult.columns else str(adult.target_names[0])
            # Convert categorical dtypes cleanly to object strings for pandas/sklearn consistency
            for col in df_adult.columns:
                if isinstance(df_adult[col].dtype, pd.CategoricalDtype):
                    df_adult[col] = df_adult[col].astype(object)
            df_adult = df_adult.dropna(subset=[target_col])
            if adult_max_rows and len(df_adult) > adult_max_rows:
                from sklearn.model_selection import train_test_split

                df_adult, _ = train_test_split(
                    df_adult,
                    train_size=adult_max_rows,
                    stratify=df_adult[target_col],
                    random_state=random_seed,
                )
                df_adult = df_adult.reset_index(drop=True)
            datasets.append(
                BenchmarkDataset(
                    name="adult_income",
                    df=df_adult,
                    target_column=target_col,
                    source="OpenML adult v2",
                    notes=f"Deterministically stratified subsample of {len(df_adult)} rows.",
                )
            )
        except Exception as exc:
            # Do NOT fabricate Adult Income data; log clearly and skip
            print(f"[benchmarks] Skipping OpenML Adult Income (unavailable: {type(exc).__name__}: {exc})")

    return datasets
