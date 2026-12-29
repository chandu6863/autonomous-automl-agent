"""Shared pytest fixtures for the Autonomous AutoML Agent test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_wine, make_classification, make_regression


@pytest.fixture
def breast_cancer_df() -> pd.DataFrame:
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    return df


@pytest.fixture
def wine_df() -> pd.DataFrame:
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    return df


@pytest.fixture
def imbalanced_mixed_df() -> pd.DataFrame:
    X, y = make_classification(
        n_samples=220,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        weights=[0.85, 0.15],
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(6)])
    rng = np.random.default_rng(42)
    df["cat_region"] = rng.choice(["north", "south", "east"], size=len(df))
    df.loc[rng.choice(df.index, size=10, replace=False), "num_0"] = np.nan
    df.loc[rng.choice(df.index, size=6, replace=False), "cat_region"] = np.nan
    df["target"] = y
    return df


@pytest.fixture
def regression_df() -> pd.DataFrame:
    X, y = make_regression(
        n_samples=160,
        n_features=5,
        n_informative=4,
        noise=5.0,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    df["target"] = y
    return df
