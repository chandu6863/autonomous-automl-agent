"""Tests for Phases 12–13: UI module import/syntax checks and benchmark runner."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd

from automl_agent.benchmarks.datasets import BenchmarkDataset, load_benchmark_datasets
from automl_agent.benchmarks.runner import run_benchmark_suite
from automl_agent.config import load_settings


def test_streamlit_pages_compile_cleanly() -> None:
    app_dir = Path(__file__).resolve().parent.parent / "app"
    py_files = list(app_dir.rglob("*.py"))
    assert len(py_files) >= 10
    for f in py_files:
        py_compile.compile(str(f), doraise=True)


def test_benchmark_runner_produces_honest_metrics(
    tmp_path: Path,
    wine_df: pd.DataFrame,
) -> None:
    ds = BenchmarkDataset(
        name="wine_test",
        df=wine_df,
        target_column="target",
        source="sklearn.datasets.load_wine",
    )
    settings = load_settings().model_copy(
        update={
            "gemini_api_key": None,
            "llm_provider": "fallback",
            "data_dir": tmp_path,
            "sqlite_db_path": tmp_path / "bench.db",
        }
    )
    out_json = tmp_path / "results.json"
    out_md = tmp_path / "results.md"
    payload = run_benchmark_suite(
        datasets=[ds],
        seeds=[42],
        fit_budget=25,
        wall_clock_budget=60.0,
        n_splits=3,
        settings=settings,
        output_json=out_json,
        output_md=out_md,
    )
    assert out_json.exists()
    assert out_md.exists()
    assert len(payload["runs"]) == 3  # Baseline, Optuna-only, Proposed Agent
    assert "DETERMINISTIC FALLBACK" in payload["notes"]
    for row in payload["runs"]:
        assert 0.0 <= row["test_f1"] <= 1.0
        assert 0.0 <= row["best_cv_f1"] <= 1.0
        assert row["n_model_fits"] >= 1


def test_load_benchmark_datasets_offline_safe() -> None:
    datasets = load_benchmark_datasets(include_adult=False)
    names = {d.name for d in datasets}
    assert "breast_cancer_wisconsin" in names
    assert "wine" in names
