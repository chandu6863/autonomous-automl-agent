"""Benchmark runner comparing Baseline ML, Optuna-only, and Proposed Autonomous Agent."""

from __future__ import annotations

import json
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from automl_agent.benchmarks.datasets import BenchmarkDataset
from automl_agent.config import Settings, load_settings
from automl_agent.controller import AgentController
from automl_agent.memory import ExperimentMemory
from automl_agent.ml.baseline import evaluate_model_cv, run_baseline_experiment
from automl_agent.ml.models import get_allowed_models, suggest_optuna_params
from automl_agent.ml.splits import prepare_dataset_splits
from automl_agent.perception import PerceptionEngine
from automl_agent.schemas import (
    ExperimentBudget,
    ImbalanceStrategy,
    PreprocessingStrategy,
    TaskType,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _run_baseline_only(
    ds: BenchmarkDataset,
    seed: int,
    n_splits: int = 5,
    test_size: float = 0.20,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    profile = PerceptionEngine().profile(ds.df, ds.target_column, dataset_name=ds.name)
    prepared = prepare_dataset_splits(
        ds.df,
        ds.target_column,
        profile.task_type,
        profile.numerical_features,
        profile.categorical_features,
        "f1_macro",
        test_size=test_size,
        n_splits=n_splits,
        random_seed=seed,
    )
    exp, model = run_baseline_experiment(prepared, session_id=f"bench_base_{seed}", random_seed=seed)
    prepared.vault.unlock_for_final_evaluation()
    ft = prepared.vault.evaluate_once(model, exp.model_name, exp.experiment_id)
    elapsed = time.perf_counter() - t0
    return {
        "dataset": ds.name,
        "method": "Baseline ML (LogReg)",
        "seed": seed,
        "fit_budget": exp.n_model_fits,
        "best_model": exp.model_name,
        "best_cv_f1": round(exp.cv_score, 6),
        "test_f1": round(ft.primary_metric_score, 6),
        "test_accuracy": round(ft.accuracy or 0.0, 6),
        "n_experiments": 1,
        "n_model_fits": exp.n_model_fits,
        "total_runtime_seconds": round(elapsed, 4),
        "n_llm_calls": 0,
        "n_fallback_calls": 0,
        "llm_latency_seconds": 0.0,
        "n_invalid_actions": 0,
        "n_repeated_plans": 0,
        "validation_improvement": 0.0,
        "decision_mode": "fixed_baseline",
    }


def _run_optuna_only(
    ds: BenchmarkDataset,
    seed: int,
    fit_budget: int,
    wall_clock_budget: float,
    n_splits: int = 5,
    test_size: float = 0.20,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    profile = PerceptionEngine().profile(ds.df, ds.target_column, dataset_name=ds.name)
    prepared = prepare_dataset_splits(
        ds.df,
        ds.target_column,
        profile.task_type,
        profile.numerical_features,
        profile.categorical_features,
        "f1_macro",
        test_size=test_size,
        n_splits=n_splits,
        random_seed=seed,
    )
    allowed_models = get_allowed_models(TaskType.CLASSIFICATION)
    preproc_choices = [p.value for p in PreprocessingStrategy]
    imb_choices = [i.value for i in ImbalanceStrategy] if profile.is_imbalanced else ["none"]

    # Reserve 1 fit for final refit on best trial
    max_trials = max(1, (fit_budget - 1) // prepared.n_splits)
    total_fits = 0
    baseline_cv: float | None = None
    n_trials_done = 0

    def objective(trial: optuna.Trial) -> float:
        nonlocal total_fits, baseline_cv, n_trials_done
        if (time.perf_counter() - t0) >= wall_clock_budget:
            trial.study.stop()
            raise optuna.TrialPruned()
        if (total_fits + prepared.n_splits + 1) > fit_budget:
            trial.study.stop()
            raise optuna.TrialPruned()

        model_name = trial.suggest_categorical("model_name", allowed_models)
        preproc_val = trial.suggest_categorical("preprocessing", preproc_choices)
        imb_val = trial.suggest_categorical("imbalance", imb_choices)
        params = suggest_optuna_params(trial, model_name, max_n_samples=len(prepared.X_train_val))

        metrics, _ = evaluate_model_cv(
            prepared=prepared,
            model_name=model_name,
            params=params,
            preprocessing_strategy=PreprocessingStrategy(preproc_val),
            imbalance_strategy=ImbalanceStrategy(imb_val),
            random_seed=seed,
            fit_full_model=False,
        )
        total_fits += int(metrics["n_model_fits"])
        n_trials_done += 1
        if baseline_cv is None:
            baseline_cv = float(metrics["cv_score"])
        trial.set_user_attr("resolved_params", params)
        return float(metrics["cv_score"])

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=max_trials, show_progress_bar=False)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best_t = study.best_trial if completed else None
    if best_t is None:
        return _run_baseline_only(ds, seed, n_splits=n_splits, test_size=test_size)

    best_model_name = best_t.params["model_name"]
    best_preproc = PreprocessingStrategy(best_t.params["preprocessing"])
    best_imb = ImbalanceStrategy(best_t.params["imbalance"])
    best_params = dict(best_t.user_attrs["resolved_params"])
    best_cv = float(best_t.value)

    final_metrics, fitted = evaluate_model_cv(
        prepared=prepared,
        model_name=best_model_name,
        params=best_params,
        preprocessing_strategy=best_preproc,
        imbalance_strategy=best_imb,
        random_seed=seed,
        fit_full_model=True,
    )
    total_fits += 1  # final refit
    prepared.vault.unlock_for_final_evaluation()
    ft = prepared.vault.evaluate_once(fitted, best_model_name, f"optuna_{seed}")
    elapsed = time.perf_counter() - t0
    _ = final_metrics

    return {
        "dataset": ds.name,
        "method": "Optuna-Only",
        "seed": seed,
        "fit_budget": fit_budget,
        "best_model": best_model_name,
        "best_cv_f1": round(best_cv, 6),
        "test_f1": round(ft.primary_metric_score, 6),
        "test_accuracy": round(ft.accuracy or 0.0, 6),
        "n_experiments": n_trials_done,
        "n_model_fits": total_fits,
        "total_runtime_seconds": round(elapsed, 4),
        "n_llm_calls": 0,
        "n_fallback_calls": 0,
        "llm_latency_seconds": 0.0,
        "n_invalid_actions": 0,
        "n_repeated_plans": 0,
        "validation_improvement": round(best_cv - (baseline_cv or best_cv), 6),
        "decision_mode": "optuna_tpe",
    }


def _run_proposed_agent(
    ds: BenchmarkDataset,
    seed: int,
    fit_budget: int,
    wall_clock_budget: float,
    settings: Settings,
    n_splits: int = 5,
    test_size: float = 0.20,
    max_experiments: int = 12,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        run_settings = settings.model_copy(
            update={"data_dir": tmp_path, "sqlite_db_path": tmp_path / "bench.db"}
        )
        ctrl = AgentController(
            settings=run_settings,
            random_seed=seed,
            persist_models=False,
        )
        budget = ExperimentBudget(
            max_experiments=max_experiments,
            max_model_fits=fit_budget,
            max_wall_clock_seconds=wall_clock_budget,
            max_consecutive_rejections=15,
            min_improvement_delta=0.001,
        )
        summary = ctrl.run(
            df=ds.df,
            target_column=ds.target_column,
            dataset_name=ds.name,
            budget=budget,
            primary_metric="f1_macro",
            n_splits=n_splits,
            test_size=test_size,
        )

    ft = summary.final_test_evaluation
    if summary.n_llm_calls > 0 and summary.n_fallback_calls == 0:
        decision_mode = "llm_gemini"
    elif summary.n_llm_calls > 0 and summary.n_fallback_calls > 0:
        decision_mode = "mixed_llm_and_fallback"
    else:
        decision_mode = "deterministic_fallback"

    return {
        "dataset": ds.name,
        "method": "Proposed Agent" + (" (Gemini)" if summary.n_llm_calls > 0 else " (Fallback Mode)"),
        "seed": seed,
        "fit_budget": fit_budget,
        "best_model": summary.best_model_name or "-",
        "best_cv_f1": round(summary.best_cv_score or 0.0, 6),
        "test_f1": round(ft.primary_metric_score if ft else 0.0, 6),
        "test_accuracy": round((ft.accuracy or 0.0) if ft else 0.0, 6),
        "n_experiments": summary.n_experiments_run,
        "n_model_fits": summary.n_model_fits_used,
        "total_runtime_seconds": round(summary.total_runtime_seconds, 4),
        "n_llm_calls": summary.n_llm_calls,
        "n_fallback_calls": summary.n_fallback_calls,
        "llm_latency_seconds": round(summary.total_llm_latency_seconds, 4),
        "n_invalid_actions": summary.n_invalid_actions,
        "n_repeated_plans": summary.n_repeated_plans,
        "validation_improvement": round(summary.validation_improvement, 6),
        "decision_mode": decision_mode,
    }


def aggregate_benchmark_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    df = pd.DataFrame(runs)
    if df.empty:
        return []
    agg_rows: list[dict[str, Any]] = []
    for (dataset, method), grp in df.groupby(["dataset", "method"], sort=False):
        agg_rows.append(
            {
                "dataset": str(dataset),
                "method": str(method),
                "n_seeds": int(len(grp)),
                "best_cv_f1_mean": round(float(grp["best_cv_f1"].mean()), 4),
                "best_cv_f1_std": round(float(grp["best_cv_f1"].std(ddof=0)), 4),
                "test_f1_mean": round(float(grp["test_f1"].mean()), 4),
                "test_f1_std": round(float(grp["test_f1"].std(ddof=0)), 4),
                "test_accuracy_mean": round(float(grp["test_accuracy"].mean()), 4),
                "mean_model_fits": round(float(grp["n_model_fits"].mean()), 1),
                "mean_runtime_s": round(float(grp["total_runtime_seconds"].mean()), 2),
                "mean_llm_calls": round(float(grp["n_llm_calls"].mean()), 1),
                "mean_fallback_calls": round(float(grp["n_fallback_calls"].mean()), 1),
                "mean_invalid_actions": round(float(grp["n_invalid_actions"].mean()), 1),
                "decision_mode": str(grp["decision_mode"].iloc[0]),
            }
        )
    return agg_rows


def run_benchmark_suite(
    datasets: list[BenchmarkDataset],
    seeds: list[int] | None = None,
    fit_budget: int = 45,
    wall_clock_budget: float = 120.0,
    n_splits: int = 5,
    settings: Settings | None = None,
    output_json: Path | None = None,
    output_md: Path | None = None,
    memory: ExperimentMemory | None = None,
) -> dict[str, Any]:
    """Run Baseline vs Optuna-only vs Proposed Agent across all datasets & seeds."""
    effective_settings = settings or load_settings()
    effective_seeds = seeds or [42, 7, 123]
    run_group_id = f"bench_{uuid.uuid4().hex[:8]}"
    runs: list[dict[str, Any]] = []

    for ds in datasets:
        for seed in effective_seeds:
            b_row = _run_baseline_only(ds, seed=seed, n_splits=n_splits)
            o_row = _run_optuna_only(
                ds,
                seed=seed,
                fit_budget=fit_budget,
                wall_clock_budget=wall_clock_budget,
                n_splits=n_splits,
            )
            a_row = _run_proposed_agent(
                ds,
                seed=seed,
                fit_budget=fit_budget,
                wall_clock_budget=wall_clock_budget,
                settings=effective_settings,
                n_splits=n_splits,
            )
            for row in (b_row, o_row, a_row):
                runs.append(row)
                if memory is not None:
                    memory.save_benchmark_run(
                        run_group_id=run_group_id,
                        dataset_name=ds.name,
                        method=row["method"],
                        seed=seed,
                        fit_budget=fit_budget,
                        wall_clock_budget=wall_clock_budget,
                        metrics=row,
                    )

    aggregated = aggregate_benchmark_runs(runs)
    has_real_llm = any(r["n_llm_calls"] > 0 for r in runs)
    notes = (
        "Proposed Agent runs executed with REAL Google Gemini API calls."
        if has_real_llm
        else (
            "IMPORTANT: No GEMINI_API_KEY was configured during this benchmark run. "
            "Proposed Agent results reflect its transparent DETERMINISTIC FALLBACK policy "
            "(NOT live LLM reasoning). Re-run with GEMINI_API_KEY set to measure live LLM-guided performance."
        )
    )

    payload = {
        "run_group_id": run_group_id,
        "fit_budget": fit_budget,
        "wall_clock_budget_seconds": wall_clock_budget,
        "cv_folds": n_splits,
        "seeds": effective_seeds,
        "datasets": [
            {"name": d.name, "rows": len(d.df), "cols": d.df.shape[1], "source": d.source, "notes": d.notes}
            for d in datasets
        ],
        "notes": notes,
        "aggregated_summary": aggregated,
        "runs": runs,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            "# Experimental Results",
            "",
            f"> **Run Transparency Note:** {notes}",
            "",
            f"**Protocol:** `{n_splits}`-fold stratified CV | Fit budget: `{fit_budget}` | Wall-clock budget: `{wall_clock_budget:.0f}s` | Seeds: `{effective_seeds}` | Primary metric: `f1_macro`",
            "",
            "## Aggregated Comparison (Mean ± Std)",
            "",
            "| Dataset | Method | Seeds | Best CV F1 | Final Test F1 | Test Acc | Mean Fits | Mean Runtime (s) | LLM Calls | Fallback Calls | Mode |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for r in aggregated:
            md_lines.append(
                f"| `{r['dataset']}` | {r['method']} | {r['n_seeds']} | "
                f"{r['best_cv_f1_mean']:.4f}±{r['best_cv_f1_std']:.4f} | "
                f"{r['test_f1_mean']:.4f}±{r['test_f1_std']:.4f} | "
                f"{r['test_accuracy_mean']:.4f} | {r['mean_model_fits']:.1f} | "
                f"{r['mean_runtime_s']:.2f} | {r['mean_llm_calls']:.1f} | "
                f"{r['mean_fallback_calls']:.1f} | `{r['decision_mode']}` |"
            )
        md_lines.extend(
            [
                "",
                "## Honest Interpretation",
                "",
                "1. All methods shared identical train/test splits, fixed CV folds, leak-free preprocessing, and single untouched final test evaluation (`TestSetVault`).",
                "2. Notice that the **deterministic fallback** mode evaluates the agent's closed-loop architecture (perception → heuristic reasoning → planning → rule-based validation → Optuna/sklearn tools → observation → SQLite memory) independently of LLM API latency.",
                "3. When evaluating the core research question (*LLM-guided vs Optuna*), researchers must run `python scripts/run_benchmarks.py` with `GEMINI_API_KEY` configured so live LLM calls and API latency are directly included in the wall-clock comparison.",
                "4. On small well-separated datasets such as Breast Cancer Wisconsin and Wine, fixed `LogisticRegression` and `Optuna-only` are already strong baselines; we report exact numbers without claiming unproven superiority.",
                "",
            ]
        )
        output_md.write_text("\n".join(md_lines), encoding="utf-8")

    return payload
