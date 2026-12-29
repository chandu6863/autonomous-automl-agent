#!/usr/bin/env python3
"""CLI entrypoint to run reproducible research benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from automl_agent.benchmarks.datasets import load_benchmark_datasets
from automl_agent.benchmarks.runner import run_benchmark_suite
from automl_agent.config import load_settings
from automl_agent.memory import ExperimentMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoML Agent research benchmarks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    parser.add_argument("--fit-budget", type=int, default=45)
    parser.add_argument("--wall-clock", type=float, default=120.0)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--skip-adult", action="store_true")
    parser.add_argument("--adult-max-rows", type=int, default=3000)
    args = parser.parse_args()

    settings = load_settings()
    settings.ensure_directories()
    memory = ExperimentMemory(settings.sqlite_db_path)

    datasets = load_benchmark_datasets(
        include_adult=not args.skip_adult,
        adult_max_rows=args.adult_max_rows,
    )
    print(f"Loaded {len(datasets)} datasets: {[d.name for d in datasets]}")

    payload = run_benchmark_suite(
        datasets=datasets,
        seeds=args.seeds,
        fit_budget=args.fit_budget,
        wall_clock_budget=args.wall_clock,
        n_splits=args.cv_folds,
        settings=settings,
        output_json=ROOT / "docs" / "benchmark_results.json",
        output_md=ROOT / "docs" / "experimental_results.md",
        memory=memory,
    )
    print("\n=== Benchmark Complete ===")
    print(payload["notes"])
    for row in payload["aggregated_summary"]:
        print(
            f"  {row['dataset']:25s} | {row['method']:28s} | "
            f"CV={row['best_cv_f1_mean']:.4f}±{row['best_cv_f1_std']:.4f} | "
            f"Test={row['test_f1_mean']:.4f}±{row['test_f1_std']:.4f} | "
            f"Fits={row['mean_model_fits']:.1f} | {row['mean_runtime_s']:.2f}s"
        )


if __name__ == "__main__":
    main()
