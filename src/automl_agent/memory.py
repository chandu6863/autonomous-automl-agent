"""Persistent Experiment Memory backed by SQLite.

Note: This module implements persistent structured experiment memory so the agent
can recall past decisions, configurations, validations, and results across iterations
and sessions. It is NOT model training or machine learning.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from automl_agent.schemas import (
    DatasetProfile,
    DecisionAuditRecord,
    ExperimentPlan,
    ExperimentResult,
    ObservationReport,
    SessionSummary,
    ValidationResult,
    utc_now_iso,
)


class ExperimentMemory:
    """SQLite-backed store for datasets, sessions, experiments, decisions, and validations."""

    def __init__(self, db_path: Path | str = "data/agent_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    target_column TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    n_rows INTEGER NOT NULL,
                    n_cols INTEGER NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    target_column TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    stop_reason TEXT,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    plan_signature TEXT NOT NULL,
                    action TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    preprocessing_strategy TEXT NOT NULL,
                    imbalance_strategy TEXT NOT NULL,
                    train_score REAL NOT NULL,
                    cv_score REAL NOT NULL,
                    cv_std REAL NOT NULL,
                    n_model_fits INTEGER NOT NULL,
                    execution_time_seconds REAL NOT NULL,
                    decision_source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    plan_signature TEXT NOT NULL,
                    decision_source TEXT NOT NULL,
                    fallback_reason TEXT,
                    proposed_action TEXT NOT NULL,
                    validation_approved INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    plan_json TEXT,
                    validation_json TEXT,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    accepted INTEGER NOT NULL,
                    observation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_group_id TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    method TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    fit_budget INTEGER NOT NULL,
                    wall_clock_budget REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_dataset_profile(self, profile: DatasetProfile) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, dataset_name, target_column, task_type,
                    n_rows, n_cols, profile_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    dataset_name=excluded.dataset_name,
                    profile_json=excluded.profile_json
                """,
                (
                    profile.dataset_id,
                    profile.dataset_name,
                    profile.target_column,
                    profile.task_type.value,
                    profile.n_rows,
                    profile.n_cols,
                    profile.model_dump_json(),
                    utc_now_iso(),
                ),
            )

    def save_session_summary(self, summary: SessionSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, dataset_id, dataset_name, target_column,
                    task_type, phase, stop_reason, summary_json, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    phase=excluded.phase,
                    stop_reason=excluded.stop_reason,
                    summary_json=excluded.summary_json,
                    completed_at=excluded.completed_at
                """,
                (
                    summary.session_id,
                    summary.dataset_id,
                    summary.dataset_name,
                    summary.target_column,
                    summary.task_type.value,
                    summary.phase.value,
                    summary.stop_reason,
                    summary.model_dump_json(),
                    summary.created_at,
                    summary.completed_at,
                ),
            )

    def save_experiment(self, result: ExperimentResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, session_id, iteration, plan_signature, action,
                    model_name, preprocessing_strategy, imbalance_strategy,
                    train_score, cv_score, cv_std, n_model_fits,
                    execution_time_seconds, decision_source, status,
                    result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    status=excluded.status,
                    result_json=excluded.result_json
                """,
                (
                    result.experiment_id,
                    result.session_id,
                    result.iteration,
                    result.plan_signature,
                    result.action.value,
                    result.model_name,
                    result.preprocessing_strategy.value,
                    result.imbalance_strategy.value,
                    result.train_score,
                    result.cv_score,
                    result.cv_std,
                    result.n_model_fits,
                    result.execution_time_seconds,
                    result.decision_source.value,
                    result.status.value,
                    result.model_dump_json(),
                    result.created_at,
                ),
            )

    def save_decision(
        self,
        session_id: str,
        record: DecisionAuditRecord,
        plan: ExperimentPlan | None = None,
        validation: ValidationResult | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decisions (
                    session_id, iteration, plan_signature, decision_source,
                    fallback_reason, proposed_action, validation_approved,
                    record_json, plan_json, validation_json, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    record.iteration,
                    record.plan_signature,
                    record.decision_source.value,
                    record.fallback_reason,
                    record.proposed_action.value,
                    1 if record.validation_approved else 0,
                    record.model_dump_json(),
                    plan.model_dump_json() if plan else None,
                    validation.model_dump_json() if validation else None,
                    record.timestamp,
                ),
            )

    def save_observation(self, session_id: str, observation: ObservationReport) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO observations (
                    session_id, experiment_id, iteration, accepted,
                    observation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    observation.experiment_id,
                    observation.iteration,
                    1 if observation.accepted else 0,
                    observation.model_dump_json(),
                    utc_now_iso(),
                ),
            )

    def get_session_experiments(self, session_id: str) -> list[ExperimentResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT result_json FROM experiments WHERE session_id = ? ORDER BY iteration ASC",
                (session_id,),
            ).fetchall()
        return [ExperimentResult.model_validate_json(r["result_json"]) for r in rows]

    def get_session_decisions(self, session_id: str) -> list[DecisionAuditRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM decisions WHERE session_id = ? ORDER BY iteration ASC, id ASC",
                (session_id,),
            ).fetchall()
        return [DecisionAuditRecord.model_validate_json(r["record_json"]) for r in rows]

    def get_session_observations(self, session_id: str) -> list[ObservationReport]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT observation_json FROM observations WHERE session_id = ? ORDER BY iteration ASC",
                (session_id,),
            ).fetchall()
        return [ObservationReport.model_validate_json(r["observation_json"]) for r in rows]

    def get_dataset_history_signatures(self, dataset_id: str) -> set[str]:
        """Retrieve plan signatures previously run on this dataset across sessions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.plan_signature FROM experiments e
                JOIN sessions s ON s.session_id = e.session_id
                WHERE s.dataset_id = ?
                """,
                (dataset_id,),
            ).fetchall()
        return {r["plan_signature"] for r in rows}

    def list_sessions(self, limit: int = 50) -> list[SessionSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT summary_json FROM sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [SessionSummary.model_validate_json(r["summary_json"]) for r in rows]

    def save_benchmark_run(
        self,
        run_group_id: str,
        dataset_name: str,
        method: str,
        seed: int,
        fit_budget: int,
        wall_clock_budget: float,
        metrics: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_group_id, dataset_name, method, seed,
                    fit_budget, wall_clock_budget, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_group_id,
                    dataset_name,
                    method,
                    seed,
                    fit_budget,
                    wall_clock_budget,
                    json.dumps(metrics, default=str),
                    utc_now_iso(),
                ),
            )

    def get_benchmark_runs(self, run_group_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if run_group_id:
                rows = conn.execute(
                    "SELECT * FROM benchmark_runs WHERE run_group_id = ? ORDER BY id ASC",
                    (run_group_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM benchmark_runs ORDER BY created_at DESC, id ASC"
                ).fetchall()
        output: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.pop("metrics_json"))
            output.append(d)
        return output

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def delete_all_data(self) -> None:
        """Delete all stored datasets, sessions, experiments, decisions, and benchmarks."""
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM observations;
                DELETE FROM decisions;
                DELETE FROM experiments;
                DELETE FROM sessions;
                DELETE FROM datasets;
                DELETE FROM benchmark_runs;
                """
            )
