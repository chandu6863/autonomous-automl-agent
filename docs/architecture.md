# System Architecture

**Project:** An LLM-Guided Autonomous AutoML Agent for Evidence-Based Experiment Selection on Tabular Data

## Modular Component Map

| Module | Path | Responsibility |
| :--- | :--- | :--- |
| Config & Logging | `src/automl_agent/config.py`, `logging_config.py` | Environment-based configuration (`.env`), safe defaults, structured logging. |
| Typed Contracts | `src/automl_agent/schemas.py` | Pydantic v2 models shared across every subsystem. |
| Security & Privacy | `src/automl_agent/security.py` | CSV validation, code-injection regex guards, LLM key stripping, `skops` safe serialization. |
| Perception Engine | `src/automl_agent/perception.py` | Aggregate pandas/NumPy dataset profiling, task identification, imbalance & leakage indicators. |
| Split & Vault | `src/automl_agent/ml/splits.py` | `TestSetVault` enforcing single post-loop test evaluation + fixed CV splits. |
| Preprocessing | `src/automl_agent/ml/preprocessing.py` | Fold-safe `ColumnTransformer` + `Pipeline` builders (`standard`, `robust`, `minmax`, `none`). |
| Model Registry | `src/automl_agent/ml/models.py` | Strict allow-list (4 classification, 5 regression), parameter validation bounds, Optuna spaces, simplification presets. |
| Baseline Runner | `src/automl_agent/ml/baseline.py` | Leak-free CV loop with fold-safe random oversampling and baseline runner. |
| Agent State | `src/automl_agent/state.py` | Lifecycle phases, budget counters, stop checks, telemetry. |
| Reasoning Engine | `src/automl_agent/reasoning.py` | Google Gemini (`google-genai`) structured JSON reasoning + transparent `DeterministicFallbackProvider`. |
| Planning Engine | `src/automl_agent/planner.py` | Converts reasoning into canonical `ExperimentPlan` within the 6-action restricted space. |
| Safety Validator | `src/automl_agent/validator.py` | Independent deterministic rules approving/rejecting every plan before execution. |
| Tool Executor | `src/automl_agent/tools.py` | Explicit `ToolRegistry` wrapping approved Python ML tools (sklearn + Optuna). |
| Observation Engine | `src/automl_agent/observer.py` | Computes metrics, diagnostic hypotheses, and evidence-based accept/reject verdicts. |
| Experiment Memory | `src/automl_agent/memory.py` | SQLite persistence for datasets, sessions, experiments, decisions, validations, observations, and benchmarks. |
| Agent Controller | `src/automl_agent/controller.py` | Closed-loop coordinator owning `PERCEIVE → BASELINE → REASON → PLAN → VALIDATE → ACT → OBSERVE → REMEMBER → REPEAT`. |
| Reporting | `src/automl_agent/reporting.py` | Markdown report, JSON export, and DataFrame formatters. |
| Benchmarks | `src/automl_agent/benchmarks/` | Reproducible Baseline vs Optuna-only vs Proposed Agent comparisons. |
| Streamlit UI | `app/Home.py`, `app/views/` | 8-page dashboard with visual provenance separation. |

## Core Architectural Separation

```mermaid
flowchart TD
    subgraph Probabilistic["Probabilistic Proposal Layer"]
        R["Reasoning Engine\n(Gemini SDK / Fallback)"]
    end

    subgraph Deterministic["Deterministic Control & Safety Layer"]
        P["Planning Engine\n(6-Action Space)"]
        V["Safety Validator\n(Allow-lists, Bounds, Budgets, Isolation)"]
        O["Observation Engine\n(Evidence-Based Accept/Reject)"]
    end

    subgraph Execution["Isolated Execution & Storage Layer"]
        T["Tool Registry & Executor\n(sklearn Pipelines + Optuna)"]
        M[("SQLite Experiment Memory")]
        Vault[["TestSetVault\n(Locked Until End)"]]
    end

    M --> R
    R --> P
    P --> V
    V -- Approved --> T
    V -- Rejected --> M
    T --> O
    O --> M
    Vault -. "Unlocked ONCE after loop" .-> T
```

## Security & Privacy Boundaries

1. **No Arbitrary Code Execution:** The LLM never outputs Python code for execution. Every action maps to a pre-registered tool in `ToolRegistry`.
2. **Data Minimization:** `DatasetProfile.to_llm_summary()` emits aggregate counts, distributions, and flags only. `sanitize_for_llm()` and `assert_no_disallowed_llm_keys()` reject keys such as `raw_rows`, `sample_records`, `X_test`, `y_test`, and `api_key`.
3. **Test-Set Isolation:** `TestSetVault` locks the test split until `AgentController` transitions to `FINAL_EVALUATION` after exiting the loop. Attempting to read or evaluate twice raises `TestSetIsolationError`.
4. **Safe Model Serialization:** Best pipelines are stored with `skops.io` and verified against `_TRUSTED_SKOPS_PREFIXES` before loading.
