# An LLM-Guided Autonomous AutoML Agent for Evidence-Based Experiment Selection on Tabular Data

A final-year B.Tech CSE research project implementing a genuine, bounded, closed-loop autonomous AI Agent for tabular machine learning — built cleanly from scratch in Python 3.12 without heavy agent frameworks (no LangChain, CrewAI, or multi-agent swarms).

## Research Question

> *"Can an LLM-guided autonomous AutoML Agent select experiments more effectively than conventional optimization approaches under comparable computational budgets?"*

## Autonomous Control Loop

```
PERCEIVE → BASELINE → REASON → PLAN → VALIDATE → ACT → OBSERVE → REMEMBER → REPEAT → FINAL_EVALUATION → REPORT
```

1. **Perception Engine** (`src/automl_agent/perception.py`) — Profiles tabular datasets using pandas/NumPy, detects task type, missingness, duplicates, imbalance, cardinality, and leakage indicators. Exposes aggregate metadata only.
2. **Reasoning Engine** (`src/automl_agent/reasoning.py`) — Uses Google Gemini (`google-genai` SDK) with strict structured JSON output. When API credentials are unavailable or calls fail, falls back transparently to an explicitly tagged `deterministic_fallback` heuristic (never disguised as LLM output).
3. **Planning Engine** (`src/automl_agent/planner.py`) — Maps reasoning decisions into canonical `ExperimentPlan` objects over a restricted 6-action space (`TRY_MODEL`, `TUNE_MODEL`, `HANDLE_IMBALANCE`, `SIMPLIFY_MODEL`, `CHANGE_PREPROCESSING`, `STOP`).
4. **Rule-Based Safety & Validation Engine** (`src/automl_agent/validator.py`) — Independently approves or rejects every plan against action/model allow-lists, strict parameter bounds, budgets, code-injection patterns, duplicate signatures, and test-set isolation.
5. **Tool Execution Engine** (`src/automl_agent/tools.py`) — Explicit `ToolRegistry` wrapping leak-free scikit-learn `Pipeline` + `ColumnTransformer` operations, fold-safe imbalance mitigation, and bounded Optuna TPE tuning.
6. **Observation & Evaluation Engine** (`src/automl_agent/observer.py`) — Computes CV metrics, emits evidence-based diagnostic hypotheses, and accepts/rejects candidates purely from validation evidence.
7. **Persistent Experiment Memory** (`src/automl_agent/memory.py`) — SQLite storage for datasets, sessions, experiments, decisions, validations, observations, and benchmark runs (with deletion controls).
8. **Strict Test-Set Isolation** (`src/automl_agent/ml/splits.py`) — `TestSetVault` locks held-out test data throughout experiment selection and permits exactly one final evaluation after the loop terminates.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: add GEMINI_API_KEY in .env for live Gemini LLM reasoning

# Run full test suite
pytest

# Launch 8-page Streamlit UI
streamlit run app/Home.py

# Run reproducible research benchmarks
python scripts/run_benchmarks.py --seeds 42 7 123 --fit-budget 45 --cv-folds 5
```

## Technology Stack

- **Core:** Python 3.12, pandas, NumPy, scikit-learn, Optuna, Pydantic, SQLite
- **LLM SDK:** `google-genai` (official Google Gemini Python SDK)
- **UI & Charts:** Streamlit, Plotly
- **Safe Model Serialization:** `skops` (type-allow-listed loading)
- **Testing:** `pytest`

## Documentation

- [System Architecture](docs/architecture.md)
- [Closed-Loop Workflow](docs/workflow.md)
- [Research Methodology](docs/research_methodology.md)
- [Experimental Results](docs/experimental_results.md)
- [Limitations & Future Scope](docs/limitations_and_future_scope.md)
- [Committee Demonstration Guide](docs/demo_guide.md)

## Security & Privacy Highlights

- API keys loaded solely from environment / `.env` (gitignored).
- Zero raw dataset rows or sample records sent to external LLM APIs.
- No arbitrary code execution; only allow-listed tools in `ToolRegistry` can run.
- `TestSetVault` blocks premature and repeated test-set evaluation.
- Data deletion controls remove stored local SQLite experiment records.
- Safe `.skops` pipeline serialization instead of unsafe pickle deserialization.
