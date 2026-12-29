# Project Demonstration Guide

Follow these steps to demonstrate the Autonomous AutoML Agent before a project review committee.

## 1. Environment Setup

```bash
cd automl_agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: set GEMINI_API_KEY in .env for live Google Gemini reasoning
```

## 2. Verify Automated Tests

```bash
pytest
```

## 3. Launch the Streamlit Dashboard

```bash
streamlit run app/Home.py
```

## 4. Suggested 5-Minute Committee Walkthrough

1. **Home Dashboard:** Explain the closed-loop agent architecture, strict `TestSetVault` isolation, and sidebar indicator showing whether live Gemini LLM or transparent deterministic fallback is active.
2. **Dataset Analysis:** Click **Load Breast Cancer Wisconsin** (or upload a CSV), select `target`, and click **Run Perception Engine**. Open **"Inspect Exact Privacy-Minimized Metadata Sent to LLM"** to prove zero raw rows leave the app.
3. **Autonomous Agent:** Set `Max Experiments = 6`, `Max Model Fits = 60`, and click **Start Autonomous Agent**. Point out live **Reasoning Source**, **Deterministic Rule Validator**, **Tool Execution**, and **Observation** badges on every iteration.
4. **Agent Decisions:** Show accepted vs. rejected proposals, evidence cited, and validation rule notes.
5. **Experiment Comparison:** Walk through the Train vs. CV trajectory chart and model-fit efficiency scatter plot.
6. **Best Model:** Highlight the single untouched final test-set evaluation, confusion matrix, and safe `.skops` model artifact download.
7. **Research Evaluation:** Show the reproducible comparison tables from `scripts/run_benchmarks.py` (Baseline vs. Optuna-only vs. Proposed Agent).
8. **Reports:** Download the Markdown report, JSON export, and demonstrate the SQLite data deletion controls.

## 5. Re-running Research Benchmarks

```bash
# Fast run on built-in datasets (Breast Cancer & Wine)
python scripts/run_benchmarks.py --skip-adult --seeds 42 7 123 --fit-budget 45

# Full run including Adult Income (requires OpenML network access)
python scripts/run_benchmarks.py --seeds 42 7 123 --fit-budget 45 --adult-max-rows 2500
```
