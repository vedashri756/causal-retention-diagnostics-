# RetainCausal — Causal Funnel & Retention Diagnostic Tool

A product analytics & causal inference diagnostic engine for small apps, e-commerce shops, and student organizations—built as a spin-off of big-tech experimentation platforms to answer **"Why did users drop off, and which product changes actually *cause* retention vs. correlation?"**

## Why This Exists
Small teams rarely have traffic for clean randomized A/B tests on every feature. Naive analytics (*"users who turned on Dark Mode retained 19% higher!"*) routinely confuse **selection bias** (high-intent power users adopt optional settings) with **causal product lift**. RetainCausal separates true causal drivers from confounding noise.

## Key Capabilities
- **Funnel Drop-Off & Markov Transition Graph (`funnel/transitions.py`)**: Reconstructs ordered user paths from timestamped clickstream logs to compute step conversion rates, drop-off bottlenecks, and absorbing `drop_off` transition probabilities.
- **Multi-Estimator Causal Engine (`causal/estimators.py`)**:
  - **Naive Observational Difference** (shows unadjusted correlation bias)
  - **1:1 Caliper Propensity Score Matching (PSM)**
  - **Stabilized Hajek Inverse Probability Weighting (IPW)**
  - **5-Fold Cross-Fitted Doubly Robust Estimation (AIPW)** with analytical influence-function 95% CIs and heterogeneous **Segment CATE** (`student_org`, `solo_learner`, `team_lead`)
- **Refutation & Balance Audit (`causal/refutation.py`)**:
  - **Love Plot Covariate Balance** (`Standardized Mean Difference` before vs. after adjustment)
  - **Positivity / Propensity Overlap Check**
  - **Placebo Treatment Permutation Test** & **Random Common Cause Test**
  - **VanderWeele E-Value Sensitivity Bound**
- **Benchmarked Against Known Ground Truth**: Reduces ATE recovery MAE by **88%** compared to naive correlation (`0.0959 -> 0.0115`) across 11 treatments in 3 product scenarios. See [BENCHMARKS.md](BENCHMARKS.md).
- **FastAPI + Streamlit UI**: REST endpoints (`/health`, `/scenarios`, `/analyze`, `/benchmarks`) and an interactive Streamlit dashboard supporting built-in scenarios or custom CSV cohort/event uploads.

## Project Structure
```text
causal-retention-diagnostics/
├── pyproject.toml
├── BENCHMARKS.md
├── Dockerfile
├── scripts/
│   └── run_diagnostics.py          # SCM benchmark across all 3 scenarios
├── src/retain_causal/
│   ├── config.py                   # Scenario SCM specs & confounders
│   ├── pipeline.py                 # Shared funnel + causal diagnostic orchestrator
│   ├── data/
│   │   ├── schema.py               # Pydantic schemas & DataFrame validators
│   │   └── generator.py            # SCM-backed cohort & clickstream generator
│   ├── funnel/
│   │   └── transitions.py          # Funnel steps & Markov transition matrix
│   ├── causal/
│   │   ├── estimators.py           # Naive, PSM, IPW, Cross-Fitted AIPW, Segment CATE
│   │   └── refutation.py           # SMD Love Plot, Placebo, Random Confounder, E-value
│   ├── api/
│   │   └── main.py                 # FastAPI service
│   └── ui/
│       └── app.py                  # Interactive Streamlit dashboard
└── tests/                          # Pytest suite (Markov math, causal recovery, API)
```

## Quickstart

### 1. Install
```bash
pip install -e ".[dev]"
```

### 2. Run Causal Recovery Benchmarks
```bash
python scripts/run_diagnostics.py
```

### 3. Run Tests
```bash
pytest -v
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run src/retain_causal/ui/app.py
```

### 5. Launch the FastAPI Service
```bash
uvicorn retain_causal.api.main:app --reload
```
