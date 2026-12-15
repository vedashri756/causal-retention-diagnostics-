"""FastAPI endpoints for funnel drop-off diagnostics, causal inference, and benchmarks."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException

from retain_causal.config import ARTIFACTS_DIR, SCENARIO_CONFIGS
from retain_causal.data.schema import AnalyzeResponse, AnalyzeScenarioRequest
from retain_causal.pipeline import analyze_builtin_scenario

app = FastAPI(
    title="RetainCausal — Causal Funnel & Retention Diagnostic API",
    version="0.1.0",
    description=(
        "Product analytics causal inference API combining Markov funnel diagnostics "
        "with PSM, IPW, cross-fitted Doubly Robust (AIPW), and refutation tests."
    ),
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Service readiness check."""
    return {
        "status": "ok",
        "scenarios": list(SCENARIO_CONFIGS.keys()),
        "benchmarks_cached": (ARTIFACTS_DIR / "benchmarks.json").exists(),
    }


@app.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    """List available product analytics scenarios and evaluated features."""
    return {
        "scenarios": [
            {
                "scenario": k,
                "display_name": v["display_name"],
                "description": v["description"],
                "outcome_label": v["outcome_label"],
                "funnel_steps": v["funnel_steps"],
                "treatments": {tk: tv["label"] for tk, tv in v["treatments"].items()},
            }
            for k, v in SCENARIO_CONFIGS.items()
        ]
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_scenario(request: AnalyzeScenarioRequest) -> AnalyzeResponse:
    """Run funnel drop-off, causal estimators, CATE segments, and refutations."""
    if request.scenario not in SCENARIO_CONFIGS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown scenario '{request.scenario}'. Valid: {list(SCENARIO_CONFIGS.keys())}",
        )
    resp, _, _ = analyze_builtin_scenario(
        scenario=request.scenario,
        n_users=request.n_users,
        run_refutations=request.run_refutations,
    )
    return resp


@app.get("/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    """Return cached ATE recovery MAE benchmarks across all scenarios."""
    path = ARTIFACTS_DIR / "benchmarks.json"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="Benchmarks not generated yet. Run `python scripts/run_diagnostics.py`.",
        )
    return json.loads(path.read_text(encoding="utf-8"))
