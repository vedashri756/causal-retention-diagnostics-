"""FastAPI contract tests for RetainCausal endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from retain_causal.api.main import app

client = TestClient(app)


def test_health_and_scenarios() -> None:
    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_s = client.get("/scenarios")
    assert r_s.status_code == 200
    assert len(r_s.json()["scenarios"]) == 3


def test_analyze_endpoint() -> None:
    r = client.post(
        "/analyze",
        json={"scenario": "ecommerce_checkout", "n_users": 1500, "run_refutations": False},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["n_users"] == 1500
    assert len(body["funnel_steps"]) == 5
    assert len(body["diagnostics"]) == 4
    assert "Biggest funnel drop-off" in body["top_recommendation"]
