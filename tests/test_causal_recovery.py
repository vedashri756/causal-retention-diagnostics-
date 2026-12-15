"""Tests verifying causal ATE recovery, selection-bias removal, and refutation stability."""

from __future__ import annotations

import numpy as np

from retain_causal.pipeline import analyze_builtin_scenario


def test_aipw_recovers_true_causal_lift_and_exposes_selection_trap() -> None:
    """AIPW must recover true causal effects across features while exposing selection bias."""
    resp, _, _ = analyze_builtin_scenario(scenario="saas_study_app", n_users=3500, run_refutations=True)
    by_name = {d.treatment: d for d in resp.diagnostics}

    # Overall MAE across all 4 treatments must beat naive observational difference
    naive_mae = float(np.mean([abs(d.naive_lift - d.true_ate) for d in resp.diagnostics if d.true_ate is not None]))
    aipw_mae = float(np.mean([abs(d.aipw_ate - d.true_ate) for d in resp.diagnostics if d.true_ate is not None]))
    assert aipw_mae < naive_mae * 0.5
    assert aipw_mae < 0.03

    # 1. Selection bias trap: naive looks strongly positive (> +0.14), AIPW collapses near 0
    trap = by_name["dark_mode_enabled"]
    assert trap.naive_lift > 0.14
    assert abs(trap.aipw_ate) < 0.04
    assert trap.selection_bias_gap > 0.12
    assert "Spurious" in trap.verdict

    # 2. Genuine positive causal driver: passes balance, placebo, and refutation checks
    driver = by_name["completed_interactive_template"]
    assert driver.aipw_ate > 0.10
    assert driver.aipw_p_value < 0.01
    assert driver.max_smd_after < driver.max_smd_before
    assert driver.max_smd_after < 0.10
    assert abs(driver.placebo_ate) < 0.035
    assert driver.refutation_passed is True
    assert "Validated Causal Driver" in driver.verdict

    # 3. Genuine negative causal friction
    friction = by_name["aggressive_push_modal"]
    assert friction.aipw_ate < -0.03
    assert "Friction" in friction.verdict
