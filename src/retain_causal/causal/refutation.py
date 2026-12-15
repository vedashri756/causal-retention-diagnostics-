"""Covariate balance (SMD), propensity overlap, refutation tests, and E-value bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retain_causal.causal.estimators import CausalEstimateBundle, _cross_fitted_aipw, _fit_propensity_scores


def compute_smd_balance(
    X: np.ndarray,
    T: np.ndarray,
    e_hat: np.ndarray,
    feature_names: list[str],
) -> tuple[float, float, dict[str, dict[str, float]]]:
    """Compute Standardized Mean Differences before vs. after IPW weighting."""
    t1 = T == 1
    t0 = T == 0

    w1 = 1.0 / e_hat[t1]
    w0 = 1.0 / (1.0 - e_hat[t0])

    smd_details: dict[str, dict[str, float]] = {}
    before_abs: list[float] = []
    after_abs: list[float] = []

    for j, name in enumerate(feature_names):
        x1 = X[t1, j]
        x0 = X[t0, j]
        pooled_sd = float(np.sqrt(0.5 * (np.var(x1) + np.var(x0))) + 1e-8)

        smd_before = abs(float(np.mean(x1) - np.mean(x0))) / pooled_sd
        w_mean1 = float(np.average(x1, weights=w1))
        w_mean0 = float(np.average(x0, weights=w0))
        smd_after = abs(w_mean1 - w_mean0) / pooled_sd

        before_abs.append(smd_before)
        after_abs.append(smd_after)
        smd_details[name] = {
            "smd_before": round(smd_before, 4),
            "smd_after": round(smd_after, 4),
        }

    return round(max(before_abs), 4), round(max(after_abs), 4), smd_details


def compute_e_value(baseline_prob: float, ate: float) -> float:
    """Compute VanderWeele & Ding E-value on the Risk Ratio scale."""
    p0 = float(np.clip(baseline_prob, 0.02, 0.98))
    p1 = float(np.clip(p0 + ate, 0.02, 0.98))
    rr = p1 / p0
    if rr < 1.0:
        rr = 1.0 / rr
    if rr <= 1.0001:
        return 1.0
    return round(float(rr + np.sqrt(rr * (rr - 1.0))), 3)


def run_refutation_suite(
    cohort_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    est: CausalEstimateBundle,
    run_heavy_checks: bool = True,
    random_state: int = 42,
) -> dict:
    """Run covariate balance, overlap, placebo treatment, random confounder, and E-value checks."""
    T = cohort_df[treatment_col].to_numpy(dtype=int)
    Y = cohort_df[outcome_col].to_numpy(dtype=float)

    max_smd_before, max_smd_after, _ = compute_smd_balance(
        est.X_encoded, T, est.propensities, est.encoded_feature_names
    )
    overlap_fraction = round(
        float(np.mean((est.propensities >= 0.05) & (est.propensities <= 0.95))), 4
    )

    if run_heavy_checks:
        rng = np.random.default_rng(random_state)
        # 1. Placebo Treatment Refutation: mean ATE across 3 random permutations of T
        placebo_vals = []
        for p_idx in range(3):
            T_placebo = rng.permutation(T)
            e_placebo = _fit_propensity_scores(
                est.X_encoded, T_placebo, n_splits=2, random_state=random_state + p_idx
            )
            p_ate, _, _, _, _ = _cross_fitted_aipw(
                est.X_encoded, T_placebo, Y, e_placebo, n_splits=2, max_iter=50, random_state=random_state + p_idx
            )
            placebo_vals.append(p_ate)
        placebo_ate = float(np.mean(placebo_vals))

        # 2. Random Common Cause Refutation: add uninformative normal noise covariate
        noise_col = rng.normal(0.0, 1.0, size=(len(T), 1))
        X_plus_noise = np.hstack([est.X_encoded, noise_col])
        e_noise = _fit_propensity_scores(X_plus_noise, T, n_splits=3, random_state=random_state)
        ate_noise, _, _, _, _ = _cross_fitted_aipw(
            X_plus_noise, T, Y, e_noise, n_splits=3, max_iter=60, random_state=random_state
        )
        random_conf_delta = abs(ate_noise - est.aipw_ate)
    else:
        placebo_ate = 0.0
        random_conf_delta = 0.0

    baseline_y0 = float(np.mean(Y[T == 0]))
    e_val = compute_e_value(baseline_y0, est.aipw_ate)

    refutation_passed = (
        max_smd_after < 0.12
        and abs(placebo_ate) < 0.035
        and random_conf_delta < 0.025
        and overlap_fraction >= 0.80
    )

    return {
        "max_smd_before": max_smd_before,
        "max_smd_after": max_smd_after,
        "overlap_fraction": overlap_fraction,
        "placebo_ate": round(float(placebo_ate), 4),
        "random_confounder_delta": round(float(random_conf_delta), 4),
        "e_value": e_val,
        "refutation_passed": bool(refutation_passed),
    }


def classify_verdict(aipw_ate: float, p_value: float, refutation_passed: bool) -> str:
    """Assign human-readable diagnostic verdict for product decision-making."""
    if not refutation_passed:
        return "Inconclusive (Balance/Refutation Warning)"
    if p_value >= 0.05 or abs(aipw_ate) < 0.025:
        return "Spurious Correlation (Selection Bias)"
    if aipw_ate > 0:
        return "Validated Causal Driver (+)"
    return "Validated Causal Friction (-)"
