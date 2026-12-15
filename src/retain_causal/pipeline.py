"""Shared diagnostic pipeline orchestrating funnel analysis, causal estimation, and refutation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retain_causal.causal.estimators import estimate_all_causal_effects
from retain_causal.causal.refutation import classify_verdict, compute_smd_balance, run_refutation_suite
from retain_causal.config import (
    CONFOUNDER_CATEGORICAL,
    CONFOUNDER_NUMERIC,
    RANDOM_SEED,
    SCENARIO_CONFIGS,
)
from retain_causal.data.generator import GeneratedScenarioData, generate_scenario_data
from retain_causal.data.schema import AnalyzeResponse, TreatmentDiagnosticResult
from retain_causal.funnel.transitions import compute_funnel_and_markov


def run_diagnostic_for_data(
    scenario_key: str,
    display_name: str,
    outcome_col: str,
    outcome_label: str,
    funnel_steps: list[str],
    treatments_meta: dict[str, str],
    cohort_df: pd.DataFrame,
    events_df: pd.DataFrame,
    true_ates: dict[str, float] | None = None,
    run_refutations: bool = True,
    segment_col: str = "user_segment",
    random_state: int = RANDOM_SEED,
) -> tuple[AnalyzeResponse, dict[str, dict[str, dict[str, float]]]]:
    """Run funnel drop-off analysis and causal inference for every treatment feature."""
    funnel_summary, transition_matrix = compute_funnel_and_markov(events_df, funnel_steps)

    diagnostics: list[TreatmentDiagnosticResult] = []
    love_plot_data: dict[str, dict[str, dict[str, float]]] = {}

    for t_col, t_label in treatments_meta.items():
        est = estimate_all_causal_effects(
            cohort_df=cohort_df,
            treatment_col=t_col,
            outcome_col=outcome_col,
            numeric_confounders=CONFOUNDER_NUMERIC,
            categorical_confounders=CONFOUNDER_CATEGORICAL,
            random_state=random_state,
        )
        ref = run_refutation_suite(
            cohort_df=cohort_df,
            treatment_col=t_col,
            outcome_col=outcome_col,
            est=est,
            run_heavy_checks=run_refutations,
            random_state=random_state,
        )
        _, _, smd_details = compute_smd_balance(
            est.X_encoded,
            cohort_df[t_col].to_numpy(dtype=int),
            est.propensities,
            est.encoded_feature_names,
        )
        love_plot_data[t_col] = smd_details

        # Heterogeneous segment CATE using doubly robust psi scores
        seg_cate: dict[str, float] = {}
        if segment_col in cohort_df.columns:
            seg_series = cohort_df[segment_col].astype(str)
            for seg_val in sorted(seg_series.unique()):
                mask = (seg_series == seg_val).to_numpy()
                if np.sum(mask) >= 20:
                    seg_cate[seg_val] = round(float(np.mean(est.psi_scores[mask])), 4)

        treated_n = int((cohort_df[t_col] == 1).sum())
        control_n = int((cohort_df[t_col] == 0).sum())
        verdict = classify_verdict(est.aipw_ate, est.aipw_p_value, ref["refutation_passed"])

        diagnostics.append(
            TreatmentDiagnosticResult(
                treatment=t_col,
                label=t_label,
                treated_count=treated_n,
                control_count=control_n,
                adoption_rate=round(treated_n / max(len(cohort_df), 1), 4),
                naive_lift=est.naive_lift,
                psm_ate=est.psm_ate,
                ipw_ate=est.ipw_ate,
                aipw_ate=est.aipw_ate,
                aipw_ci_low=est.aipw_ci_low,
                aipw_ci_high=est.aipw_ci_high,
                aipw_p_value=est.aipw_p_value,
                selection_bias_gap=round(est.naive_lift - est.aipw_ate, 4),
                max_smd_before=ref["max_smd_before"],
                max_smd_after=ref["max_smd_after"],
                overlap_fraction=ref["overlap_fraction"],
                placebo_ate=ref["placebo_ate"],
                random_confounder_delta=ref["random_confounder_delta"],
                e_value=ref["e_value"],
                refutation_passed=ref["refutation_passed"],
                verdict=verdict,
                segment_cate=seg_cate,
                true_ate=true_ates.get(t_col) if true_ates else None,
            )
        )

    diagnostics.sort(key=lambda d: d.aipw_ate, reverse=True)

    # Identify biggest funnel bottleneck & top causal lever
    worst_step = max(funnel_summary[1:], key=lambda s: s.drop_off_rate)
    top_driver = diagnostics[0]
    top_trap = max(diagnostics, key=lambda d: abs(d.selection_bias_gap))
    recommendation = (
        f"Biggest funnel drop-off is at '{worst_step.step_name}' ({worst_step.drop_off_rate * 100:.1f}% drop). "
        f"Prioritize '{top_driver.label}' (Causal AIPW lift: {top_driver.aipw_ate * 100:+.1f} pp, "
        f"95% CI [{top_driver.aipw_ci_low * 100:+.1f}, {top_driver.aipw_ci_high * 100:+.1f}] pp); "
        f"avoid optimizing '{top_trap.label}' based on naive correlation "
        f"(selection bias gap: {top_trap.selection_bias_gap * 100:+.1f} pp)."
    )

    resp = AnalyzeResponse(
        scenario=scenario_key,
        display_name=display_name,
        outcome_label=outcome_label,
        n_users=int(len(cohort_df)),
        overall_outcome_rate=round(float(cohort_df[outcome_col].mean()), 4),
        funnel_steps=funnel_summary,
        transition_matrix=transition_matrix,
        diagnostics=diagnostics,
        top_recommendation=recommendation,
    )
    return resp, love_plot_data


def analyze_builtin_scenario(
    scenario: str = "saas_study_app",
    n_users: int = 4000,
    run_refutations: bool = True,
    seed: int = RANDOM_SEED,
) -> tuple[AnalyzeResponse, GeneratedScenarioData, dict[str, dict[str, dict[str, float]]]]:
    """Generate scenario cohort + events and run the full diagnostic pipeline."""
    spec = SCENARIO_CONFIGS[scenario]
    gen = generate_scenario_data(scenario=scenario, n_users=n_users, seed=seed)
    treatments_meta = {k: v["label"] for k, v in spec["treatments"].items()}
    resp, love_data = run_diagnostic_for_data(
        scenario_key=scenario,
        display_name=spec["display_name"],
        outcome_col=spec["outcome_name"],
        outcome_label=spec["outcome_label"],
        funnel_steps=spec["funnel_steps"],
        treatments_meta=treatments_meta,
        cohort_df=gen.cohort_df,
        events_df=gen.events_df,
        true_ates=gen.true_ates,
        run_refutations=run_refutations,
        random_state=seed,
    )
    return resp, gen, love_data
