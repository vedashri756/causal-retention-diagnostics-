"""Streamlit dashboard for funnel drop-off & causal retention diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from retain_causal.config import ARTIFACTS_DIR, SCENARIO_CONFIGS
from retain_causal.data.generator import generate_scenario_data
from retain_causal.data.schema import validate_cohort_df, validate_events_df
from retain_causal.pipeline import analyze_builtin_scenario, run_diagnostic_for_data

st.set_page_config(
    page_title="Causal Retention Diagnostics",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def _load_precomputed_cache() -> dict:
    path = ARTIFACTS_DIR / "precomputed_scenarios.joblib"
    if path.exists():
        return joblib.load(path)
    return {}


@st.cache_data(show_spinner=False)
def _cached_builtin_analysis(scenario: str, n_users: int, run_refutations: bool):
    pre = _load_precomputed_cache()
    key = (scenario, n_users, run_refutations)
    if key in pre:
        resp, love_data = pre[key]
        return resp, None, love_data
    return analyze_builtin_scenario(
        scenario=scenario,
        n_users=n_users,
        run_refutations=run_refutations,
    )


def main() -> None:
    st.title("Causal Retention & Funnel Diagnostics")
    st.caption(
        "Separates genuine causal retention drivers from selection bias in observational clickstream data "
        "using Markov funnel graphs, Propensity Score Matching, IPW, 5-fold Cross-Fitted AIPW, and refutation checks."
    )

    up_cohort = None
    up_events = None
    selected = "saas_study_app"
    n_users = 4000

    with st.sidebar:
        st.header("Diagnostic Data Source")
        mode = st.radio("Mode", ["Built-in Product Scenario", "Upload Custom Cohort & Events CSV"])

        if mode == "Built-in Product Scenario":
            scenario_keys = list(SCENARIO_CONFIGS.keys())
            selected = st.selectbox(
                "Select Scenario",
                scenario_keys,
                format_func=lambda k: SCENARIO_CONFIGS[k]["display_name"],
            )
            st.info(SCENARIO_CONFIGS[selected]["description"])
            n_users = st.slider("Sample Size (Users)", 1500, 8000, 4000, step=500)
            run_ref = st.checkbox("Run Placebo & Confounder Refutation Tests", value=True)
        else:
            sample_gen = generate_scenario_data("saas_study_app", n_users=1500)
            st.download_button(
                "Download Sample Cohort CSV",
                data=sample_gen.cohort_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_cohort.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download Sample Events CSV",
                data=sample_gen.events_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_events.csv",
                mime="text/csv",
            )
            up_cohort = st.file_uploader("Upload User Cohort CSV", type=["csv"])
            up_events = st.file_uploader("Upload Funnel Events CSV", type=["csv"])
            run_ref = st.checkbox("Run Placebo & Confounder Refutation Tests", value=True)

    # Run causal estimation in the main container (instant when precomputed)
    pre = _load_precomputed_cache()
    if mode == "Built-in Product Scenario" and (selected, n_users, run_ref) in pre:
        resp, _, love_data = _cached_builtin_analysis(selected, n_users, run_ref)
    else:
        with st.spinner("Running cross-fitted causal estimators & refutation suite..."):
            if mode == "Built-in Product Scenario":
                resp, gen_data, love_data = _cached_builtin_analysis(selected, n_users, run_ref)
            elif up_cohort is not None and up_events is not None:
                c_df = pd.read_csv(up_cohort)
                e_df = validate_events_df(pd.read_csv(up_events))
                spec = SCENARIO_CONFIGS["saas_study_app"]
                t_cols = list(spec["treatments"].keys())
                c_df = validate_cohort_df(
                    c_df,
                    outcome_col=spec["outcome_name"],
                    treatment_cols=t_cols,
                    confounder_cols=["intent_score", "sessions_day1", "onboarding_seconds"],
                )
                resp, love_data = run_diagnostic_for_data(
                    scenario_key="custom_upload",
                    display_name="Custom Uploaded Cohort",
                    outcome_col=spec["outcome_name"],
                    outcome_label="Target Outcome",
                    funnel_steps=spec["funnel_steps"],
                    treatments_meta={k: v["label"] for k, v in spec["treatments"].items()},
                    cohort_df=c_df,
                    events_df=e_df,
                    run_refutations=run_ref,
                )
            else:
                st.info("Showing sample SaaS preview until both CSVs are uploaded.")
                resp, gen_data, love_data = _cached_builtin_analysis("saas_study_app", 3000, run_ref)

    # Top KPI summary
    worst_step = max(resp.funnel_steps[1:], key=lambda s: s.drop_off_rate)
    top_driver = resp.diagnostics[0]
    top_trap = max(resp.diagnostics, key=lambda d: abs(d.selection_bias_gap))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Users Analyzed", f"{resp.n_users:,}", f"{resp.overall_outcome_rate * 100:.1f}% {resp.outcome_label}")
    k2.metric(
        "Biggest Funnel Bottleneck",
        worst_step.step_name,
        f"-{worst_step.drop_off_rate * 100:.1f}% step drop",
        delta_color="inverse",
    )
    k3.metric(
        "Top Causal Driver (AIPW)",
        top_driver.label.split("(")[0].strip(),
        f"{top_driver.aipw_ate * 100:+.1f} pp lift",
    )
    k4.metric(
        "Largest Selection Bias Trap",
        top_trap.label.split("(")[0].strip(),
        f"{top_trap.selection_bias_gap * 100:+.1f} pp naive bias",
        delta_color="off",
    )

    st.success(f"**Diagnostic Recommendation:** {resp.top_recommendation}")

    tab_causal, tab_funnel, tab_trust = st.tabs(
        ["Causal Lift vs. Selection Bias", "Funnel Drop-Off & Markov Graph", "Covariate Balance & Refutations"]
    )

    with tab_causal:
        st.subheader("Naive Correlation vs. Cross-Fitted Doubly Robust (AIPW) Lift")
        diag_df = pd.DataFrame([d.model_dump() for d in resp.diagnostics])

        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Bar(
                name="Naive Observational Diff",
                x=diag_df["label"],
                y=diag_df["naive_lift"] * 100,
                marker_color="#94a3b8",
            )
        )
        fig_cmp.add_trace(
            go.Bar(
                name="Causal AIPW Lift (95% CI)",
                x=diag_df["label"],
                y=diag_df["aipw_ate"] * 100,
                marker_color=["#16a34a" if v > 0.02 else ("#dc2626" if v < -0.02 else "#eab308") for v in diag_df["aipw_ate"]],
                error_y=dict(
                    type="data",
                    array=((diag_df["aipw_ci_high"] - diag_df["aipw_ate"]) * 100).tolist(),
                    visible=True,
                ),
            )
        )
        if diag_df["true_ate"].notna().all():
            fig_cmp.add_trace(
                go.Scatter(
                    name="True SCM Lift (Ground Truth)",
                    x=diag_df["label"],
                    y=diag_df["true_ate"] * 100,
                    mode="markers",
                    marker=dict(size=12, symbol="diamond", color="#1d4ed8"),
                )
            )
        fig_cmp.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig_cmp.update_layout(
            barmode="group",
            height=400,
            yaxis_title="Retention / Conversion Lift (percentage points)",
            margin=dict(l=10, r=10, t=25, b=10),
        )
        st.plotly_chart(fig_cmp)

        display_cols = [
            "label",
            "adoption_rate",
            "naive_lift",
            "psm_ate",
            "ipw_ate",
            "aipw_ate",
            "selection_bias_gap",
            "aipw_p_value",
            "verdict",
        ]
        if diag_df["true_ate"].notna().all():
            display_cols.insert(2, "true_ate")
        st.dataframe(diag_df[display_cols], width="stretch", hide_index=True)

        st.subheader("Heterogeneous Treatment Effects (Segment CATE)")
        seg_rows = []
        for d in resp.diagnostics:
            for seg_name, seg_val in d.segment_cate.items():
                seg_rows.append({"Feature": d.label, "Segment": seg_name, "Causal Lift (pp)": round(seg_val * 100, 2)})
        if seg_rows:
            seg_df = pd.DataFrame(seg_rows)
            fig_seg = go.Figure()
            for seg_name, grp in seg_df.groupby("Segment"):
                fig_seg.add_trace(go.Bar(name=seg_name, x=grp["Feature"], y=grp["Causal Lift (pp)"]))
            fig_seg.update_layout(barmode="group", height=340, yaxis_title="Segment Lift (pp)", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_seg)

    with tab_funnel:
        c_left, c_right = st.columns(2)
        f_df = pd.DataFrame([s.model_dump() for s in resp.funnel_steps])

        with c_left:
            st.subheader("Step-by-Step User Funnel")
            fig_fun = go.Figure(
                go.Funnel(
                    y=f_df["step_name"],
                    x=f_df["users_reached"],
                    textinfo="value+percent initial",
                )
            )
            fig_fun.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_fun)

        with c_right:
            st.subheader("Markov Next-State Transition Probabilities")
            tm_df = pd.DataFrame(resp.transition_matrix).T.fillna(0.0)
            fig_hm = go.Figure(
                go.Heatmap(
                    z=tm_df.values,
                    x=tm_df.columns.tolist(),
                    y=tm_df.index.tolist(),
                    text=[[f"{v:.1%}" for v in row] for row in tm_df.values],
                    texttemplate="%{text}",
                    colorscale="Blues",
                )
            )
            fig_hm.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_hm)

        st.dataframe(f_df, width="stretch", hide_index=True)

    with tab_trust:
        st.subheader("Covariate Balance Love Plot (Standardized Mean Difference)")
        chosen_t = st.selectbox(
            "Inspect Balance for Feature",
            options=[d.treatment for d in resp.diagnostics],
            format_func=lambda k: next(d.label for d in resp.diagnostics if d.treatment == k),
        )
        smd_map = love_data.get(chosen_t, {})
        if smd_map:
            love_df = pd.DataFrame(
                [{"Confounder": k, **v} for k, v in smd_map.items()]
            ).sort_values("smd_before", ascending=True)
            fig_love = go.Figure()
            fig_love.add_trace(
                go.Scatter(x=love_df["smd_before"], y=love_df["Confounder"], mode="markers", name="Unadjusted (Before)", marker=dict(size=10, color="#dc2626"))
            )
            fig_love.add_trace(
                go.Scatter(x=love_df["smd_after"], y=love_df["Confounder"], mode="markers", name="IPW Adjusted (After)", marker=dict(size=10, color="#16a34a"))
            )
            fig_love.add_vline(x=0.10, line_dash="dash", line_color="#475569", annotation_text="0.10 Balance Threshold")
            fig_love.update_layout(height=360, xaxis_title="|Standardized Mean Difference|", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_love)

        st.subheader("Refutation & Sensitivity Scorecard")
        ref_cols = [
            "label",
            "max_smd_before",
            "max_smd_after",
            "overlap_fraction",
            "placebo_ate",
            "random_confounder_delta",
            "e_value",
            "refutation_passed",
        ]
        st.dataframe(diag_df[ref_cols], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
