"""Central scenario specs, confounder definitions, and causal diagnostic thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RANDOM_SEED = 42

# Pre-treatment confounders used across observational causal adjustment
CONFOUNDER_NUMERIC = [
    "intent_score",
    "sessions_day1",
    "onboarding_seconds",
]
CONFOUNDER_CATEGORICAL = [
    "acquisition_channel",
    "device_type",
    "user_segment",
]

# Product scenario specifications with ground-truth Structural Causal Model (SCM) parameters.
# Used both to benchmark causal estimators against known true lift and to power interactive demos.
SCENARIO_CONFIGS: dict[str, dict] = {
    "saas_study_app": {
        "display_name": "SaaS / Student Study App Onboarding",
        "description": (
            "Diagnosing Week-1 retention in a collaborative study & notes app. "
            "Includes a classic selection-bias trap (power users enable Dark Mode) vs. real causal drivers."
        ),
        "outcome_name": "week1_retained",
        "outcome_label": "7-Day Retention",
        "funnel_steps": [
            "signup",
            "profile_setup",
            "first_workspace_created",
            "active_session_day2",
            "week1_retained",
        ],
        "treatments": {
            "completed_interactive_template": {
                "label": "Interactive Starter Template",
                "true_ate": 0.135,
                "selection_bias": 0.04,
                "segment_boost": {"student_org": 0.05, "solo_learner": 0.01, "team_lead": 0.04},
                "base_adoption": 0.42,
            },
            "invited_teammate_24h": {
                "label": "Teammate Invite within 24h",
                "true_ate": 0.115,
                "selection_bias": 0.10,
                "segment_boost": {"student_org": 0.08, "solo_learner": -0.04, "team_lead": 0.09},
                "base_adoption": 0.30,
            },
            "dark_mode_enabled": {
                "label": "Dark Mode Enabled (Selection Trap)",
                "true_ate": 0.000,
                "selection_bias": 0.34,
                "segment_boost": {"student_org": 0.0, "solo_learner": 0.0, "team_lead": 0.0},
                "base_adoption": 0.46,
            },
            "aggressive_push_modal": {
                "label": "Aggressive Push Permission Modal",
                "true_ate": -0.065,
                "selection_bias": 0.02,
                "segment_boost": {"student_org": -0.01, "solo_learner": -0.04, "team_lead": -0.02},
                "base_adoption": 0.52,
            },
        },
    },
    "ecommerce_checkout": {
        "display_name": "Indie E-Commerce Checkout Funnel",
        "description": (
            "Diagnosing 48h checkout completion. Separates high-intent coupon hunters "
            "from genuine checkout-UX improvements."
        ),
        "outcome_name": "purchased_48h",
        "outcome_label": "48-Hour Checkout Conversion",
        "funnel_steps": [
            "landing_visit",
            "product_viewed",
            "added_to_cart",
            "checkout_started",
            "purchased_48h",
        ],
        "treatments": {
            "one_click_guest_checkout": {
                "label": "One-Click Guest Checkout",
                "true_ate": 0.115,
                "selection_bias": 0.03,
                "segment_boost": {"student_org": 0.02, "solo_learner": 0.04, "team_lead": 0.03},
                "base_adoption": 0.44,
            },
            "delivery_eta_badge": {
                "label": "Guaranteed Delivery ETA Badge",
                "true_ate": 0.075,
                "selection_bias": 0.05,
                "segment_boost": {"student_org": 0.01, "solo_learner": 0.02, "team_lead": 0.03},
                "base_adoption": 0.50,
            },
            "visited_faq_page": {
                "label": "Visited Shipping FAQ (Selection Trap)",
                "true_ate": 0.000,
                "selection_bias": 0.29,
                "segment_boost": {"student_org": 0.0, "solo_learner": 0.0, "team_lead": 0.0},
                "base_adoption": 0.38,
            },
            "exit_intent_spin_wheel": {
                "label": "Exit-Intent Promo Spin Wheel",
                "true_ate": -0.055,
                "selection_bias": 0.01,
                "segment_boost": {"student_org": -0.02, "solo_learner": -0.01, "team_lead": -0.04},
                "base_adoption": 0.40,
            },
        },
    },
    "community_newsletter": {
        "display_name": "Creator Newsletter & Community Portal",
        "description": (
            "Diagnosing 14-day reader retention. Evaluates topic personalization, "
            "weekly digest previews, and paywall timing."
        ),
        "outcome_name": "day14_retained",
        "outcome_label": "14-Day Reader Retention",
        "funnel_steps": [
            "article_landed",
            "scrolled_50pct",
            "newsletter_subscribed",
            "second_issue_opened",
            "day14_retained",
        ],
        "treatments": {
            "topic_onboarding_quiz": {
                "label": "3-Tap Topic Preference Quiz",
                "true_ate": 0.120,
                "selection_bias": 0.06,
                "segment_boost": {"student_org": 0.04, "solo_learner": 0.05, "team_lead": 0.02},
                "base_adoption": 0.45,
            },
            "bio_modal_opened": {
                "label": "Opened Author Bio Modal (Selection Trap)",
                "true_ate": 0.000,
                "selection_bias": 0.31,
                "segment_boost": {"student_org": 0.0, "solo_learner": 0.0, "team_lead": 0.0},
                "base_adoption": 0.36,
            },
            "hard_paywall_day1": {
                "label": "Day-1 Hard Paywall Gate",
                "true_ate": -0.095,
                "selection_bias": 0.04,
                "segment_boost": {"student_org": -0.04, "solo_learner": -0.03, "team_lead": 0.01},
                "base_adoption": 0.34,
            },
        },
    },
}
