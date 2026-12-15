# Causal Retention Diagnostics — Benchmarks & Refutation Results

## Evaluation Protocol
To verify that our causal inference pipeline accurately recovers true product lift from confounded observational logs (without relying on clean randomized A/B tests), we benchmarked 4 estimators across **3 product scenarios** and **11 product features** (`N = 4,000` users per scenario) generated from Structural Causal Models (SCMs) with known counterfactual lift (`ATE_true`):

1. **Naive Observational Difference**: `E[Y | T=1] - E[Y | T=0]` (unadjusted correlation)
2. **Propensity Score Matching (PSM)**: 1:1 nearest-neighbor logit caliper matching (`0.25 SD`)
3. **Stabilized Hajek IPW**: Inverse Probability Weighting with `[0.03, 0.97]` clipping
4. **5-Fold Cross-Fitted AIPW (Doubly Robust)**: Combines cross-fitted Logistic propensity scores with `HistGradientBoosting` outcome models (`mu_1(X), mu_0(X)`)

## Overall ATE Recovery Error (MAE vs. True Causal Lift across 11 Features)

| Estimator | Mean Absolute Error (MAE) | Error Reduction vs. Naive |
| --- | ---: | ---: |
| Naive Observational Difference | 0.0969 | — |
| PSM (1:1 Caliper) | 0.0201 | 79.3% |
| Hajek IPW | 0.0096 | 90.1% |
| **5-Fold Cross-Fitted AIPW** | **0.0103** | **89.4%** |

## Scenario-by-Scenario Breakdown

### 1. SaaS / Student Study App Onboarding (`N = 4,000`, `50.98%` Week-1 Retention)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Interactive Starter Template | +0.166 | +0.242 | +0.188 | +0.169 | **+0.170** | 0.008 | -0.001 | Validated Causal Driver (+) |
| Teammate Invite within 24h | +0.148 | +0.234 | +0.107 | +0.122 | **+0.118** | 0.019 | +0.003 | Validated Causal Driver (+) |
| Dark Mode Enabled *(Selection Trap)* | 0.000 | +0.179 | -0.042 | -0.005 | **-0.019** | 0.118 | +0.003 | Spurious Correlation (Selection Bias) |
| Aggressive Push Permission Modal | -0.088 | -0.004 | -0.075 | -0.078 | **-0.079** | 0.005 | -0.009 | Validated Causal Friction (-) |

### 2. Indie E-Commerce Checkout Funnel (`N = 4,000`, `50.05%` 48h Conversion)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| One-Click Guest Checkout | +0.145 | +0.197 | +0.154 | +0.137 | **+0.138** | 0.006 | -0.008 | Validated Causal Driver (+) |
| Guaranteed Delivery ETA Badge | +0.093 | +0.163 | +0.070 | +0.086 | **+0.091** | 0.002 | +0.017 | Validated Causal Driver (+) |
| Visited Shipping FAQ *(Selection Trap)* | 0.000 | +0.187 | -0.006 | +0.007 | **-0.001** | 0.063 | +0.005 | Spurious Correlation (Selection Bias) |
| Exit-Intent Promo Spin Wheel | -0.075 | -0.029 | -0.090 | -0.087 | **-0.085** | 0.004 | +0.001 | Validated Causal Friction (-) |

### 3. Creator Newsletter & Community Portal (`N = 4,000`, `46.90%` Day-14 Retention)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3-Tap Topic Preference Quiz | +0.160 | +0.204 | +0.133 | +0.145 | **+0.144** | 0.004 | -0.002 | Validated Causal Driver (+) |
| Opened Author Bio Modal *(Selection Trap)* | 0.000 | +0.154 | -0.014 | +0.004 | **+0.006** | 0.051 | -0.017 | Spurious Correlation (Selection Bias) |
| Day-1 Hard Paywall Gate | -0.120 | -0.033 | -0.110 | -0.109 | **-0.110** | 0.011 | -0.011 | Validated Causal Friction (-) |
