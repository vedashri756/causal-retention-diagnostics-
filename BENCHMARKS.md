# RetainCausal — Causal Recovery Benchmarks & Refutation Results

## Evaluation Protocol
To verify that our causal inference pipeline accurately recovers true product lift from confounded observational logs (without relying on clean randomized A/B tests), we benchmarked 4 estimators across **3 product scenarios** and **11 product features** (`N = 4,500` users per scenario) generated from Structural Causal Models (SCMs) with known counterfactual lift (`ATE_true`):

1. **Naive Observational Difference**: `E[Y | T=1] - E[Y | T=0]` (unadjusted correlation)
2. **Propensity Score Matching (PSM)**: 1:1 nearest-neighbor logit caliper matching (`0.25 SD`)
3. **Stabilized Hajek IPW**: Inverse Probability Weighting with `[0.03, 0.97]` clipping
4. **5-Fold Cross-Fitted AIPW (Doubly Robust)**: Combines cross-fitted Logistic propensity scores with `HistGradientBoosting` outcome models (`mu_1(X), mu_0(X)`)

## Overall ATE Recovery Error (MAE vs. True Causal Lift across 11 Features)

| Estimator | Mean Absolute Error (MAE) | Error Reduction vs. Naive |
| --- | ---: | ---: |
| Naive Observational Difference | 0.0959 | — |
| PSM (1:1 Caliper) | 0.0116 | 87.9% |
| Hajek IPW | 0.0103 | 89.3% |
| **5-Fold Cross-Fitted AIPW** | **0.0115** | **88.0%** |

## Scenario-by-Scenario Breakdown

### 1. SaaS / Student Study App Onboarding (`N = 4,500`, `51.93%` Week-1 Retention)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Interactive Starter Template | +0.166 | +0.249 | +0.175 | +0.169 | **+0.166** | 0.004 | -0.015 | Validated Causal Driver (+) |
| Teammate Invite within 24h | +0.147 | +0.242 | +0.156 | +0.148 | **+0.147** | 0.026 | +0.002 | Validated Causal Driver (+) |
| Dark Mode Enabled *(Selection Trap)* | 0.000 | +0.189 | 0.000 | -0.001 | **-0.017** | 0.115 | +0.023 | Spurious Correlation (Selection Bias) |
| Aggressive Push Permission Modal | -0.088 | -0.028 | -0.104 | -0.105 | **-0.102** | 0.004 | +0.007 | Validated Causal Friction (-) |

### 2. Indie E-Commerce Checkout Funnel (`N = 4,500`, `52.31%` 48h Conversion)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| One-Click Guest Checkout | +0.145 | +0.212 | +0.151 | +0.149 | **+0.144** | 0.003 | +0.009 | Validated Causal Driver (+) |
| Guaranteed Delivery ETA Badge | +0.093 | +0.169 | +0.098 | +0.101 | **+0.102** | 0.005 | -0.000 | Validated Causal Driver (+) |
| Visited Shipping FAQ *(Selection Trap)* | 0.000 | +0.169 | +0.027 | +0.024 | **+0.022** | 0.043 | +0.005 | Spurious Correlation (Selection Bias) |
| Exit-Intent Promo Spin Wheel | -0.075 | -0.004 | -0.069 | -0.067 | **-0.066** | 0.003 | -0.006 | Validated Causal Friction (-) |

### 3. Creator Newsletter & Community Portal (`N = 4,500`, `45.82%` Day-14 Retention)
| Feature | True ATE | Naive Diff | PSM | IPW | Cross-Fitted AIPW | Post-IPW Max SMD | Placebo ATE | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3-Tap Topic Preference Quiz | +0.160 | +0.226 | +0.154 | +0.168 | **+0.170** | 0.008 | +0.005 | Validated Causal Driver (+) |
| Opened Author Bio Modal *(Selection Trap)* | 0.000 | +0.140 | +0.024 | -0.010 | **-0.010** | 0.056 | -0.000 | Spurious Correlation (Selection Bias) |
| Day-1 Hard Paywall Gate | -0.120 | -0.081 | -0.140 | -0.150 | **-0.155** | 0.009 | +0.004 | Validated Causal Friction (-) |
