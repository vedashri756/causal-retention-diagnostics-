"""Observational causal effect estimators with 5-fold cross-fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import logit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class CausalEstimateBundle:
    """Intermediate arrays and point estimates from multiple causal estimators."""

    naive_lift: float
    psm_ate: float
    ipw_ate: float
    aipw_ate: float
    aipw_ci_low: float
    aipw_ci_high: float
    aipw_p_value: float
    propensities: np.ndarray
    psi_scores: np.ndarray
    matched_treated_idx: np.ndarray
    matched_control_idx: np.ndarray
    X_encoded: np.ndarray
    encoded_feature_names: list[str]


def encode_confounders(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Standardize numeric confounders and one-hot encode categorical confounders."""
    active_num = [c for c in numeric_cols if c in df.columns]
    active_cat = [c for c in categorical_cols if c in df.columns]

    transformers = []
    if active_num:
        transformers.append(("num", StandardScaler(), active_num))
    if active_cat:
        transformers.append(
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), active_cat)
        )
    if not transformers:
        raise ValueError("No valid confounder columns found in cohort DataFrame.")

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X_enc = ct.fit_transform(df)
    feat_names = list(ct.get_feature_names_out())
    return np.asarray(X_enc, dtype=float), feat_names


def _fit_propensity_scores(
    X: np.ndarray,
    T: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Compute cross-fitted propensity scores P(T=1 | X) clipped to [0.03, 0.97]."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    e_hat = np.empty(len(T), dtype=float)
    for tr_idx, va_idx in skf.split(X, T):
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X[tr_idx], T[tr_idx])
        e_hat[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
    return np.clip(e_hat, 0.03, 0.97)


def _propensity_score_matching(
    e_hat: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    caliper_std: float = 0.25,
) -> tuple[float, np.ndarray, np.ndarray]:
    """1:1 Nearest-neighbor caliper matching on logit propensity score."""
    z = logit(np.clip(e_hat, 0.01, 0.99))
    caliper = caliper_std * float(np.std(z) + 1e-8)

    idx_t = np.where(T == 1)[0]
    idx_c = np.where(T == 0)[0]
    if len(idx_t) == 0 or len(idx_c) == 0:
        return 0.0, np.array([], dtype=int), np.array([], dtype=int)

    # Match treated -> nearest control (ATT) and control -> nearest treated (ATC) for ATE
    tree_c = cKDTree(z[idx_c].reshape(-1, 1))
    dist_tc, nn_c = tree_c.query(z[idx_t].reshape(-1, 1), k=1)
    valid_t = dist_tc <= caliper
    matched_t_idx = idx_t[valid_t]
    matched_c_for_t = idx_c[nn_c[valid_t]]

    tree_t = cKDTree(z[idx_t].reshape(-1, 1))
    dist_ct, nn_t = tree_t.query(z[idx_c].reshape(-1, 1), k=1)
    valid_c = dist_ct <= caliper
    matched_c_idx = idx_c[valid_c]
    matched_t_for_c = idx_t[nn_t[valid_c]]

    if len(matched_t_idx) == 0 and len(matched_c_idx) == 0:
        return 0.0, np.array([], dtype=int), np.array([], dtype=int)

    att = float(np.mean(Y[matched_t_idx] - Y[matched_c_for_t])) if len(matched_t_idx) > 0 else 0.0
    atc = float(np.mean(Y[matched_t_for_c] - Y[matched_c_idx])) if len(matched_c_idx) > 0 else 0.0
    n_t = len(matched_t_idx)
    n_c = len(matched_c_idx)
    ate = (n_t * att + n_c * atc) / max(n_t + n_c, 1)
    return float(ate), matched_t_idx, matched_c_for_t


def _hajek_ipw(e_hat: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
    """Stabilized Hajek Inverse Probability Weighting ATE estimator."""
    w1 = T / e_hat
    w0 = (1.0 - T) / (1.0 - e_hat)
    mu1 = float(np.sum(w1 * Y) / max(np.sum(w1), 1e-8))
    mu0 = float(np.sum(w0 * Y) / max(np.sum(w0), 1e-8))
    return mu1 - mu0


def _cross_fitted_aipw(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    e_hat: np.ndarray,
    n_splits: int = 5,
    max_iter: int = 100,
    random_state: int = 42,
) -> tuple[float, float, float, float, np.ndarray]:
    """5-fold cross-fitted Augmented Inverse Probability Weighting (Doubly Robust) ATE."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    mu1_hat = np.empty(len(Y), dtype=float)
    mu0_hat = np.empty(len(Y), dtype=float)

    for tr_idx, va_idx in skf.split(X, T):
        tr_t1 = tr_idx[T[tr_idx] == 1]
        tr_t0 = tr_idx[T[tr_idx] == 0]

        m1 = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=max_iter,
            learning_rate=0.06,
            min_samples_leaf=25,
            random_state=random_state,
        )
        m0 = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=max_iter,
            learning_rate=0.06,
            min_samples_leaf=25,
            random_state=random_state,
        )

        m1.fit(X[tr_t1], Y[tr_t1])
        m0.fit(X[tr_t0], Y[tr_t0])

        mu1_hat[va_idx] = m1.predict_proba(X[va_idx])[:, 1]
        mu0_hat[va_idx] = m0.predict_proba(X[va_idx])[:, 1]

    psi = (
        (mu1_hat - mu0_hat)
        + (T * (Y - mu1_hat) / e_hat)
        - ((1.0 - T) * (Y - mu0_hat) / (1.0 - e_hat))
    )
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    ci_low = ate - 1.96 * se
    ci_high = ate + 1.96 * se
    z_stat = abs(ate) / max(se, 1e-8)
    p_val = float(2.0 * (1.0 - norm.cdf(z_stat)))
    return ate, ci_low, ci_high, p_val, psi


def estimate_all_causal_effects(
    cohort_df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    numeric_confounders: list[str],
    categorical_confounders: list[str],
    random_state: int = 42,
) -> CausalEstimateBundle:
    """Run Naive, PSM, IPW, and Cross-Fitted AIPW estimators for a binary treatment."""
    X_enc, feat_names = encode_confounders(cohort_df, numeric_confounders, categorical_confounders)
    T = cohort_df[treatment_col].to_numpy(dtype=int)
    Y = cohort_df[outcome_col].to_numpy(dtype=float)

    naive_lift = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0]))
    e_hat = _fit_propensity_scores(X_enc, T, random_state=random_state)
    psm_ate, m_t, m_c = _propensity_score_matching(e_hat, T, Y)
    ipw_ate = _hajek_ipw(e_hat, T, Y)
    aipw_ate, ci_low, ci_high, p_val, psi = _cross_fitted_aipw(
        X_enc, T, Y, e_hat, random_state=random_state
    )

    return CausalEstimateBundle(
        naive_lift=round(naive_lift, 4),
        psm_ate=round(psm_ate, 4),
        ipw_ate=round(ipw_ate, 4),
        aipw_ate=round(aipw_ate, 4),
        aipw_ci_low=round(ci_low, 4),
        aipw_ci_high=round(ci_high, 4),
        aipw_p_value=round(p_val, 6),
        propensities=e_hat,
        psi_scores=psi,
        matched_treated_idx=m_t,
        matched_control_idx=m_c,
        X_encoded=X_enc,
        encoded_feature_names=feat_names,
    )
