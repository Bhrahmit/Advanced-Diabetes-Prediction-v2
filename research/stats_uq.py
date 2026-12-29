#!/usr/bin/env python3
"""
stats_uq.py — Statistical utilities for uncertainty quantification.

Provides:
  - bootstrap_ci():        Bootstrap confidence intervals for any metric
  - delong_test():         DeLong test for comparing two AUCs
  - mcnemar_test():        McNemar's test for paired binary predictions
  - holm_correction():     Holm-Bonferroni multiple testing correction
  - nadeau_bengio_ttest(): Corrected repeated k-fold t-test
"""

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss


# ═══════════════════════════════════════════════════════════════════════════
#  Bootstrap confidence intervals
# ═══════════════════════════════════════════════════════════════════════════

def bootstrap_ci(y_true, y_score, metric_fn, B=2000, alpha=0.05,
                 random_state=42):
    """
    Compute a bootstrap percentile confidence interval for a given metric.

    Parameters
    ----------
    y_true : array-like, shape (n,)
    y_score : array-like, shape (n,)
        Predicted probabilities or scores.
    metric_fn : callable(y_true, y_score) -> float
    B : int
        Number of bootstrap samples.
    alpha : float
        Significance level (0.05 → 95% CI).
    random_state : int

    Returns
    -------
    point : float
        Point estimate on the original sample.
    ci_low : float
    ci_high : float
    boot_dist : np.ndarray, shape (B,)
        Full bootstrap distribution.
    """
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)

    point = metric_fn(y_true, y_score)

    boot_vals = np.zeros(B)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        # Skip degenerate samples (single class)
        if len(np.unique(yt)) < 2:
            boot_vals[b] = np.nan
        else:
            try:
                boot_vals[b] = metric_fn(yt, ys)
            except Exception:
                boot_vals[b] = np.nan

    # Drop NaNs
    boot_vals = boot_vals[~np.isnan(boot_vals)]

    ci_low = np.percentile(boot_vals, 100 * alpha / 2)
    ci_high = np.percentile(boot_vals, 100 * (1 - alpha / 2))

    return point, ci_low, ci_high, boot_vals


def bootstrap_ci_f1(y_true, y_pred, B=2000, alpha=0.05, random_state=42):
    """Bootstrap CI for F1 score (binary predictions, not probabilities)."""
    def f1_fn(yt, yp):
        return f1_score(yt, (yp >= 0.5).astype(int), zero_division=0)
    return bootstrap_ci(y_true, y_pred, f1_fn, B=B, alpha=alpha,
                        random_state=random_state)


# ═══════════════════════════════════════════════════════════════════════════
#  DeLong test for comparing two AUCs
# ═══════════════════════════════════════════════════════════════════════════

def _auc_variance_components(y_true, y_score):
    """Compute the DeLong variance components for AUC."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    m = len(pos)
    n = len(neg)

    # Placement values
    V10 = np.zeros(m)
    for i in range(m):
        V10[i] = np.mean(pos[i] > neg) + 0.5 * np.mean(pos[i] == neg)

    V01 = np.zeros(n)
    for j in range(n):
        V01[j] = np.mean(pos > neg[j]) + 0.5 * np.mean(pos == neg[j])

    return V10, V01, m, n


def delong_test(y_true, y_score_a, y_score_b):
    """
    DeLong test for the difference between two correlated AUCs.

    Returns
    -------
    auc_a : float
    auc_b : float
    z_stat : float
    p_value : float (two-sided)
    """
    y_true = np.asarray(y_true)
    y_score_a = np.asarray(y_score_a)
    y_score_b = np.asarray(y_score_b)

    auc_a = roc_auc_score(y_true, y_score_a)
    auc_b = roc_auc_score(y_true, y_score_b)

    V10_a, V01_a, m, n = _auc_variance_components(y_true, y_score_a)
    V10_b, V01_b, _, _ = _auc_variance_components(y_true, y_score_b)

    # Covariance matrix of (AUC_a, AUC_b)
    S10 = np.cov(np.column_stack([V10_a, V10_b]).T)
    S01 = np.cov(np.column_stack([V01_a, V01_b]).T)

    S = S10 / m + S01 / n

    # Variance of the difference
    L = np.array([1, -1])
    var_diff = L @ S @ L

    if var_diff <= 0:
        return auc_a, auc_b, 0.0, 1.0

    z = (auc_a - auc_b) / np.sqrt(var_diff)
    p = 2 * stats.norm.sf(abs(z))

    return auc_a, auc_b, float(z), float(p)


# ═══════════════════════════════════════════════════════════════════════════
#  McNemar's test
# ═══════════════════════════════════════════════════════════════════════════

def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """
    McNemar's test for paired nominal data.

    Tests whether two classifiers have the same error rate.

    Returns
    -------
    b : int  — cases where A wrong, B right
    c : int  — cases where A right, B wrong
    chi2 : float
    p_value : float
    """
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)

    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # b = A wrong, B right
    b = int(np.sum(~correct_a & correct_b))
    # c = A right, B wrong
    c = int(np.sum(correct_a & ~correct_b))

    if b + c == 0:
        return b, c, 0.0, 1.0

    # McNemar with continuity correction
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1.0 - stats.chi2.cdf(chi2, df=1)

    return b, c, float(chi2), float(p)


# ═══════════════════════════════════════════════════════════════════════════
#  Holm-Bonferroni correction
# ═══════════════════════════════════════════════════════════════════════════

def holm_correction(p_values, alpha=0.05):
    """
    Holm-Bonferroni step-down procedure for multiple testing correction.

    Parameters
    ----------
    p_values : dict or list
        If dict: {name: p_value}. If list: [(name, p_value), ...].
    alpha : float

    Returns
    -------
    results : list of dict
        Each with keys: name, p_raw, p_adjusted, reject
    """
    if isinstance(p_values, dict):
        items = list(p_values.items())
    else:
        items = list(p_values)

    m = len(items)
    # Sort by p-value ascending
    sorted_items = sorted(items, key=lambda x: x[1])

    results = []
    for rank, (name, p_raw) in enumerate(sorted_items):
        adjusted = min(p_raw * (m - rank), 1.0)
        results.append({
            "name": name,
            "p_raw": p_raw,
            "p_adjusted": adjusted,
            "reject": adjusted < alpha,
        })

    # Enforce monotonicity (adjusted p-values should be non-decreasing)
    for i in range(1, len(results)):
        results[i]["p_adjusted"] = max(
            results[i]["p_adjusted"], results[i - 1]["p_adjusted"]
        )
        results[i]["reject"] = results[i]["p_adjusted"] < alpha

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  Nadeau-Bengio corrected t-test for repeated hold-out
# ═══════════════════════════════════════════════════════════════════════════

def nadeau_bengio_ttest(scores_a, scores_b, n_train, n_test):
    """
    Corrected repeated measures t-test (Nadeau & Bengio, 2003).

    Accounts for the non-independence of overlapping training sets
    in repeated hold-out or repeated k-fold cross-validation.

    Parameters
    ----------
    scores_a : array-like, shape (n_repeats,)
        Metric values for model A across repeats.
    scores_b : array-like, shape (n_repeats,)
        Metric values for model B across repeats.
    n_train : int
        Size of training set in each repeat.
    n_test : int
        Size of test set in each repeat.

    Returns
    -------
    t_stat : float
    p_value : float (two-sided)
    mean_diff : float
    """
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)

    diffs = scores_a - scores_b
    n = len(diffs)

    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)

    # Nadeau-Bengio correction factor
    # variance_corrected = (1/n + n_test/n_train) * var
    correction = (1.0 / n) + (n_test / n_train)
    var_corrected = correction * var_diff

    if var_corrected <= 0:
        return 0.0, 1.0, mean_diff

    t_stat = mean_diff / np.sqrt(var_corrected)
    # Degrees of freedom = n - 1
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)

    return float(t_stat), float(p_value), float(mean_diff)


if __name__ == "__main__":
    # Quick test with synthetic data
    rng = np.random.RandomState(42)
    y = rng.binomial(1, 0.3, size=200)
    s1 = y * 0.7 + (1 - y) * 0.3 + rng.normal(0, 0.1, 200)
    s2 = y * 0.6 + (1 - y) * 0.3 + rng.normal(0, 0.15, 200)
    s1 = np.clip(s1, 0, 1)
    s2 = np.clip(s2, 0, 1)

    print("=== Bootstrap CI (AUC) ===")
    pt, lo, hi, _ = bootstrap_ci(y, s1, roc_auc_score, B=1000)
    print(f"  AUC = {pt:.4f} [{lo:.4f}, {hi:.4f}]")

    print("\n=== DeLong test ===")
    a1, a2, z, p = delong_test(y, s1, s2)
    print(f"  AUC_a={a1:.4f}, AUC_b={a2:.4f}, z={z:.3f}, p={p:.4f}")

    print("\n=== McNemar test ===")
    p1 = (s1 >= 0.5).astype(int)
    p2 = (s2 >= 0.5).astype(int)
    b, c, chi2, p = mcnemar_test(y, p1, p2)
    print(f"  b={b}, c={c}, chi2={chi2:.3f}, p={p:.4f}")

    print("\n=== Nadeau-Bengio ===")
    a_scores = rng.normal(0.8, 0.02, 10)
    b_scores = rng.normal(0.78, 0.02, 10)
    t, p, md = nadeau_bengio_ttest(a_scores, b_scores, 600, 150)
    print(f"  t={t:.3f}, p={p:.4f}, mean_diff={md:.4f}")
