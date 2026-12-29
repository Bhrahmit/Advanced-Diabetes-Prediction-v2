#!/usr/bin/env python3
"""
multiseed.py — 10-seed repeated hold-out with specialist retraining.

For each seed:
  1. Split each dataset with that seed
  2. Retrain all 3 specialist models
  3. Evaluate all ensemble strategies
  4. Collect metrics

Reports mean ± SD across seeds and Nadeau-Bengio corrected p-values.
"""

import json
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, brier_score_loss,
    accuracy_score, average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.cohorts import (
    load_clinical, load_brfss, load_pima,
    build_brfss_from_clinical, build_pima_from_clinical,
    CLINICAL_FEATURES, BRFSS_FEATURES, PIMA_FEATURES,
    PIMA_CONTINUOUS, PIMA_PASSTHROUGH,
    BRFSS_CONTINUOUS, BRFSS_PASSTHROUGH,
)
from research.baselines import findrisc_predict_array, ada_predict_array
from research.uq_eval import strategies
from research.stats_uq import nadeau_bengio_ttest

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"

SEEDS = list(range(42, 52))  # 10 seeds: 42..51


def train_clinical_model(X_train, y_train):
    """Retrain M1 (clinical LightGBM) from scratch."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_scaled, y_train)
    model = LGBMClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.05,
        num_leaves=31, is_unbalance=True, random_state=42,
        n_jobs=-1, verbose=-1,
    )
    model.fit(X_res, y_res)
    return model, scaler


def train_brfss_model(X_train, y_train):
    """Retrain M2 (BRFSS RandomForest pipeline)."""
    preprocessor = ColumnTransformer([
        ("scale", StandardScaler(), BRFSS_CONTINUOUS),
        ("pass", "passthrough", BRFSS_PASSTHROUGH),
    ])
    pipe = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_pima_model(X_train, y_train):
    """Retrain M3 (Pima SVM pipeline)."""
    preprocessor = ColumnTransformer([
        ("scale", StandardScaler(), PIMA_CONTINUOUS),
        ("pass", "passthrough", PIMA_PASSTHROUGH),
    ])
    pipe = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("model", SVC(kernel="rbf", probability=True, random_state=42, C=1.0)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_meta_model(model_clinical, scaler, model_brfss, model_pima,
                     X_train_clin, y_train_clin, df_clin):
    """Train stacked meta-model on clinical TRAINING split only (no leakage)."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X = X_train_clin.values
    y = y_train_clin.values

    oof_m1 = np.zeros(len(y))
    oof_m2 = np.zeros(len(y))
    oof_m3 = np.zeros(len(y))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        # M1: retrain LightGBM on this fold
        m1_pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42, k_neighbors=5)),
            ("model", LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.05,
                num_leaves=31, is_unbalance=True, random_state=42,
                n_jobs=-1, verbose=-1,
            )),
        ])
        m1_pipe.fit(X[tr_idx], y[tr_idx])
        oof_m1[val_idx] = m1_pipe.predict_proba(X[val_idx])[:, 1]

        # M2: use the pre-trained BRFSS model on approximated features
        val_indices = X_train_clin.index[val_idx]
        brfss_rows = [build_brfss_from_clinical(df_clin.loc[i]) for i in val_indices]
        brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
        oof_m2[val_idx] = model_brfss.predict_proba(brfss_df)[:, 1]

        # M3: use the pre-trained Pima model on approximated features
        pima_rows = [build_pima_from_clinical(df_clin.loc[i]) for i in val_indices]
        pima_df = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
        oof_m3[val_idx] = model_pima.predict_proba(pima_df)[:, 1]

    meta_X = np.column_stack([oof_m1, oof_m2, oof_m3])
    meta_model = LogisticRegression(
        C=1.0, class_weight="balanced", random_state=42, max_iter=500
    )
    meta_model.fit(meta_X, y)
    return meta_model


def run_one_seed(seed, verbose=True):
    """Run full evaluation for one seed."""
    if verbose:
        print(f"\n{'='*60}")
        print(f"  SEED {seed}")
        print(f"{'='*60}")

    # Load all datasets with this seed
    X_tr_clin, X_te_clin, y_tr_clin, y_te_clin, df_clin = load_clinical(random_state=seed)
    X_tr_brfss, X_te_brfss, y_tr_brfss, y_te_brfss, _ = load_brfss(random_state=seed)
    X_tr_pima, X_te_pima, y_tr_pima, y_te_pima, _ = load_pima(random_state=seed)

    # Retrain all specialists
    model_clin, scaler_clin = train_clinical_model(X_tr_clin, y_tr_clin)
    model_brfss = train_brfss_model(X_tr_brfss, y_tr_brfss)
    model_pima = train_pima_model(X_tr_pima, y_tr_pima)

    # Train meta-model on clinical train split only
    meta_model = train_meta_model(
        model_clin, scaler_clin, model_brfss, model_pima,
        X_tr_clin, y_tr_clin, df_clin
    )

    # Evaluate on clinical test split
    y_true = y_te_clin.values
    X_test_scaled = scaler_clin.transform(X_te_clin)
    prob_m1 = model_clin.predict_proba(X_test_scaled)[:, 1]

    brfss_rows = [build_brfss_from_clinical(df_clin.loc[i]) for i in X_te_clin.index]
    brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
    prob_m2 = model_brfss.predict_proba(brfss_df)[:, 1]

    pima_rows = [build_pima_from_clinical(df_clin.loc[i]) for i in X_te_clin.index]
    pima_df = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
    prob_m3 = model_pima.predict_proba(pima_df)[:, 1]

    # has_lab: clinical dataset has HbA1c and blood_glucose if columns exist
    has_lab = np.zeros(len(y_true), dtype=bool)
    if "HbA1c_level" in df_clin.columns and "blood_glucose_level" in df_clin.columns:
        test_df = df_clin.loc[X_te_clin.index]
        has_lab = (
            test_df["HbA1c_level"].notna() &
            test_df["blood_glucose_level"].notna()
        ).values

    strats = strategies(prob_m1, prob_m2, prob_m3, has_lab, meta_model)

    # Add baselines
    test_df_bl = df_clin.loc[X_te_clin.index]
    findrisc_prob, _ = findrisc_predict_array(test_df_bl)
    ada_prob, _ = ada_predict_array(test_df_bl)
    strats["FINDRISC (partial)"] = findrisc_prob
    strats["ADA Risk Test"] = ada_prob

    # Compute metrics for each strategy
    seed_results = {}
    for name, probs in strats.items():
        preds = (probs >= 0.5).astype(int)
        try:
            auc = roc_auc_score(y_true, probs)
        except ValueError:
            auc = float('nan')
        f1 = f1_score(y_true, preds, zero_division=0)
        brier = brier_score_loss(y_true, probs)
        acc = accuracy_score(y_true, preds)
        ap = average_precision_score(y_true, probs)

        seed_results[name] = {
            "auc": auc, "f1": f1, "brier": brier,
            "accuracy": acc, "avg_precision": ap,
        }

    if verbose:
        for name, m in seed_results.items():
            print(f"  {name:40s}  AUC={m['auc']:.4f}  F1={m['f1']:.4f}")

    return seed_results, len(y_true), int(len(X_tr_clin))


def main():
    print("=" * 70)
    print("  MULTISEED EVALUATION — 10 Seeds, Retrain All Specialists")
    print("=" * 70)

    all_seeds = {}
    n_test = None
    n_train = None

    for seed in SEEDS:
        seed_res, nt, ntr = run_one_seed(seed, verbose=True)
        all_seeds[seed] = seed_res
        n_test = nt
        n_train = ntr

    # Aggregate: mean ± SD
    strategy_names = list(all_seeds[SEEDS[0]].keys())
    metrics = ["auc", "f1", "brier", "accuracy", "avg_precision"]

    print("\n" + "=" * 70)
    print("  AGGREGATED RESULTS (mean ± SD over 10 seeds)")
    print("=" * 70)

    summary = {}
    for name in strategy_names:
        s = {}
        for m in metrics:
            vals = [all_seeds[seed][name][m] for seed in SEEDS]
            s[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            s[f"{m}_std"] = round(float(np.std(vals)), 4)
            s[f"{m}_values"] = [round(v, 4) for v in vals]
        summary[name] = s
        print(f"  {name:40s}  AUC={s['auc_mean']:.4f}±{s['auc_std']:.4f}  "
              f"F1={s['f1_mean']:.4f}±{s['f1_std']:.4f}")

    # Nadeau-Bengio corrected p-values: each strategy vs M1 alone
    print("\n--- Nadeau-Bengio corrected t-tests (AUC vs M1 alone) ---")
    m1_aucs = summary["M1 (clinical) alone"]["auc_values"]
    nb_results = {}
    for name in strategy_names:
        if name == "M1 (clinical) alone":
            continue
        other_aucs = summary[name]["auc_values"]
        t, p, md = nadeau_bengio_ttest(other_aucs, m1_aucs, n_train, n_test)
        nb_results[name] = {"t": round(t, 4), "p": round(p, 6), "mean_diff": round(md, 4)}
        print(f"  {name:40s}  t={t:+.3f}  p={p:.6f}  Δ={md:+.4f}")

    # Holm correction on NB p-values
    from research.stats_uq import holm_correction
    p_vals = {k: v["p"] for k, v in nb_results.items()}
    holm = holm_correction(p_vals)

    print("\n--- Holm-corrected ---")
    for r in holm:
        print(f"  {r['name']:40s}  p_adj={r['p_adjusted']:.6f}  reject={r['reject']}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "description": "10-seed repeated hold-out with specialist retraining",
        "seeds": SEEDS,
        "n_train": n_train,
        "n_test": n_test,
        "summary": summary,
        "nadeau_bengio_vs_m1": nb_results,
        "holm_correction": [{k: v for k, v in r.items()} for r in holm],
        "per_seed": {str(s): {name: {k: round(v, 4) if isinstance(v, float) else v
                                      for k, v in vals.items()}
                              for name, vals in res.items()}
                     for s, res in all_seeds.items()},
    }

    out_path = RESULTS_DIR / "multiseed.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n[OK] Saved: {out_path}")
    return output


if __name__ == "__main__":
    main()
