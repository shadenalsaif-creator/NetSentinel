"""
Model improvement study.

All choices (model family, settings, decision threshold) are made on a
stratified 20% validation split of the TRAINING set. The official test set is
used exactly once, at the end, for the selected configuration.

Steps
  1. Fit each candidate on the 80% fit split; score average precision (PR-AUC)
     on the validation split. PR-AUC is threshold-free, so it compares models
     fairly before any threshold is chosen.
  2. Select the candidate with the highest validation PR-AUC.
  3. Choose its threshold on validation: the highest threshold whose validation
     recall is still >= TARGET_RECALL (fewest false alarms at that detection rate).
  4. Refit the selected candidate on the full training set and evaluate once on
     the test set, at the default 0.5 and at the chosen threshold.

Usage:
    python src/improve.py --data-dir data --out-dir results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from train import DROP, SEED, build_preprocessor, load
from tune_threshold import TARGET_RECALL, counts


def candidates():
    return {
        "Random Forest (baseline, 100 trees)": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Random Forest (300 trees, balanced)": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "Extra Trees (300 trees)": lambda: ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=SEED),
        "LightGBM (500 trees, 63 leaves)": lambda: LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1),
        "LightGBM (1000 trees, 127 leaves)": lambda: LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=127, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=40, random_state=SEED, verbose=-1),
    }


def dense(m):
    return m.toarray() if hasattr(m, "toarray") else m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out-dir", default="results", type=Path)
    args = ap.parse_args()

    train, test = load(args.data_dir)
    X, y = train.drop(columns=DROP), train["label"].values
    X_test, y_test = test.drop(columns=DROP), test["label"].values
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    pre = build_preprocessor(X_fit)
    A, V = dense(pre.fit_transform(X_fit)).astype(np.float32), dense(pre.transform(X_val)).astype(np.float32)

    study = {}
    for name, make in candidates().items():
        t0 = time.time()
        p = make().fit(A, y_fit).predict_proba(V)[:, 1]
        study[name] = {"val_pr_auc": float(average_precision_score(y_val, p)),
                       "val_roc_auc": float(roc_auc_score(y_val, p)),
                       "seconds": round(time.time() - t0, 1), "_p": p}
        print(f"{name:38s} val PR-AUC={study[name]['val_pr_auc']:.5f}  ROC-AUC={study[name]['val_roc_auc']:.5f}  ({study[name]['seconds']}s)", flush=True)

    best = max(study, key=lambda k: study[k]["val_pr_auc"])
    p_val = study[best]["_p"]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    t_star = float(max(t for t in grid if counts(y_val, (p_val > t).astype(int))["recall"] >= TARGET_RECALL))
    print(f"Selected: {best}; threshold {t_star:.2f}")

    pre_full = build_preprocessor(X)
    A_full = dense(pre_full.fit_transform(X)).astype(np.float32)
    T = dense(pre_full.transform(X_test)).astype(np.float32)
    final = candidates()[best]().fit(A_full, y)
    p_test = final.predict_proba(T)[:, 1]
    res = {"default_0.50": counts(y_test, (p_test > 0.5).astype(int)),
           f"tuned_{t_star:.2f}": counts(y_test, (p_test > t_star).astype(int))}
    for k, s in res.items():
        print(f"TEST {k:12s} acc={s['accuracy']:.4f} prec={s['precision']:.4f} rec={s['recall']:.4f} "
              f"f1={s['f1']:.4f} FPR={s['fpr']:.4f} FN={s['fn']} FP={s['fp']}")

    sweep = []
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        s = counts(y_test, (p_test > t).astype(int)); s["threshold"] = float(t); sweep.append(s)

    out = {"selection_rule": "highest validation PR-AUC; threshold = highest with validation recall >= %.2f" % TARGET_RECALL,
           "validation": {k: {kk: vv for kk, vv in v.items() if kk != "_p"} for k, v in study.items()},
           "selected_model": best, "threshold": t_star, "test": res, "test_sweep": sweep}
    (args.out_dir / "improvement.json").write_text(json.dumps(out, indent=2))
    np.save(args.out_dir / "_p_test_selected.npy", p_test)


if __name__ == "__main__":
    main()
