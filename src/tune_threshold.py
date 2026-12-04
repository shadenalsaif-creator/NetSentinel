"""
Choose the Random Forest decision threshold on a validation split, then
evaluate it once on the untouched official test set.

Rule: the highest threshold whose validation recall is still >= TARGET_RECALL,
i.e. the fewest false alarms that still catch the target share of attacks.

Usage:
    python src/tune_threshold.py --data-dir data --out-dir results
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from train import DROP, SEED, build_preprocessor, load

TARGET_RECALL = 0.95


def counts(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn), "accuracy": (tp + tn) / len(y)}


def rf():
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out-dir", default="results", type=Path)
    args = ap.parse_args()

    train, test = load(args.data_dir)
    X, y = train.drop(columns=DROP), train["label"].values
    X_test, y_test = test.drop(columns=DROP), test["label"].values

    # 1) validation split carved out of the training set only
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pre = build_preprocessor(X_fit)
    model = rf().fit(pre.fit_transform(X_fit), y_fit)
    p_val = model.predict_proba(pre.transform(X_val))[:, 1]

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    ok = [t for t in grid if counts(y_val, (p_val > t).astype(int))["recall"] >= TARGET_RECALL]
    t_star = float(max(ok))
    val_stats = counts(y_val, (p_val > t_star).astype(int))
    print(f"Chosen threshold on validation: {t_star:.2f}  (val recall {val_stats['recall']:.4f}, val FPR {val_stats['fpr']:.4f})")

    # 2) refit on the full training set, apply the chosen threshold once on the test set
    pre_full = build_preprocessor(X)
    final = rf().fit(pre_full.fit_transform(X), y)
    p_test = final.predict_proba(pre_full.transform(X_test))[:, 1]
    default = counts(y_test, (p_test > 0.5).astype(int))
    tuned = counts(y_test, (p_test > t_star).astype(int))
    for name, s in [("default 0.50", default), (f"tuned {t_star:.2f}", tuned)]:
        print(f"Test @ {name:12s} recall={s['recall']:.4f} precision={s['precision']:.4f} "
              f"f1={s['f1']:.4f} FPR={s['fpr']:.4f} FN={s['fn']} FP={s['fp']}")

    out = {"rule": f"highest threshold with validation recall >= {TARGET_RECALL}",
           "validation_size": int(len(y_val)), "threshold": t_star, "validation": val_stats,
           "test_default": default, "test_tuned": tuned}
    (args.out_dir / "threshold_tuning.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
