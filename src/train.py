"""
Train and evaluate four classifiers for binary network intrusion detection
on the official UNSW-NB15 train/test partitions.

Usage:
    python src/train.py --data-dir data --out-dir results

Outputs (in --out-dir):
    metrics.json           accuracy / precision / recall / F1 + confusion matrix per model
    category_detection.csv Random Forest detection rate per attack category
    threshold_sweep.csv    Random Forest precision / recall / FPR across decision thresholds
    feature_importance.csv Random Forest impurity-based feature importance (top 20)
    demo_data.json         compact data file consumed by the interactive demo (docs/)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]  # id = identifier, attack_cat = target leakage
SEED = 42


def load(data_dir: Path):
    train = pd.read_csv(data_dir / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    test = pd.read_csv(data_dir / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
    # Guard against copies of the dataset whose file names are swapped.
    if len(train) < len(test):
        train, test = test, train
    return train, test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numerical = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def models():
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out-dir", default="results", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, test = load(args.data_dir)
    print(f"Train {train.shape}  Test {test.shape}")
    X_train, y_train = train.drop(columns=DROP), train["label"]
    X_test, y_test = test.drop(columns=DROP), test["label"]

    pre = build_preprocessor(X_train)
    Xtr = pre.fit_transform(X_train)   # fit on training data only (no leakage)
    Xte = pre.transform(X_test)
    print(f"Features after preprocessing: {Xtr.shape[1]}")

    results, preds, fitted = {}, {}, {}
    for name, model in models().items():
        t0 = time.time()
        model.fit(Xtr, y_train)
        p = model.predict(Xte)
        tn, fp, fn, tp = confusion_matrix(y_test, p, labels=[0, 1]).ravel()
        results[name] = {
            "accuracy": accuracy_score(y_test, p),
            "precision": precision_score(y_test, p),
            "recall": recall_score(y_test, p),
            "f1": f1_score(y_test, p),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "seconds": round(time.time() - t0, 1),
        }
        preds[name], fitted[name] = p, model
        r = results[name]
        print(f"{name:20s} acc={r['accuracy']:.4f} prec={r['precision']:.4f} "
              f"rec={r['recall']:.4f} f1={r['f1']:.4f} FN={fn} FP={fp} ({r['seconds']}s)")

    best = max(results, key=lambda m: results[m]["f1"])
    print(f"Best model by F1: {best}")
    (args.out_dir / "metrics.json").write_text(json.dumps({"best_model": best, "models": results}, indent=2))

    # ---- Random Forest analyses ----
    rf = fitted["Random Forest"]
    rf_pred = preds["Random Forest"]
    rf_proba = rf.predict_proba(Xte)[:, 1]

    attacks = test["label"].values == 1
    cat = (pd.DataFrame({"category": test["attack_cat"].values[attacks], "detected": rf_pred[attacks]})
           .groupby("category")["detected"].agg(total="count", detected="sum"))
    cat["missed"] = cat["total"] - cat["detected"]
    cat["detection_rate"] = cat["detected"] / cat["total"]
    cat = cat.sort_values("detection_rate", ascending=False)
    cat.to_csv(args.out_dir / "category_detection.csv")

    y = y_test.values
    sweep = []
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        p = (rf_proba > t).astype(int)  # ">" matches predict(): 50/50 votes go to class 0
        tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
        sweep.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "precision": tp / (tp + fp) if tp + fp else 0.0,
                      "recall": tp / (tp + fn), "fpr": fp / (fp + tn),
                      "accuracy": (tp + tn) / len(y)})
    pd.DataFrame(sweep).to_csv(args.out_dir / "threshold_sweep.csv", index=False)

    names = pre.get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    fi = (pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False).head(20))
    fi.rename("importance").to_csv(args.out_dir / "feature_importance.csv", index_label="feature")

    # ---- Sample of test connections for the demo's replay view ----
    rng = np.random.default_rng(SEED)
    df = test.assign(pred=rf_pred, proba=rf_proba)
    picks = []
    for c, g in df.groupby("attack_cat"):
        k = 40 if c == "Normal" else 14
        picks.append(g.sample(min(k, len(g)), random_state=SEED))
    # make sure some errors are represented, since they are the interesting cases
    picks.append(df[(df.label == 1) & (df.pred == 0)].sample(12, random_state=SEED))
    picks.append(df[(df.label == 0) & (df.pred == 1)].sample(12, random_state=SEED))
    sample = pd.concat(picks).drop_duplicates("id").sample(frac=1, random_state=SEED)
    keep = ["id", "proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes",
            "rate", "sttl", "dttl", "sload", "dload", "attack_cat", "label", "pred", "proba"]
    sample = sample[keep].round(4)

    demo = {
        "dataset": {"train_rows": len(train), "test_rows": len(test),
                    "train_normal": int((train.label == 0).sum()), "train_attack": int((train.label == 1).sum()),
                    "test_normal": int((test.label == 0).sum()), "test_attack": int((test.label == 1).sum()),
                    "input_features": X_train.shape[1], "model_features": int(Xtr.shape[1])},
        "best_model": best,
        "models": results,
        "categories": cat.reset_index().to_dict(orient="records"),
        "threshold_sweep": sweep,
        "feature_importance": [{"feature": k, "importance": float(v)} for k, v in fi.items()],
        "samples": sample.to_dict(orient="records"),
    }
    (args.out_dir / "demo_data.json").write_text(json.dumps(demo))
    print("Saved results to", args.out_dir)


if __name__ == "__main__":
    main()
