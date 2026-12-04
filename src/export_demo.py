"""
Build results/demo_data.json for the interactive demo from:
  results/metrics.json        baseline models at the default threshold (train.py)
  results/threshold_tuning.json  Random Forest with a validation-chosen threshold (tune_threshold.py)
  results/improvement.json    selected model and threshold (improve.py)

The selected model is refit on the full training set (deterministic) to get its
test probabilities, per-category detection and feature importance.

Usage:
    python src/export_demo.py --data-dir data --out-dir results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from improve import candidates, dense
from train import DROP, SEED, build_preprocessor, load
from tune_threshold import counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--out-dir", default="results", type=Path)
    args = ap.parse_args()
    out = args.out_dir

    base = json.loads((out / "metrics.json").read_text())["models"]
    rf_tuned = json.loads((out / "threshold_tuning.json").read_text())
    imp = json.loads((out / "improvement.json").read_text())
    name, t_star = imp["selected_model"], imp["threshold"]

    train, test = load(args.data_dir)
    X, y = train.drop(columns=DROP), train["label"].values
    X_test, y_test = test.drop(columns=DROP), test["label"].values
    pre = build_preprocessor(X)
    model = candidates()[name]().fit(dense(pre.fit_transform(X)).astype(np.float32), y)
    p = model.predict_proba(dense(pre.transform(X_test)).astype(np.float32))[:, 1]
    pred = (p > t_star).astype(int)

    final = counts(y_test, pred)
    assert final["fn"] == imp["test"][f"tuned_{t_star:.2f}"]["fn"], "refit differs from improve.py run"

    sweep = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        s = counts(y_test, (p > t).astype(int)); s["threshold"] = float(t); sweep.append(s)

    attacks = y_test == 1
    cat = (pd.DataFrame({"category": test["attack_cat"].values[attacks], "detected": pred[attacks]})
           .groupby("category")["detected"].agg(total="count", detected="sum"))
    cat["missed"] = cat["total"] - cat["detected"]
    cat["detection_rate"] = cat["detected"] / cat["total"]
    cat = cat.sort_values("detection_rate", ascending=False)
    cat.to_csv(out / "category_detection_final.csv")

    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    gain = model.booster_.feature_importance(importance_type="gain")
    fi = pd.Series(gain / gain.sum(), index=names).sort_values(ascending=False).head(20)
    fi.rename("importance").to_csv(out / "feature_importance_final.csv", index_label="feature")

    # Same sample of connections as before, re-scored by the final model
    old = json.loads((out / "demo_data.json").read_text()) if (out / "demo_data.json").exists() else None
    pm = dict(zip(test["id"].values, p))
    if old and "samples" in old:
        samples = old["samples"]
    else:
        raise SystemExit("run train.py first (it creates the connection sample)")
    for s in samples:
        s["proba"] = round(float(pm[s["id"]]), 4)
        s["pred"] = int(pm[s["id"]] > t_star)
    # keep the 'model errors' filter meaningful: add errors of the final model if missing
    have = {s["id"] for s in samples}
    df = test.assign(proba=p, pred=pred)
    keep = list(samples[0].keys())
    extra = []
    for mask in [(df.label == 1) & (df.pred == 0), (df.label == 0) & (df.pred == 1)]:
        extra.append(df[mask & ~df.id.isin(have)].sample(10, random_state=SEED))
    extra = pd.concat(extra)[keep].round(4).to_dict(orient="records")
    samples = samples + extra

    models = {k: {**v, "group": "baseline", "threshold": 0.5} for k, v in base.items()}
    rt = rf_tuned["test_tuned"]
    models[f"Random Forest, tuned ({rf_tuned['threshold']:.2f})"] = {**rt, "group": "tuned", "threshold": rf_tuned["threshold"]}
    models[f"LightGBM, tuned ({t_star:.2f})"] = {**final, "group": "final", "threshold": t_star}

    demo = {
        "dataset": old["dataset"],
        "final_model": f"LightGBM, tuned ({t_star:.2f})",
        "threshold": t_star,
        "baseline_rf": base["Random Forest"],
        "final": final,
        "models": models,
        "validation_study": {k: v["val_pr_auc"] for k, v in imp["validation"].items()},
        "categories": cat.reset_index().to_dict(orient="records"),
        "threshold_sweep": sweep,
        "feature_importance": [{"feature": k, "importance": float(v)} for k, v in fi.items()],
        "samples": samples,
    }
    (out / "demo_data.json").write_text(json.dumps(demo))
    print("final:", {k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()})
    print(cat.to_string())
    print(fi.head(10).to_string())


if __name__ == "__main__":
    main()
