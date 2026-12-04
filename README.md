# NetSentinel: Network Intrusion Detection with Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shadenalsaif-creator/NetSentinel/blob/main/notebooks/netsentinel.ipynb)

Binary classification of network connections as **normal** or **attack** on the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) benchmark, comparing four classifiers and analysing the results from a security-operations point of view.

**[Live interactive demo](https://shadenalsaif-creator.github.io/NetSentinel/)**: move the decision threshold and watch detection rate, false alarms and the confusion matrix update, then inspect real test connections.

![Demo screenshot](docs/assets/demo.png)

## Highlights

- **Final model: tuned LightGBM.** On 82,332 unseen test connections it reaches **90.52% accuracy, 91.77% F1 and 95.93% recall**, and it cuts false alarms by 40% compared with the baseline Random Forest (9,955 → 5,960).
- **No test-set peeking:** the model and its decision threshold were chosen on a validation split carved from the training data; the official test set was used once, at the end.
- **Key finding:** choosing the threshold mattered more than changing the algorithm. Random Forest with a validation-chosen threshold reaches almost the same F1 (91.71%).
- **Per-attack-type breakdown:** most attack types are detected at 95–100%; **Fuzzers** remain the hard case and account for 90% of the remaining misses.
- **Leakage-free and reproducible:** official train/test partitions, preprocessing fitted on training data only, the attack-category column excluded from the inputs, and one script per step.

## Improved model (validation-tuned)

| Model | Threshold | Accuracy | Precision | Recall | F1-score | Missed attacks | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (baseline) | 0.50 | 87.11% | 81.78% | **98.54%** | 89.38% | **660** | 9,955 |
| Random Forest, tuned | 0.66 | 90.47% | **88.00%** | 95.74% | 91.71% | 1,932 | **5,916** |
| **LightGBM, tuned (final)** | **0.74** | **90.52%** | 87.95% | 95.93% | **91.77%** | 1,843 | 5,960 |

**How it was tuned:**
1. Split 20% of the training set off as a stratified validation set.
2. Compared six candidates (Random Forest variants, Extra Trees, HistGradientBoosting, two LightGBM configurations) by validation PR-AUC, which does not depend on the threshold. LightGBM (1,000 trees, 127 leaves) scored highest (0.9975).
3. Chose the highest threshold that still detects at least 95% of attacks on validation (0.74), which gives the fewest false alarms at that detection rate.
4. Refit on the full training set and evaluated once on the test set.

The trade-off is explicit: the tuned model misses more attacks than the baseline (1,843 vs 660) in exchange for 40% fewer false alarms. Most of the extra misses are Fuzzers (72.6% detected at the tuned threshold).

## Baseline results (official test set, default threshold 0.50)

| Model | Accuracy | Precision | Recall | F1-score | Missed attacks (FN) | False alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 86.36% | **82.43%** | 95.60% | 88.53% | 1,996 | **9,238** |
| **Random Forest** | **87.11%** | 81.78% | **98.54%** | **89.38%** | **660** | 9,955 |
| Logistic Regression | 80.98% | 75.35% | 97.27% | 84.92% | 1,238 | 14,425 |
| KNN (k = 5) | 84.47% | 79.62% | 96.49% | 87.25% | 1,591 | 11,194 |

Among the baselines, Random Forest had the highest F1-score and recall. It has fewer false alarms *and* fewer misses than Logistic Regression and KNN. Against the Decision Tree, it catches 1,336 more attacks at the cost of 717 more false alarms, which is usually the right trade in intrusion detection, where a missed attack costs more than an extra alert.

<details>
<summary>Baseline Random Forest detection rate per attack category</summary>

| Attack category | Test records | Detected | Missed | Detection rate |
|---|---:|---:|---:|---:|
| Backdoor | 583 | 583 | 0 | 100.00% |
| Worms | 44 | 44 | 0 | 100.00% |
| Generic | 18,871 | 18,871 | 0 | 100.00% |
| Reconnaissance | 3,496 | 3,494 | 2 | 99.94% |
| DoS | 4,089 | 4,086 | 3 | 99.93% |
| Analysis | 677 | 676 | 1 | 99.85% |
| Exploits | 11,132 | 11,087 | 45 | 99.60% |
| Shellcode | 378 | 375 | 3 | 99.21% |
| Fuzzers | 6,062 | 5,456 | 606 | 90.00% |
</details>

## How it works

![Pipeline](docs/assets/pipeline.png)

1. **Data:** official UNSW-NB15 partitions: 175,341 training and 82,332 testing connections, 45 columns each (68.1% / 55.1% attack).
2. **Cleaning:** no missing values. `id` (identifier) and `attack_cat` (which reveals the label) are dropped, leaving 42 features.
3. **Preprocessing:** `StandardScaler` on 39 numerical features and `OneHotEncoder` on `proto`, `service` and `state`, giving 194 features. Fitted on the training set only.
4. **Models:** Decision Tree, Random Forest (100 trees), Logistic Regression and KNN (k = 5), all with `random_state=42` where applicable.
5. **Tuning:** model selection and decision threshold chosen on a validation split of the training data (see above).
6. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrices on the test set, plus per-category detection, a threshold sweep and feature importance.

## Repository structure

```
├── src/
│   ├── train.py           # baseline: 4 models at the default threshold
│   ├── tune_threshold.py  # Random Forest threshold chosen on validation
│   ├── improve.py         # model selection on validation + final test evaluation
│   ├── export_demo.py     # builds the demo data for the final model
│   └── build_demo.py      # injects the data into the demo page
├── notebooks/
│   └── netsentinel.ipynb   # EDA, baselines and Part 3 improvement, with outputs (Colab-ready)
├── results/              # metrics, threshold tuning, model study, per-category results, feature importance
├── docs/                 # interactive demo (GitHub Pages): index.html, template.html, assets/
├── data/                 # put the UNSW-NB15 CSV files here (not committed)
└── requirements.txt
```

## Run it yourself

```bash
git clone https://github.com/shadenalsaif-creator/NetSentinel.git
cd NetSentinel
pip install -r requirements.txt

# Download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv
# from https://research.unsw.edu.au/projects/unsw-nb15-dataset into data/

python src/train.py            # baselines (10–20 min; KNN is the slowest step)
python src/tune_threshold.py   # Random Forest with a validation-chosen threshold
python src/improve.py          # model selection + final evaluation
python src/export_demo.py      # demo data for the final model
python src/build_demo.py       # rebuilds docs/index.html
```

The training file has 175,341 rows and the testing file has 82,332. Some public copies swap the two file names; `train.py` detects this and uses the larger file for training.

**Reproducibility:** scikit-learn is pinned to 1.6.1. With it, the Decision Tree and Random Forest results are bit-for-bit reproducible. Logistic Regression and KNN can differ by a handful of predictions across numerical-library builds, because the Logistic Regression optimizer stops at `max_iter=1000` and KNN breaks distance ties differently.

## Limitations and next steps

- One static benchmark dataset, so performance on live traffic is not guaranteed.
- Trained on binary labels only; attack types were used only to analyse misses.
- The validation split comes from the training data, whose traffic mix differs from the test set (validation false-positive rate 4% vs 16% on test), so validation scores are optimistic. The demo's threshold slider sweeps the test set for exploration only.
- Next steps: features or models that separate Fuzzers from normal traffic, a validation set closer to the test distribution, multiclass attack-type prediction, and cross-dataset testing.

## Dataset

Moustafa, N., & Slay, J. (2015). UNSW-NB15: A comprehensive data set for network intrusion detection systems. *Military Communications and Information Systems Conference (MilCIS)*, IEEE. The dataset is not redistributed in this repository; please obtain it from the official source and follow its terms.

## Author

**Shaden Alsaif**: [GitHub](https://github.com/shadenalsaif-creator)

## License

Code released under the MIT License (see `LICENSE`).
