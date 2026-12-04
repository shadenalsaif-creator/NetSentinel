# NetSentinel: Network Intrusion Detection with Machine Learning

Binary classification of network connections as **normal** or **attack** on the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) benchmark, comparing four classifiers and analysing the results from a security-operations point of view.

**[Live interactive demo](https://shadenalsaif-creator.github.io/NetSentinel/)**: move the decision threshold and watch detection rate, false alarms and the confusion matrix update, then inspect real test connections.

![Demo screenshot](docs/assets/demo.png)

## Highlights

- **98.54% of attacks detected** by Random Forest on 82,332 unseen test connections (F1 = 89.38%), with the fewest missed attacks of all models (660).
- **Honest trade-off analysis:** the same model flags 26.9% of normal traffic, so about one alert in five is a false alarm. A threshold sweep shows that raising the threshold to 0.70 halves false alarms (9,955 → 4,977) at the cost of 1,719 more missed attacks.
- **Per-attack-type breakdown:** eight of nine attack categories are detected at 99.2% or more; **Fuzzers account for 91.8% of all missed attacks**.
- **Leakage-free pipeline:** official train/test partitions, preprocessing fitted on training data only, and the attack-category column excluded from the inputs.
- **Reproducible:** one script regenerates every number and the demo data (scikit-learn version pinned).

## Results (official test set, default threshold)

| Model | Accuracy | Precision | Recall | F1-score | Missed attacks (FN) | False alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 86.36% | **82.43%** | 95.60% | 88.53% | 1,996 | **9,238** |
| **Random Forest** | **87.11%** | 81.78% | **98.54%** | **89.38%** | **660** | 9,955 |
| Logistic Regression | 80.98% | 75.35% | 97.27% | 84.92% | 1,238 | 14,425 |
| KNN (k = 5) | 84.47% | 79.62% | 96.49% | 87.25% | 1,591 | 11,194 |

Random Forest was selected for its highest F1-score and recall. It has fewer false alarms *and* fewer misses than Logistic Regression and KNN. Against the Decision Tree, it catches 1,336 more attacks at the cost of 717 more false alarms, which is usually the right trade in intrusion detection, where a missed attack costs more than an extra alert.

<details>
<summary>Random Forest detection rate per attack category</summary>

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
5. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrices, followed by per-category detection, a threshold sweep and feature importance for Random Forest.

## Repository structure

```
├── src/
│   ├── train.py          # full pipeline: train, evaluate, export results + demo data
│   └── build_demo.py     # injects results into the demo page
├── notebooks/
│   └── netsentinel.ipynb   # exploratory analysis and modelling, with outputs
├── results/              # metrics.json, category_detection.csv, threshold_sweep.csv, feature_importance.csv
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

python src/train.py        # about 10–15 minutes on a laptop; KNN is the slowest step
python src/build_demo.py   # rebuilds docs/index.html from results/
```

The training file has 175,341 rows and the testing file has 82,332. Some public copies swap the two file names; `train.py` detects this and uses the larger file for training.

**Reproducibility:** scikit-learn is pinned to 1.6.1. With it, the Decision Tree and Random Forest results are bit-for-bit reproducible. Logistic Regression and KNN can differ by a handful of predictions across numerical-library builds, because the Logistic Regression optimizer stops at `max_iter=1000` and KNN breaks distance ties differently.

## Limitations and next steps

- One static benchmark dataset, so performance on live traffic is not guaranteed.
- Trained on binary labels only; attack types were used only to analyse misses.
- No separate validation split or hyperparameter tuning. The threshold sweep in the demo is measured on the test set and is meant for exploration.
- Next steps: validation-based tuning of hyperparameters and the decision threshold to cut false alarms, gradient-boosting models, multiclass attack-type prediction, and cross-dataset testing.

## Dataset

Moustafa, N., & Slay, J. (2015). UNSW-NB15: A comprehensive data set for network intrusion detection systems. *Military Communications and Information Systems Conference (MilCIS)*, IEEE. The dataset is not redistributed in this repository; please obtain it from the official source and follow its terms.

## Author

**Shaden Alsaif**: [GitHub](https://github.com/shadenalsaif-creator)

## License

Code released under the MIT License (see `LICENSE`).
