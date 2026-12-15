# Cervical cancer risk factors: target leakage and honest evaluation

> **Educational project only.** This is not a diagnostic or screening tool and must never be used
> for medical decisions. It is a case study in how a medical model can look excellent for the wrong
> reasons.

This repository studies the UCI *Cervical Cancer (Risk Factors)* data, which comes from cervical
cancer screening (not cancer of the uterine body), and asks one question: how good does a model of
biopsy outcome look before and after removing information it should never have had? Three of the
columns are other screening exams done at the same visit as the biopsy, so they partly encode the
answer. The pipeline audits them, keeps every preprocessing step inside cross-validation, chooses the
decision threshold on out-of-fold predictions only, and scores a locked test set once.

<!-- results:headline:start -->
**Finding:** a score of 0.95 ROC-AUC collapses to 0.63 once the leaky columns are removed, and on the locked test set the model barely beats random (ROC-AUC 0.662, 95% CI 0.527 to 0.794; lift 1.14x).
<!-- results:headline:end -->

![Cross-validation versus locked test set](reports/figures/cv_vs_test.png)

## Results

All numbers below are written by `python -m cervical_risk report` from `artifacts/results.json`.
Each table names the model it belongs to. Two random-forest settings appear in the original
analysis and are kept as they were: **RF-audit** (300 trees, `class_weight="balanced"`) for the
leakage audit, and **RF-compare** (the same plus `min_samples_leaf=3`) for the model comparison. That
is why the same 26 features score differently in the two tables.

<!-- results:full:start -->
Data after cleaning: 835 patients, 33 columns besides the target, 6.5% positive (Biopsy +). Train 668 (43 positives), locked test 167 (11 positives).

**Leakage audit** (5-fold CV on the training set):

| Feature set | Model | Features | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| all columns (with screening exams) | RF-audit (300 trees, balanced) | 33 | 0.951 | 0.681 |
| without screening exams (Dx kept) | RF-audit (300 trees, balanced) | 30 | 0.658 | 0.154 |
| without screening exams and Dx | RF-audit (300 trees, balanced) | 26 | 0.630 | 0.140 |

**Model comparison** on the 26 final features (5-fold CV):

| Model | ROC-AUC | PR-AUC | PR-AUC std |
|---|---|---|---|
| LogReg (balanced) | 0.581 | 0.147 | 0.076 |
| RF-compare (300 trees, balanced, min_samples_leaf=3) | 0.644 | 0.151 | 0.073 |

**Imbalance handling**, logistic regression (5-fold CV, recall and precision at 0.5):

| Strategy | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| no handling | 0.581 | 0.144 | 0.025 | 0.067 |
| class_weight | 0.581 | 0.147 | 0.419 | 0.117 |
| SMOTE (inside CV) | 0.505 | 0.128 | 0.300 | 0.064 |

**Feature selection** (SelectKBest, mutual information, + LogReg (balanced)): ROC-AUC between 0.488 and 0.598 for k in [3, 5, 8, 12, 18]; features selected in all folds: 0. The final model keeps all 26 features.

**Threshold** (LogReg (balanced), out-of-fold on the training set, recall target 0.8): 0.313, OOF recall 0.814, OOF precision 0.064, 82.0% of patients flagged.

**Locked test set**, scored once (LogReg (balanced), threshold 0.313):

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.662 | 0.527 to 0.794 |
| PR-AUC | 0.105 (random 0.066) | 0.051 to 0.214 |
| Recall | 1.000 | |
| Flagged share | 88.0% | |
| Lift (recall / flagged share) | 1.14x | |

Confusion matrix: TP 11, FN 0, FP 136, TN 20. Bootstrap: 1000 resamples used, 0 degenerate skipped.
<!-- results:full:end -->

| | |
|---|---|
| ![Missing values](reports/figures/missing_values.png) | ![Leaky versus clean](reports/figures/leaky_vs_clean.png) |
| ![Precision-recall and threshold](reports/figures/precision_recall_threshold.png) | ![Test confusion matrix](reports/figures/test_confusion_matrix.png) |
| ![Feature selection](reports/figures/feature_selection.png) | |

## Leakage lessons

- **Ask when each column is known.** `Hinselmann`, `Schiller` and `Citology` are exams from the same
  visit as the biopsy. A model that uses them predicts the decision to biopsy, not the risk.
- **Exclude what you cannot date.** The four `Dx*` columns have undocumented timing. They are
  excluded as a precaution; keeping them changes the score only slightly (see the audit table).
- **Split first, fit inside the fold.** Imputation, scaling, feature selection and SMOTE all live in
  pipelines refitted on each training fold. Tests check that imputer medians and scaler means come
  from training rows only and that SMOTE never touches validation rows.
- **Pick the threshold without the test set.** The threshold comes from out-of-fold predictions on
  the training set; the test set is read once, in the last stage, which refuses to run without a
  stored threshold.
- **Report uncertainty and workload.** With 11 positives in the test set, a bootstrap CI is wider
  than most differences between models. Recall means little without the share of patients flagged;
  lift (recall divided by flagged share) shows how much better than random flagging the model is.

## How to run

Requires Python 3.11. CPU only, about half a minute end to end.

```bash
make install            # .venv + pinned dependencies + editable package
make run                # python -m cervical_risk all: download, audit, compare, threshold, test, report
make external           # same pipeline on the second dataset
make test               # pytest, synthetic data, no network
make lint               # ruff
```

Stages can run on their own: `python -m cervical_risk {data,audit,compare,threshold,test,report,all}`.
Settings live in [configs/default.yaml](configs/default.yaml) (seed, test size, CV folds, missing
threshold, leaky and Dx columns, recall target, bootstrap size). Useful flags:

- `--config PATH` another YAML config
- `--data-path PATH` a local copy of `risk_factors_cervical_cancer.csv` if the download is blocked
- `--docs FILE ...` markdown files whose results blocks are regenerated

The data is downloaded at runtime (UCI zip, with `ucimlrepo` as a fallback) and cached in
`artifacts/`, which is never committed. scikit-learn is pinned to 1.6.1: newer releases change the
random-forest results, and the pin reproduces the original analysis exactly.

## Data and licence

Fernandes, K., Cardoso, J., & Fernandes, J. (2017). Cervical Cancer (Risk Factors) [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5Z310.

The UCI page states: "This dataset is licensed under a Creative Commons Attribution 4.0 International
(CC BY 4.0) license." The data was collected at Hospital Universitario de Caracas, Venezuela. It is
not redistributed here. Code in this repository is MIT-licensed ([LICENSE](LICENSE)); see
[CITATION.cff](CITATION.cff) to cite it.

## Limitations

- Small sample: 835 patients after deduplication, and only 11 positive biopsies in the test set, so
  every test metric has a wide interval.
- One hospital and one population; nothing here says anything about other settings.
- The timing of the `Dx*` columns is undocumented; excluding them is a judgment call.
- The threshold is chosen on out-of-fold scores, but the final model is refitted on the whole
  training set, so its score distribution shifts: about 82% of patients are flagged out of fold
  versus 88% on the test set.
- The best `k` for feature selection is picked by mean PR-AUC across folds whose error bars overlap;
  the selection result is not stable and the final model keeps all features.

See also the [model card](docs/MODEL_CARD.md).

## Second dataset

The same pipeline, unchanged, also runs on the Breast Cancer Wisconsin (Diagnostic) data with one
planted leaky column. There the model separates the classes almost perfectly, which shows the weak
cervical result comes from the data and not from the code. Results and reading:
[reports/external/RESULTS.md](reports/external/RESULTS.md).

## Roadmap

- Repeated cross-validation to tighten the CV estimates.
- Calibration analysis of the final model.

## Companion project

[covid-xray-classifier](https://github.com/sankara226/covid-xray-classifier) studies
shortcut learning on chest X-rays. The two projects form a pair: that one shows a model learning the
image source instead of the disease, this one shows a tabular model learning from target leakage.

![Two projects comparison](reports/figures/two_projects_comparison.png)

The Project 1 numbers come from [reports/part1_results.json](reports/part1_results.json), copied
from the masking audit in the companion repository (source commit linked in the file).

## Credits

Dataset by Kelwin Fernandes, Jaime S. Cardoso and Jessica C. Fernandes (UCI Machine Learning
Repository). Code by Drake. The original exploration notebook is kept in
[notebooks/cervical_cancer.ipynb](notebooks/cervical_cancer.ipynb).

## Contact

Questions or feedback: reach me on [LinkedIn](https://www.linkedin.com/in/josu%C3%A9-ou%C3%A9draogo-077a2a372).
