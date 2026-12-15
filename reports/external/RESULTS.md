# Second dataset: Breast Cancer Wisconsin (Diagnostic)

> Educational check of the pipeline, not a diagnostic tool.

The same code and settings as the main study, run on a dataset with a strong real signal and
one planted leaky column. Two questions: does the audit catch a known leak, and does the
pipeline score well when the features genuinely carry information? If both hold, the weak
result on the cervical data comes from the data, not from a broken pipeline.

**Data.** Breast Cancer Wisconsin (Diagnostic), as bundled with scikit-learn: 569 tumours,
30 numeric features computed from images of fine-needle aspirates, target `malignant`.
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin
(Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.
Licensed CC BY 4.0. The column `Pathology report flag (planted leak)` is synthetic: the label
with 5% of values flipped, added by [scripts/make_breast_cancer_csv.py](../../scripts/make_breast_cancer_csv.py).

**Reproduce.**

```bash
python scripts/make_breast_cancer_csv.py
python -m cervical_risk all --config configs/breast_cancer.yaml \
  --data-path artifacts/breast_cancer/breast_cancer.csv --docs reports/external/RESULTS.md
```

## Results

<!-- results:headline:start -->
**Finding:** a score of 0.99 ROC-AUC barely moves, to 0.99 once the leaky columns are removed, and on the locked test set the model separates the classes well (ROC-AUC 0.995, 95% CI 0.986 to 1.000; lift 2.71x).
<!-- results:headline:end -->

<!-- results:full:start -->
Data after cleaning: 569 patients, 31 columns besides the target, 37.3% positive (malignant). Train 455 (170 positives), locked test 114 (42 positives).

**Leakage audit** (5-fold CV on the training set):

| Feature set | Model | Features | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| all columns (with planted leak) | RF-audit (300 trees, balanced) | 31 | 0.994 | 0.993 |
| without planted leak | RF-audit (300 trees, balanced) | 30 | 0.989 | 0.988 |

**Model comparison** on the 30 final features (5-fold CV):

| Model | ROC-AUC | PR-AUC | PR-AUC std |
|---|---|---|---|
| LogReg (balanced) | 0.995 | 0.994 | 0.005 |
| RF-compare (300 trees, balanced, min_samples_leaf=3) | 0.989 | 0.987 | 0.005 |

**Imbalance handling**, logistic regression (5-fold CV, recall and precision at 0.5):

| Strategy | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| no handling | 0.996 | 0.995 | 0.953 | 0.977 |
| class_weight | 0.995 | 0.994 | 0.959 | 0.965 |
| SMOTE (inside CV) | 0.996 | 0.995 | 0.959 | 0.959 |

**Feature selection** (SelectKBest, mutual information, + LogReg (balanced)): ROC-AUC between 0.975 and 0.995 for k in [3, 5, 8, 12, 18]; features selected in all folds: 16. The final model keeps all 30 features.

**Threshold** (LogReg (balanced), out-of-fold on the training set, recall target 0.8): 0.975, OOF recall 0.800, OOF precision 1.000, 29.9% of patients flagged.

**Locked test set**, scored once (LogReg (balanced), threshold 0.975):

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.995 | 0.986 to 1.000 |
| PR-AUC | 0.993 (random 0.368) | 0.978 to 1.000 |
| Recall | 0.714 | |
| Flagged share | 26.3% | |
| Lift (recall / flagged share) | 2.71x | |

Confusion matrix: TP 30, FN 12, FP 0, TN 72. Bootstrap: 1000 resamples used, 0 degenerate skipped.
<!-- results:full:end -->

![CV versus test](figures/cv_vs_test.png)


## Reading

- **The pipeline is not the problem.** On data with a real signal, the same code, seed and
  settings give a model that separates the classes almost perfectly in cross-validation and on
  the locked test set, with a narrow interval. The weak cervical result comes from the data.
- **A leak audit only shows what the honest features leave room for.** Removing the planted leak
  costs almost nothing here, because the real features already sit near the ceiling. A small
  drop in an audit does not prove a column is safe; whether a column is known before the outcome
  is a question about the data collection, not about the score.
- **The threshold transfers imperfectly again.** The threshold that reaches the recall target out
  of fold gives a lower recall on the test set (see the tables). Choosing a threshold on a small
  training set, then refitting, shifts the score distribution, which matches the shift seen on the
  cervical data.
- **Imbalance handling and feature selection matter little when the signal is strong**, which is
  the same conclusion as on the cervical data, reached for the opposite reason.
