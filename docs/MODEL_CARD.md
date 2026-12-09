# Model card: cervical cancer risk-factor model (educational)

> **Educational only. Not a diagnostic or screening tool.** Do not use it for any clinical or
> individual decision.

## Intended use

Teaching material on target leakage, preprocessing leakage, threshold selection and honest
evaluation of tabular medical models. Out of scope: any use on real patients, triage, screening
or risk communication.

## Data

UCI *Cervical Cancer (Risk Factors)* (Fernandes, Cardoso and Fernandes, 2017,
https://doi.org/10.24432/C5Z310, CC BY 4.0). Cervical cancer screening data from Hospital
Universitario de Caracas, Venezuela, not uterine-corpus cancer. Target: `Biopsy`. Cleaning removes
exact duplicates and the two columns with more than half of their values missing. The split is
stratified 80/20 with a fixed seed; the test set is used once.

Excluded features: `Hinselmann`, `Schiller`, `Citology` (exams from the same visit as the biopsy,
which is target leakage) and `Dx:Cancer`, `Dx:CIN`, `Dx:HPV`, `Dx` (undocumented timing, excluded as
a precaution). The remaining features are self-reported risk factors: age, sexual history,
pregnancies, smoking, contraception, IUD and STD history.

## Model

scikit-learn pipeline: median imputation, standard scaling, logistic regression
(`class_weight="balanced"`, `max_iter=2000`). Chosen over a random forest, feature selection and
SMOTE because none of them gave a reliable gain in cross-validation. The decision threshold is the
highest one whose out-of-fold recall on the training set is at least 0.80.

## Results

<!-- results:test:start -->
Model: LogReg (balanced), threshold 0.313 chosen out of fold (OOF recall 0.814, OOF precision 0.064, 82.0% flagged).

| Locked test set | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.662 | 0.527 to 0.794 |
| PR-AUC | 0.105 (random 0.066) | 0.051 to 0.214 |
| Recall / flagged share / lift | 1.000 / 88.0% / 1.14x | |

Confusion matrix: TP 11, FN 0, FP 136, TN 20.
<!-- results:test:end -->

The model barely separates the classes. Catching every positive in the test set costs flagging
almost everyone, which is little better than flagging at random.

## Limitations

- Very few positives (11 in the test set); intervals are wide and a single patient moves the metrics.
- Single hospital and population; no external validation.
- Undocumented timing of the `Dx*` columns.
- Threshold chosen out of fold, applied to a model refitted on all training data; the share flagged
  shifts between the two (see README).
- Self-reported risk factors with many missing values, imputed by the median.

## Ethical considerations

The data describes sensitive sexual and reproductive health of real patients. A model like this one,
presented as a risk score, could mislead patients or clinicians, and could stigmatise people based on
sexual history. Its value is in showing how a model can look accurate for the wrong reasons, not as a
predictor. Any real screening decision belongs to clinicians and validated guidelines.
