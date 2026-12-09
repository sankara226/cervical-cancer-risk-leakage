from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    make_scorer,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

# Folds where a model predicts no positives score precision 0, the scikit-learn default,
# set explicitly to avoid a warning per fold.
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
}


def make_cv(folds: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)


def cv_scores(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
              cv: StratifiedKFold, label: str) -> dict:
    """Single CV entry point: every CV number in the project comes from here."""
    s = cross_validate(clone(model), X, y, cv=cv, scoring=SCORING)
    return {
        "model": label,
        "n_features": X.shape[1],
        "roc_auc": float(s["test_roc_auc"].mean()),
        "pr_auc": float(s["test_average_precision"].mean()),
        "pr_auc_std": float(s["test_average_precision"].std()),
        "recall": float(s["test_recall"].mean()),
        "precision": float(s["test_precision"].mean()),
        "pr_auc_folds": s["test_average_precision"].tolist(),
    }


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    oof_recall: float
    oof_precision: float
    share_flagged: float


def out_of_fold_scores(model: BaseEstimator, X: pd.DataFrame, y: pd.Series,
                       cv: StratifiedKFold) -> np.ndarray:
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def choose_threshold(y: np.ndarray | pd.Series, oof: np.ndarray,
                     recall_target: float) -> ThresholdChoice:
    """Highest threshold whose out-of-fold recall still meets the target."""
    prec, rec, thr = precision_recall_curve(y, oof)
    ok = np.where(rec[:-1] >= recall_target)[0]
    if ok.size == 0:
        raise ValueError(f"No threshold reaches recall {recall_target}")
    i = ok[-1]
    return ThresholdChoice(float(thr[i]), float(rec[i]), float(prec[i]),
                           float((oof >= thr[i]).mean()))


def lift(recall: float, flagged_share: float) -> float:
    """How many times more positives are caught than by flagging the same share at random."""
    return recall / flagged_share


def score_test(y_true: np.ndarray | pd.Series, proba: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn)
    flagged = float(pred.mean())
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "random_pr_auc": float(y_true.mean()),
        "recall": float(recall),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "flagged_share": flagged,
        "lift": float(lift(recall, flagged)),
        "confusion": {"TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)},
    }


@dataclass(frozen=True)
class BootstrapCI:
    roc_auc: tuple[float, float]
    pr_auc: tuple[float, float]
    used: int
    skipped: int

    def to_dict(self) -> dict:
        return asdict(self)


def bootstrap_ci(y_true: np.ndarray | pd.Series, proba: np.ndarray,
                 n_resamples: int, seed: int) -> BootstrapCI:
    """Percentile 95% CI; resamples with a single class are skipped (AUC is undefined)."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    aucs, prs = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() in (0, len(idx)):
            continue
        aucs.append(roc_auc_score(y_true[idx], proba[idx]))
        prs.append(average_precision_score(y_true[idx], proba[idx]))
    if not aucs:
        raise ValueError("Every bootstrap resample was degenerate")
    ci = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))  # noqa: E731
    return BootstrapCI(ci(aucs), ci(prs), len(aucs), n_resamples - len(aucs))
