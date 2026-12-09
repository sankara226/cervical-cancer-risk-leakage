from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import models
from .config import Config
from .evaluate import cv_scores


def positive_rate_by_flag(X: pd.DataFrame, y: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Biopsy-positive rate when a binary column is 0 versus 1 (training rows only)."""
    rows = []
    for c in columns:
        rows.append({"column": c,
                     "rate_when_0": float(y[X[c] == 0].mean()),
                     "rate_when_1": float(y[X[c] == 1].mean()),
                     "n_when_1": int((X[c] == 1).sum())})
    return pd.DataFrame(rows)


def leakage_audit(X_train: pd.DataFrame, y_train: pd.Series, cfg: Config,
                  cv: StratifiedKFold) -> list[dict]:
    """Same forest, three feature sets: all, minus screening exams, minus Dx too."""
    all_cols = list(X_train.columns)
    no_screening = [c for c in all_cols if c not in cfg.leaky_columns]
    clean = [c for c in no_screening if c not in cfg.dx_columns]
    model = models.rf_audit(cfg.seed)
    results = []
    for name, cols in (("all columns (with screening exams)", all_cols),
                       ("without screening exams (Dx kept)", no_screening),
                       ("without screening exams and Dx", clean)):
        r = cv_scores(model, X_train[cols], y_train, cv, models.RF_AUDIT)
        r["feature_set"] = name
        results.append(r)
    return results


def preprocessing_leak_demo(X_all: pd.DataFrame, X_train: pd.DataFrame) -> pd.DataFrame:
    """Medians and means fitted on all rows versus training rows only, where they differ."""
    med_all, med_tr = X_all.median(), X_train.median()
    mean_all, mean_tr = X_all.mean(), X_train.mean()
    diff = pd.DataFrame({"median_all": med_all, "median_train": med_tr,
                         "mean_all": mean_all, "mean_train": mean_tr})
    mask = (med_all != med_tr) | ((mean_all - mean_tr).abs() > 0.01)
    return diff[mask]
