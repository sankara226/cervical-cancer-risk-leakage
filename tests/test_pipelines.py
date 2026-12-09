import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE

from cervical_risk import models
from cervical_risk.data import clean, split
from cervical_risk.evaluate import make_cv


@pytest.fixture
def train(synthetic, cfg):
    sp = split(clean(synthetic, cfg).frame, cfg)
    return sp.X_train, sp.y_train


def test_imputer_medians_come_from_training_fold_only(train, cfg):
    X, y = train
    for tr_idx, _ in make_cv(cfg.cv_folds, cfg.seed).split(X, y):
        pipe = models.logreg().fit(X.iloc[tr_idx], y.iloc[tr_idx])
        fitted = pipe.named_steps["simpleimputer"].statistics_
        np.testing.assert_allclose(fitted, X.iloc[tr_idx].median().to_numpy())
        assert not np.allclose(fitted, X.median().to_numpy())


def test_scaler_mean_comes_from_training_fold_only(train, cfg):
    X, y = train
    tr_idx, _ = next(make_cv(cfg.cv_folds, cfg.seed).split(X, y))
    pipe = models.logreg().fit(X.iloc[tr_idx], y.iloc[tr_idx])
    imputed = X.iloc[tr_idx].fillna(X.iloc[tr_idx].median())
    np.testing.assert_allclose(pipe.named_steps["standardscaler"].mean_, imputed.mean().to_numpy())


def test_smote_only_resamples_the_fitting_data(train, cfg, monkeypatch):
    X, y = train
    seen = []
    original = SMOTE.fit_resample

    def spy(self, Xs, ys):
        seen.append(len(Xs))
        return original(self, Xs, ys)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    tr_idx, va_idx = next(make_cv(cfg.cv_folds, cfg.seed).split(X, y))
    pipe = models.smote_logreg(cfg.seed).fit(X.iloc[tr_idx], y.iloc[tr_idx])
    pipe.predict_proba(X.iloc[va_idx])
    assert seen == [len(tr_idx)]


def test_selectk_keeps_k_features(train, cfg):
    X, y = train
    pipe = models.selectk_logreg(3, cfg.seed).fit(X, y)
    assert pipe.named_steps["selectkbest"].get_support().sum() == 3


def test_builders_do_not_mutate_input(train, cfg):
    X, y = train
    before = X.copy()
    models.rf_compare(cfg.seed, n_estimators=10).fit(X, y)
    pd.testing.assert_frame_equal(X, before)
