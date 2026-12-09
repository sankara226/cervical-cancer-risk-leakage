import numpy as np
import pytest

from cervical_risk import models
from cervical_risk.data import clean, split
from cervical_risk.evaluate import (
    bootstrap_ci,
    choose_threshold,
    lift,
    make_cv,
    out_of_fold_scores,
    score_test,
)


def test_lift_is_recall_over_flagged_share():
    assert lift(1.0, 0.88) == pytest.approx(1 / 0.88)
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([.9, .4, .8, .7, .1, .1, .1, .1, .1, .1])
    r = score_test(y, p, threshold=0.35)
    assert r["recall"] == 1.0 and r["flagged_share"] == 0.4
    assert r["lift"] == pytest.approx(2.5)
    assert r["confusion"] == {"TP": 2, "FN": 0, "FP": 2, "TN": 6}


def test_threshold_meets_recall_target_and_is_highest():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    scores = y * 0.3 + rng.random(300)
    choice = choose_threshold(y, scores, 0.8)
    assert choice.oof_recall >= 0.8
    above = scores > choice.threshold
    assert (y[above] == 1).sum() / y.sum() < 0.8


def test_threshold_uses_out_of_fold_scores_only(synthetic, cfg, monkeypatch):
    import cervical_risk.evaluate as ev

    sp = split(clean(synthetic, cfg).frame, cfg)
    X, y = sp.X_train, sp.y_train
    calls = {}
    original = ev.cross_val_predict

    def spy(model, Xs, ys, **kw):
        calls["n"] = len(Xs)
        return original(model, Xs, ys, **kw)

    monkeypatch.setattr(ev, "cross_val_predict", spy)
    oof = out_of_fold_scores(models.logreg(), X, y, make_cv(cfg.cv_folds, cfg.seed))
    assert calls["n"] == len(X)
    in_sample = models.logreg().fit(X, y).predict_proba(X)[:, 1]
    assert not np.allclose(oof, in_sample)
    assert choose_threshold(y, oof, cfg.recall_target).oof_recall >= cfg.recall_target


def test_bootstrap_is_deterministic():
    rng = np.random.default_rng(1)
    y = (rng.random(150) < 0.1).astype(int)
    p = rng.random(150) + 0.3 * y
    a, b = bootstrap_ci(y, p, 300, seed=42), bootstrap_ci(y, p, 300, seed=42)
    assert a == b
    assert a.roc_auc[0] < a.roc_auc[1]
    assert bootstrap_ci(y, p, 300, seed=7) != a


def test_bootstrap_skips_degenerate_resamples():
    y = np.array([1] + [0] * 29)
    p = np.linspace(0, 1, 30)
    ci = bootstrap_ci(y, p, 200, seed=0)
    assert ci.skipped > 0
    assert ci.used + ci.skipped == 200


def test_bootstrap_fails_when_all_degenerate():
    with pytest.raises(ValueError):
        bootstrap_ci(np.zeros(10, dtype=int), np.random.default_rng(0).random(10), 10, 0)
