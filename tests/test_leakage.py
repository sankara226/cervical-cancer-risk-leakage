from cervical_risk import leakage, models
from cervical_risk.data import clean, split
from cervical_risk.evaluate import cv_scores, make_cv


def test_planted_leak_inflates_score_and_removal_lowers_it(synthetic, cfg):
    sp = split(clean(synthetic, cfg).frame, cfg)
    audit = leakage.leakage_audit(sp.X_train, sp.y_train, cfg, make_cv(cfg.cv_folds, cfg.seed))
    with_leak, _, clean_set = audit
    assert with_leak["roc_auc"] > 0.9
    assert clean_set["roc_auc"] < with_leak["roc_auc"] - 0.2
    assert clean_set["n_features"] == sp.X_train.shape[1] - len(cfg.excluded_columns)
    assert {r["model"] for r in audit} == {models.RF_AUDIT}


def test_positive_rate_by_flag_shows_leak(synthetic, cfg):
    sp = split(clean(synthetic, cfg).frame, cfg)
    rates = leakage.positive_rate_by_flag(sp.X_train, sp.y_train, ["Schiller"]).iloc[0]
    assert rates["rate_when_1"] > 0.5 > rates["rate_when_0"]


def test_preprocessing_demo_reports_differences(synthetic, cfg):
    frame = clean(synthetic, cfg).frame
    sp = split(frame, cfg)
    X_all = frame.drop(columns=[cfg.target])
    diff = leakage.preprocessing_leak_demo(X_all, sp.X_train)
    assert "Noise A" in diff.index or len(diff) > 0


def test_cv_scores_label_model(synthetic, cfg):
    sp = split(clean(synthetic, cfg).frame, cfg)
    r = cv_scores(models.logreg(), sp.X_train, sp.y_train, make_cv(3, 0), "label")
    assert r["model"] == "label"
    assert len(r["pr_auc_folds"]) == 3


def test_audit_without_uncertain_columns_has_two_sets(synthetic, cfg):
    from dataclasses import replace

    sp = split(clean(synthetic, cfg).frame, cfg)
    X = sp.X_train.drop(columns=list(cfg.dx_columns))
    cfg2 = replace(cfg, dx_columns=(), leaky_name="planted leak")
    audit = leakage.leakage_audit(X, sp.y_train, cfg2, make_cv(cfg.cv_folds, cfg.seed))
    assert [r["feature_set"] for r in audit] == ["all columns (with planted leak)", "without planted leak"]
