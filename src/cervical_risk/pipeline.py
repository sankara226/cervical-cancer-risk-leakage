"""Stages of the analysis. Each stage reads and extends artifacts/results.json."""
from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import leakage, models, plots
from .config import Config
from .data import clean, drop_columns, load_raw, split
from .evaluate import bootstrap_ci, choose_threshold, cv_scores, make_cv, out_of_fold_scores, score_test

log = logging.getLogger(__name__)

RESULTS = "results.json"
OOF_FILE = "oof_scores.npy"


class StageOrderError(RuntimeError):
    pass


def _results_path(cfg: Config) -> Path:
    return cfg.artifacts_dir / RESULTS


def load_results(cfg: Config) -> dict:
    path = _results_path(cfg)
    return json.loads(path.read_text()) if path.exists() else {}


def _update(cfg: Config, key: str, value: object) -> None:
    results = load_results(cfg)
    results[key] = value
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    _results_path(cfg).write_text(json.dumps(results, indent=2))


def _prepare(cfg: Config, data_path: Path | None):
    data = clean(load_raw(cfg, data_path), cfg)
    sp = split(data.frame, cfg)
    return data, sp


def _final_features(X: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return drop_columns(X, cfg.excluded_columns)


def run_data(cfg: Config, data_path: Path | None = None) -> dict:
    data, sp = _prepare(cfg, data_path)
    y = data.frame[cfg.target]
    summary = {
        "n_raw_rows": int(len(data.frame) + data.duplicates_removed),
        "duplicates_removed": data.duplicates_removed,
        "dropped_sparse_columns": data.dropped_columns,
        "n_rows": int(len(data.frame)),
        "n_features": int(data.frame.shape[1] - 1),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "positive_class": cfg.class_names[1],
        "train": {"n": int(len(sp.y_train)), "positives": int(sp.y_train.sum())},
        "test": {"n": int(len(sp.y_test)), "positives": int(sp.y_test.sum())},
    }
    _update(cfg, "data", summary)
    plots.missing_values(data.missing_share, cfg.missing_threshold, summary["n_raw_rows"], cfg.figures_dir)
    return summary


def run_audit(cfg: Config, data_path: Path | None = None) -> dict:
    data, sp = _prepare(cfg, data_path)
    cv = make_cv(cfg.cv_folds, cfg.seed)
    audit = leakage.leakage_audit(sp.X_train, sp.y_train, cfg, cv)
    rates = leakage.positive_rate_by_flag(
        sp.X_train, sp.y_train, [*cfg.leaky_columns, *cfg.dx_columns])
    X_all_final = _final_features(data.frame.drop(columns=[cfg.target]), cfg)
    demo = leakage.preprocessing_leak_demo(X_all_final, _final_features(sp.X_train, cfg))
    out = {
        "excluded_columns": list(cfg.excluded_columns),
        "cv": audit,
        "positive_rate_by_flag": rates.to_dict(orient="records"),
        "preprocessing_leak_columns": demo.index.tolist(),
    }
    _update(cfg, "audit", out)
    plots.leakage_comparison(audit, float(sp.y_train.mean()), cfg.figures_dir)
    return out


def run_compare(cfg: Config, data_path: Path | None = None) -> dict:
    _, sp = _prepare(cfg, data_path)
    X, y = _final_features(sp.X_train, cfg), sp.y_train
    cv = make_cv(cfg.cv_folds, cfg.seed)

    model_rows = [
        cv_scores(models.logreg(), X, y, cv, models.LOGREG),
        cv_scores(models.rf_compare(cfg.seed), X, y, cv, models.RF_COMPARE),
    ]
    sweep = []
    for k in cfg.k_values:
        row = cv_scores(models.selectk_logreg(k, cfg.seed), X, y, cv, f"SelectKBest k={k} + LogReg (balanced)")
        row["k"] = k
        sweep.append(row)
    best_k = max(sweep, key=lambda r: r["pr_auc"])["k"]
    counts: Counter[str] = Counter()
    for tr_idx, _ in cv.split(X, y):
        selector = models.selectk_logreg(best_k, cfg.seed)[:-1]
        selector.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        counts.update(X.columns[selector[-1].get_support()])
    imbalance = [cv_scores(m, X, y, cv, f"LogReg, {name}")
                 | {"strategy": name}
                 for name, m in models.imbalance_strategies(cfg.seed).items()]
    out = {
        "models": model_rows,
        "feature_selection": {
            "sweep": sweep,
            "best_k": best_k,
            "selection_counts": dict(counts.most_common()),
            "always_selected": [f for f, c in counts.items() if c == cfg.cv_folds],
        },
        "imbalance": imbalance,
    }
    _update(cfg, "compare", out)
    plots.feature_selection(sweep, float(y.mean()), "LogReg (balanced)", cfg.figures_dir)
    return out


def run_threshold(cfg: Config, data_path: Path | None = None) -> dict:
    _, sp = _prepare(cfg, data_path)
    X, y = _final_features(sp.X_train, cfg), sp.y_train
    oof = out_of_fold_scores(models.logreg(), X, y, make_cv(cfg.cv_folds, cfg.seed))
    choice = choose_threshold(y, oof, cfg.recall_target)
    out = {"model": models.LOGREG, "recall_target": cfg.recall_target, **asdict(choice)}
    np.save(cfg.artifacts_dir / OOF_FILE, oof)
    _update(cfg, "threshold", out)
    plots.precision_recall(y.to_numpy(), oof, out, models.LOGREG, cfg.figures_dir)
    return out


def run_test(cfg: Config, data_path: Path | None = None) -> dict:
    """The only stage that touches the test set; it needs a threshold chosen beforehand."""
    threshold = load_results(cfg).get("threshold")
    if threshold is None:
        raise StageOrderError("Run the 'threshold' stage before 'test'.")
    _, sp = _prepare(cfg, data_path)
    X_train, X_test = _final_features(sp.X_train, cfg), _final_features(sp.X_test, cfg)
    model = models.logreg().fit(X_train, sp.y_train)
    proba = model.predict_proba(X_test)[:, 1]
    out = {"model": models.LOGREG, "threshold": threshold["threshold"],
           **score_test(sp.y_test, proba, threshold["threshold"])}
    ci = bootstrap_ci(sp.y_test, proba, cfg.bootstrap_resamples, cfg.seed)
    out["ci"] = ci.to_dict()
    _update(cfg, "test", out)
    pred = (proba >= threshold["threshold"]).astype(int)
    plots.confusion(sp.y_test.to_numpy(), pred, models.LOGREG, cfg.class_names, cfg.figures_dir)
    return out


def run_figures(cfg: Config, part1_path: Path) -> None:
    results = load_results(cfg)
    missing = {"audit", "compare", "test"} - results.keys()
    if missing:
        raise StageOrderError(f"Missing stages in results.json: {sorted(missing)}")
    cv_row = next(r for r in results["compare"]["imbalance"] if r["strategy"] == "class_weight")
    cv_row = cv_row | {"model": models.LOGREG}
    plots.cv_vs_test(cv_row, results["test"], results["audit"]["cv"], cfg.figures_dir)
    if part1_path.exists():
        part1 = json.loads(part1_path.read_text())
        plots.two_projects(part1, {"audit": results["audit"]["cv"], "test": results["test"]},
                           cfg.figures_dir)
    else:
        log.warning("%s not found: skipping the two-project figure", part1_path)
