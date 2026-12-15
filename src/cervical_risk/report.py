"""Render the README results block from artifacts/results.json, so docs cannot drift from code."""
from __future__ import annotations

from pathlib import Path


def _markers(name: str) -> tuple[str, str]:
    return f"<!-- results:{name}:start -->", f"<!-- results:{name}:end -->"


def _f(x: float) -> str:
    return f"{x:.3f}"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def render(results: dict) -> str:
    d, audit, cmp_, thr, test = (results[k] for k in ("data", "audit", "compare", "threshold", "test"))
    ci = test["ci"]
    c = test["confusion"]
    fs = cmp_["feature_selection"]
    lines = [
        f"Data after cleaning: {d['n_rows']} patients, {d['n_features']} columns besides the target, "
        f"{_pct(d['positive_rate'])} positive ({d.get('positive_class', 'positive class')}). Train {d['train']['n']} "
        f"({d['train']['positives']} positives), locked test {d['test']['n']} "
        f"({d['test']['positives']} positives).",
        "",
        "**Leakage audit** (5-fold CV on the training set):",
        "",
        "| Feature set | Model | Features | ROC-AUC | PR-AUC |",
        "|---|---|---|---|---|",
        *[f"| {r['feature_set']} | {r['model']} | {r['n_features']} | {_f(r['roc_auc'])} | {_f(r['pr_auc'])} |"
          for r in audit["cv"]],
        "",
        f"**Model comparison** on the {cmp_['models'][0]['n_features']} final features (5-fold CV):",
        "",
        "| Model | ROC-AUC | PR-AUC | PR-AUC std |",
        "|---|---|---|---|",
        *[f"| {r['model']} | {_f(r['roc_auc'])} | {_f(r['pr_auc'])} | {_f(r['pr_auc_std'])} |"
          for r in cmp_["models"]],
        "",
        "**Imbalance handling**, logistic regression (5-fold CV, recall and precision at 0.5):",
        "",
        "| Strategy | ROC-AUC | PR-AUC | Recall | Precision |",
        "|---|---|---|---|---|",
        *[f"| {r['strategy']} | {_f(r['roc_auc'])} | {_f(r['pr_auc'])} | {_f(r['recall'])} | {_f(r['precision'])} |"
          for r in cmp_["imbalance"]],
        "",
        f"**Feature selection** (SelectKBest, mutual information, + LogReg (balanced)): ROC-AUC between "
        f"{_f(min(r['roc_auc'] for r in fs['sweep']))} and {_f(max(r['roc_auc'] for r in fs['sweep']))} "
        f"for k in {[r['k'] for r in fs['sweep']]}; features selected in all folds: "
        f"{len(fs['always_selected'])}. The final model keeps all {cmp_['models'][0]['n_features']} features.",
        "",
        f"**Threshold** ({thr['model']}, out-of-fold on the training set, recall target "
        f"{thr['recall_target']}): {_f(thr['threshold'])}, OOF recall {_f(thr['oof_recall'])}, "
        f"OOF precision {_f(thr['oof_precision'])}, {_pct(thr['share_flagged'])} of patients flagged.",
        "",
        f"**Locked test set**, scored once ({test['model']}, threshold {_f(test['threshold'])}):",
        "",
        "| Metric | Value | 95% bootstrap CI |",
        "|---|---|---|",
        f"| ROC-AUC | {_f(test['roc_auc'])} | {_f(ci['roc_auc'][0])} to {_f(ci['roc_auc'][1])} |",
        f"| PR-AUC | {_f(test['pr_auc'])} (random {_f(test['random_pr_auc'])}) | "
        f"{_f(ci['pr_auc'][0])} to {_f(ci['pr_auc'][1])} |",
        f"| Recall | {_f(test['recall'])} | |",
        f"| Flagged share | {_pct(test['flagged_share'])} | |",
        f"| Lift (recall / flagged share) | {test['lift']:.2f}x | |",
        "",
        f"Confusion matrix: TP {c['TP']}, FN {c['FN']}, FP {c['FP']}, TN {c['TN']}. "
        f"Bootstrap: {ci['used']} resamples used, {ci['skipped']} degenerate skipped.",
    ]
    return "\n".join(lines)


def render_headline(results: dict) -> str:
    audit, test = results["audit"]["cv"], results["test"]
    drop = audit[0]["roc_auc"] - audit[-1]["roc_auc"]
    change = "collapses to" if drop > 0.1 else "barely moves, to"
    # Lower CI bound under 0.6: the test set cannot rule out a near-random model.
    verdict = ("the model barely beats random" if test["ci"]["roc_auc"][0] < 0.6
               else "the model separates the classes well")
    return (f"**Finding:** a score of {audit[0]['roc_auc']:.2f} ROC-AUC {change} "
            f"{audit[-1]['roc_auc']:.2f} once the leaky columns are removed, and on the locked "
            f"test set {verdict} (ROC-AUC {test['roc_auc']:.3f}, 95% CI "
            f"{test['ci']['roc_auc'][0]:.3f} to {test['ci']['roc_auc'][1]:.3f}; lift {test['lift']:.2f}x).")


def render_test(results: dict) -> str:
    """Compact test-set summary for the model card."""
    test, thr = results["test"], results["threshold"]
    ci, c = test["ci"], test["confusion"]
    return "\n".join([
        f"Model: {test['model']}, threshold {_f(thr['threshold'])} chosen out of fold "
        f"(OOF recall {_f(thr['oof_recall'])}, OOF precision {_f(thr['oof_precision'])}, "
        f"{_pct(thr['share_flagged'])} flagged).",
        "",
        "| Locked test set | Value | 95% bootstrap CI |",
        "|---|---|---|",
        f"| ROC-AUC | {_f(test['roc_auc'])} | {_f(ci['roc_auc'][0])} to {_f(ci['roc_auc'][1])} |",
        f"| PR-AUC | {_f(test['pr_auc'])} (random {_f(test['random_pr_auc'])}) | "
        f"{_f(ci['pr_auc'][0])} to {_f(ci['pr_auc'][1])} |",
        f"| Recall / flagged share / lift | {_f(test['recall'])} / {_pct(test['flagged_share'])} / "
        f"{test['lift']:.2f}x | |",
        "",
        f"Confusion matrix: TP {c['TP']}, FN {c['FN']}, FP {c['FP']}, TN {c['TN']}.",
    ])


RENDERERS = {"headline": render_headline, "full": render, "test": render_test}


def update_file(path: Path, results: dict) -> list[str]:
    """Replace every known results block found in the file; return the names updated."""
    text = path.read_text()
    updated = []
    for name, renderer in RENDERERS.items():
        start, end = _markers(name)
        if start not in text:
            continue
        if end not in text:
            raise ValueError(f"{path}: {start} has no matching {end}")
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        text = f"{head}{start}\n{renderer(results)}\n{end}{tail}"
        updated.append(name)
    if not updated:
        raise ValueError(f"{path} has no results block")
    path.write_text(text)
    return updated

