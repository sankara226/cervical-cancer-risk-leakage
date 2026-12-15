from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve  # noqa: E402

log = logging.getLogger(__name__)
BLUE, ORANGE, RED, GREEN, PURPLE = "#4c72b0", "#dd8452", "#c44e52", "#55a868", "#8172b2"


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("Saved %s", path)
    return path


def missing_values(missing_share: pd.Series, threshold: float, n_rows: int, out_dir: Path) -> Path:
    miss = missing_share[missing_share > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 7 if len(miss) else 2))
    if miss.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, out_dir, "missing_values.png")
    ax.barh(miss.index, miss.values, color=BLUE)
    ax.axvline(threshold, color="red", ls="--", label=f"{threshold:.0%} missing")
    ax.invert_yaxis()
    ax.set_xlabel("Share of patients with a missing value")
    ax.set_title(f"Missing values per column (raw data, {n_rows} rows)")
    ax.legend()
    return _save(fig, out_dir, "missing_values.png")


def leakage_comparison(audit: list[dict], random_pr: float, out_dir: Path) -> Path:
    labels = [r["feature_set"].replace(" (", "\n(") for r in audit]
    x, w = np.arange(len(audit)), 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w / 2, [r["roc_auc"] for r in audit], w, label="ROC-AUC", color=BLUE)
    b2 = ax.bar(x + w / 2, [r["pr_auc"] for r in audit], w, label="PR-AUC", color=ORANGE)
    ax.bar_label(b1, fmt="%.3f")
    ax.bar_label(b2, fmt="%.3f")
    ax.axhline(random_pr, ls=":", c="gray", label="PR-AUC of random guessing")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Leaky versus clean features, 5-fold CV on training set\nModel: {audit[0]['model']}")
    ax.legend()
    return _save(fig, out_dir, "leaky_vs_clean.png")


def feature_selection(sweep: list[dict], random_pr: float, model: str, out_dir: Path) -> Path:
    ks = [str(r["k"]) for r in sweep]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(ks, [r["pr_auc"] for r in sweep], yerr=[r["pr_auc_std"] for r in sweep],
                marker="o", capsize=5, label="PR-AUC (mean ± std)")
    ax.plot(ks, [r["roc_auc"] for r in sweep], marker="s", label="ROC-AUC (mean)")
    ax.axhline(random_pr, ls=":", c="gray", label="PR-AUC of random guessing")
    ax.set_xlabel("Number of features kept (k)")
    ax.set_ylim(0, 1)
    ax.set_title(f"SelectKBest(mutual information) inside CV\nModel: {model}")
    ax.legend()
    return _save(fig, out_dir, "feature_selection.png")


def _wrap(feature_set: str) -> str:
    return feature_set.replace("without ", "no ").replace(" (", "\n(").replace(" and ", "\nand ")


def _short(model: str) -> str:
    return model.split(" (")[0] if model.startswith("RF-") else model


def cv_vs_test(cv_row: dict, test: dict, audit: list[dict], out_dir: Path) -> Path:
    """Every bar names its model; the final model is the only one scored on the test set."""
    bars = [(f"CV\n{_wrap(r['feature_set'])}\n{_short(r['model'])}",
             r, RED if i == 0 else BLUE) for i, r in enumerate(audit)]
    bars.append((f"CV\nfinal features\n{cv_row['model']}", cv_row, PURPLE))
    bars.append((f"locked test\nfinal features\n{test['model']}", test, GREEN))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, metric in ((axes[0], "roc_auc"), (axes[1], "pr_auc")):
        vals = [b[1][metric] for b in bars]
        lo, hi = test["ci"][metric]
        err = np.zeros((2, len(bars)))
        err[:, -1] = np.clip([vals[-1] - lo, hi - vals[-1]], 0, None)
        b = ax.bar(range(len(bars)), vals, yerr=np.where(err > 0, err, np.nan), capsize=6,
                   color=[x[2] for x in bars])
        ax.bar_label(b, fmt="%.3f", padding=3)
        ax.set_xticks(range(len(bars)), [x[0] for x in bars], fontsize=7.5)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric.replace("_", "-").upper())
    axes[0].axhline(0.5, ls="--", c="gray", label="random (0.5)")
    axes[1].axhline(test["random_pr_auc"], ls="--", c="gray", label="random (positive rate)")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Cross-validation versus locked test set (test bar: 95% bootstrap CI)\n"
                 "RF-audit = random forest, 300 trees, class_weight balanced", fontsize=11)
    return _save(fig, out_dir, "cv_vs_test.png")


def precision_recall(y: np.ndarray, oof: np.ndarray, threshold: dict, model: str,
                     out_dir: Path) -> Path:
    prec, rec, _ = precision_recall_curve(y, oof)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, label="out-of-fold, training set")
    ax.plot(threshold["oof_recall"], threshold["oof_precision"], "ro",
            label=f"chosen threshold {threshold['threshold']:.3f}")
    ax.axhline(np.mean(y), ls="--", c="gray", label="random guessing")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curve (out of fold)\nModel: {model}")
    ax.legend()
    return _save(fig, out_dir, "precision_recall_threshold.png")


def confusion(y_test: np.ndarray, pred: np.ndarray, model: str, class_names: tuple[str, ...],
              out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=list(class_names),
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Locked test set confusion matrix\n{model}", fontsize=10)
    return _save(fig, out_dir, "test_confusion_matrix.png")


def two_projects(part1: dict, part2: dict, out_dir: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    mk = part1["step7_masking_auc"]
    b = ax[0].bar(list(mk), list(mk.values()), color=[BLUE, RED, GREEN, PURPLE][: len(mk)])
    ax[0].bar_label(b, fmt="%.2f")
    ax[0].axhline(0.5, ls="--", c="gray", label="random (0.5)")
    ax[0].set_ylim(0, 1.05)
    ax[0].tick_params(axis="x", rotation=15)
    ax[0].set_ylabel("ROC-AUC")
    ax[0].set_title("Project 1, chest X-rays: source shortcuts")
    ax[0].legend()

    audit, test = part2["audit"], part2["test"]
    labels = [f"CV, with leaky columns\n{audit[0]['model']}",
              f"CV, clean features\n{audit[-1]['model']}",
              f"Locked test, final model\n{test['model']}"]
    vals = [audit[0]["roc_auc"], audit[-1]["roc_auc"], test["roc_auc"]]
    b = ax[1].bar(range(3), vals, color=[RED, BLUE, GREEN])
    ax[1].set_xticks(range(3), labels, fontsize=8)
    ax[1].bar_label(b, fmt="%.2f")
    ax[1].axhline(0.5, ls="--", c="gray", label="random (0.5)")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Project 2, cervical cancer risk factors: target leakage")
    ax[1].legend()
    return _save(fig, out_dir, "two_projects_comparison.png")
