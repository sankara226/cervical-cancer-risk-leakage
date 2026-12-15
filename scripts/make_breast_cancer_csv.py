"""Write the Breast Cancer Wisconsin (Diagnostic) data with one planted leaky column.

The leak copies the label with 5% of values flipped, standing in for information recorded
after the diagnosis. It exists only to check that the audit catches a known leak.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer

LEAK = "Pathology report flag (planted leak)"


def build(seed: int = 42):
    data = load_breast_cancer(as_frame=True)
    frame = data.frame.rename(columns={"target": "malignant"})
    frame["malignant"] = 1 - frame["malignant"]  # scikit-learn codes malignant as 0
    flip = np.random.default_rng(seed).random(len(frame)) < 0.05
    frame[LEAK] = np.where(flip, 1 - frame["malignant"], frame["malignant"])
    return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/breast_cancer/breast_cancer.csv"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    build().to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
