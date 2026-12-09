from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cervical_risk.config import Config


@pytest.fixture
def cfg(tmp_path) -> Config:
    return Config(cv_folds=3, bootstrap_resamples=200, k_values=(2, 3),
                  artifacts_dir=tmp_path / "artifacts", figures_dir=tmp_path / "figures")


def make_synthetic(n: int = 400, seed: int = 0, positive_rate: float = 0.15) -> pd.DataFrame:
    """Weak real signal in 'Age', a planted leak in the screening columns, plus noise,
    missing values, one very sparse column and a few exact duplicates."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < positive_rate).astype(int)
    df = pd.DataFrame({
        "Age": rng.normal(30, 8, n) + 3 * y,
        "Smokes": rng.integers(0, 2, n).astype(float),
        "Num of pregnancies": rng.poisson(2, n).astype(float),
        "Noise A": rng.normal(size=n),
        "Noise B": rng.normal(size=n),
    })
    for col in ("Hinselmann", "Schiller", "Citology"):
        flip = rng.random(n) < 0.05
        df[col] = np.where(flip, 1 - y, y).astype(float)
    for col in ("Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx"):
        df[col] = (rng.random(n) < 0.03).astype(float)
    df.loc[rng.random(n) < 0.1, "Num of pregnancies"] = np.nan
    df["STDs: Time since first diagnosis"] = np.where(rng.random(n) < 0.9, np.nan, 1.0)
    df["Biopsy"] = y
    return pd.concat([df, df.iloc[:5]], ignore_index=True)


@pytest.fixture
def synthetic() -> pd.DataFrame:
    return make_synthetic()
