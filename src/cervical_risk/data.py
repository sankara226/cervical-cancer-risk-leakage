from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config

log = logging.getLogger(__name__)

RAW_CACHE = "raw.csv"


class DataUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class CleanData:
    frame: pd.DataFrame
    dropped_columns: list[str]
    duplicates_removed: int
    missing_share: pd.Series


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def _download_zip(url: str) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    csv_name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
    return pd.read_csv(archive.open(csv_name), na_values="?")


def _download_ucimlrepo(uci_id: int) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=uci_id)
    raw = pd.concat([ds.data.features, ds.data.targets], axis=1)
    return raw.replace("?", np.nan).apply(pd.to_numeric, errors="coerce")


def load_raw(cfg: Config, data_path: Path | None = None) -> pd.DataFrame:
    """Read a local CSV, else the cache, else download (UCI zip, then ucimlrepo)."""
    if data_path is not None:
        log.info("Reading local data from %s", data_path)
        return pd.read_csv(data_path, na_values="?")

    cache = cfg.artifacts_dir / RAW_CACHE
    if cache.exists():
        log.info("Reading cached data from %s", cache)
        return pd.read_csv(cache)

    errors = []
    for name, fetch in (("UCI zip", lambda: _download_zip(cfg.data_url)),
                        ("ucimlrepo", lambda: _download_ucimlrepo(cfg.uci_id))):
        try:
            raw = fetch()
            log.info("Downloaded data via %s: %s", name, raw.shape)
            break
        except Exception as exc:  # noqa: BLE001 - any failure moves to the next source
            errors.append(f"{name}: {exc}")
    else:
        raise DataUnavailableError(
            "Could not download the UCI dataset (" + "; ".join(errors) + "). "
            "Download it manually from https://archive.ics.uci.edu/dataset/383 "
            "and pass the CSV with --data-path."
        )

    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache, index=False)
    return raw


def clean(raw: pd.DataFrame, cfg: Config) -> CleanData:
    if cfg.target not in raw.columns:
        raise ValueError(f"Target column {cfg.target!r} not found")
    # The sparsity rule reads only missing shares, never the target, so applying it
    # before the split cannot leak label information.
    missing = raw.isna().mean().sort_values(ascending=False)
    too_sparse = missing[missing > cfg.missing_threshold].index.tolist()
    deduped = raw.drop_duplicates().reset_index(drop=True)
    frame = deduped.drop(columns=too_sparse)
    log.info("Removed %d duplicates, dropped %s, shape %s",
             len(raw) - len(deduped), too_sparse, frame.shape)
    return CleanData(frame, too_sparse, len(raw) - len(deduped), missing)


def split(frame: pd.DataFrame, cfg: Config) -> Split:
    X = frame.drop(columns=[cfg.target])
    y = frame[cfg.target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed)
    return Split(X_train, X_test, y_train, y_test)


def drop_columns(X: pd.DataFrame, columns: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Return a copy of X without the given columns; all must be present."""
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise KeyError(f"Columns to drop not found: {missing}")
    return X.drop(columns=list(columns))
