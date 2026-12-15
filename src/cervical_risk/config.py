from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    seed: int = 42
    target: str = "Biopsy"
    test_size: float = 0.20
    cv_folds: int = 5
    missing_threshold: float = 0.5
    leaky_columns: tuple[str, ...] = ("Hinselmann", "Schiller", "Citology")
    dx_columns: tuple[str, ...] = ("Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx")
    leaky_name: str = "screening exams"
    uncertain_name: str = "Dx"
    class_names: tuple[str, ...] = ("Biopsy -", "Biopsy +")
    recall_target: float = 0.80
    bootstrap_resamples: int = 1000
    k_values: tuple[int, ...] = (3, 5, 8, 12, 18)
    data_url: str = "https://archive.ics.uci.edu/static/public/383/cervical+cancer+risk+factors.zip"
    uci_id: int = 383
    artifacts_dir: Path = field(default=Path("artifacts"))
    figures_dir: Path = field(default=Path("reports/figures"))

    def __post_init__(self) -> None:
        checks = {
            "test_size must be in (0, 1)": 0 < self.test_size < 1,
            "cv_folds must be >= 2": self.cv_folds >= 2,
            "missing_threshold must be in (0, 1]": 0 < self.missing_threshold <= 1,
            "recall_target must be in (0, 1]": 0 < self.recall_target <= 1,
            "bootstrap_resamples must be >= 1": self.bootstrap_resamples >= 1,
            "class_names must have two entries": len(self.class_names) == 2,
            "leaky_columns must not be empty": len(self.leaky_columns) > 0,
            "k_values must be positive": all(k > 0 for k in self.k_values),
            "target must not be a leaky or Dx column": self.target
            not in (*self.leaky_columns, *self.dx_columns),
        }
        failed = [msg for msg, ok in checks.items() if not ok]
        if failed:
            raise ConfigError("; ".join(failed))

    @property
    def excluded_columns(self) -> tuple[str, ...]:
        return (*self.leaky_columns, *self.dx_columns)


_TUPLES = {"leaky_columns", "dx_columns", "k_values", "class_names"}
_PATHS = {"artifacts_dir", "figures_dir"}


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"Unknown config keys: {sorted(unknown)}")
    for key in _TUPLES & raw.keys():
        raw[key] = tuple(raw[key])
    for key in _PATHS & raw.keys():
        raw[key] = Path(raw[key])
    return Config(**raw)
