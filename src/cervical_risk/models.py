from __future__ import annotations

from functools import partial

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# Two forest settings exist in the original analysis. They are kept separate and named
# so every reported number can be traced to the exact configuration.
RF_AUDIT = "RF-audit (300 trees, balanced)"
RF_COMPARE = "RF-compare (300 trees, balanced, min_samples_leaf=3)"
LOGREG = "LogReg (balanced)"


def logreg(balanced: bool = True) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced" if balanced else None),
    )


def rf_audit(seed: int) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed),
    )


def rf_compare(seed: int, n_estimators: int = 300) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                               min_samples_leaf=3, random_state=seed),
    )


def selectk_logreg(k: int, seed: int) -> Pipeline:
    mi = partial(mutual_info_classif, random_state=seed)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SelectKBest(mi, k=k),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def smote_logreg(seed: int) -> ImbPipeline:
    """SMOTE lives inside the pipeline so it only ever resamples the fitting fold."""
    return ImbPipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("smote", SMOTE(random_state=seed)),
        ("clf", LogisticRegression(max_iter=2000)),
    ])


def imbalance_strategies(seed: int) -> dict[str, Pipeline | ImbPipeline]:
    return {
        "no handling": logreg(balanced=False),
        "class_weight": logreg(balanced=True),
        "SMOTE (inside CV)": smote_logreg(seed),
    }
