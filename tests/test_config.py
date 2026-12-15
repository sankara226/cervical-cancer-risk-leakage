import pytest

from cervical_risk.config import Config, ConfigError, load_config


def test_default_yaml_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg.seed == 42
    assert cfg.excluded_columns == ("Hinselmann", "Schiller", "Citology",
                                    "Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx")


@pytest.mark.parametrize("kwargs", [
    {"test_size": 0}, {"test_size": 1.2}, {"cv_folds": 1}, {"missing_threshold": 0},
    {"recall_target": 1.5}, {"bootstrap_resamples": 0}, {"k_values": (0, 3)},
    {"target": "Schiller"}, {"class_names": ("a",)}, {"leaky_columns": ()},
])
def test_rejects_bad_values(kwargs):
    with pytest.raises(ConfigError):
        Config(**kwargs)


def test_rejects_unknown_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seed: 1\nsede: 2\n")
    with pytest.raises(ConfigError, match="sede"):
        load_config(path)


def test_breast_cancer_yaml_loads():
    cfg = load_config("configs/breast_cancer.yaml")
    assert cfg.dx_columns == () and cfg.class_names == ("benign", "malignant")
