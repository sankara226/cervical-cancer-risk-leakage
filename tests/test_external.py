import importlib.util
from pathlib import Path


def test_breast_cancer_builder_plants_a_noisy_copy_of_the_label():
    path = Path(__file__).parents[1] / "scripts" / "make_breast_cancer_csv.py"
    spec = importlib.util.spec_from_file_location("make_bc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    frame = mod.build()
    agreement = (frame[mod.LEAK] == frame["malignant"]).mean()
    assert 0.9 < agreement < 1.0
    assert frame["malignant"].mean() < 0.5  # malignant is the minority class after recoding
