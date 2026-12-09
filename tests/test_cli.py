import json

import pytest

from cervical_risk import pipeline
from cervical_risk.cli import build_parser, main
from tests.conftest import make_synthetic


def test_help_carries_disclaimer():
    assert "Not a diagnostic" in build_parser().format_help()


def test_test_stage_requires_threshold(cfg, tmp_path):
    path = tmp_path / "d.csv"
    make_synthetic().to_csv(path, index=False)
    with pytest.raises(pipeline.StageOrderError):
        pipeline.run_test(cfg, path)


def test_end_to_end_on_synthetic(tmp_path):
    data = tmp_path / "d.csv"
    make_synthetic(n=300).to_csv(data, index=False)
    config = tmp_path / "c.yaml"
    config.write_text(
        f"cv_folds: 3\nbootstrap_resamples: 50\nk_values: [2, 3]\n"
        f"artifacts_dir: {tmp_path / 'a'}\nfigures_dir: {tmp_path / 'f'}\n")
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- results:full:start -->\nSTALE_BLOCK\n<!-- results:full:end -->\nbottom\n")
    assert main(["all", "--config", str(config), "--data-path", str(data),
                 "--docs", str(readme), "--part1-results", str(tmp_path / "none.json")]) == 0
    results = json.loads((tmp_path / "a" / "results.json").read_text())
    assert {"data", "audit", "compare", "threshold", "test"} <= results.keys()
    text = readme.read_text()
    assert "STALE_BLOCK" not in text and "Locked test set" in text and text.endswith("bottom\n")
    assert (tmp_path / "f" / "cv_vs_test.png").exists()
