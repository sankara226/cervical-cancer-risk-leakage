import pytest

from cervical_risk.report import render_headline, update_file

RESULTS = {
    "audit": {"cv": [{"roc_auc": 0.951}, {"roc_auc": 0.658}, {"roc_auc": 0.6304}]},
    "test": {"roc_auc": 0.662, "lift": 1.136, "ci": {"roc_auc": [0.5267, 0.7941]}},
}


def test_headline_uses_results_values():
    text = render_headline(RESULTS)
    assert "0.95" in text and "0.63" in text and "0.662" in text and "1.14x" in text


def test_update_file_replaces_only_the_block(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("a\n<!-- results:headline:start -->\nold text\n<!-- results:headline:end -->\nb\n")
    assert update_file(doc, RESULTS) == ["headline"]
    text = doc.read_text()
    assert "old text" not in text and text.startswith("a\n") and text.endswith("\nb\n")


def test_update_file_rejects_unclosed_block(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("<!-- results:headline:start -->\n")
    with pytest.raises(ValueError):
        update_file(doc, RESULTS)


def test_update_file_rejects_file_without_blocks(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("nothing here\n")
    with pytest.raises(ValueError):
        update_file(doc, RESULTS)
