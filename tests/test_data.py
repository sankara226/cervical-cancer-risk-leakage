import pandas as pd
import pytest

from cervical_risk.data import DataUnavailableError, clean, drop_columns, load_raw, split


def test_duplicates_removed_and_sparse_column_dropped(synthetic, cfg):
    out = clean(synthetic, cfg)
    assert out.duplicates_removed == 5
    assert not out.frame.duplicated().any()
    assert out.dropped_columns == ["STDs: Time since first diagnosis"]


def test_split_is_stratified_and_disjoint(synthetic, cfg):
    frame = clean(synthetic, cfg).frame
    sp = split(frame, cfg)
    assert set(sp.X_train.index).isdisjoint(sp.X_test.index)
    assert len(sp.X_train) + len(sp.X_test) == len(frame)
    assert abs(sp.y_train.mean() - sp.y_test.mean()) < 0.02
    assert cfg.target not in sp.X_train.columns


def test_split_is_deterministic(synthetic, cfg):
    frame = clean(synthetic, cfg).frame
    assert split(frame, cfg).X_test.index.equals(split(frame, cfg).X_test.index)


def test_leaky_filter_drops_exactly_configured_columns(synthetic, cfg):
    X = clean(synthetic, cfg).frame.drop(columns=[cfg.target])
    before = X.copy()
    out = drop_columns(X, cfg.excluded_columns)
    assert set(X.columns) - set(out.columns) == set(cfg.excluded_columns)
    pd.testing.assert_frame_equal(X, before)


def test_leaky_filter_fails_on_missing_column(synthetic, cfg):
    with pytest.raises(KeyError):
        drop_columns(synthetic, ["not a column"])


def test_local_csv_path(tmp_path, synthetic, cfg):
    path = tmp_path / "d.csv"
    synthetic.to_csv(path, index=False, na_rep="?")
    raw = load_raw(cfg, path)
    assert raw["Num of pregnancies"].isna().sum() == synthetic["Num of pregnancies"].isna().sum()


def test_blocked_download_gives_clear_error(cfg, monkeypatch):
    import cervical_risk.data as data

    def boom(*_):
        raise OSError("network blocked")

    monkeypatch.setattr(data, "_download_zip", boom)
    monkeypatch.setattr(data, "_download_ucimlrepo", boom)
    with pytest.raises(DataUnavailableError, match="--data-path"):
        load_raw(cfg)
