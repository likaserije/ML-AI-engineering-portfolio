import pytest

from src import config
from src.data import three_way_split, validate_schema
from src.synthetic import make_synthetic


def test_validate_schema_accepts_good_data():
    validate_schema(make_synthetic(100))


def test_validate_schema_rejects_missing_column():
    df = make_synthetic(100).drop(columns=["delivery_days"])
    with pytest.raises(ValueError, match="delivery_days"):
        validate_schema(df)


def test_split_sizes_and_no_leakage():
    df = make_synthetic(2000)
    train, val, test = three_way_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(len(train) / len(df) - 0.6) < 0.02
    assert abs(len(val) / len(df) - 0.2) < 0.02
    ids = [set(x[config.ID_COLUMN]) for x in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_split_keeps_bad_review_rate():
    df = make_synthetic(4000)
    for part in three_way_split(df):
        assert abs(part[config.TARGET].mean() - df[config.TARGET].mean()) < 0.02
