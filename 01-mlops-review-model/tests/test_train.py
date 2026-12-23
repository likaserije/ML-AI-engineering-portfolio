import json

from src.modeling import select_threshold


def test_training_creates_artifacts(trained_artifacts):
    for name in ("model.joblib", "metadata.json", "reference_stats.json"):
        assert (trained_artifacts / name).exists()


def test_model_beats_random_guessing(trained_artifacts):
    meta = json.loads((trained_artifacts / "metadata.json").read_text())
    assert meta["test_metrics"]["pr_auc"] > meta["base_rate"] * 1.5
    assert 0 < meta["threshold"] < 1


def test_select_threshold_returns_valid_probability():
    y = [0, 0, 0, 1, 1, 0, 1, 0]
    p = [0.1, 0.2, 0.3, 0.8, 0.7, 0.4, 0.9, 0.15]
    assert 0 <= select_threshold(y, p) <= 1
