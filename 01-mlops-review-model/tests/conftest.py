import pytest

from src.synthetic import make_synthetic
from src.train import run_training


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory):
    """Train a small model ONCE on synthetic data and share it across all tests."""
    out = tmp_path_factory.mktemp("artifacts")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(out)  # keeps MLflow's files inside the temp folder, not your repo
        run_training(
            make_synthetic(4000, seed=1),
            artifacts_dir=out,
            tracking_uri=f"sqlite:///{(out / 'mlflow.db').as_posix()}",
            experiment_name="test-experiment",
        )
    return out
