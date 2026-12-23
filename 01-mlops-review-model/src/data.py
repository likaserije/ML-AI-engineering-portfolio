"""Loading, validating and splitting the dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

REQUIRED_COLUMNS = [config.ID_COLUMN, *config.ALL_FEATURES, config.TARGET]


def validate_schema(df: pd.DataFrame, columns=None) -> None:
    """Fail early, with a clear message, if expected columns are missing."""
    required = columns if columns is not None else REQUIRED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def load_dataset(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy your modeling_dataset.parquet into the data/ folder, "
            "or run with --synthetic to use generated demo data."
        )
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    validate_schema(df)
    return df


def three_way_split(df: pd.DataFrame, val_size: float = 0.2, test_size: float = 0.2,
                    seed: int = config.RANDOM_STATE):
    """Split into train / validation / test, keeping the bad-review rate equal in each.

    - train: the model learns from this
    - validation: we compare models and choose the threshold on this
    - test: touched ONCE at the end, to give an honest final score
    """
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[config.TARGET], random_state=seed
    )
    train, val = train_test_split(
        train_val, test_size=val_size / (1 - test_size),
        stratify=train_val[config.TARGET], random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
