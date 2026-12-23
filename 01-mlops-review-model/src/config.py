"""Central settings: one place to change paths, feature lists and constants."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "modeling_dataset.parquet"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

# Experiment tracking: a local SQLite file, so nothing needs to be installed or paid for.
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "bad-review-prediction"

ID_COLUMN = "order_id"
TARGET = "bad_review"
NUMERIC_FEATURES = [
    "delivery_days",
    "days_vs_estimate",
    "total_price",
    "total_freight",
    "num_items",
    "payment_installments",
]
CATEGORICAL_FEATURES = ["product_category_name_english"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
MIN_CATEGORY_COUNT = 30  # rarer categories are grouped together by the encoder
