"""Loading the saved model and scoring orders (used by the API and for batch jobs)."""

import argparse
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from . import config
from .data import validate_schema


def load_artifacts(model_dir):
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    if metadata.get("sklearn_version") != sklearn.__version__:
        warnings.warn(
            f"Model was trained with scikit-learn {metadata.get('sklearn_version')} but this "
            f"environment has {sklearn.__version__}. Pin the same version to avoid surprises."
        )
    return model, metadata


def predict_frame(df: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    validate_schema(df, config.ALL_FEATURES)
    proba = model.predict_proba(df[config.ALL_FEATURES])[:, 1]
    out = df[[config.ID_COLUMN]].copy() if config.ID_COLUMN in df.columns else pd.DataFrame(index=df.index)
    out["bad_review_probability"] = proba.round(4)
    out["flagged"] = proba >= threshold
    return out


def main():
    parser = argparse.ArgumentParser(description="Score a file of orders in batch.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifacts", default=str(config.ARTIFACTS_DIR))
    args = parser.parse_args()

    model, metadata = load_artifacts(args.artifacts)
    path = Path(args.input)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    result = predict_frame(df, model, metadata["threshold"])
    result.to_parquet(args.output, index=False)
    print(f"Scored {len(result):,} orders; {int(result['flagged'].sum()):,} flagged -> {args.output}")


if __name__ == "__main__":
    main()
