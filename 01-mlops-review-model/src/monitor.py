"""Data-drift monitoring with the Population Stability Index (PSI).

PSI compares how a feature is distributed in NEW data versus the data the model
was trained on. Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def build_reference(df: pd.DataFrame, features=None, bins: int = 10) -> dict:
    """Summarise the training data so we can compare future data against it."""
    reference = {}
    for col in features or config.NUMERIC_FEATURES:
        values = df[col].dropna().to_numpy(dtype=float)
        inner_edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))[1:-1]
        edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
        counts = np.histogram(values, bins=edges)[0]
        reference[col] = {"edges": inner_edges.tolist(), "expected": (counts / counts.sum()).tolist()}
    return reference


def psi(expected, actual, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(score: float) -> str:
    if score < 0.10:
        return "stable"
    if score < 0.25:
        return "moderate shift"
    return "MAJOR SHIFT - investigate / consider retraining"


def psi_report(reference: dict, new_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, info in reference.items():
        values = new_df[col].dropna().to_numpy(dtype=float)
        edges = np.concatenate(([-np.inf], info["edges"], [np.inf]))
        counts = np.histogram(values, bins=edges)[0]
        actual = counts / max(counts.sum(), 1)
        score = psi(info["expected"], actual)
        rows.append({"feature": col, "psi": round(score, 4), "status": status(score)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Check new data for drift against the training data.")
    parser.add_argument("--new", required=True, help="Parquet/CSV file with new orders")
    parser.add_argument("--artifacts", default=str(config.ARTIFACTS_DIR))
    args = parser.parse_args()

    reference = json.loads((Path(args.artifacts) / "reference_stats.json").read_text())
    new_path = Path(args.new)
    new_df = pd.read_parquet(new_path) if new_path.suffix == ".parquet" else pd.read_csv(new_path)
    print(psi_report(reference, new_df).to_string(index=False))


if __name__ == "__main__":
    main()
