"""Training pipeline: compare models, log everything to MLflow, save the winner.

Run:   python -m src.train                  (uses data/modeling_dataset.parquet)
       python -m src.train --synthetic      (uses generated demo data)
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import sklearn

from . import config
from .data import load_dataset, three_way_split
from .modeling import build_pipeline, candidate_models, score_model, select_threshold
from .monitor import build_reference
from .synthetic import make_synthetic


def _loggable_params(model) -> dict:
    return {f"model__{k}": v for k, v in model.get_params().items()
            if isinstance(v, (int, float, str, bool, type(None)))}


def run_training(df, artifacts_dir, tracking_uri: str, experiment_name: str,
                 seed: int = config.RANDOM_STATE) -> dict:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    train_df, val_df, test_df = three_way_split(df, seed=seed)
    X_train, y_train = train_df[config.ALL_FEATURES], train_df[config.TARGET]
    X_val, y_val = val_df[config.ALL_FEATURES], val_df[config.TARGET]
    X_test, y_test = test_df[config.ALL_FEATURES], test_df[config.TARGET]

    # 1) Train every candidate and judge them on the VALIDATION set
    fitted, val_metrics = {}, {}
    for name, model in candidate_models(seed).items():
        pipeline = build_pipeline(model)
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_type", name)
            mlflow.log_params(_loggable_params(model))
            mlflow.log_param("n_train_rows", len(train_df))
            pipeline.fit(X_train, y_train)
            proba = pipeline.predict_proba(X_val)[:, 1]
            metrics = score_model(y_val, proba, select_threshold(y_val, proba))
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        fitted[name], val_metrics[name] = pipeline, metrics

    # 2) Champion = best PR-AUC (a fair metric when bad reviews are rare)
    champion = max(val_metrics, key=lambda n: val_metrics[n]["pr_auc"])
    pipeline, threshold = fitted[champion], val_metrics[champion]["threshold"]

    # 3) Final, honest score on the untouched TEST set
    test_metrics = score_model(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)

    metadata = {
        "model_name": champion,
        "threshold": threshold,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "n_train": len(train_df),
        "base_rate": float(df[config.TARGET].mean()),
        "validation_metrics": val_metrics[champion],
        "test_metrics": test_metrics,
        "all_candidates_validation": val_metrics,
    }

    joblib.dump(pipeline, artifacts_dir / "model.joblib")
    (artifacts_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (artifacts_dir / "reference_stats.json").write_text(
        json.dumps(build_reference(train_df), indent=2))

    with mlflow.start_run(run_name=f"champion-{champion}"):
        mlflow.log_param("model_type", champion)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        for file in ("model.joblib", "metadata.json", "reference_stats.json"):
            mlflow.log_artifact(str(artifacts_dir / file))

    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train and save the bad-review model.")
    parser.add_argument("--data", default=str(config.DEFAULT_DATA_PATH))
    parser.add_argument("--synthetic", action="store_true", help="use generated demo data")
    parser.add_argument("--artifacts", default=str(config.ARTIFACTS_DIR))
    parser.add_argument("--tracking-uri", default=config.MLFLOW_TRACKING_URI)
    parser.add_argument("--experiment", default=config.MLFLOW_EXPERIMENT)
    args = parser.parse_args()

    df = make_synthetic(8000) if args.synthetic else load_dataset(args.data)
    print(f"Training on {len(df):,} orders ({df[config.TARGET].mean():.1%} bad reviews)...\n")

    meta = run_training(df, args.artifacts, args.tracking_uri, args.experiment)

    print("Validation PR-AUC per model (higher is better):")
    for name, m in meta["all_candidates_validation"].items():
        print(f"  {name:<24} {m['pr_auc']:.3f}")
    t = meta["test_metrics"]
    print(f"\nChampion: {meta['model_name']}  (threshold {meta['threshold']:.2f})")
    print(f"Test set -> precision {t['precision']:.2f} | recall {t['recall']:.2f} | "
          f"PR-AUC {t['pr_auc']:.3f} | baseline (random) PR-AUC = {meta['base_rate']:.3f}")
    print(f"\nArtifacts saved to {args.artifacts}")
    print("View experiments:  mlflow ui --backend-store-uri " + args.tracking_uri)


if __name__ == "__main__":
    main()
