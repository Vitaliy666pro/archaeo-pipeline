"""Optional MLflow tracking for model training runs."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
    )


def evaluation_metrics(evaluation: dict) -> dict:
    """Flatten numeric evaluation fields into MLflow metric names."""
    metrics = {}
    for split in ("oof", "validation", "test"):
        for key, value in evaluation[split].items():
            if _is_number(value):
                metrics[f"{split}_{key}"] = float(value)
    for index, fold in enumerate(evaluation["folds"]):
        for key, value in fold.items():
            if _is_number(value):
                metrics[f"fold_{index}_{key}"] = float(value)
    for key, value in evaluation.get("embedding_coverage", {}).items():
        metrics[f"coverage_{key}"] = int(value)
    return metrics


def tracking_run(config: dict):
    """Return an MLflow run context only when config enables tracking."""
    settings = config.get("mlflow") or {}
    if not settings.get("enabled", False):
        return nullcontext()
    import mlflow

    tracking_uri = settings.get("tracking_uri", "sqlite:///mlflow.db")
    if "://" not in tracking_uri:
        tracking_uri = Path(tracking_uri).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings.get("experiment_name", "archaeo-pipeline"))
    run_name = settings.get("run_name") or f"{config.get('label_policy', 'legacy')}-model"
    return mlflow.start_run(run_name=run_name)


def log_training_run(
    config: dict,
    evaluation: dict,
    pca,
    train,
    val,
    test,
    results_dir: Path,
) -> None:
    """Log parameters, metrics and exported artifacts for an enabled run."""
    if not (config.get("mlflow") or {}).get("enabled", False):
        return
    import mlflow

    params = {f"model_{key}": value for key, value in evaluation["parameters"].items()}
    params.update({
        "label_policy": evaluation["label_policy"],
        "candidate_threshold": evaluation["candidate_threshold"],
        "n_components": pca.components_.shape[0],
        "n_samples": pca.n_samples_,
        "n_train": len(train),
        "n_validation": len(val),
        "n_test": len(test),
    })
    mlflow.set_tags({"pipeline_stage": "model", "label_policy": evaluation["label_policy"]})
    mlflow.log_params(params)
    mlflow.log_metrics(evaluation_metrics(evaluation))
    mlflow.log_artifacts(str(results_dir), artifact_path="results")
