"""Spatial-CV sensitivity to a centroid-distance buffer around held-out folds.

Buffers are haversine great-circle kilometres between WGS84 tile centroids.
``--baseline-only`` runs only the cheap nearest-positive baseline (useful for
the larger 75-150 km buffers, where retraining LightGBM is unnecessary to see
the proximity baseline's behaviour).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold

from scripts.model.geography import centroid_radians, nearest_distance_km
from scripts.model.model_comparison import (
    analysis_dir,
    analysis_seed,
    nearest_positive_baseline,
)
from scripts.model.train_model import (
    BASE_FEATURES,
    MODEL_PARAMS,
    evaluate_predictions,
    load_model_data,
)
from scripts.model.validation import (
    downsample,
    fit_embedding_pca,
    model_features,
    split_non_lidar_tiles,
)

DEFAULT_MODEL_BUFFERS_KM = [0, 10, 25, 50]
DEFAULT_BASELINE_ONLY_BUFFERS_KM = [75, 100, 150]


def distance_to_eval_km(fold_train, fold_eval) -> np.ndarray:
    """Distance (km) from every training tile to the nearest eval tile."""
    return nearest_distance_km(centroid_radians(fold_train), centroid_radians(fold_eval))


def drop_train_near_eval(fold_train, fold_eval, buffer_km):
    """Remove training tiles within ``buffer_km`` (haversine) of an eval tile."""
    if buffer_km <= 0:
        return fold_train
    distances = distance_to_eval_km(fold_train, fold_eval)
    return fold_train.iloc[distances > buffer_km].reset_index(drop=True)


def _evaluate_buffer(train, embeddings, buffer_km, with_model, seed):
    labels = train["has_geoglyph"].astype(bool).to_numpy()
    pred_model = np.full(len(train), np.nan) if with_model else None
    pred_nearest = np.full(len(train), np.nan)
    folds = []
    for fold_number, (fit_idx, eval_idx) in enumerate(
        GroupKFold(n_splits=5).split(train, groups=train["spatial_group"]), start=1
    ):
        fold_train = train.iloc[fit_idx]
        fold_eval = train.iloc[eval_idx]
        kept = drop_train_near_eval(fold_train, fold_eval, buffer_km)
        residual = distance_to_eval_km(kept, fold_eval) if len(kept) else np.array([])
        record = {
            "fold": fold_number,
            "fit_rows": int(len(fold_train)),
            "kept_train_rows": int(len(kept)),
            "kept_train_positives": int(kept["has_geoglyph"].sum()),
            "eval_rows": int(len(fold_eval)),
            "eval_positives": int(fold_eval["has_geoglyph"].sum()),
            "residual_train_within_buffer": int((residual <= buffer_km).sum()),
            "metrics": {},
        }
        nearest = nearest_positive_baseline(kept, fold_eval)
        pred_nearest[eval_idx] = nearest
        record["metrics"]["nearest_positive"] = evaluate_predictions(
            fold_eval["has_geoglyph"], nearest
        )
        if with_model:
            pca = fit_embedding_pca(kept, embeddings)
            sampled = downsample(kept, seed=seed)
            model = lgb.LGBMClassifier(**MODEL_PARAMS)
            model.fit(
                model_features(sampled, BASE_FEATURES, embeddings, pca),
                sampled["has_geoglyph"],
            )
            pred_model[eval_idx] = model.predict_proba(
                model_features(fold_eval, BASE_FEATURES, embeddings, pca)
            )[:, 1]
            record["metrics"]["full_lightgbm"] = evaluate_predictions(
                fold_eval["has_geoglyph"], pred_model[eval_idx]
            )
        folds.append(record)

    result = {
        "buffer_km": float(buffer_km),
        "with_model": bool(with_model),
        "kept_train_rows_total": int(sum(f["kept_train_rows"] for f in folds)),
        "kept_train_positives_total": int(
            sum(f["kept_train_positives"] for f in folds)
        ),
        "residual_train_within_buffer_total": int(
            sum(f["residual_train_within_buffer"] for f in folds)
        ),
        "folds": folds,
        "nearest_positive": evaluate_predictions(
            pd.Series(labels), pred_nearest
        ),
    }
    if with_model:
        result["full_lightgbm"] = evaluate_predictions(pd.Series(labels), pred_model)
    return result


def run_buffer_cv(
    train, embeddings, model_buffers, baseline_only_buffers=(), seed: int = 42
):
    """Pooled and per-fold metrics for model and/or baseline at each buffer."""
    results = {}
    for buffer_km in model_buffers:
        results[str(buffer_km)] = _evaluate_buffer(
            train, embeddings, buffer_km, True, seed
        )
        print("buffer", buffer_km, "km done (model + baseline)", flush=True)
    for buffer_km in baseline_only_buffers:
        key = str(buffer_km)
        if key in results:
            continue
        results[key] = _evaluate_buffer(train, embeddings, buffer_km, False, seed)
        print("buffer", buffer_km, "km done (baseline only)", flush=True)
    return {key: results[key] for key in sorted(results, key=float)}


def _buffers_from_config(config):
    block = config.get("analysis", {}).get("buffers", {})
    return (
        [float(v) for v in block.get("model_km", DEFAULT_MODEL_BUFFERS_KM)],
        [float(v) for v in block.get("baseline_only_km", DEFAULT_BASELINE_ONLY_BUFFERS_KM)],
    )


def main(
    config_path: str = "config.yaml",
    baseline_only: bool = False,
    buffers=None,
    output: str | None = None,
) -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    seed = analysis_seed(config)
    model_buffers, baseline_buffers = _buffers_from_config(config)
    if buffers is not None:
        if baseline_only:
            model_buffers, baseline_buffers = [], [float(v) for v in buffers]
        else:
            model_buffers, baseline_buffers = [float(v) for v in buffers], []
    if baseline_only:
        model_buffers = []

    tiles, _, embeddings = load_model_data(config)
    train, _, _ = split_non_lidar_tiles(tiles, seed=seed)
    results = run_buffer_cv(train, embeddings, model_buffers, baseline_buffers, seed)
    payload = {
        "parameters": {
            "split_seed": seed,
            "model_buffers_km": [float(v) for v in model_buffers],
            "baseline_only_buffers_km": [float(v) for v in baseline_buffers],
            "distance": "haversine great-circle km between WGS84 tile centroids",
            "model_params": MODEL_PARAMS,
            "base_features": BASE_FEATURES,
            "embedding_components": 7,
            "negative_ratio": 2,
            "downsample_seed": seed,
            "rows": int(len(train)),
            "positive_tiles": int(train["has_geoglyph"].sum()),
        },
        "buffers": results,
    }
    if output is None:
        name = (
            "buffer_validation_baseline_only.json"
            if baseline_only
            else "buffer_validation.json"
        )
        output = analysis_dir(config) / name
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    for key, value in results.items():
        print(
            key,
            "km",
            {name: value[name] for name in ("full_lightgbm", "nearest_positive") if name in value},
        )
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate only the nearest-positive baseline for the configured buffers.",
    )
    parser.add_argument("--buffers", nargs="+", type=float, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    main(args.config, args.baseline_only, args.buffers, args.output)
