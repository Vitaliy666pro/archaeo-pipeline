"""Distance baselines, feature ablations and a distance-feature comparison.

All distances are haversine great-circle kilometres between WGS84 tile
centroids (see ``scripts/model/geography.py``), not EPSG:3857 metres.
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

from scripts.model.geography import (
    EARTH_RADIUS_KM,
    centroid_radians,
    haversine_tree,
    nearest_distance_km,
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

FEATURE_GROUPS = {
    "terrain": [
        "mean_elev_m", "mean_slope_deg", "tri", "twi",
        "curv_plan", "curv_prof", "dist_to_mountain_m",
    ],
    "hydrology": ["dist_to_river_m", "drainage_density", "drainage_density_m"],
    "soil": ["clay_0_5cm", "ph_h2o_0_5cm", "soc_0_5cm"],
}
assert set(BASE_FEATURES) == set(sum(FEATURE_GROUPS.values(), []))

# name -> (base feature columns, include the 7 embedding PCs)
VARIANTS = {
    "full": (list(BASE_FEATURES), True),
    "without_embeddings": (list(BASE_FEATURES), False),
    "without_terrain": (
        [c for c in BASE_FEATURES if c not in FEATURE_GROUPS["terrain"]], True
    ),
    "without_hydrology": (
        [c for c in BASE_FEATURES if c not in FEATURE_GROUPS["hydrology"]], True
    ),
    "without_soil": (
        [c for c in BASE_FEATURES if c not in FEATURE_GROUPS["soil"]], True
    ),
    "embeddings_only": ([], True),
}

DISTANCE_FEATURE = "dist_to_known_positive_km"
DISTANCE_VARIANT = "full_plus_distance"
DEFAULT_ANALYSIS_DIR = "results/runs/local-analysis"


def analysis_dir(config: dict) -> Path:
    """Read the analysis output directory from ``config`` and create it."""
    directory = Path(config.get("analysis", {}).get("dir", DEFAULT_ANALYSIS_DIR))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def analysis_seed(config: dict) -> int:
    return int(config.get("analysis", {}).get("seed", 42))


def variant_features(tiles, embeddings, pca, base_cols, use_embeddings):
    """Build a model matrix for one ablation variant."""
    frame = model_features(tiles, base_cols, embeddings, pca)
    if not use_embeddings:
        frame = frame[base_cols]
    return frame


def nearest_positive_distance_km(train, eval_tiles) -> np.ndarray:
    """Distance (km) from every eval tile to the nearest training positive."""
    positives = train.loc[train["has_geoglyph"].astype(bool)]
    if positives.empty:
        raise ValueError("No training positives for the nearest-positive distance.")
    return nearest_distance_km(centroid_radians(eval_tiles), centroid_radians(positives))


def nearest_positive_baseline(train, eval_tiles) -> np.ndarray:
    """Negative great-circle distance to the nearest training positive."""
    return -nearest_positive_distance_km(train, eval_tiles)


def training_distance_feature(train: pd.DataFrame) -> np.ndarray:
    """Leave-one-out distance (km) from each training tile to a known positive.

    A positive row is measured to the nearest *other* positive so its own
    label never becomes distance zero. Negative rows use the nearest positive.
    Evaluation rows are scored with ``nearest_positive_distance_km(training
    fold, eval tiles)``, so only training-fold labels enter either value.
    """
    mask = train["has_geoglyph"].astype(bool).to_numpy()
    if int(mask.sum()) < 2:
        raise ValueError("Need at least two training positives for leave-one-out distance.")
    positives = train.loc[mask]
    distances, indices = haversine_tree(centroid_radians(positives)).query(
        centroid_radians(train), k=2
    )
    self_position = np.full(len(train), -1, dtype=int)
    self_position[mask] = np.arange(int(mask.sum()))
    nearest_is_self = mask & (indices[:, 0] == self_position)
    out = distances[:, 0].copy()
    out[nearest_is_self] = distances[nearest_is_self, 1]
    return out * EARTH_RADIUS_KM


def _fold_records_base(fold_number, fold_train, fold_eval, sampled):
    return {
        "fold": fold_number,
        "train_rows": int(len(fold_train)),
        "eval_rows": int(len(fold_eval)),
        "eval_positives": int(fold_eval["has_geoglyph"].sum()),
        "fit_rows_after_downsampling": int(len(sampled)),
        "variants": {},
        "baselines": {},
    }


def run_cv_variants(
    train,
    embeddings,
    seed: int = 42,
    variants=None,
    with_distance: bool = True,
    include_baselines: bool = True,
):
    """Five-fold grouped OOF predictions, per-fold metrics and fold metadata."""
    variant_names = list(VARIANTS if variants is None else variants)
    predictions = {name: np.full(len(train), np.nan) for name in variant_names}
    if with_distance:
        predictions[DISTANCE_VARIANT] = np.full(len(train), np.nan)
    if include_baselines:
        predictions["nearest_positive_baseline"] = np.full(len(train), np.nan)

    fold_records = []
    for fold_number, (fit_idx, eval_idx) in enumerate(
        GroupKFold(n_splits=5).split(train, groups=train["spatial_group"]), start=1
    ):
        fold_train = train.iloc[fit_idx]
        fold_eval = train.iloc[eval_idx]
        pca = fit_embedding_pca(fold_train, embeddings)
        sampled = downsample(fold_train, seed=seed)
        labels = fold_eval["has_geoglyph"]
        record = _fold_records_base(fold_number, fold_train, fold_eval, sampled)

        for name in variant_names:
            base_cols, use_embeddings = VARIANTS[name]
            model = lgb.LGBMClassifier(**MODEL_PARAMS)
            model.fit(
                variant_features(sampled, embeddings, pca, base_cols, use_embeddings),
                sampled["has_geoglyph"],
            )
            predictions[name][eval_idx] = model.predict_proba(
                variant_features(fold_eval, embeddings, pca, base_cols, use_embeddings)
            )[:, 1]
            record["variants"][name] = evaluate_predictions(
                labels, predictions[name][eval_idx]
            )

        if with_distance:
            dist_train = training_distance_feature(fold_train)
            dist_eval = nearest_positive_distance_km(fold_train, fold_eval)
            sampled_aug = downsample(
                fold_train.assign(**{DISTANCE_FEATURE: dist_train}), seed=seed
            )
            eval_aug = fold_eval.assign(**{DISTANCE_FEATURE: dist_eval})
            base_cols, use_embeddings = VARIANTS["full"]
            model = lgb.LGBMClassifier(**MODEL_PARAMS)
            train_x = variant_features(
                sampled_aug, embeddings, pca, base_cols, use_embeddings
            )
            train_x[DISTANCE_FEATURE] = sampled_aug[DISTANCE_FEATURE].to_numpy()
            model.fit(train_x, sampled_aug["has_geoglyph"])
            eval_x = variant_features(
                eval_aug, embeddings, pca, base_cols, use_embeddings
            )
            eval_x[DISTANCE_FEATURE] = eval_aug[DISTANCE_FEATURE].to_numpy()
            predictions[DISTANCE_VARIANT][eval_idx] = model.predict_proba(eval_x)[:, 1]
            record["variants"][DISTANCE_VARIANT] = evaluate_predictions(
                labels, predictions[DISTANCE_VARIANT][eval_idx]
            )

        if include_baselines:
            nearest = nearest_positive_baseline(fold_train, fold_eval)
            predictions["nearest_positive_baseline"][eval_idx] = nearest
            record["baselines"]["nearest_positive"] = evaluate_predictions(
                labels, nearest
            )
            river = -fold_eval["dist_to_river_m"].to_numpy(dtype=float)
            record["baselines"]["river_distance"] = evaluate_predictions(labels, river)

        fold_records.append(record)
        print(f"fold {fold_number}/5 done", flush=True)
    return predictions, fold_records


def run_analysis(config_path: str = "config.yaml"):
    """Run baselines, ablations and the distance-feature model on the seed split."""
    config = yaml.safe_load(Path(config_path).read_text())
    seed = analysis_seed(config)
    tiles, _, embeddings = load_model_data(config)
    train, _, _ = split_non_lidar_tiles(tiles, seed=seed)
    predictions, fold_records = run_cv_variants(train, embeddings, seed=seed)

    labels = train["has_geoglyph"].astype(bool).to_numpy()
    labels_series = pd.Series(labels)
    result = {
        "protocol": {
            "name": "grouped five-fold OOF over the non-LiDAR training partition",
            "split_seed": seed,
            "rows": int(len(train)),
            "positive_tiles": int(labels.sum()),
            "spatial_group_bins": int(config.get("spatial_group_bins", 12)),
            "n_folds": 5,
            "distance": "haversine great-circle km between WGS84 tile centroids",
            "distance_feature": DISTANCE_FEATURE,
        },
        "parameters": {
            "model_params": MODEL_PARAMS,
            "base_features": BASE_FEATURES,
            "embedding_components": 7,
            "negative_ratio": 2,
            "downsample_seed": seed,
            "feature_groups": FEATURE_GROUPS,
            "variants": {
                name: {"features": cols, "use_embeddings": use}
                for name, (cols, use) in VARIANTS.items()
            },
            "distance_variant": {
                "name": DISTANCE_VARIANT,
                "base_variant": "full",
                "extra_feature": DISTANCE_FEATURE,
                "training_value": "leave-one-out distance to the nearest other positive",
                "evaluation_value": "distance to the nearest positive in the training fold",
            },
        },
        "ablations": {
            name: evaluate_predictions(labels_series, predictions[name])
            for name in VARIANTS
        },
        "distance_feature": {
            "variant": DISTANCE_VARIANT,
            "feature": DISTANCE_FEATURE,
            "metrics": evaluate_predictions(labels_series, predictions[DISTANCE_VARIANT]),
        },
        "baselines": {
            "river_distance": evaluate_predictions(
                labels_series, -train["dist_to_river_m"].to_numpy(dtype=float)
            ),
            "nearest_positive": evaluate_predictions(
                labels_series, predictions["nearest_positive_baseline"]
            ),
        },
        "folds": fold_records,
    }
    return result, predictions


def main(config_path: str = "config.yaml") -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    result, _ = run_analysis(config_path)
    out = analysis_dir(config) / "model_comparison.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
