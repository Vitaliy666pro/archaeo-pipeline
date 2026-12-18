"""Leave-one-region-out validation: hold out whole geographic regions.

For each region all of its non-LiDAR tiles are scored by models fitted on
every other region. PCA, downsampling, the distance feature and the
nearest-positive baseline use the training regions only. The LiDAR-covered
subset stays separate and is not part of this protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import yaml

from scripts.model.model_comparison import (
    DISTANCE_FEATURE,
    DISTANCE_VARIANT,
    VARIANTS,
    analysis_dir,
    analysis_seed,
    nearest_positive_baseline,
    nearest_positive_distance_km,
    training_distance_feature,
    variant_features,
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
    split_non_lidar_tiles,
)

REGIONAL_VARIANTS = ("full", "without_embeddings")


def run_region_holdout(fit, hold, embeddings, seed: int = 42) -> dict:
    """Train on ``fit`` regions only and score one held-out region."""
    labels = hold["has_geoglyph"]
    record = {
        "eval_rows": int(len(hold)),
        "eval_positives": int(labels.sum()),
        "train_rows": int(len(fit)),
        "train_positives": int(fit["has_geoglyph"].sum()),
        "variants": {},
        "baselines": {},
    }
    if labels.nunique() < 2:
        record["note"] = "No positive tiles in the held-out region: ROC AUC is undefined."
        return record

    pca = fit_embedding_pca(fit, embeddings)
    sampled = downsample(fit, seed=seed)
    for name in REGIONAL_VARIANTS:
        base_cols, use_embeddings = VARIANTS[name]
        model = lgb.LGBMClassifier(**MODEL_PARAMS)
        model.fit(
            variant_features(sampled, embeddings, pca, base_cols, use_embeddings),
            sampled["has_geoglyph"],
        )
        scores = model.predict_proba(
            variant_features(hold, embeddings, pca, base_cols, use_embeddings)
        )[:, 1]
        record["variants"][name] = evaluate_predictions(labels, scores)

    dist_fit = training_distance_feature(fit)
    dist_hold = nearest_positive_distance_km(fit, hold)
    sampled_aug = downsample(
        fit.assign(**{DISTANCE_FEATURE: dist_fit}), seed=seed
    )
    hold_aug = hold.assign(**{DISTANCE_FEATURE: dist_hold})
    base_cols, use_embeddings = VARIANTS["full"]
    model = lgb.LGBMClassifier(**MODEL_PARAMS)
    train_x = variant_features(sampled_aug, embeddings, pca, base_cols, use_embeddings)
    train_x[DISTANCE_FEATURE] = sampled_aug[DISTANCE_FEATURE].to_numpy()
    model.fit(train_x, sampled_aug["has_geoglyph"])
    eval_x = variant_features(hold_aug, embeddings, pca, base_cols, use_embeddings)
    eval_x[DISTANCE_FEATURE] = hold_aug[DISTANCE_FEATURE].to_numpy()
    record["variants"][DISTANCE_VARIANT] = evaluate_predictions(
        labels, model.predict_proba(eval_x)[:, 1]
    )

    record["baselines"]["nearest_positive"] = evaluate_predictions(
        labels, nearest_positive_baseline(fit, hold)
    )
    record["baselines"]["river_distance"] = evaluate_predictions(
        labels, -hold["dist_to_river_m"].to_numpy(dtype=float)
    )
    return record


def run_regional_validation(config_path: str = "config.yaml") -> dict:
    config = yaml.safe_load(Path(config_path).read_text())
    seed = analysis_seed(config)
    tiles, _, embeddings = load_model_data(config)
    train, validation, _ = split_non_lidar_tiles(tiles, seed=seed)
    non_lidar = pd.concat([train, validation])
    regions = sorted(non_lidar["region"].dropna().unique())
    records = []
    for region in regions:
        hold = non_lidar.loc[non_lidar["region"] == region]
        fit = non_lidar.loc[non_lidar["region"] != region]
        record = {"region": region, **run_region_holdout(fit, hold, embeddings, seed)}
        records.append(record)
        print(
            region,
            "rows",
            record["eval_rows"],
            "positives",
            record["eval_positives"],
            "done",
            flush=True,
        )
    return {
        "protocol": {
            "name": "leave-one-region-out over the non-LiDAR tiles",
            "split_seed": seed,
            "rows": int(len(non_lidar)),
            "positive_tiles": int(non_lidar["has_geoglyph"].sum()),
            "n_regions": len(regions),
            "distance": "haversine great-circle km between WGS84 tile centroids",
            "distance_feature": DISTANCE_FEATURE,
        },
        "parameters": {
            "model_params": MODEL_PARAMS,
            "base_features": BASE_FEATURES,
            "embedding_components": 7,
            "negative_ratio": 2,
            "downsample_seed": seed,
            "variants": list(REGIONAL_VARIANTS) + [DISTANCE_VARIANT],
        },
        "regions": records,
    }


def main(config_path: str = "config.yaml") -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    result = run_regional_validation(config_path)
    out = analysis_dir(config) / "regional_validation.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
