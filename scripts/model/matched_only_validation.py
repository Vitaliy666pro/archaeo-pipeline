"""Embedding ablation on tiles with verified embedding coverage only.

All positive tiles have an embedding match while some unlabelled tiles do not,
so the all-rows 'with embeddings vs without embeddings' comparison is also a
comparison of coverage. This experiment restricts both training and evaluation
to matched tiles: the variants then differ only in the seven embedding PCs.
It also scores the coverage indicator itself (1 if matched, else 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from scripts.model.model_comparison import (
    analysis_dir,
    analysis_seed,
    run_cv_variants,
)
from scripts.model.train_model import (
    BASE_FEATURES,
    MODEL_PARAMS,
    evaluate_predictions,
    load_model_data,
)
from scripts.model.validation import split_non_lidar_tiles

MATCHED_VARIANTS = ("full", "without_embeddings", "embeddings_only")


def run_matched_only_validation(config_path: str = "config.yaml") -> dict:
    config = yaml.safe_load(Path(config_path).read_text())
    seed = analysis_seed(config)
    tiles, _, embeddings = load_model_data(config)
    train = split_non_lidar_tiles(tiles, seed=seed)[0]
    matched = train.loc[train["match_id"].notna()].reset_index(drop=True)
    predictions, fold_records = run_cv_variants(
        matched,
        embeddings,
        seed=seed,
        variants=MATCHED_VARIANTS,
        with_distance=False,
        include_baselines=True,
    )

    labels = matched["has_geoglyph"].astype(bool).to_numpy()
    labels_series = pd.Series(labels)
    coverage = train["match_id"].notna().astype(float).to_numpy()
    positive = train["has_geoglyph"].astype(bool).to_numpy()
    result = {
        "protocol": {
            "name": "matched-only grouped five-fold OOF on the non-LiDAR training partition",
            "split_seed": seed,
            "rows": int(len(matched)),
            "positive_tiles": int(labels.sum()),
            "rows_excluded_unmatched": int(train["match_id"].isna().sum()),
            "positive_tiles_excluded_unmatched": int(
                (positive & train["match_id"].isna().to_numpy()).sum()
            ),
            "distance": "haversine great-circle km between WGS84 tile centroids",
        },
        "parameters": {
            "model_params": MODEL_PARAMS,
            "base_features": BASE_FEATURES,
            "embedding_components": 7,
            "negative_ratio": 2,
            "downsample_seed": seed,
            "variants": list(MATCHED_VARIANTS),
        },
        "variants": {
            name: evaluate_predictions(labels_series, predictions[name])
            for name in MATCHED_VARIANTS
        },
        "baselines": {
            "nearest_positive": evaluate_predictions(
                labels_series, predictions["nearest_positive_baseline"]
            )
        },
        "availability_indicator": {
            "description": "score 1 if the tile has a verified embedding match, else 0",
            "all_rows": {
                **evaluate_predictions(pd.Series(positive), coverage),
                "unmatched_negatives": int((~positive & (coverage == 0)).sum()),
            },
        },
        "folds": fold_records,
    }
    return result


def main(config_path: str = "config.yaml") -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    result = run_matched_only_validation(config_path)
    out = analysis_dir(config) / "matched_only_validation.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
