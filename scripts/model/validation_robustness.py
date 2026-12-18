"""Seed sensitivity of the spatial split and a spatial-group bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.model.model_comparison import analysis_dir
from scripts.model.train_model import (
    BASE_FEATURES,
    MODEL_PARAMS,
    evaluate_predictions,
    load_model_data,
    spatial_cross_validation,
    train_final_model,
)
from scripts.model.validation import model_features, split_non_lidar_tiles

SEEDS = [0, 1, 2, 3, 4, 42]
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 2026


def _summary(values) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        # Population SD over the six seeds, as in the earlier robustness JSON.
        "sd": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def group_bootstrap(labels, scores, groups, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) -> dict:
    """Resample spatial groups with replacement and recompute ranking metrics."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    aucs, aps = [], []
    for _ in range(n):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        rows = np.concatenate([indices[group] for group in sampled])
        if np.unique(labels[rows]).size < 2:
            continue
        aucs.append(roc_auc_score(labels[rows], scores[rows]))
        aps.append(average_precision_score(labels[rows], scores[rows]))
    return {
        "n": n,
        "seed": seed,
        "auc_ci": [float(v) for v in np.percentile(aucs, [2.5, 50, 97.5])],
        "ap_ci": [float(v) for v in np.percentile(aps, [2.5, 50, 97.5])],
    }


def run_validation_robustness(config_path: str = "config.yaml") -> dict:
    config = yaml.safe_load(Path(config_path).read_text())
    tiles, _, embeddings = load_model_data(config)
    per_seed = []
    bootstrap_payload = None
    for seed in SEEDS:
        train, val, test = split_non_lidar_tiles(tiles, seed=seed)
        evaluation, oof_predictions = spatial_cross_validation(
            train, embeddings, return_predictions=True
        )
        model, pca = train_final_model(train, val, embeddings)
        scores = {}
        for name, split in (("validation", val), ("test", test)):
            split = split.copy()
            split["pred_prob"] = model.predict_proba(
                model_features(split, BASE_FEATURES, embeddings, pca)
            )[:, 1]
            scores[name] = evaluate_predictions(split["has_geoglyph"], split["pred_prob"])
        record = {
            "seed": seed,
            "val_rows": int(len(val)),
            "val_pos": int(val["has_geoglyph"].sum()),
            "train_rows": int(len(train)),
            "train_pos": int(train["has_geoglyph"].sum()),
            "oof_roc_auc": evaluation["oof"]["roc_auc"],
            "oof_ap": evaluation["oof"]["average_precision"],
            "val_roc_auc": scores["validation"]["roc_auc"],
            "val_ap": scores["validation"]["average_precision"],
            "test_roc_auc": scores["test"]["roc_auc"],
            "test_ap": scores["test"]["average_precision"],
            "fold_aucs": [fold["roc_auc"] for fold in evaluation["folds"]],
            "fold_pos": [fold["known_site_tiles"] for fold in evaluation["folds"]],
        }
        per_seed.append(record)
        print("seed", seed, "done", flush=True)
        if seed == 42:
            bootstrap_payload = (
                train["has_geoglyph"].astype(bool).to_numpy(),
                oof_predictions,
                train["spatial_group"].to_numpy(),
            )

    labels, oof, groups = bootstrap_payload
    keys = ["oof_roc_auc", "oof_ap", "val_roc_auc", "val_ap", "test_roc_auc", "test_ap"]
    return {
        "seeds": SEEDS,
        "per_seed": per_seed,
        "summary": {key: _summary([row[key] for row in per_seed]) for key in keys},
        "bootstrap": group_bootstrap(labels, oof, groups),
        "bootstrap_unit": (
            f"spatial_group (seed 42 OOF, {BOOTSTRAP_N} resamples, "
            f"rng seed {BOOTSTRAP_SEED})"
        ),
        "parameters": {
            "splitter": "StratifiedGroupKFold, five outer folds",
            "spatial_group_bins": int(config.get("spatial_group_bins", 12)),
            "model_params": MODEL_PARAMS,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "sd_ddof": 0,
        },
    }


def main(config_path: str = "config.yaml") -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    result = run_validation_robustness(config_path)
    out = analysis_dir(config) / "validation_robustness.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
