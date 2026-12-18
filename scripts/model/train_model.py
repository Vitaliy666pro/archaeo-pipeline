"""Train a tile-level LightGBM ranker with spatially separated evaluation."""

import json
import logging
from pathlib import Path

import geopandas as gpd
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import box
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from scripts.model.validation import (
    downsample,
    fit_embedding_pca,
    model_features,
    split_non_lidar_tiles,
    unique_model_tiles,
)
from scripts.model.tracking import log_training_run, tracking_run

log = logging.getLogger(__name__)

BASE_FEATURES = [
    "drainage_density",
    "dist_to_mountain_m",
    "dist_to_river_m",
    "mean_elev_m",
    "mean_slope_deg",
    "drainage_density_m",
    "tri",
    "twi",
    "curv_plan",
    "curv_prof",
    "clay_0_5cm",
    "ph_h2o_0_5cm",
    "soc_0_5cm",
]
MODEL_PARAMS = {
    "n_estimators": 150,
    "is_unbalance": True,
    "random_state": 42,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
    "min_gain_to_split": 0.0,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "verbosity": -1,
    "n_jobs": 2,
}


def load_lidar_inventory(path: Path, crs: str) -> gpd.GeoDataFrame:
    """Read the inventory bounding boxes in the same CRS as the tile grid."""
    inventory = pd.read_csv(path)
    geometry = inventory.apply(
        lambda row: box(row.min_lon, row.min_lat, row.max_lon, row.max_lat), axis=1
    )
    return gpd.GeoDataFrame(inventory, geometry=geometry, crs="EPSG:4326").to_crs(crs)


def compute_spatial_groups(tiles: gpd.GeoDataFrame, n_bins: int = 5) -> gpd.GeoDataFrame:
    """Partition tile centroids into spatial groups without using the target."""
    out = tiles.copy()
    centroids = out.geometry.centroid.to_crs("EPSG:4326")
    lon_bin = pd.qcut(centroids.x, q=n_bins, labels=False, duplicates="drop")
    lat_bin = pd.qcut(centroids.y, q=n_bins, labels=False, duplicates="drop")
    out["spatial_group"] = lon_bin * n_bins + lat_bin
    return out


def load_model_data(config: dict) -> tuple:
    """Load unique tiles with original polygons and raw satellite embeddings."""
    path = Path(config["processed_data_dir"]) / "all_tiles_without_roads.pkl"
    tiles = pd.read_pickle(path)
    tiles = tiles.loc[tiles["mean_elev_m"] <= 350].copy()
    embeddings = pd.read_parquet(Path(config["processed_data_dir"]) / "matched_embeddings.parquet")
    if not embeddings.index.is_unique or not len(embeddings.columns):
        raise ValueError("Expected one vector per satellite embedding ID.")
    matched = tiles["match_id"].notna()
    if not tiles.loc[matched, "match_id"].isin(embeddings.index).all():
        raise ValueError("Tile embedding IDs are missing from matched_embeddings.parquet.")
    tiles = unique_model_tiles(tiles, BASE_FEATURES + ["match_id"])
    tiles = gpd.GeoDataFrame(tiles, geometry="geometry")
    if tiles.crs is None:
        raise ValueError("Tile polygon CRS is missing.")
    tiles = tiles.to_crs(config["metric_crs"])
    inventory = load_lidar_inventory(
        Path(config["raw_data_dir"]) / "datasets/cms_brazil_lidar_tile_inventory.csv",
        config["metric_crs"],
    )
    tiles["lidar_cover"] = tiles.geometry.intersects(inventory.geometry.union_all())
    return compute_spatial_groups(
        tiles, n_bins=config.get("spatial_group_bins", 5)
    ), inventory, embeddings


def evaluate_predictions(labels: pd.Series, scores: np.ndarray) -> dict:
    """Report ranking metrics for recorded site labels, not confirmed absences."""
    metrics = {"rows": len(labels), "known_site_tiles": int(labels.sum())}
    if labels.nunique() != 2:
        return {**metrics, "roc_auc": None, "average_precision": None}
    return {
        **metrics,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def spatial_cross_validation(
    train: pd.DataFrame, embeddings: pd.DataFrame, return_predictions: bool = False
):
    """Estimate spatial generalization with independent preprocessing per fold."""
    predictions = np.full(len(train), np.nan)
    fold_metrics = []
    splitter = GroupKFold(n_splits=5)
    for fit_idx, eval_idx in splitter.split(train, groups=train["spatial_group"]):
        fold_train = train.iloc[fit_idx]
        fold_eval = train.iloc[eval_idx]
        pca = fit_embedding_pca(fold_train, embeddings)
        sampled = downsample(fold_train)
        model = lgb.LGBMClassifier(**MODEL_PARAMS)
        model.fit(
            model_features(sampled, BASE_FEATURES, embeddings, pca),
            sampled["has_geoglyph"],
        )
        scores = model.predict_proba(
            model_features(fold_eval, BASE_FEATURES, embeddings, pca)
        )[:, 1]
        predictions[eval_idx] = scores
        fold_metrics.append(evaluate_predictions(fold_eval["has_geoglyph"], scores))
    result = {
        "folds": fold_metrics,
        "oof": evaluate_predictions(train["has_geoglyph"], predictions),
    }
    if return_predictions:
        return result, predictions
    return result


def train_final_model(train: pd.DataFrame, val: pd.DataFrame, embeddings: pd.DataFrame) -> tuple:
    """Fit PCA and LightGBM on training only; early-stop on separate spatial groups."""
    pca = fit_embedding_pca(train, embeddings)
    sampled = downsample(train)
    val_features = model_features(val, BASE_FEATURES, embeddings, pca)
    model = lgb.LGBMClassifier(**MODEL_PARAMS)
    model.fit(
        model_features(sampled, BASE_FEATURES, embeddings, pca),
        sampled["has_geoglyph"],
        eval_set=[(val_features, val["has_geoglyph"])],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(10)],
    )
    return model, pca


def get_top_candidates(test: gpd.GeoDataFrame, top_n: int = 500) -> gpd.GeoDataFrame:
    """Rank unique, unlabelled tiles in the LiDAR-covered subset (exploratory)."""
    candidates = test.loc[test["has_geoglyph"] == 0].copy()
    candidates = candidates.sort_values(["pred_prob", "tile_id"], ascending=[False, True])
    candidates = candidates.head(top_n).copy()
    centroids = candidates.geometry.centroid.to_crs("EPSG:4326")
    candidates["lon"], candidates["lat"] = centroids.x, centroids.y
    return candidates


def get_final_predictions(
    candidates: gpd.GeoDataFrame, inventory: gpd.GeoDataFrame, threshold: float
) -> pd.DataFrame:
    """Associate high-score, unlabelled tiles with intersecting LiDAR footprints."""
    high_score = candidates.loc[candidates["pred_prob"] > threshold]
    columns = ["filename", "geometry", "max_lat", "min_lat", "max_lon", "min_lon"]
    joined = gpd.sjoin(high_score, inventory[columns], how="inner", predicate="intersects")
    fields = [
        "tile_id", "pred_prob", "n_geoglyphs", "filename",
        "max_lat", "min_lat", "max_lon", "min_lon", "lon", "lat",
    ]
    return (
        joined[fields]
        .drop_duplicates(subset=["tile_id", "filename"])
        .sort_values(["pred_prob", "tile_id", "filename"], ascending=[False, True, True])
        .head(100)
        .reset_index(drop=True)
    )


def export_results(results_dir: Path, results: dict) -> None:
    """Save model, its preprocessing, metrics and candidates together."""
    results_dir.mkdir(parents=True, exist_ok=True)
    results["model"].booster_.save_model(str(results_dir / "lightgbm_model.txt"))
    joblib.dump(results["pca"], results_dir / "embedding_pca.pkl")
    joblib.dump(results["model"], results_dir / "lightgbm_model.pkl")
    (results_dir / "evaluation.json").write_text(json.dumps(results["evaluation"], indent=2))
    results["short_list"].to_csv(results_dir / "short_list.csv", index=False)
    results["candidates"].to_csv(results_dir / "candidates_top500.csv", index=False)


def run_model(config_path: str = "config.yaml", threshold: float = 0.5) -> None:
    """Train and evaluate the revised methodology; keep historic artifacts intact."""
    config = yaml.safe_load(Path(config_path).read_text())
    results_dir = Path(config["results_dir"])
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"Results already exist in {results_dir}; choose a new directory.")
    with tracking_run(config):
        tiles, inventory, embeddings = load_model_data(config)
        train, val, test = split_non_lidar_tiles(tiles)
        evaluation = spatial_cross_validation(train, embeddings)
        evaluation["embedding_coverage"] = {
            "tiles": len(tiles.loc[tiles["match_id"].notna()]),
            "tiles_total": len(tiles),
            "positive_tiles": len(tiles.loc[(tiles["has_geoglyph"] == 1) & tiles["match_id"].notna()]),
            "positive_tiles_total": len(tiles.loc[tiles["has_geoglyph"] == 1]),
        }
        model, pca = train_final_model(train, val, embeddings)
        for name, split in [("validation", val), ("test", test)]:
            split["pred_prob"] = model.predict_proba(
                model_features(split, BASE_FEATURES, embeddings, pca)
            )[:, 1]
            evaluation[name] = evaluate_predictions(split["has_geoglyph"], split["pred_prob"])
        evaluation["label_policy"] = config.get("label_policy", "legacy")
        evaluation["features"] = {"base": BASE_FEATURES, "embeddings": list(embeddings.columns)}
        evaluation["parameters"] = MODEL_PARAMS
        evaluation["candidate_threshold"] = threshold
        candidates = get_top_candidates(test)
        short_list = get_final_predictions(candidates, inventory, threshold)
        export_results(results_dir, {
            "model": model, "pca": pca, "evaluation": evaluation, "short_list": short_list,
            "candidates": candidates[["tile_id", "n_geoglyphs", "pred_prob", "lon", "lat"]],
        })
        log_training_run(config, evaluation, pca, train, val, test, results_dir)
    log.info("Saved revised model and evaluation to %s", results_dir)


if __name__ == "__main__":
    run_model()
