"""Tile-level splitting and fold-local embedding transformations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits


def unique_model_tiles(tiles: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Collapse identical model rows and reject conflicting rows for a tile."""
    columns = ["tile_id", "has_geoglyph", "n_geoglyphs", *features]
    if tiles[columns[:3]].isna().any().any():
        raise ValueError("Missing tile ID or label.")
    repeats = tiles.loc[tiles["tile_id"].duplicated(keep=False), columns]
    if repeats.drop_duplicates()["tile_id"].duplicated().any():
        raise ValueError("Conflicting labels or features for the same tile_id.")
    return tiles.drop_duplicates(subset="tile_id").reset_index(drop=True)


def split_non_lidar_tiles(
    tiles: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate LiDAR-covered tiles and a spatially disjoint, class-complete fold."""
    if not tiles["tile_id"].is_unique:
        raise ValueError("Split input must contain unique tile IDs.")
    if tiles["lidar_cover"].isna().any() or tiles["spatial_group"].isna().any():
        raise ValueError("LiDAR coverage and spatial groups must be defined.")
    test = tiles.loc[tiles["lidar_cover"]].copy()
    remaining = tiles.loc[~tiles["lidar_cover"]]
    if test.empty:
        raise ValueError("LiDAR-covered subset is empty.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(
        splitter.split(remaining, remaining["has_geoglyph"], remaining["spatial_group"])
    )
    mean_positives = remaining["has_geoglyph"].sum() / len(folds)
    all_idx = np.arange(len(remaining))
    candidates = []
    for i, (_, val_idx) in enumerate(folds):
        train_idx = np.setdiff1d(all_idx, val_idx)
        if (remaining["has_geoglyph"].iloc[val_idx].nunique() != 2
                or remaining["has_geoglyph"].iloc[train_idx].nunique() != 2):
            continue
        gap = abs(remaining["has_geoglyph"].iloc[val_idx].sum() - mean_positives)
        candidates.append((gap, i))
    if not candidates:
        raise ValueError("No class-complete spatial validation fold found.")
    _, chosen = min(candidates)
    train_idx, val_idx = folds[chosen]
    return remaining.iloc[train_idx].copy(), remaining.iloc[val_idx].copy(), test


def downsample(tiles: pd.DataFrame, neg_ratio: int = 2, seed: int = 42) -> pd.DataFrame:
    """Reduce only the training unlabelled rows, without replacement."""
    positive = tiles.loc[tiles["has_geoglyph"] == 1]
    unlabelled = tiles.loc[tiles["has_geoglyph"] == 0]
    if positive.empty or unlabelled.empty:
        raise ValueError("Training data must include both label classes.")
    count = min(len(positive) * neg_ratio, len(unlabelled))
    sampled = unlabelled.sample(n=count, random_state=seed)
    return pd.concat([positive, sampled]).sample(frac=1, random_state=seed)


@dataclass
class TileEmbeddingPCA:
    """PCA fitted with one observation per training tile, stored compactly."""

    mean_: np.ndarray
    components_: np.ndarray
    n_samples_: int

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) @ self.components_.T


def fit_embedding_pca(
    train: pd.DataFrame, embeddings: pd.DataFrame, n_components: int = 7
) -> TileEmbeddingPCA:
    """Exact tile-weighted PCA without expanding repeated satellite vectors.

    The weighted covariance is the covariance of the dense tile-by-vector matrix.
    Only matched tiles, their match IDs and counts of this training partition
    enter the fit; tiles without an intersecting footprint are left out.
    """
    match_ids = train["match_id"].dropna()
    counts = match_ids.value_counts(sort=False)
    values = embeddings.loc[counts.index].to_numpy(dtype=np.float64)
    n_samples = int(counts.sum())
    if n_components > min(len(counts), values.shape[1]) or n_samples < 2:
        raise ValueError("Not enough distinct training embeddings for PCA.")
    if not np.isfinite(values).all():
        raise ValueError("Training embeddings contain missing or non-finite values.")
    weights = counts.to_numpy(dtype=np.float64)
    mean = np.average(values, axis=0, weights=weights)
    centered = (values - mean) * np.sqrt(weights[:, None])
    with threadpool_limits(limits=2):
        covariance = (centered.T @ centered) / (n_samples - 1)
        _, vectors = eigh(
            covariance, subset_by_index=[values.shape[1] - n_components, values.shape[1] - 1]
        )
    components = vectors[:, ::-1].T.copy()
    # Match the convention of sklearn's full PCA solver (positive max loading).
    signs = np.sign(components[np.arange(n_components), np.abs(components).argmax(axis=1)])
    components *= signs[:, None]
    return TileEmbeddingPCA(mean, components, n_samples)


def model_features(
    tiles: pd.DataFrame, base_cols: list[str], embeddings: pd.DataFrame, pca: TileEmbeddingPCA
) -> pd.DataFrame:
    """Transform each needed vector once and gather its PC scores for each tile."""
    ids = pd.Index(tiles["match_id"].dropna().unique())
    values = embeddings.loc[ids].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Embeddings contain missing or non-finite values.")
    with threadpool_limits(limits=2):
        transformed = pca.transform(values)
    features = tiles[base_cols].copy()
    scores = pd.DataFrame(transformed, index=ids)
    for component in range(transformed.shape[1]):
        features[f"PC{component + 1}"] = tiles["match_id"].map(scores[component])
    return features
