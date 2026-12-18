import numpy as np
import pandas as pd
import pytest

from scripts.model.validation import (
    downsample,
    fit_embedding_pca,
    model_features,
    split_non_lidar_tiles,
    unique_model_tiles,
)


def test_identical_model_rows_are_one_tile() -> None:
    rows = pd.DataFrame({
        "tile_id": [1, 1, 2],
        "has_geoglyph": [1, 1, 0],
        "n_geoglyphs": [2, 2, 0],
        "elev": [10, 10, 20],
    })
    unique = unique_model_tiles(rows, ["elev"])
    assert unique["tile_id"].tolist() == [1, 2]
    assert unique["n_geoglyphs"].tolist() == [2, 0]


def test_conflicting_model_rows_are_rejected() -> None:
    rows = pd.DataFrame({
        "tile_id": [1, 1],
        "has_geoglyph": [1, 1],
        "n_geoglyphs": [2, 2],
        "elev": [10, 20],
    })
    with pytest.raises(ValueError, match="Conflicting"):
        unique_model_tiles(rows, ["elev"])


def test_spatial_split_keeps_coverage_and_groups_separate() -> None:
    tiles = pd.DataFrame({
        "tile_id": range(40),
        "has_geoglyph": [0, 1] * 20,
        "spatial_group": np.repeat(np.arange(10), 4),
        "lidar_cover": [False] * 36 + [True] * 4,
    })
    train, val, test = split_non_lidar_tiles(tiles)
    assert not set(train["spatial_group"]) & set(val["spatial_group"])
    assert not set(train["tile_id"]) & set(val["tile_id"])
    assert set(test["tile_id"]) == {36, 37, 38, 39}
    assert len(train) + len(val) + len(test) == len(tiles)


def test_pca_is_fit_only_on_train() -> None:
    train = pd.DataFrame({"elev": [1, 2, 3], "match_id": ["a", "b", "c"]})
    holdout = pd.DataFrame({"elev": [4], "match_id": ["d"]})
    embeddings = pd.DataFrame(
        {"emb_0": [0, 1, 2, 999], "emb_1": [2, 4, 6, 999]}, index=["a", "b", "c", "d"]
    )
    pca = fit_embedding_pca(train, embeddings, n_components=1)
    np.testing.assert_allclose(pca.mean_, [1, 4])
    output = model_features(holdout, ["elev"], embeddings, pca)
    np.testing.assert_allclose(pca.mean_, [1, 4])
    assert output.columns.tolist() == ["elev", "PC1"]
    assert pca.n_samples_ == len(train)


def test_tile_weighted_pca_matches_dense_pca() -> None:
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(42)
    embeddings = pd.DataFrame(rng.normal(size=(12, 8)))
    train = pd.DataFrame({"match_id": np.repeat(embeddings.index, np.arange(1, 13)), "elev": 0})
    dense = embeddings.loc[train["match_id"]].to_numpy()
    reference = PCA(n_components=7, svd_solver="full").fit(dense)
    compact = fit_embedding_pca(train, embeddings)
    np.testing.assert_allclose(compact.mean_, reference.mean_, atol=1e-12)
    np.testing.assert_allclose(compact.components_, reference.components_, atol=1e-10)
    features = model_features(train, ["elev"], embeddings, compact)
    np.testing.assert_allclose(features.iloc[:, 1:], reference.transform(dense), atol=1e-10)


def test_pca_ignores_unmatched_tiles_and_keeps_missing_features() -> None:
    rng = np.random.default_rng(0)
    embeddings = pd.DataFrame(rng.normal(size=(4, 8)), index=["a", "b", "c", "d"])
    train = pd.DataFrame({"match_id": ["a", "a", "b", None], "elev": 0})
    pca = fit_embedding_pca(train, embeddings, n_components=1)
    assert pca.n_samples_ == 3
    features = model_features(train, ["elev"], embeddings, pca)
    assert np.isnan(features["PC1"].iloc[3])
    assert features["PC1"].iloc[:3].notna().all()


def test_downsampling_small_class_does_not_duplicate() -> None:
    tiles = pd.DataFrame({"tile_id": [1, 2, 3], "has_geoglyph": [1, 1, 0]})
    out = downsample(tiles)
    assert len(out) == 3
    assert out["tile_id"].is_unique
