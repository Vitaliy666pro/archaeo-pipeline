"""Small checks for the feature-ablation definitions and distance helpers."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from scripts.model.model_comparison import (
    DISTANCE_VARIANT,
    FEATURE_GROUPS,
    VARIANTS,
    analysis_dir,
    nearest_positive_baseline,
    run_cv_variants,
    training_distance_feature,
)
from scripts.model.train_model import BASE_FEATURES


def test_feature_groups_partition_base_features() -> None:
    grouped = [column for group in FEATURE_GROUPS.values() for column in group]
    assert sorted(grouped) == sorted(BASE_FEATURES)
    assert set(VARIANTS) >= {"full", "without_embeddings", "without_terrain"}


def test_nearest_positive_baseline_uses_training_positives_only() -> None:
    # WGS84 points: 1 degree of longitude at the equator is ~111.195 km.
    train = gpd.GeoDataFrame(
        {"has_geoglyph": [1, 0, 1]},
        geometry=[Point(0, 0), Point(5, 0), Point(10, 0)],
        crs=4326,
    )
    eval_tiles = gpd.GeoDataFrame(geometry=[Point(1, 0), Point(8, 0)], crs=4326)
    scores = nearest_positive_baseline(train, eval_tiles)
    np.testing.assert_allclose(scores, [-111.195080, -222.390160], rtol=1e-6)


def test_nearest_positive_baseline_is_haversine_not_web_mercator() -> None:
    # At latitude 60 the same longitude step is half as long on the ground
    # as its EPSG:3857 x-coordinate suggests.
    train = gpd.GeoDataFrame(
        {"has_geoglyph": [1]}, geometry=[Point(0, 60)], crs=4326
    )
    eval_tiles = gpd.GeoDataFrame(geometry=[Point(0.9, 60)], crs=4326)
    score = nearest_positive_baseline(train, eval_tiles)[0]
    np.testing.assert_allclose(-score, 50.037400, rtol=1e-6)


def test_training_distance_feature_is_leave_one_out_for_positives() -> None:
    train = gpd.GeoDataFrame(
        {"has_geoglyph": [1, 1, 0]},
        geometry=[Point(0, 0), Point(0.1, 0), Point(0.05, 0)],
        crs=4326,
    )
    distances = training_distance_feature(train)
    # Each positive is measured to the other positive, never to itself.
    np.testing.assert_allclose(distances[:2], 11.119508, rtol=1e-5)
    np.testing.assert_allclose(distances[2], 5.559754, rtol=1e-5)
    assert (distances > 0).all()


def test_training_distance_feature_needs_two_positives() -> None:
    train = gpd.GeoDataFrame(
        {"has_geoglyph": [1, 0]}, geometry=[Point(0, 0), Point(1, 0)], crs=4326
    )
    with pytest.raises(ValueError, match="two training positives"):
        training_distance_feature(train)


def test_analysis_dir_is_read_from_config_and_created(tmp_path) -> None:
    target = tmp_path / "nested" / "analysis"
    assert analysis_dir({"analysis": {"dir": str(target)}}) == target
    assert target.is_dir()


def test_cv_variants_record_per_fold_metrics_and_distance_model() -> None:
    rng = np.random.default_rng(42)
    embeddings = pd.DataFrame(rng.normal(size=(144, 8)))
    frame = pd.DataFrame(rng.normal(size=(144, len(BASE_FEATURES))), columns=BASE_FEATURES)
    frame["match_id"] = embeddings.index
    frame["tile_id"] = np.arange(len(frame))
    frame["has_geoglyph"] = np.tile([0, 1], 72)
    frame["spatial_group"] = np.repeat(np.arange(12), 12)
    train = gpd.GeoDataFrame(
        frame,
        geometry=[Point(0.01 * i, 0.01 * (i % 10)) for i in range(len(frame))],
        crs=4326,
    )

    predictions, folds = run_cv_variants(
        train,
        embeddings,
        variants=("full",),
        with_distance=True,
        include_baselines=True,
    )
    assert len(folds) == 5
    assert DISTANCE_VARIANT in predictions
    for fold in folds:
        assert fold["eval_rows"] > 0
        assert "full" in fold["variants"]
        assert DISTANCE_VARIANT in fold["variants"]
        assert "nearest_positive" in fold["baselines"]
        assert "roc_auc" in fold["variants"]["full"]
    assert np.isfinite(predictions[DISTANCE_VARIANT]).all()
