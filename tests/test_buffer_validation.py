"""Synthetic tests for the geographic buffer filter."""

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from scripts.model.buffer_validation import (
    distance_to_eval_km,
    drop_train_near_eval,
)


def _frame(longitudes, latitude=0.0):
    return gpd.GeoDataFrame(
        {
            "tile_id": list(range(len(longitudes))),
            "has_geoglyph": [1] + [0] * (len(longitudes) - 1),
        },
        geometry=[Point(lon, latitude) for lon in longitudes],
        crs=4326,
    )


def test_buffer_drops_training_tiles_within_haversine_radius() -> None:
    train = _frame([0.0, 0.1, 0.2, 0.5])
    eval_tiles = _frame([0.0])
    kept = drop_train_near_eval(train, eval_tiles, 50)
    assert kept["tile_id"].tolist() == [3]  # 0.5 degrees at the equator = 55.6 km


def test_zero_buffer_returns_training_unchanged() -> None:
    train = _frame([0.0, 0.1, 0.2])
    eval_tiles = _frame([0.0])
    kept = drop_train_near_eval(train, eval_tiles, 0)
    assert kept.equals(train)


def test_buffer_uses_geographic_distance_not_web_mercator_metres() -> None:
    # At latitude 60 the 0.9 degree step is 50.0 km on the ground but
    # ~100 km in EPSG:3857. A 80 km buffer must drop the first point; the
    # old projected calculation would have kept it.
    train = _frame([0.9, 3.0], latitude=60.0)
    eval_tiles = _frame([0.0], latitude=60.0)
    kept = drop_train_near_eval(train, eval_tiles, 80)
    assert kept["tile_id"].tolist() == [1]
    distances = distance_to_eval_km(train, eval_tiles)
    np.testing.assert_allclose(distances[:1], 50.037400, rtol=1e-6)
    np.testing.assert_allclose(distances[1:], 166.778330, rtol=1e-6)


def test_no_kept_training_tile_remains_within_the_buffer() -> None:
    train = _frame([0.0, 0.1, 0.2, 0.5, 1.0])
    eval_tiles = _frame([0.0])
    for buffer_km in (60.0, 250.0, 600.0):
        kept = drop_train_near_eval(train, eval_tiles, buffer_km)
        if len(kept):
            assert (distance_to_eval_km(kept, eval_tiles) > buffer_km).all()
