"""Regression cases for spatial calculations; no external data or API calls."""

import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyarrow")

from shapely.geometry import LineString, Point, box

from scripts.feature_engine.get_rivers_and_mountains import (
    add_river_attrs_sjoin,
    pixel_size_m,
    point_to_rowcol,
    slope_radians,
)
from scripts.feature_engine.get_emb_pca import match_tiles_to_embeddings


def test_raster_row_col_order() -> None:
    with rasterio.io.MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=6, height=8, count=1, dtype="float32",
            crs="EPSG:3857", transform=rasterio.transform.from_origin(0, 100, 10, 10),
        ) as src:
            assert point_to_rowcol(Point(35, 85), src) == (1, 3)


def test_pixel_size_uses_metric_units() -> None:
    with rasterio.io.MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=6, height=8, count=1, dtype="float32",
            crs="EPSG:4326",
            transform=rasterio.transform.from_origin(-60, 0, 0.001, 0.001),
        ) as src:
            dx, dy = pixel_size_m(src, 2)
            assert 100 < dx < 120
            assert 100 < dy < 120


def test_metric_slope_on_known_plane() -> None:
    elevation = np.tile([0., 10., 20.], (3, 1))
    assert np.degrees(slope_radians(elevation, 10, 10)) == pytest.approx(45)


def test_nearest_river_preserves_polygon_and_unique_tile() -> None:
    tiles = gpd.GeoDataFrame({"tile_id": [1]}, geometry=[box(-1, -1, 1, 1)], crs=3857)
    rivers = gpd.GeoDataFrame(
        {"ORD_FLOW": [4, 2], "UPLAND_SKM": [1, 2]},
        geometry=[LineString([(-5, -2), (-5, 2)]), LineString([(5, -2), (5, 2)])],
        crs=3857,
    )
    out = add_river_attrs_sjoin(tiles, rivers)
    assert len(out) == 1
    assert out.geometry.iloc[0].equals(tiles.geometry.iloc[0])
    assert out["dist_to_river_m"].iloc[0] == pytest.approx(5)
    assert out["ord_flow"].iloc[0] == 2


def test_embedding_match_requires_real_footprint_overlap(tmp_path) -> None:
    import geopandas as gpd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyproj import Transformer

    footprints = [box(0, 0, 1000, 1000), box(500, 0, 1500, 1000), box(5000, 5000, 6000, 6000)]
    centers = [footprint.centroid for footprint in footprints]
    transformer = Transformer.from_crs(32633, 4326, always_xy=True)
    lon_lat = [transformer.transform(point.x, point.y) for point in centers]
    tiles = gpd.GeoDataFrame(
        {"tile_id": [1, 2]},
        geometry=gpd.GeoSeries([footprints[0], box(-500, -500, -400, -400)], crs=32633).to_crs(3857),
        crs=3857,
    )
    tiles["geometry_point"] = tiles.geometry.centroid
    pq.write_table(pa.table({
        "unique_id": ["near", "shifted", "far"],
        "centre_lon": [pair[0] for pair in lon_lat],
        "centre_lat": [pair[1] for pair in lon_lat],
        "utm_footprint": [footprint.wkt for footprint in footprints],
        "utm_crs": ["EPSG:32633"] * 3,
    }), tmp_path / "footprints.parquet")

    out = match_tiles_to_embeddings(tiles, str(tmp_path))
    assert out["match_id"].iloc[0] == "near"
    assert out["footprint_verified"].iloc[0]
    assert pd.isna(out["match_id"].iloc[1])
    assert np.isnan(out["dist_to_emb"].iloc[1])
    assert out.crs == tiles.crs


def test_embedding_loader_streams_selected_vectors(tmp_path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.feature_engine.get_emb_pca import load_embedding_metadata, load_required_embeddings

    for n in range(2):
        pq.write_table(pa.table({
            "unique_id": [f"{n}-a", f"{n}-b", f"{n}-c"],
            "centre_lat": [0., 1., 2.], "centre_lon": [0., 1., 2.],
            "embedding": [[1., 2.], [3., 4.], [5., 6.]],
        }), tmp_path / f"{n}.parquet", row_group_size=1)
    coords, ids, offsets = load_embedding_metadata(tmp_path)
    assert coords.shape == (6, 2)
    table = load_required_embeddings({"0-b", "1-c"}, offsets, ids, batch_size=1)
    assert set(table.index) == {"0-b", "1-c"}
    np.testing.assert_array_equal(table.loc["0-b"], [3., 4.])
    np.testing.assert_array_equal(table.loc["1-c"], [5., 6.])
    assert table.dtypes.tolist() == [np.dtype("float32")] * 2


def test_terrain_region_matches_individual_functions(tmp_path) -> None:
    from scripts.feature_engine.get_rivers_and_mountains import (
        curv_at,
        process_region,
        tri_at,
        twi_at,
    )

    path = tmp_path / "region_1_srtmgl3_90m.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=8, height=8, count=1, dtype="float32",
        crs="EPSG:3857", transform=rasterio.transform.from_origin(0, 100, 10, 10),
    ) as src:
        src.write(np.arange(64, dtype=np.float32).reshape(8, 8), 1)
    tiles = gpd.GeoDataFrame(geometry=[box(31, 51, 39, 59)], crs=3857)
    _, result = process_region("region_1", tiles, tmp_path, 3)
    index = (4, 3)
    expected = [tri_at(index, path, 3), twi_at(index, path, 3), *curv_at(index, path, 3)]
    np.testing.assert_allclose(result[["tri", "twi", "curv_plan", "curv_prof"]].iloc[0], expected)


def test_road_filter_reprojects_and_uses_geometry_intersections(tmp_path) -> None:
    from scripts.feature_engine.cut_roads import ROAD_LAYER, filter_road_tiles, load_roads_for_tiles

    tiles = gpd.GeoDataFrame({"tile_id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], crs=4326)
    roads = gpd.GeoDataFrame(geometry=[LineString([(0.5, 0), (0.5, 1)]), LineString([(10, 10), (11, 11)])], crs=4326)
    path = tmp_path / "roads.gpkg"
    roads.to_file(path, layer=ROAD_LAYER)
    tiles = tiles.to_crs(3857)
    nearby = load_roads_for_tiles(tiles, path)
    assert nearby.crs == tiles.crs
    assert len(nearby) == 1
    assert filter_road_tiles(tiles, nearby)["tile_id"].tolist() == [2]


def test_tagged_tile_metadata_survives_geopackage_roundtrip(tmp_path) -> None:
    from scripts.feature_engine.get_rivers_and_mountains import flatten_tile_hits_with_negatives
    from scripts.feature_engine.get_tiles_with_regions_and_sites import tag_tiles_by_geoglyphs, write_tagged_tiles

    tiles = gpd.GeoDataFrame({"tile_id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], crs=4326)
    sites = gpd.GeoDataFrame({"name": [None, "second"], "source": ["survey", "catalog"],
                              "longitude": [.3, .8]}, geometry=[Point(.3, .3), Point(.8, .8)], crs=4326)
    tagged = tag_tiles_by_geoglyphs(tiles, sites)
    assert tagged["n_geoglyphs"].tolist() == [2, 0]
    path = tmp_path / "tagged.gpkg"
    write_tagged_tiles(tagged, path)
    flattened = flatten_tile_hits_with_negatives(gpd.read_file(path))
    assert flattened["source"].iloc[:2].tolist() == ["survey", "catalog"]
    assert pd.isna(flattened["source"].iloc[2])
    assert pd.isna(flattened["name"].iloc[0])
    assert flattened["name"].iloc[1] == "second"
    assert pd.isna(flattened["name"].iloc[2])
    assert flattened["longitude"].iloc[:2].tolist() == [.3, .8]


def test_indexed_grid_matches_dissolved_buffer(tmp_path) -> None:
    from scripts.feature_engine.get_tiles_with_regions_and_sites import generate_tiles_from_buffer

    tile_size = 9
    step = tile_size * .008333
    bounds = (0., 0., .3, .3)
    buffers = gpd.GeoDataFrame(geometry=[box(.01, .01, .1, .1), box(.15, .12, .23, .25)], crs=4326)
    tiles = generate_tiles_from_buffer(buffers, bounds, "EPSG:4326", tile_size, tmp_path / "tiles.gpkg")
    dissolved = buffers.geometry.union_all()
    n = int(.3 / step)
    expected = [i * n + j for i in range(n) for j in range(n)
                if box(j * step, .3 - (i + 1) * step, (j + 1) * step, .3 - i * step).intersects(dissolved)]
    assert tiles["tile_id"].tolist() == expected


def test_cached_dem_is_used_without_credentials(tmp_path, monkeypatch) -> None:
    from scripts.feature_engine.get_rivers_and_mountains import load_dem_data

    monkeypatch.delenv("OPENTOPO_KEY", raising=False)
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=1, dtype="float32",
                       crs="EPSG:4326", transform=rasterio.transform.from_origin(0, 1, .1, .1)) as src:
        src.write(np.ones((10, 10), dtype=np.float32), 1)
    assert load_dem_data("SRTMGL3", (.1, .1, .9, .9), "dem.tif", str(tmp_path)) == str(path)
    # A border snapped by a little more than one source pixel is still a valid cache.
    assert load_dem_data("SRTMGL3", (0, 0, 1.11, 1), "dem.tif", str(tmp_path)) == str(path)
    with pytest.raises(ValueError, match="does not cover"):
        load_dem_data("SRTMGL3", (-1, -1, 2, 2), "dem.tif", str(tmp_path))
