"""Exclude tiles crossed by modern roads from the archived GRIP4 layer."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import yaml
from pyproj import Transformer
from tqdm.auto import tqdm

ROAD_LAYER = "GRIP4_region2"


def load_roads_for_tiles(tiles: gpd.GeoDataFrame, path: Path) -> gpd.GeoDataFrame:
    """Read only source geometries intersecting the tile extent, in source CRS."""
    info = pyogrio.read_info(path, layer=ROAD_LAYER)
    if not info["crs"] or tiles.crs is None:
        raise ValueError("Road and tile CRS must be defined.")
    transformer = Transformer.from_crs(tiles.crs, info["crs"], always_xy=True)
    bounds = transformer.transform_bounds(*tiles.total_bounds, densify_pts=21)
    roads = gpd.read_file(path, layer=ROAD_LAYER, engine="pyogrio", bbox=bounds, columns=[])
    return roads.to_crs(tiles.crs)


def filter_road_tiles(tiles: gpd.GeoDataFrame, roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Build a spatial index and exclude intersections in bounded-size batches."""
    if tiles.crs is None or roads.crs is None:
        raise ValueError("Road and tile CRS must be defined.")
    roads = roads.to_crs(tiles.crs)
    index = roads.sindex
    keep = np.ones(len(tiles), dtype=bool)
    batch_size = 5_000
    for start in tqdm(range(0, len(tiles), batch_size), desc="Filtering tiles without roads"):
        pairs = index.query(tiles.geometry.iloc[start:start + batch_size], predicate="intersects")
        keep[start + np.unique(pairs[0])] = False
    return tiles.loc[keep].copy()


def cut_roads() -> gpd.GeoDataFrame:
    config = yaml.safe_load(Path("config.yaml").read_text())
    datasets = Path(config["raw_data_dir"]) / "datasets"
    processed = Path(config["processed_data_dir"])
    road_path = datasets / "GRIP4_region2.gdb"
    if not road_path.is_dir():
        raise FileNotFoundError(f"Archived GRIP4 source missing: {road_path}")
    tiles = pd.read_pickle(processed / "all_tiles_features_with_emb.pkl")
    if tiles.crs is None:
        raise ValueError("Tile geometry has no declared CRS.")
    tiles = tiles.to_crs(config["metric_crs"])
    roads = load_roads_for_tiles(tiles, road_path)
    clean_tiles = filter_road_tiles(tiles, roads)
    output = processed / "all_tiles_without_roads.pkl"
    clean_tiles.to_pickle(output)
    print(f"Saved filtered tiles: {output} ({len(clean_tiles):,}/{len(tiles):,})")
    return clean_tiles


if __name__ == "__main__":
    cut_roads()
