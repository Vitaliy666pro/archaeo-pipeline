import os
import glob
import yaml
import pickle
import itertools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import geopandas as gpd
import shapely
from pyproj import Transformer

from sklearn.neighbors import BallTree
from tqdm.auto import tqdm


def build_tile_dataframe(df: pd.DataFrame, crs: str = "EPSG:3857") -> gpd.GeoDataFrame:
    """Preserve the polygon CRS; derive centroids from projected polygons."""
    gdf = gpd.GeoDataFrame(df.copy(), geometry="geometry")
    if gdf.crs is None:
        raise ValueError("Tile polygon geometry must have a declared CRS.")
    gdf = gdf.to_crs(crs)
    gdf["geometry_point"] = gdf.geometry.centroid
    return gdf


def load_embedding_metadata(parquet_dir):
    parquets = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in {parquet_dir}")

    coords, ids, offsets = [], [], []
    offset = 0

    for path in tqdm(parquets, desc="Reading coords from parquet"):
        part = pq.read_table(
            path, columns=["unique_id", "centre_lat", "centre_lon"]
        ).to_pandas()
        coords.append(np.vstack([part["centre_lat"], part["centre_lon"]]).T)
        ids.append(part["unique_id"].tolist())
        offsets.append((path, offset, offset + len(part)))
        offset += len(part)

    return np.vstack(coords), list(itertools.chain.from_iterable(ids)), offsets


def iter_embedding_footprints(parquet_dir, metric_crs="EPSG:3857"):
    """Read satellite footprints shard by shard and project them to the tile CRS."""
    paths = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not paths:
        raise FileNotFoundError(f"No .parquet files found in {parquet_dir}")
    for path in tqdm(paths, desc="Reading embedding footprints"):
        table = pq.read_table(path, columns=["unique_id", "utm_footprint", "utm_crs"])
        polygons = shapely.from_wkt(table["utm_footprint"].to_numpy())
        crs = table["utm_crs"].to_pandas().reset_index(drop=True)
        for code, positions in crs.groupby(crs).indices.items():
            xy = shapely.get_coordinates(polygons[positions])
            transformer = Transformer.from_crs(code, metric_crs, always_xy=True)
            x, y = transformer.transform(xy[:, 0], xy[:, 1])
            polygons[positions] = shapely.set_coordinates(polygons[positions], np.column_stack([x, y]))
        yield table["unique_id"].to_pylist(), polygons


def match_tiles_to_embeddings(gdf, parquet_dir, metric_crs="EPSG:3857"):
    """Keep a nearest-centre match only when its real footprint intersects the tile.

    The nearest centre can be hundreds of kilometres away. Footprints with no
    intersection are removed with their distance; a tile then stays unlabelled
    for embedding features instead of receiving an unrelated vector.
    """
    if gdf.crs is None:
        raise ValueError("Tile geometry must have a declared CRS.")
    if gdf.crs.to_epsg() != int(metric_crs.split(":")[-1]):
        raise ValueError(f"Tile geometry must be in {metric_crs}.")
    tiles = gdf.reset_index(drop=True).copy()
    emb_coords, emb_ids, _ = load_embedding_metadata(parquet_dir)
    points = tiles.set_geometry("geometry_point").to_crs("EPSG:4326").geometry
    tile_xy = np.column_stack([points.y, points.x])
    tree = BallTree(np.radians(emb_coords), metric="haversine")
    dist_rad, idx = tree.query(np.radians(tile_xy), k=1)
    tiles["match_id"] = [emb_ids[i] for i in idx[:, 0]]
    tiles["dist_to_emb"] = dist_rad[:, 0] * 6_371_000

    tile_geometry = tiles.geometry.to_numpy()
    tile_index = shapely.STRtree(tile_geometry)
    matched_ids = tiles["match_id"].to_numpy(dtype=object)
    verified = np.zeros(len(tiles), dtype=bool)

    for ids, polygons in iter_embedding_footprints(parquet_dir, metric_crs):
        emb_pos, tile_pos = tile_index.query(polygons, predicate="intersects")
        if not len(tile_pos):
            continue
        hit = matched_ids[tile_pos] == np.asarray(ids, dtype=object)[emb_pos]
        verified[tile_pos[hit]] = True

    tiles["footprint_verified"] = verified
    tiles.loc[~verified, "match_id"] = None
    tiles.loc[~verified, "dist_to_emb"] = np.nan
    return tiles


def load_required_embeddings(needed_ids, file_offsets, emb_ids_flat, batch_size=512):
    """Stream only the required vectors, without materializing a full parquet shard."""
    vectors = {}
    for path, start, end in tqdm(file_offsets, desc="Loading embeddings blocks"):
        want = needed_ids.intersection(emb_ids_flat[start:end])
        if not want:
            continue
        parquet = pq.ParquetFile(path)
        id_type = parquet.schema_arrow.field("unique_id").type
        wanted = pa.array(list(want), type=id_type)
        for batch in parquet.iter_batches(
            batch_size=batch_size, columns=["unique_id", "embedding"], use_threads=False
        ):
            matching = batch.filter(pc.is_in(batch.column(0), value_set=wanted))
            for emb_id, embedding in zip(matching.column(0).to_pylist(), matching.column(1).to_pylist()):
                vector = np.asarray(embedding, dtype=np.float32)
                if vector.ndim != 1 or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid satellite embedding for {emb_id!r}.")
                if emb_id in vectors and not np.array_equal(vectors[emb_id], vector):
                    raise ValueError(f"Conflicting satellite embedding for {emb_id!r}.")
                vectors[emb_id] = vector
    if not vectors or needed_ids.difference(vectors):
        raise ValueError("Missing satellite embeddings.")
    matrix = np.stack(list(vectors.values()))
    return pd.DataFrame(
        matrix, index=pd.Index(vectors.keys(), name="match_id"),
        columns=[f"emb_{i}" for i in range(matrix.shape[1])],
    )


def get_tile_embeddings(config_path: str = "config.yaml") -> gpd.GeoDataFrame:
    """
    Match raw embeddings and store each vector once; defer PCA until training.
    """
    # 1) Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    processed_dir   = config["processed_data_dir"]
    parquet_dir     = config["embedding_parquet_dir"]
    input_path      = os.path.join(processed_dir, "all_tiles_features_with_soil.pkl")
    output_path     = os.path.join(processed_dir, "all_tiles_features_with_emb.pkl")

    # 2) Load raw DataFrame
    with open(input_path, "rb") as f:
        df = pickle.load(f)

    # 3) Build GeoDataFrame and match intersecting satellite footprints
    gdf = build_tile_dataframe(df)
    gdf = match_tiles_to_embeddings(gdf, parquet_dir)

    _, emb_ids_flat, file_offsets = load_embedding_metadata(parquet_dir)
    needed_ids = set(gdf["match_id"].dropna())
    embeddings = load_required_embeddings(needed_ids, file_offsets, emb_ids_flat)
    embeddings.to_parquet(os.path.join(processed_dir, "matched_embeddings.parquet"))

    # 5) Select and type-cast final columns
    base_cols = [
        "tile_id", "n_geoglyphs", "has_geoglyph",
        "mean_elev_m", "mean_slope_deg", "geometry_point",
        "is_mountain", "dist_to_mountain_m", "dist_to_river_m",
        "country", "drainage_density_m",
        "tile_area_km2", "drainage_density", "tri", "twi",
        "curv_plan", "curv_prof", "geometry", "coordinates",
        "source", "bbox", "longitude", "latitude",
        "region", "clay_0_5cm", "ph_h2o_0_5cm", "soc_0_5cm",
    ]
    all_cols = base_cols + ["match_id", "dist_to_emb", "footprint_verified"]

    missing = [c for c in all_cols if c not in gdf.columns]
    if missing:
        raise KeyError(f"Missing expected columns: {missing}")

    final_gdf = gdf[all_cols].copy()

    # 6) Save to pickle
    with open(output_path, "wb") as f:
        pickle.dump(final_gdf, f)

    print(f"[✓] Saved {final_gdf.shape[1]} columns × {final_gdf.shape[0]} rows to:\n  {output_path}")
    return final_gdf


if __name__ == "__main__":
    get_tile_embeddings()
