"""Great-circle distances between tile centroids.

Tile geometries are stored in the configured projected CRS (EPSG:3857),
which distorts distances (roughly 1.5% at the equator, more towards the
southern edge of the study area). Validation distances, buffers and the
nearest-positive baseline therefore use haversine great-circle distance on
WGS84 centroids. scikit-learn's ``haversine`` metric expects
``(latitude, longitude)`` in radians, so ``centroid_radians`` returns columns
in that order.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088


def centroid_radians(tiles: gpd.GeoDataFrame) -> np.ndarray:
    """Return ``(lat, lon)`` in radians for the centroid of every tile."""
    if tiles.geometry.crs is None:
        raise ValueError("Tile geometry CRS is missing.")
    if tiles.geometry.crs.is_geographic:
        # Centroid in a projected CRS, as for the real EPSG:3857 tile frames.
        centroids = tiles.geometry.to_crs("EPSG:3857").centroid.to_crs("EPSG:4326")
    else:
        centroids = tiles.geometry.centroid.to_crs("EPSG:4326")
    lon = np.radians(centroids.x.to_numpy(dtype=float))
    lat = np.radians(centroids.y.to_numpy(dtype=float))
    return np.column_stack([lat, lon])


def haversine_tree(points: np.ndarray) -> BallTree:
    """BallTree with the haversine metric for ``(lat, lon)`` radians."""
    return BallTree(points, metric="haversine")


def nearest_distance_km(query_points: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    """Distance from every query point to the nearest reference point, km."""
    if len(reference_points) == 0:
        raise ValueError("No reference points for a nearest-distance query.")
    distances, _ = haversine_tree(reference_points).query(query_points, k=1)
    return distances[:, 0] * EARTH_RADIUS_KM


def neighbors_within_km(
    query_points: np.ndarray, reference_points: np.ndarray, radius_km: float
) -> list[np.ndarray]:
    """Indices of reference points within ``radius_km`` of each query point."""
    return haversine_tree(reference_points).query_radius(
        query_points, r=radius_km / EARTH_RADIUS_KM
    )
