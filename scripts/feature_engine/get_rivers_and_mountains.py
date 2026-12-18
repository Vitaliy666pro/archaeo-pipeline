import json
import logging
import os
import pickle
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import yaml
from dotenv import load_dotenv
from joblib import Parallel, delayed
from pyproj import CRS
from rasterio.mask import mask as rio_mask
from rasterio.windows import Window
from shapely.geometry import Point, box, mapping
from tqdm import tqdm

from scripts.general_utils.utils import label_tiles_dir

load_dotenv()
pd.set_option("display.max_columns", 250)
pd.set_option("display.max_rows", 250)
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)

def validate_dem(path, aoi):
    """Check that a cached geographic DEM covers the requested tile extent."""
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            raise ValueError(f"Expected a WGS84 DEM: {path}")
        left, bottom, right, top = src.bounds
        dx, dy = src.res
        # OpenTopography snaps returned rasters to its pixel/tile grid, so the
        # clipped border can be up to a few source pixels inside the request.
        tol_x, tol_y = 2 * abs(dx), 2 * abs(dy)
        if (left > aoi[0] + tol_x or bottom > aoi[1] + tol_y
                or right < aoi[2] - tol_x or top < aoi[3] - tol_y):
            raise ValueError(f"Cached DEM does not cover the required area: {path}")
        log.info("DEM shape: %s, CRS: %s", src.shape, src.crs)


def load_dem_data(dem_type, aoi, out_file, interim_dir="."):
    os.makedirs(interim_dir, exist_ok=True)
    out_path = os.path.join(interim_dir, out_file)
    if os.path.isfile(out_path):
        validate_dem(out_path, aoi)
        return out_path
    key = os.getenv("OPENTOPO_KEY")
    if not key:
        raise EnvironmentError("Missing OPENTOPO_KEY; set it in .env or restore the original DEM files.")
    url = "https://portal.opentopography.org/API/globaldem"
    params = {
        "demtype": dem_type, "west": aoi[0], "south": aoi[1], "east": aoi[2],
        "north": aoi[3], "outputFormat": "GTiff", "API_Key": key,
    }
    temp_path = out_path + ".part"
    try:
        with requests.get(url, params=params, timeout=180, stream=True) as response:
            if not response.ok:
                raise RuntimeError(f"OpenTopography download failed (HTTP {response.status_code}).")
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
        validate_dem(temp_path, aoi)
        os.replace(temp_path, out_path)
    except requests.RequestException:
        # Request exceptions may include the URL and credential query parameter.
        raise RuntimeError("OpenTopography DEM download failed; check connectivity and credentials.") from None
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return out_path


def download_region_dems() -> None:
    """Download only missing DEMs for already prepared region grids."""
    config = yaml.safe_load(Path("config.yaml").read_text())
    raw = Path(config["raw_data_dir"])
    tiles_dir = label_tiles_dir(config)
    for i in range(1, 7):
        region = f"region_{i}"
        tiles = gpd.read_file(
            tiles_dir / f"{region}_tagged_with_site.gpkg", columns=["tile_id"]
        ).to_crs("EPSG:4326")
        if tiles.empty:
            continue
        load_dem_data("SRTMGL3", tiles.total_bounds, f"{region}_srtmgl3_90m.tif", str(raw))

def pixel_size_m(src, row: int) -> tuple[float, float]:
    """Convert a north-up DEM pixel size to metres at its row latitude."""
    if src.crs is None or src.transform.b != 0 or src.transform.d != 0:
        raise ValueError("A north-up DEM with declared CRS is required.")
    crs = CRS.from_user_input(src.crs)
    dx, dy = src.res
    if crs.is_projected:
        x_factor, y_factor = [axis.unit_conversion_factor for axis in crs.axis_info[:2]]
        return dx * x_factor, dy * y_factor
    if not crs.is_geographic:
        raise ValueError("Unsupported DEM CRS.")
    lon, lat = src.xy(row, 0)
    geod = crs.get_geod()
    _, _, dx_m = geod.inv(lon, lat, lon + dx, lat)
    _, _, dy_m = geod.inv(lon, lat - dy / 2, lon, lat + dy / 2)
    return abs(dx_m), abs(dy_m)


def read_dem_window(src, row: int, col: int, size: int = 3) -> np.ndarray:
    """Read a raster window, masking nodata and dataset boundaries."""
    half = size // 2
    data = src.read(
        1,
        window=Window(col - half, row - half, size, size),
        boundless=True,
        masked=True,
    ).astype(np.float32)
    return data.filled(np.nan)


def slope_radians(window: np.ndarray, dx_m: float, dy_m: float) -> float:
    """Central-difference slope with elevation and horizontal distances in metres."""
    center = len(window) // 2
    dzdx = (window[center, center + 1] - window[center, center - 1]) / (2 * dx_m)
    dzdy = (window[center + 1, center] - window[center - 1, center]) / (2 * dy_m)
    return float(np.arctan(np.hypot(dzdx, dzdy)))


def add_relief_features(gdf: gpd.GeoDataFrame, dem_path: str) -> gpd.GeoDataFrame:
    """Add mean tile elevation and slope at the tile centroid."""
    means, slopes = [], []
    with rasterio.open(dem_path) as src:
        for poly in tqdm(gdf.to_crs(src.crs).geometry, desc="relief"):
            try:
                window, _ = rio_mask(src, [mapping(poly)], crop=True, filled=False)
            except ValueError:
                means.append(np.nan)
                slopes.append(np.nan)
                continue
            elevation = window[0].mean()
            means.append(float(elevation) if not np.ma.is_masked(elevation) else np.nan)
            row, col = point_to_rowcol(poly.centroid, src)
            dx_m, dy_m = pixel_size_m(src, row)
            delta = read_dem_window(src, row, col)
            slopes.append(float(np.degrees(slope_radians(delta, dx_m, dy_m))))
    out = gdf.copy()
    out["mean_elev_m"] = means
    out["mean_slope_deg"] = slopes  # retained historical name; centroid slope, not tile mean
    return out


def add_geometry_point(gdf: gpd.GeoDataFrame, method: str = "centroid") -> gpd.GeoDataFrame:
    if "geometry" not in gdf.columns:
        raise ValueError("gdf must have a 'geometry' column.")
    def _make_point(poly):
        if poly is None or poly.is_empty:
            return None
        if method == "centroid":
            return poly.centroid
        elif method == "first_vert":
            x, y = poly.exterior.coords[0]
            return Point(x, y)
        elif method == "bounds":
            minx, miny, *_ = poly.bounds
            return Point(minx, miny)
        else:
            raise ValueError("Method must be 'centroid', 'first_vert', or 'bounds'.")
    out = gdf.copy()
    out["geometry_point"] = gpd.GeoSeries(out.geometry.apply(_make_point), crs=gdf.crs)
    return out

def flag_mountains(gdf: gpd.GeoDataFrame,
                   slope_field: str = "mean_slope_deg",
                   slope_thr: float = 20,
                   elev_thr: float = 300,
                   out_col: str = "is_mountain") -> gpd.GeoDataFrame:
    condition = (gdf[slope_field] > slope_thr) & (gdf["mean_elev_m"] > elev_thr)
    out = gdf.copy()
    out[out_col] = condition
    return out

def add_distance_to_mountains(gdf: gpd.GeoDataFrame,
                              mountain_col: str = "is_mountain",
                              point_col: str = "geometry_point",
                              out_col: str = "dist_to_mountain_m") -> gpd.GeoDataFrame:
    points = gdf.set_geometry(point_col).to_crs("EPSG:3857").geometry
    pts = np.array([[p.x, p.y] for p in points[gdf[mountain_col]]])
    dists = []
    for pt, is_mountain in tqdm(zip(points, gdf[mountain_col]), total=len(gdf), desc="dist2mountain"):
        if is_mountain:
            dists.append(0.0)
        elif pts.size:
            dists.append(float(np.hypot(pts[:,0]-pt.x, pts[:,1]-pt.y).min()))
        else:
            dists.append(np.nan)
    out = gdf.copy()
    out[out_col] = dists
    return out   

def get_distance_to_rivers_parallel(
    geo_gdf: gpd.GeoDataFrame,
    riv_gdf: gpd.GeoDataFrame,
    geometry_col: str = "geometry",
    n_jobs: int = -1
) -> gpd.GeoDataFrame:
    if geometry_col not in geo_gdf.columns:
        raise ValueError(f"Колонка '{geometry_col}' не найдена в geo_gdf.")
    metric_geometries = geo_gdf.set_geometry(geometry_col).to_crs(riv_gdf.crs).geometry
    river_union = riv_gdf.geometry.unary_union
    def _dist(pt):
        return pt.distance(river_union) if pt else None
    distances = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_dist)(pt)
        for pt in tqdm(metric_geometries, desc=f"dist-to-river ({geometry_col})")
    )
    out = geo_gdf.copy()
    out["dist_to_river_m"] = distances
    return out

from shapely.strtree import STRtree


def get_distance_to_rivers_fast(
    geo_gdf: gpd.GeoDataFrame,
    riv_gdf: gpd.GeoDataFrame,
    geometry_col: str = "geometry"
) -> gpd.GeoDataFrame:
    if geometry_col not in geo_gdf.columns:
        raise ValueError(f"Column '{geometry_col}' not found in geo_gdf.")

    river_geoms = []
    for geom in riv_gdf.geometry:
        if geom is not None and hasattr(geom, "is_empty") and not geom.is_empty:
            river_geoms.append(geom)

    if not river_geoms:
        raise ValueError("No valid geometries found in riv_gdf.")

    tree = STRtree(river_geoms)

    def nearest_distance(pt):
        if pt is None or not hasattr(pt, "is_empty") or pt.is_empty:
            return None
        try:
            nearest_geom = tree.nearest(pt)
            if nearest_geom is None or not hasattr(nearest_geom, "distance"):
                return None
            return pt.distance(nearest_geom)
        except Exception:
            return None

    distances = [nearest_distance(pt) for pt in tqdm(geo_gdf[geometry_col], desc="dist-to-river")]
    out = geo_gdf.copy()
    out["dist_to_river_m"] = distances
    return out

def add_river_attrs_sjoin(
    tiles: gpd.GeoDataFrame,
    rivers: gpd.GeoDataFrame,
    metric_crs: str = "EPSG:3857",
) -> gpd.GeoDataFrame:
    """Attach the nearest river without replacing the active tile polygons."""
    polygons = tiles.to_crs(metric_crs).reset_index(drop=True)
    points = gpd.GeoDataFrame(geometry=polygons.geometry.centroid, crs=metric_crs)
    rivers_m = rivers[["geometry", "ORD_FLOW", "UPLAND_SKM"]].to_crs(metric_crs)
    joined = gpd.sjoin_nearest(points, rivers_m, how="left", distance_col="dist_to_river_m")
    # Resolve equidistant rivers explicitly: smaller river order, then source index.
    nearest = joined.sort_values(["ORD_FLOW", "index_right"]).loc[
        lambda frame: ~frame.index.duplicated(keep="first")
    ]
    polygons["ord_flow"] = nearest["ORD_FLOW"]
    polygons["upland_skm"] = nearest["UPLAND_SKM"]
    polygons["dist_to_river_m"] = nearest["dist_to_river_m"]
    polygons["geometry_point"] = polygons.geometry.centroid
    return polygons


def compute_drainage_density(
    tiles_gdf,
    rivers_gdf,
    tile_geom_col: str = "geometry",
    river_geom_col: str = "geometry",
    metric_crs: str = "EPSG:3857",
    source_crs: str = "EPSG:4326"):
    tiles = tiles_gdf.copy().set_geometry(tile_geom_col)
    rivers = rivers_gdf.copy().set_geometry(river_geom_col)
    if tiles.crs is None:
        bounds = tiles.total_bounds
        tiles.set_crs(metric_crs if abs(bounds[2]) > 180 else source_crs, inplace=True)
    if rivers.crs is None:
        bounds = rivers.total_bounds
        rivers.set_crs(metric_crs if abs(bounds[2]) > 180 else source_crs, inplace=True)
    tiles = tiles.to_crs(metric_crs)
    rivers = rivers.to_crs(metric_crs)
    sindex = rivers.sindex
    lengths, areas, densities = [], [], []
    for poly in tqdm(tiles.geometry, desc="drainage_density", unit="tile"):
        area_km2 = poly.area / 1e6
        idxs = list(sindex.intersection(poly.bounds))
        if not idxs:
            length_m = 0.0
        else:
            candidates = rivers.iloc[idxs]
            inter = candidates[candidates.geometry.intersects(poly)]
            if inter.empty:
                length_m = 0.0
            else:
                clipped = inter.geometry.intersection(poly)
                length_m = clipped.length.sum()
        lengths.append(length_m)
        areas.append(area_km2)
        densities.append((length_m / 1000) / area_km2 if area_km2 > 0 else np.nan)
    out = tiles_gdf.copy()
    out["drainage_density_m"] = lengths
    out["tile_area_km2"] = areas
    out["drainage_density"] = densities
    return out

def flatten_tile_hits_with_negatives(tiles_tagged: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    list_cols = [c for c in tiles_tagged.columns if c.endswith("_list")]
    static_cols = [c for c in tiles_tagged.columns if c not in list_cols + ["geometry"]]
    records = []
    for _, row in tiles_tagged.iterrows():
        n = int(row.get("n_geoglyphs", 0))
        if n > 0:
            for i in range(n):
                rec = {c: row[c] for c in static_cols}
                rec["geometry"] = row.geometry
                for lc in list_cols:
                    fld = lc[:-5]
                    lst = json.loads(row[lc]) if isinstance(row[lc], str) else row[lc]
                    if not isinstance(lst, list) or len(lst) != n:
                        raise ValueError(f"Misaligned site metadata in {lc} for tile {row['tile_id']}")
                    rec[fld] = lst[i]
                records.append(rec)
        else:
            rec = {c: row[c] for c in static_cols}
            rec["geometry"] = row.geometry
            for lc in list_cols:
                rec[lc[:-5]] = None
            records.append(rec)
    df = pd.DataFrame.from_records(records)
    return gpd.GeoDataFrame(df, geometry="geometry", crs=tiles_tagged.crs)

def load_country_shapes(crs: str = "EPSG:3857",
                        use_bbox: bool = False,
                        countries: list = None) -> gpd.GeoDataFrame:
    if countries is None:
        countries = [
            "Brazil", "Bolivia", "Colombia", "Ecuador", "Guyana",
            "Peru", "Suriname", "Venezuela", "French Guiana"
        ]
    raw = Path(yaml.safe_load(Path("config.yaml").read_text())["raw_data_dir"])
    local = raw / "datasets/naturalearth/ne_110m_admin_0_countries.shp"
    if local.is_file():
        world = gpd.read_file(local)
    else:
        url = ("https://naciscdn.org/naturalearth/110m/cultural/"
               "ne_110m_admin_0_countries.zip")
        world = gpd.read_file(url)
    name_col = next(c for c in ("NAME", "ADMIN", "NAME_EN") if c in world.columns)
    world = world.rename(columns={name_col: "name"})
    mask = world["name"].str.lower().isin([c.lower() for c in countries])
    world = world[mask].to_crs(crs)
    if use_bbox:
        world["geometry"] = world.geometry.bounds.apply(lambda r: box(*r), axis=1)
    return world[["name", "geometry"]]

def load_main_rivers(RAW_DIR, AOI_BOX, METRIC_CRS):
    rivers_path = RAW_DIR / "datasets/hydrorivers-dataset/HydroRIVERS.gdb"
    rivers = gpd.read_file(rivers_path, bbox=AOI_BOX)
    rivers = rivers[rivers["ORD_FLOW"].astype(float) <= 6]
    return rivers.to_crs(METRIC_CRS)


def point_to_rowcol(pt, src):
    """Return raster indices in row, column order."""
    row, col = src.index(pt.x, pt.y)
    return int(row), int(col)

def tri_at(idx, dem_fp, WIN_SIZE):
    """Retain the historical local absolute-difference ruggedness proxy."""
    row, col = idx
    half = WIN_SIZE // 2
    with rasterio.open(dem_fp) as src:
        arr = read_dem_window(src, row, col, WIN_SIZE)
    return np.nanmean(np.abs(arr - arr[half, half]))


def twi_at(idx, dem_fp, WIN_SIZE):
    """Local wetness proxy, not a flow-accumulation hydrological TWI."""
    row, col = idx
    with rasterio.open(dem_fp) as src:
        arr = read_dem_window(src, row, col, WIN_SIZE)
        dx_m, dy_m = pixel_size_m(src, row)
    slope = slope_radians(arr, dx_m, dy_m)
    area_m2 = np.count_nonzero(np.isfinite(arr)) * dx_m * dy_m
    return np.log1p(area_m2 / (np.tan(slope) + 1e-6))


def curv_at(idx, dem_fp, WIN_SIZE):
    """Retain the historical approximate local curvature features."""
    row, col = idx
    with rasterio.open(dem_fp) as src:
        arr = read_dem_window(src, row, col, WIN_SIZE)
    corners = arr[np.ix_([0, -1], [0, -1])]
    plan = np.nanmean(arr) - np.nanmean(corners)
    prof = np.nanmean(np.abs(arr - np.nanmean(arr)))
    return float(plan), float(prof)


# ----------------------------------------------------------------------
# reg processing
# ----------------------------------------------------------------------
def process_region(region_name, tiles_gdf, RAW_DIR, WIN_SIZE):
    """Compute all local terrain proxies in one pass over the DEM."""
    dem_fp = RAW_DIR / f"{region_name}_srtmgl3_90m.tif"
    if not dem_fp.exists():
        raise FileNotFoundError(f"DEM for {region_name} not found: {dem_fp}")
    terrain = []
    half = WIN_SIZE // 2
    with rasterio.open(dem_fp) as src:
        # Compute the centroid in the projected tile CRS, then transform the point.
        pts = tiles_gdf.geometry.centroid.to_crs(src.crs)
        for pt in tqdm(pts, desc=f"Terrain {region_name}"):
            row, col = point_to_rowcol(pt, src)
            arr = read_dem_window(src, row, col, WIN_SIZE)
            dx_m, dy_m = pixel_size_m(src, row)
            slope = slope_radians(arr, dx_m, dy_m)
            area_m2 = np.count_nonzero(np.isfinite(arr)) * dx_m * dy_m
            tri = np.nanmean(np.abs(arr - arr[half, half]))
            twi = np.log1p(area_m2 / (np.tan(slope) + 1e-6))
            corners = arr[np.ix_([0, -1], [0, -1])]
            plan = np.nanmean(arr) - np.nanmean(corners)
            prof = np.nanmean(np.abs(arr - np.nanmean(arr)))
            terrain.append((tri, twi, plan, prof))
    out = tiles_gdf.copy()
    out[["tri", "twi", "curv_plan", "curv_prof"]] = np.asarray(terrain).reshape(-1, 4)
    return region_name, out


def get_rivers_and_mountains():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    RAW_DIR = Path(config["raw_data_dir"])
    PROCESSED_DIR = Path(config["processed_data_dir"])
    AOI_CRS = config["aoi_crs"]
    METRIC_CRS = config["metric_crs"]
    AOI_BOX = tuple(config["aoi_box"])
    DEM_TYPE = "SRTMGL3"

    WIN_SIZE = 3  # <-- define globally!

    # 1. Load all tagged tile files
    label_dir = label_tiles_dir(config)
    regions_gdf = {}
    for i in range(1, 7): #7
        fp = label_dir / f"region_{i}_tagged_with_site.gpkg"
        if not fp.exists():
            raise FileNotFoundError(f"Missing: {fp}")
        gdf = gpd.read_file(fp).to_crs(AOI_CRS)
        #gdf = gdf.sample(frac=0.03, random_state=42).reset_index(drop=True)
        print(len(gdf))
        regions_gdf[f"region_{i}"] = gdf
    # 2. Load main rivers
    main_rivers_web = load_main_rivers(RAW_DIR, AOI_BOX, METRIC_CRS)
    # 3. Relief features
    relief_regions = {}
    for region_name, gdf in regions_gdf.items():
        gdf_geo = gdf.to_crs(AOI_CRS)
        minx, miny, maxx, maxy = gdf_geo.total_bounds
        aoi_bbox = [minx, miny, maxx, maxy]
        dem_file = f"{region_name.lower()}_{DEM_TYPE.lower()}_90m.tif"
        dem_path = load_dem_data(
            dem_type   = DEM_TYPE,
            aoi        = aoi_bbox,
            out_file   = dem_file,
            interim_dir = str(RAW_DIR)
        )
        gdf_relief = add_relief_features(gdf, dem_path)
        relief_regions[region_name] = gdf_relief
    # 4. Mountains
    regions_final = {}
    for name, gdf in relief_regions.items():
        if "geometry_point" not in gdf.columns:
            gdf = add_geometry_point(gdf, method="centroid")
        gdf = flag_mountains(
            gdf,
            slope_field="mean_slope_deg",
            slope_thr=20,
            elev_thr=300,
            out_col="is_mountain"
        )
        gdf = add_distance_to_mountains(
            gdf,
            mountain_col="is_mountain",
            point_col="geometry_point",
            out_col="dist_to_mountain_m"
        )
        regions_final[name] = gdf
    # 6. River features
    regions_with_river_features = {}
    for name, gdf in regions_final.items():
        if "geometry_point" not in gdf.columns:
            gdf = add_geometry_point(gdf, method="centroid")

        gdf_riv = compute_drainage_density(
            tiles_gdf=gdf,
            rivers_gdf=main_rivers_web,
            tile_geom_col="geometry",
            river_geom_col="geometry",
            metric_crs=METRIC_CRS,
            source_crs=AOI_CRS
        )
        gdf_riv = add_river_attrs_sjoin(gdf_riv, main_rivers_web, metric_crs=METRIC_CRS)
        
        regions_with_river_features[name] = gdf_riv
    # 7. Update geometry_point (CRS)
    regions_updated = {}
    for name, gdf in regions_with_river_features.items():
        gdf = gdf.to_crs(METRIC_CRS)
        gdf = add_geometry_point(gdf, method="centroid")
        regions_updated[name] = gdf

    # ----------------------------------------------------------------------
    # MAIN: run with bar
    # ----------------------------------------------------------------------
    # Regions processed sequentially: avoid duplicating large raster/dataframe state.
    results = [
        process_region(name, gdf, RAW_DIR, WIN_SIZE)
        for name, gdf in regions_updated.items()
    ]

    regions_with_terrain = dict(results)

    # ----------------------------------------------------------------------
    # validation
    # ----------------------------------------------------------------------
    for reg, gdf in regions_with_terrain.items():
        print(f"{reg}: TRI mean={gdf['tri'].mean():.2f}, TWI mean={gdf['twi'].mean():.2f}")
        # 8. Flatten

    regions_updated = {}
    for name, gdf in regions_with_terrain.items():
        gdf = gdf.to_crs(METRIC_CRS)
        gdf = add_geometry_point(gdf, method="centroid")
        regions_updated[name] = gdf

    flattened = {}
    for region, tiles in regions_updated.items():
        flat = flatten_tile_hits_with_negatives(tiles)
        flat = flat.drop(columns=["index_right", "name"], errors="ignore")
        flat["region"] = region
        flattened[region] = flat
    # 9. Load and normalize country polygons
    countries_gdf = load_country_shapes(crs=METRIC_CRS, use_bbox=False)
    if "ADMIN" in countries_gdf.columns:
        countries_gdf = countries_gdf.rename(columns={"ADMIN": "name"})
    elif "NAME_EN" in countries_gdf.columns:
        countries_gdf = countries_gdf.rename(columns={"NAME_EN": "name"})
    countries_gdf = countries_gdf[["name", "geometry"]]
    # 10. Assign country by spatial join on geometry_point
    regions_flat_with_country = {}
    for region, flat in flattened.items():
        flat = flat.set_geometry("geometry_point")
        if flat.crs is None:
            flat = flat.set_crs(METRIC_CRS, allow_override=True)
        else:
            flat = flat.to_crs(METRIC_CRS)
        joined = gpd.sjoin(flat, countries_gdf, how="left", predicate="within")
        out = flat.copy()
        out["country"] = joined["name"]
        regions_flat_with_country[region] = out
    # 11. Combine all regions into final GeoDataFrame

    all_tiles_flat = pd.concat(
        regions_flat_with_country.values(), ignore_index=True
    )
    all_tiles_flat = gpd.GeoDataFrame(
        all_tiles_flat,
        geometry="geometry",
        crs=METRIC_CRS
    )

    with open(PROCESSED_DIR / "all_tiles_flat.pkl", "wb") as f:
        pickle.dump(all_tiles_flat, f)
    print(f"✅ Saved to {PROCESSED_DIR / 'all_tiles_flat.pkl'}")

    return all_tiles_flat

if __name__ == "__main__":
    all_tiles_flat = get_rivers_and_mountains()
