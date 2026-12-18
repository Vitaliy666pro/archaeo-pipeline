"""
Script to load various CSV sources from raw_datasets/, convert and merge coordinates,
return a pandas DataFrame and save combined records with bboxes to data/processed/.
"""
import os
import math
import logging
import json
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from pyproj import Transformer

# ------------------------------------------------------------
# Configuration & logging
# ------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)

from scripts.general_utils.utils import print_dataset_info

# ------------------------------------------------------------
# Coordinate transformation: UTM to WGS84
# ------------------------------------------------------------

def utm_to_latlon(x: float, y: float, zone: int, hemisphere: str = "south") -> (float, float):
    epsg_code = 32600 + zone if hemisphere.lower() == "north" else 32700 + zone
    transformer = Transformer.from_crs(f"EPSG:{epsg_code}", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    return lat, lon

# ------------------------------------------------------------
# Readers for different CSV formats
# ------------------------------------------------------------

def read_mound_villages(path: str) -> pd.DataFrame:
    print_dataset_info('mound_villages')
    df = pd.read_csv(path)
    coords = [
        utm_to_latlon(r['UTM X (Easting)'], r['UTM Y (Northing)'], 19)
        if pd.notna(r.get('UTM X (Easting)')) and pd.notna(r.get('UTM Y (Northing)'))
        else (np.nan, np.nan)
        for _, r in df.iterrows()
    ]
    df[['latitude','longitude']] = pd.DataFrame(coords, index=df.index)
    df['name'] = df['Site Name'].fillna('undefined').astype(str)
    df['source'] = 'Mound Villages'
    return df[['name','latitude','longitude','source']]


def read_casarabe(path: str) -> pd.DataFrame:
    print_dataset_info('casarabe_sites')
    df = pd.read_csv(path)
    coords = [
        utm_to_latlon(r['UTM X (Easting)'], r['UTM Y (Northing)'], 20)
        if pd.notna(r.get('UTM X (Easting)')) and pd.notna(r.get('UTM Y (Northing)'))
        else (np.nan, np.nan)
        for _, r in df.iterrows()
    ]
    df[['latitude','longitude']] = pd.DataFrame(coords, index=df.index)
    df['name'] = df['Site Name'].fillna('undefined').astype(str)
    df['source'] = 'Casarabe Sites'
    return df[['name','latitude','longitude','source']]


def read_geoglyphs(path: str) -> pd.DataFrame:
    print_dataset_info('geoglyphs')
    df = pd.read_csv(path)
    df['latitude'] = pd.to_numeric(df.get('latitude'), errors='coerce')
    df['longitude'] = pd.to_numeric(df.get('longitude'), errors='coerce')
    df['name'] = df.get('name').fillna('undefined').astype(str)
    df['source'] = 'Amazon Geoglyphs'
    return df[['name','latitude','longitude','source']]


def read_submit(path: str, earthworks_only: bool = False) -> pd.DataFrame:
    print_dataset_info('submit')
    df = pd.read_csv(path)
    if earthworks_only:
        df = df.loc[df["type"].eq("earthwork")].copy()
    lon = pd.to_numeric(df["x"], errors="coerce")
    lat = pd.to_numeric(df["y"], errors="coerce")
    if not (lon.between(-180, 180) & lat.between(-90, 90)).all():
        raise ValueError(
            "submit.csv has non-WGS84 coordinates. Confirm its source CRS and UTM zone "
            "before transforming; do not infer a zone from plausible numeric bounds."
        )
    df["longitude"], df["latitude"] = lon, lat
    df['name'] = (
        df.get('type', pd.Series()).fillna('submit').str.replace(r'\s+','_', regex=True)
        + '_' + df['latitude'].round(2).astype(str)
        + '_' + df['longitude'].round(2).astype(str)
    )
    df['source'] = 'Archaeological Survey'
    return df[['name','latitude','longitude','source']]


def read_science(path: str) -> pd.DataFrame:
    print_dataset_info('science_data')
    df = pd.read_csv(path)
    df['latitude'] = pd.to_numeric(df.get('Latitude'), errors='coerce')
    df['longitude'] = pd.to_numeric(df.get('Longitude'), errors='coerce')
    df['name'] = df.get('Site', df.get('Site Name')).fillna('undefined').astype(str)
    df['source'] = 'Science Data'
    return df[['name','latitude','longitude','source']]

# ------------------------------------------------------------
# Main processing
# ------------------------------------------------------------

def process_datasets() -> pd.DataFrame:
    cfg = yaml.safe_load(Path('config.yaml').read_text())
    raw_dir = str(Path(cfg['raw_data_dir']) / 'datasets')
    processed_dir = cfg['processed_data_dir']
    os.makedirs(processed_dir, exist_ok=True)

    dfs = [
        read_mound_villages(os.path.join(raw_dir,'mound_villages_acre.csv')),
        read_casarabe(os.path.join(raw_dir,'casarabe_sites_utm.csv')),
        read_geoglyphs(os.path.join(raw_dir,'amazon_geoglyphs_sites.csv')),
        read_submit(os.path.join(raw_dir,'submit.csv')),
        read_science(os.path.join(raw_dir,'science.ade2541_data_s2.csv'))
    ]
    df_all = pd.concat(dfs, ignore_index=True).dropna(subset=['latitude','longitude'])
    if not (df_all['longitude'].between(-180, 180) & df_all['latitude'].between(-90, 90)).all():
        raise ValueError('One or more site coordinates are outside WGS84 bounds.')
    log.info("number of points in CSV: %s", len(df_all))

    def point_to_bbox(lon, lat, side=500):
        hl = side / 111320.0
        hw = side / (111320.0 * math.cos(math.radians(lat)))
        return [lon - hw, lat - hl, lon + hw, lat + hl]

    def to_records(frame):
        return [
            {"name": r.name, "coordinates": [r.longitude, r.latitude],
             "source": r.source, "bbox": point_to_bbox(r.longitude, r.latitude)}
            for r in frame.itertuples(index=False)
        ]

    records = to_records(df_all)
    log.info("bbox for CSV: %s points", len(records))

    # Separate the earthwork catalog/survey label definition without changing the historical AOI.
    recorded = pd.concat([
        *dfs[:3], read_submit(os.path.join(raw_dir, "submit.csv"), earthworks_only=True),
    ], ignore_index=True).dropna(subset=["latitude", "longitude"])
    if not (recorded["longitude"].between(-180, 180) & recorded["latitude"].between(-90, 90)).all():
        raise ValueError("Recorded earthwork coordinates outside WGS84 bounds.")
    recorded_path = os.path.join(processed_dir, "all_coords_recorded_earthworks.csv")
    pd.DataFrame(to_records(recorded)).to_csv(recorded_path, index=False)
    log.info("saved: %s earthwork catalog/survey records in %s", len(recorded), recorded_path)

    # prepared JSON
    print_dataset_info('coords_prepared')
    prep_path = os.path.join(raw_dir,'coords_prepared.json')
    with open(prep_path,'r',encoding='utf-8') as f:
        prep = json.load(f)
    def center(b): return [(b[0]+b[2])/2,(b[1]+b[3])/2]
    prep_entries = [
        {'name':item.get('name'),'coordinates':center(item.get('bbox',[])),'bbox':item.get('bbox',[]),'source':'coords_prepared'}
        for item in prep
    ]
    log.info(f"rows JSON: {len(prep_entries)}")

    combined = records + prep_entries
    df_out = pd.DataFrame(combined)
    out_csv = os.path.join(processed_dir,'all_coords.csv')
    df_out.to_csv(out_csv,index=False)
    log.info(f"saved: {len(df_out)} rows in {out_csv}")

    return df_out

if __name__=='__main__':
    process_datasets()

