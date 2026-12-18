# Revised pipeline: implementation and validation status

The original 2025 experiment remains recorded in `docs/historical_research.md`.
The original notebooks and result files have not been regenerated. The changes
below are a new methodology and do not claim identical predictions or improved
AUC. New outputs use `results/runs/current` by default.

## Implemented

- Fail before extraction if the Git LFS dataset archive is missing or is only
  a pointer; protect previous outputs from accidental overwrite.
- Exclude credentials, data, and results from Docker's build context. Bind the
  JupyterLab port to localhost. Local paths and keys remain outside Git.
- Pin Kaggle data revisions to the versions present in historical download
  logs. Copy data from the cache rather than moving its files.
- Correct row/column lookup, convert DEM pixel distances from geographic degrees
  to metres, mask raster nodata, and preserve the original polygon geometry
  during nearest-river joins.
- Resolve ties in nearest-river joins by river order, then source index. Assign
  region-boundary tiles once in stable region order. Preserve existing labels.
- Default `label_policy` is `recorded_earthworks`: the Science forest plots,
  `coords_prepared` site types and non-earthwork survey rows are not positives.
  The resulting per-region files live in
  `data/processed/recorded_earthworks_labels/`; `legacy` keeps the old files in
  `data/processed/` and remains available for the historical comparison.
- Reproject centroid geometry explicitly for soil and satellite matching,
  reproject rather than overriding the road-filter CRS, and choose the road
  geodatabase from the road archive itself.
- Read embedding Parquet shards in bounded batches (512 rows) and store one
  float32 vector per matched satellite ID in `matched_embeddings.parquet`.
  Tile records retain the corresponding ID rather than repeating the vector.
  Fit seven-component PCA on each training fold and on the final training
  partition using count-weighted covariance, mathematically equivalent to
  repeated training-tile vectors with full PCA. Transform unique vectors once
  and gather component scores for individual tiles. Preserve fitted PCA with
  the trained model. Exact numerical equality to historical randomized PCA is
  not claimed.
- Verify the nearest-centre satellite match against the actual `utm_footprint`
  polygon. A match whose footprint does not intersect the tile is set to
  missing instead of keeping an unrelated vector. PCA and feature lookup
  accept matched tiles only; unmatched tiles keep NaN PCA scores.
- Limit LightGBM and PCA native threads to two; process terrain regions
  sequentially and compute local terrain proxies from one raster window per
  tile. Stream DEM downloads without loading the complete response or raster.
- Use `python main.py --skip-imagery` to stop after evaluation and skip the
  optional LiDAR imagery/GEDI downloads and Earth Engine initialization.
- Track each model run in local MLflow when `mlflow.enabled` is set in
  `config.yaml` (default: true). The run logs model parameters, PCA sample
  count, per-fold and final metrics, embedding coverage and the exported
  results directory; the SQLite store is `mlflow.db`, outside Git.
- Collapse identical model rows at tile granularity; fail if repeated tile IDs
  have conflicting labels or modeled features.
- Keep LiDAR coverage as a separately reported subset, not an independent
  holdout: 97 of its 108 tiles share a spatial group with the training
  partition and the LiDAR inventory boxes cover a median 2.19% of a tile's
  area. Use spatially disjoint groups for the final train/validation split
  and five-fold evaluation on the training partition. Fold models use the
  historical fixed number of estimators; early stopping is confined to the
  final validation partition.
- Downsample only training unlabelled rows. Evaluate on all available validation
  or test rows. Export per-fold ranking metrics and the final evaluation.
- Rank only unique tiles with no recorded site within LiDAR coverage and avoid
  duplicate LiDAR image downloads.
- Validation distances (`scripts/model/geography.py`) are haversine
  great-circle kilometres between WGS84 centroids. The earlier EPSG:3857
  centroid filter and nearest-positive baseline are superseded; after the fix
  no training tile inside any configured buffer remains in a fold (the old
  50 km filter left 1,101 such rows, 9 positives).
- The comparison scripts (`model_comparison`, `buffer_validation`,
  `regional_validation`, `matched_only_validation`,
  `validation_robustness`) read the output directory, seed and buffer grid
  from the `analysis` section of `config.yaml`, create the directory and
  write pooled and per-fold metrics, baselines and parameters to JSON.
  `buffer_validation --baseline-only` reproduces the 75-150 km numbers
  without LightGBM refits.
- Added the leak-free distance-to-known-positive feature: for training rows
  the distance is leave-one-out to the nearest *other* positive; for evaluation
  rows it is the nearest positive of the training fold. The distance-feature
  model is compared with the plain model and the nearest-positive baseline.
- Added leave-one-region-out validation over the six fixed 3×2 geographic
  regions (non-LiDAR tiles; 435 positives; region 3 has no positives), and a
  matched-only embedding check that restricts training and evaluation to the
  55,547 tiles with a verified embedding match.

## Important limits

As of 18 December 2026 the Git LFS archive has been restored and the corrected
pipeline has run end to end on the real data after the OpenTopography key was
supplied. See [real_data_checks.md](real_data_checks.md) for counts and the
first evaluation. The regression suite has 42 passing tests. The separate
Python 3.11 `.venv` uses GeoPandas 1.2.1, Rasterio 1.4.4, Shapely 2.2.0,
PyProj 3.7.2, PyArrow 26.0.0, LightGBM 4.5.0, NumPy 2.4.6, pandas 2.2.3,
SciPy 1.15.3 and scikit-learn 1.5.2, plus MLflow 3.18.2 for local run
tracking. `pip check` passed in the earlier pre-restoration check; Rasterio
emitted pending deprecation warnings. CI has not run remotely.

### Resource check (synthetic only)

The 2025 notebook `stg_1_3_add_emb_pca.ipynb` recorded 229,111 tiles, 2,303
matched embedding IDs and 23 Parquet shards; the download notebook recorded
8.14G for embeddings and 3.49G for LiDAR imagery. On the local M1 Pro (16 GB
RAM, 107 GiB free disk at initial check), a synthetic weighted PCA and feature
transform with those row/ID counts and *assumed* vector width 2048 completed
in 1.63 s with peak process RSS 397.4 MiB. The unique float32 vectors use
17.99 MiB versus 1,789.93 MiB for a dense tile-vector matrix. This is not a
benchmark of the real dataset, the raster data, or end-to-end execution.

`metric_crs: EPSG:3857` is used only for planar geometry storage and polygon
operations; validation distances use haversine kilometres on WGS84 centroids.
The historical column
`mean_slope_deg` actually represents centroid slope. `twi` is a local wetness
proxy rather than a hydrological flow-accumulation index; the curvature columns
are approximate local terrain statistics. Confirm raster resolution/nodata
and soil scaling against the data before drawing conclusions. The spatial-block grouping
does not impose a minimum-distance buffer between adjacent spatial groups.
An embedding ID may still be shared across spatial groups because the satellite
embeddings are coarser than individual tiles; inspect this overlap on real data.

A missing known site is not a verified absence. Scores rank unlabelled areas;
they are not calibrated probabilities of actual archaeological site presence.
The vision response does not constitute independent ground truth. Review
candidate image alignment, provider licenses and archaeological sensitivity
before publishing exact locations. Do not copy the existing private Git
history into a new public repository without resolving the exposed credential.
The three visual-check sources are not pixel-registered: the LiDAR hillshade
is the full DTM strip, the Sentinel thumbnails are 1.5 km buffers around the
tile centre, the scene dates differ and the filename date is only the search
cutoff. An apparent match between images is a lead, not a measurement.

## Before claiming reproduction

1. Materialize the source archive, verify its hash and provenance, and obtain
   the pinned external revisions and necessary credentials.
2. Re-run the regression suite in the final data-processing environment
   (42 tests passed in the local test environment).
3. Run stages from clean intermediate data and an empty new results directory;
   check CRS, unit scales, unique tile IDs, missing features and label counts.
4. Save actual package versions, data checksums, spatial split membership, and
   training parameters, and compare the new results to the historical record.
5. Check image alignment, scene IDs and independently assess candidate
   evidence; update the research notebooks only after the actual run.

## Competition references

- [Official winners](https://www.kaggle.com/competitions/openai-to-z-challenge/hackathon-winners)
- [Black Bean's winning write-up](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazon-archeological-site-discovery-a-deep-learnin)
- [Glyph Cartographer](https://github.com/mvrcii/glyph_cartographer), a separate
  segmentation and interactive labelling application.
- [Google Maps Platform archived terms, March 2025](https://cloud.google.com/archive/maps-platform/terms-20250303).
  The terms already restricted bulk downloading and derived content.
  [Map Tiles API policies](https://developers.google.com/maps/documentation/tile/policies)
  also restrict non-visualization uses. Google Maps tiles are intentionally not
  added to this pipeline. Google Earth Engine and its catalogued datasets are
  distinct from Google Maps Platform; dataset-specific licensing still applies.

The competition benchmark motivates transparent source tracking and
multi-modal evidence, not replacing the historical LightGBM methodology with
another team's model.

The original `submit.csv` reader tried a series of UTM zones and selected the
first globally plausible coordinate. The revised reader accepts WGS84 only
and stops if a source-specific CRS is required. This is intentionally a
preflight failure rather than a guessed location. The mixture of published
sites and GPT-collected/survey-predicted coordinates still needs source-level
label-quality review once the archive is restored.
