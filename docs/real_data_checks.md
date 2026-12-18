# Real-data checks (18 December 2026)

The corrected pipeline has now run on the restored data. Its first
evaluation is in [First corrected model run](#first-corrected-model-run)
and in `results/runs/current/evaluation.json`; the earlier sections record
the data checks made before that run.

The paths under `results/runs/` are local owner artifacts and are not in the
public snapshot. The safe aggregate JSON for the corrected run is mirrored in
`docs/results/spatial_bins12/` (metrics, per-fold tables and parameters; no
tile IDs or coordinates).

## Restored inputs

The Git LFS archive was restored locally (278,595,647 bytes). The Sentinel-2
embedding dataset (23 Parquet shards), HydroRIVERS and GRIP4 are present. LiDAR
imagery was not downloaded. The eight-decimal SHA-256 check from the historical
archive note has not been repeated in this step.

`OPENTOPO_KEY` was added to `.env`; a small test request returned HTTP 200.
All six SRTMGL3 DEMs were downloaded from OpenTopography. OpenTopography
snaps the returned border by up to two source pixels inside the requested
box; `validate_dem` allows that snapping tolerance. Terrain, soil, final
embedding and model stages were then run on the complete tile set.

## Tile grid and label policy

- The river-buffer grid contains 203,042 tiles. After the historical latitude
  filter, the six region files contain 166,536 unique tiles with no tile in two
  regions. Region counts: 15,313 / 24,072 / 18,503 / 47,098 / 44,543 / 17,007.
- The legacy policy used 10,484 coordinate records and labels 3,126 tiles
  positive. It includes 1,890 rows from `science.ade2541_data_s2.csv`. Those
  rows are forest-plot records (`PlotCode`, `PlotSize`, `PlotType`, `DBHmin`,
  owner/contact), not archaeological sites, so they must not be positives.
- The `recorded_earthworks` policy uses 6,865 records and labels 988 tiles
  positive (0.59% of all tiles): 5,564 Amazon geoglyph records, 1,253 survey
  records with `type == "earthwork"`, 34 Casarabe and 14 Mound Villages.
  It excludes the 1,890 Science forest plots, the 901 `coords_prepared`
  records (ancient cities, villages and other site types) and the 828
  `submit.csv` records of type `ADE` or `other`.
- This removes 2,138 legacy-positive tiles from the positive class and adds
  none. By region the removed positives are 216 / 265 / 4 / 576 / 947 / 130.
  Positive tiles under the new policy: 513 / 407 / 0 / 63 / 4 / 1.
- The sum of `n_geoglyphs` across the new region files is 6,865, equal to the
  number of source records. The files are in
  `data/processed/recorded_earthworks_labels/`.
- The exclusions of `coords_prepared`, `ADE` and `other` follow the
  "recorded earthworks only" definition. Their source-level meaning has not
  been adjudicated separately; this is a scope decision, not a claim that
  those records are not archaeological.

## Embedding footprint check

The source has 1,885,190 embedding rows with 1,870,409 distinct `unique_id`
values. There are 8,675 duplicated IDs (14,781 extra rows). All but one
duplicated ID have identical geometry and vectors; one ID
(`da486ab62cb6e3f4aa5d33f92598ef796ed6fdcfe03a594984c4f186f1b0c045`) has
four rows with two different vectors. That ID is not in the retained
nearest-centre match set, so it does not enter the current PCA input.

The old nearest-centre rule assigned an embedding to all 166,536 tiles.
Distance from tile centroid to the matched centre: median 1.02 km, 90th
percentile 365.6 km, 95th 602.9 km, 99th 871.8 km, maximum 1,116.4 km.

Checking the actual 2,240 m × 2,240 m `utm_footprint` polygon against the tile
polygon changes that result:

| Nearest-centre match | Tiles | Share | Positive tiles |
|---|---:|---:|---:|
| Footprint intersects tile | 117,048 | 70.3% | 986 of 988 |
| Footprint does not intersect tile | 49,488 | 29.7% | 2 of 988 |

For the verified matches the centre distance is median 840 m, 90th percentile
1,316 m, maximum 7.4 km. For rejected matches it is median 214.8 km. The two
positive tiles without a verified match are `tile_id` 159821 and 225639.
Rejected matches are now set to missing instead of borrowing an unrelated
vector. A further 45 rejected tiles have a different intersecting footprint
and could be recovered if all intersecting footprints are used; none of them
is positive.

Using **all** intersecting footprints gives 117,093 tiles, 1,843,003 distinct
embedding IDs and 2,978,352 unique tile–embedding pairs after removing 23,222
duplicate pairs. The number of intersecting footprints per tile has median 25
(10th percentile 15, 90th 30). A maximum-overlap single match is not a stable
choice: a median of 9 footprints per tile already cover close to the full
footprint area (at least 5.0 million m² each). For now the pipeline keeps the
verified nearest-centre match as a single match per tile. Aggregating all
overlapping embeddings is an open methodological choice, not an implemented
result.

## Verification status

`python -m pytest -q` passes 42 tests, including the footprint-intersection
case, a PCA case with unmatched tiles and a local MLflow logging check. These
are regression tests; they do not replace the real-data run.

## First corrected model run (superseded split)

The run uses the `recorded_earthworks` label policy, verified footprint
matches, spatially disjoint validation and a separately reported LiDAR-covered
subset (not an independent holdout; see below). After
road filtering and the historical `mean_elev_m <= 350` filter, 76,399 unique
model tiles remain; 440 of them are labelled positive. 70,467 of 76,399
tiles (92.2%) have a verified embedding match, including 440 of 440 positive
tiles. There are 63,278 OOF rows (433 positive tiles), 13,013 validation rows
(2 positive tiles) and 108 LiDAR-covered rows (5 positive tiles).

| Split | Rows | Positive tiles | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| OOF, five spatial folds | 63,278 | 433 | 0.8142 | 0.0215 |
| Validation | 13,013 | 2 | 0.6712 | 0.00033 |
| LiDAR-covered subset (not independent) | 108 | 5 | 0.8990 | 0.4084 |

Per-fold ROC AUC: 0.6860, 0.9703, 0.8444, 0.1343, 0.8274; per-fold positive
tiles: 146, 13, 260, 1, 13. The validation and test numbers rest on 2 and 5
positive tiles and are not stable estimates. This is not a like-for-like
comparison with the historical significantly different split and label
definition, and it is not evidence of improved discovery performance. The
model, PCA, candidates and metrics are in `results/runs/current/`, and the
run is recorded in local MLflow (`recorded_earthworks-model`, experiment
`archaeo-pipeline`).

The split was then audited. The 5x5 quantile partition had 25 spatial groups
and only 8 of them contained a positive; one group held 260 of the 435
non-LiDAR positives (60%). `GroupShuffleSplit` stopped at the first split
with both classes, which put only 2 positive tiles in validation. Its inner
five-fold split also ranged from 1 to 260 positive tiles per fold. Those
numbers cannot support a stable validation estimate.

## Revised spatial-validation run

`spatial_group_bins: 12` now defines 144 quantile blocks (143 populated).
`StratifiedGroupKFold` assigns blocks to five outer folds and the split keeps
the class-complete fold whose positive count is closest to the expected
one-fifth. Validation is 15,744 rows with 103 positive tiles; the inner
`GroupKFold` folds contain 129 / 38 / 102 / 23 / 40 positive tiles. The
LiDAR-covered subset is unchanged.

| Split | Rows | Positive tiles | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| OOF, five spatial folds | 60,547 | 332 | 0.8714 | 0.0528 |
| Validation | 15,744 | 103 | 0.9087 | 0.0751 |
| LiDAR-covered subset (not independent) | 108 | 5 | 0.7728 | 0.1242 |

Per-fold ROC AUC: 0.7961, 0.8923, 0.9536, 0.8610, 0.8437. The test estimate
still rests on 5 positive tiles and is not stable. 19 of the 103 top
candidates have `pred_prob > 0.5`; the 100 row LiDAR short list is in
`results/runs/spatial_bins12/short_list.csv`. The model, PCA, candidates and
metrics are in `results/runs/spatial_bins12/`; MLflow has a second run
(`c47fc957…`, experiment `archaeo-pipeline`). These are exploratory results
under a revised spatial split, not a directly comparable historical score.

The LiDAR-covered subset is not an independent holdout. Its tiles were
assigned to the same 12×12 quantile spatial blocks as the training rows:
97 of its 108 tiles fall into groups that also occur in the training
partition. The LiDAR inventory bounding boxes also cover a median of only
2.19% of a tile's area (tile polygon ∩ union of inventory boxes / tile
area). Its metrics therefore describe an overlapping, partly covered subset,
not detection on unseen terrain, and are reported for completeness only.
The same caveat applies to the rotated-seed LiDAR numbers below.

## Split robustness check

Six `StratifiedGroupKFold` seeds (0-4 and 42) gave OOF ROC AUC from 0.8689 to
0.8906 (mean 0.8787, sd 0.0077) and OOF average precision from 0.0334 to
0.0609 (mean 0.0489, sd 0.0086). Validation AUC ranged 0.8059-0.9087
(mean 0.8664, sd 0.0365) with 44-105 positive tiles; its AP ranged
0.0097-0.1525. The five-positive LiDAR subset ranged 0.7728-0.9359 AUC and
0.1242-0.6000 AP. So the pooled OOF result is stable across these spatial
partitions; single-seed validation and LiDAR-subset numbers are not, and the
LiDAR subset is not independent.

A 1,000-resample bootstrap over spatial groups for the seed-42 OOF
predictions gave a 95% interval of 0.7919-0.9244 for ROC AUC (median 0.8673)
and 0.0102-0.1097 for average precision (median 0.0526). Per-seed results,
per-fold values and the bootstrap seed are in
`results/runs/spatial_bins12/validation_robustness.json`; reproduce with
`python -m scripts.model.validation_robustness`.

The distance baselines, spatial buffers, leave-one-region-out validation, the
distance-feature model and the matched-only embedding check are in
[model_comparison.md](model_comparison.md). Their distances are haversine
kilometres between WGS84 centroids; the earlier EPSG:3857 versions of the
buffer and nearest-positive numbers are superseded.

## DeepSeek vision smoke test (historical images)

`scripts/verification/vision_verification.py` was added as the DeepSeek text +
image counterpart of the historical GPT-4.1 notebook. It sends each triplet
of LiDAR hillshade, Sentinel-1 and Sentinel-2 JPEGs with the same prompt and
records the full verification text, reasoning, response id, finish reason
and token usage. The notebook is
`notebooks/stg_3_1_visual_deepseek_verification.ipynb`.

On the 24 historical image triplets, DeepSeek returned `[NO]` for all 24
after retrying 6 truncated responses with a 4000-token limit (24/24 finished
with reason `stop`); the archived GPT-4.1 run had 5 `[YES]` and 19 `[NO]`.
This is a model disagreement, not independent archaeological verification.
The new top candidates from `spatial_bins12` have no images downloaded yet,
so this test does not say whether any new candidate is a real site. Results
are in `results/runs/deepseek_vision_historical/vision_verification.csv`.

## Image co-registration and date limits

The optional visual check shows a LiDAR hillshade, a Sentinel-1 SAR image
and a Sentinel-2 true-colour image of the same nominal area. They are not
pixel-registered and cannot be read as three views of one exact footprint:

- the LiDAR hillshade is the full DTM raster tile, often a narrow flight
  strip, while the Sentinel-1/2 thumbnails are rendered around the tile
  centre with a 1.5 km buffer (Earth Engine `getThumbURL`, 800 px);
- Sentinel-1 is the earliest scene and Sentinel-2 the least-cloudy scene
  below 30% in a 2024-01-01..search-date window, so their acquisition dates
  need not match each other or the LiDAR epoch;
- the date in the Sentinel filename is the configured search cutoff
  (`GE_DATE`, default 2025-05-01), not the scene acquisition date.

An apparent matching shape in two images is therefore a lead for a
georeferenced check, not evidence that the same ground point is visible in
both. The earlier prompt's phrase "three co-registered images" was inaccurate
and has been corrected.
