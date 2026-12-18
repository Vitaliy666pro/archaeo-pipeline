# Archaeo-Pipeline

Geospatial ML for ranking potential pre-Columbian earthworks in the Amazon
basin. The project was built for the Kaggle
[OpenAI to Z Challenge](https://www.kaggle.com/competitions/openai-to-z-challenge)
and combines terrain, hydrology, soil and Sentinel-2 embedding features with
recorded-site labels, spatially separated validation and an optional
multimodal image-review stage.

> **Research status.** A corrected end-to-end run completed on the restored
> data. The model ranks tiles for further checking; it does not confirm that a
> new archaeological site exists. Exact candidate coordinates, candidate
> imagery and the historical notebooks are not part of the public snapshot:
> they need a sensitivity and data-licence review first.
>
> Paths under `results/runs/`, `data/` and `notebooks/` refer to the owner's
> private working tree and are not in the public snapshot. The aggregated
> public results are in `docs/results/spatial_bins12/`.

## Results

The corrected run uses `recorded_earthworks` labels (988 positive tiles before
model filtering; forest plots and non-earthwork site types excluded),
footprint-verified satellite matches and 12×12 spatial blocks. After road
filtering and `mean_elev_m <= 350`, 76,399 tiles remain: 70,467 (92.2%) have a
verified embedding match.

| Split | Rows | Positive tiles | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| OOF, five spatial folds | 60,547 | 332 | 0.8714 | 0.0528 |
| Validation | 15,744 | 103 | 0.9087 | 0.0751 |
| LiDAR-covered subset (not independent) | 108 | 5 | 0.7728 | 0.1242 |

The LiDAR-covered subset is **not** an independent holdout: 97 of its 108
tiles fall into spatial groups that also occur in the training partition, and
the LiDAR inventory bounding boxes cover a median of only 2.19% of a tile's
area. Its AUC rests on five positive tiles and is reported for completeness
only — it is not evidence of detection on unseen terrain.

Across six `StratifiedGroupKFold` seeds, OOF ROC AUC was 0.8689–0.8906
(mean 0.8787, sd 0.0077). A spatial-group bootstrap gave a 95% interval of
0.7919–0.9244. Validation was less stable (0.8059–0.9087); the LiDAR-covered
subset has only five positive tiles and overlaps training spatial groups, so
its AUC is neither a reliable estimate nor an independent check. These numbers
are not directly comparable to the historical 2025 split and label definition.

**Baselines change the interpretation.** On the same OOF split, a simple
`-haversine distance to the nearest training positive tile` score reaches ROC
AUC 0.9585 (AP 0.1275), above the full model's 0.8714 (AP 0.0528); river
distance alone gives 0.4675. Feature ablations show the largest drops without
terrain (0.8100) or soil (0.7986), while embeddings-only gives 0.6218. A
leak-free distance-to-known-positive feature raises the model to 0.9338 but
still does not beat the bare baseline. A 50 km haversine centroid buffer
leaves the nearest-positive baseline at 0.9413. Holding out whole regions
confirms the picture: the proximity baseline is above LightGBM on the two
regions with most positive tiles (0.8596 vs 0.7153 and 0.7646 vs 0.4472) and
tied with the distance-feature model on the third (0.9662 vs 0.9678). On
matched embedding coverage only, embeddings add +0.0094 ROC AUC (0.8818 vs
0.8724). The current validation therefore does not establish added value
beyond spatial proximity. See [model_comparison.md](docs/model_comparison.md).
Reproduce with `python -m scripts.model.model_comparison`,
`python -m scripts.model.buffer_validation`,
`python -m scripts.model.regional_validation` and
`python -m scripts.model.matched_only_validation`.

![Model comparison: nearest-positive baseline, LightGBM with distance, LightGBM, embeddings only](docs/model_comparison_chart.png)

*Out-of-fold ROC AUC and average precision on the same split; the bars are the
numbers in `docs/results/spatial_bins12/model_comparison.json`, chart script
`scripts/model/model_comparison_chart.py`.*

The historical results are preserved unchanged in the owner's private working
tree and described in [historical_research.md](docs/historical_research.md).
The public snapshot reduces the detailed historical artifact manifest
([historical_artifacts.json](docs/historical_artifacts.json)) to the count of
checked artifacts: historical candidate filenames encode LiDAR tile names and
can recover locations. Details of the real-data checks and the validation
audit are in
[real_data_checks.md](docs/real_data_checks.md); implementation notes are in
[refactor_notes.md](docs/refactor_notes.md).

## How it works

`main.py` runs the stages in order:

| # | Stage | Script |
|---|---|---|
| 1 | Unpack raw archives | `scripts/data_preprocessing/unpack_data.py` |
| 2 | Combine and clean known-site datasets | `scripts/data_preprocessing/combine_datasets.py` |
| 3 | Download external Kaggle datasets | `scripts/data_preprocessing/download_external_datasets.py` |
| 4 | Build the tile grid, attach regions and known sites | `scripts/feature_engine/get_tiles_with_regions_and_sites.py` |
| 5 | Add terrain and hydrology features (OpenTopography) | `scripts/feature_engine/get_rivers_and_mountains.py` |
| 6 | Add soil features | `scripts/feature_engine/get_soil_features.py` |
| 7 | Match Sentinel-2 embeddings and verify footprints | `scripts/feature_engine/get_emb_pca.py` |
| 8 | Remove tiles crossed by modern roads | `scripts/feature_engine/cut_roads.py` |
| 9 | Train LightGBM, evaluate and rank candidates | `scripts/model/train_model.py` |
| 10 | Optional imagery download and visual assessment | `scripts/verification/download_predicted_s1_s2.py` |

The corrected protocol:

- Excludes the 1,890 Science forest-plot records and non-earthwork site types
  from positive labels (`label_policy: recorded_earthworks`).
- Keeps a nearest-centre embedding match only if its real UTM footprint
  intersects the tile; otherwise embedding features are missing.
- Uses 12×12 quantile spatial blocks (143 populated groups) with
  `StratifiedGroupKFold`; the LiDAR-covered tiles are reported separately as an
  exploratory subset, not as an independent holdout (97 of 108 share a spatial
  group with training, median LiDAR bounding-box cover 2.19% of a tile).
- Fits seven-component PCA independently inside each training fold, with
  count-weighted covariance over unique vectors (equivalent to dense tile-level
  PCA), and downsamples only training unlabelled rows.
- Logs each model run to local MLflow (SQLite): parameters, per-fold and final
  metrics, embedding coverage and exported artifacts.

Earlier leakage-prone choices (pre-split PCA, row-level splits, repeated tile
records across splits) are documented and corrected in
[refactor_notes.md](docs/refactor_notes.md).

### Optional visual verification (DeepSeek)

`scripts/verification/vision_verification.py` sends the LiDAR hillshade,
Sentinel-1 and Sentinel-2 triplet to `deepseek-flash` (text + image input).
It requires `DEEPSEEK_API_KEY` in `.env` and stores the verdict, reasoning,
response id, finish reason and token usage. The historical GPT-4.1 notebook
is kept as the record of the 2025 run; the DeepSeek counterpart is
`notebooks/stg_3_1_visual_deepseek_verification.ipynb`.

```bash
python -m scripts.verification.vision_verification \
  --predicted-dir results/predicted \
  --output results/runs/deepseek_vision/vision_verification.csv
```

On the 24 historical triplets DeepSeek returned `[NO]` for all 24, while the
archived GPT-4.1 run had 5 `[YES]`; this is a model disagreement, not
independent archaeological confirmation.

## Data

No input data is included in the public snapshot. In the owner's data store:

- Git LFS archive: `data/datasets.7z` (278,595,647 bytes, SHA-256
  `ac4fdd3719bcd94f9ed11cf99b3dfd2f201f5fb39ab7a2b65f612968e18c9de9`).
- 23 Sentinel-2 embedding Parquet shards: 1,885,190 rows.
- HydroRIVERS, GRIP4 roads, SoilGrids rasters, Natural Earth countries and the
  LiDAR tile inventory.
- Six SRTMGL3 90 m DEMs downloaded from OpenTopography (`OPENTOPO_KEY`).
- LiDAR imagery and GEDI were not downloaded for the model-only run.

Downloaded datasets carry `.dataset_version` markers pinned to the Kaggle
revisions recorded in the historical notebook. Raw data and credentials are
not tracked in Git. Review dataset licences and archaeological sensitivity
before publishing coordinates or raw imagery; see the
[publication checklist](docs/publication_checklist.md) for the required
credential and history cleanup steps. Build a public copy from the allowlist
with `python -m scripts.publication_snapshot <dir>`; it excludes local data,
results, notebooks and the old Git history, then audits the copy for
credential-like strings and sensitive paths. The safe aggregated results
(metrics, fold tables, parameters — no tile IDs or coordinates) are copied
into the snapshot as `docs/results/spatial_bins12/*.json`.

## Setup and reproduction

**Public snapshot.** It contains code, tests, docs, config and the aggregated
metrics in `docs/results/spatial_bins12/`, but no input data. Therefore
`python main.py --skip-imagery` stops immediately with `FileNotFoundError`
(there is no `data/datasets.7z`). This is intentional: the source data is not
redistributed. Without the data only the synthetic tests run:

```bash
python -m pytest -q                       # no data or API calls
python -m scripts.model.model_comparison_chart   # from the public JSON
```

**Owners of the source data (private workflow).** The verified interpreter is
Python 3.11 (3.11.16 locally); `environment.yml` pins `python=3.11` and CI
uses Python 3.11.

1. Restore the archive `data/datasets.7z` (278,595,647 bytes, SHA-256
   `ac4fdd3719bcd94f9ed11cf99b3dfd2f201f5fb39ab7a2b65f612968e18c9de9`) from
   the private store (or `git lfs pull` in the original private clone), and
   copy `.env.example` to `.env` with `OPENTOPO_KEY` filled in.
2. Create the environment: `conda env create -f environment.yml`.
3. Run the model-only pipeline from the repository root:

   ```bash
   python main.py --skip-imagery
   ```

   The optional imagery/vision stage needs Google Earth Engine and OpenAI
   credentials and may incur service charges.
4. Runs are written to `mlflow.db` (SQLite; git-ignored). Inspect them with:

   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

The full corrected run is kept locally in `results/runs/spatial_bins12/`; its
aggregated JSON is mirrored in `docs/results/spatial_bins12/`. Set `results_dir`
in `config.yaml` to a new empty directory for another run; the shipped value
is the unused `results/runs/local-run`.

## Repository layout

```text
scripts/
  data_preprocessing/   unpacking, label policy, Kaggle downloads
  feature_engine/       tiles, terrain, soil, embeddings, roads
  model/                PCA, LightGBM, splits, MLflow tracking
  verification/         optional Sentinel/LiDAR image download
notebooks/              historical research notebooks (private, not in public snapshot)
docs/                   historical record, validation checks, refactor notes
docs/results/           public aggregated run JSON (no tile IDs or coordinates)
tests/                  synthetic regression tests
config.yaml             paths, label policy, spatial bins, MLflow settings
main.py                 stage runner
LICENSE                 MIT licence for the code
```

## Limitations

A missing recorded site is not a verified absence: labels are
positive/unlabelled, so scores are ranking scores, not calibrated probabilities
of an earthwork being present. `twi` is a local wetness proxy rather than a
flow-accumulation index; `mean_slope_deg` is centroid slope; curvature columns
are local approximations. The 12×12 block split has no minimum-distance buffer
between blocks.

The LiDAR-covered subset is not an independent holdout: 97 of its 108 tiles
share a spatial group with the training partition, its LiDAR bounding boxes
cover a median of 2.19% of a tile's area, and it has only five positive tiles.
Its metrics are exploratory only.

The optional visual check combines three different sources (LiDAR hillshade,
Sentinel-1 SAR and Sentinel-2 true colour). They are not pixel-registered:
the LiDAR hillshade is the full DTM tile (often a narrow flight strip), while
the two satellite thumbnails are cropped around the tile centre with a 1.5 km
buffer. Sentinel-1 is the earliest scene and Sentinel-2 the least-cloudy
scene below 30% in the search window, so their dates need not match each
other or the LiDAR epoch; the date in a file name is the configured search
cutoff, not the scene acquisition date. A feature in one image cannot be
matched to the same ground point in another without a georeferenced check.
The GPT-4.1 and DeepSeek visual responses are model-generated hypotheses, not
independent ground truth.

## Licence

The code in this repository is MIT-licensed; see [LICENSE](LICENSE). The
input data, downloaded datasets, candidate imagery and historical notebooks
are not part of the public snapshot and remain subject to their own terms;
the MIT licence does not cover them.
