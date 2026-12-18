# Distance baselines, feature ablations and spatial validation

All distances below are haversine great-circle kilometres between WGS84 tile
centroids (`scripts/model/geography.py`). The earlier EPSG:3857 metre
calculations are superseded. Unless stated otherwise the numbers are
out-of-fold (OOF) metrics on the seed-42 split used by
`results/runs/spatial_bins12/evaluation.json`: 60,547 rows, 332 positive tiles,
five `GroupKFold` folds over the training partition. Pooled metrics, per-fold
metrics and the experiment parameters are written to JSON by each script; the
output directory and the buffer grid come from the `analysis` section of
`config.yaml` and the directory is created on write.

The aggregated JSON files of this run are included in the public snapshot
under `docs/results/spatial_bins12/` (`evaluation.json`,
`model_comparison.json`, `buffer_validation.json`, `regional_validation.json`,
`matched_only_validation.json`, `validation_robustness.json`). They contain
metrics, per-fold tables and parameters only — no tile IDs or coordinates.
`results/runs/spatial_bins12/` is the owner's local output directory with the
same aggregate numbers plus the non-public per-candidate artifacts. The README
chart is rendered from the public `model_comparison.json` by
`scripts/model/model_comparison_chart.py` into
`docs/model_comparison_chart.png`.

## Geographic distances

`drop_train_near_eval` and `nearest_positive_baseline` now use
`scripts/model/geography.py`: haversine on `(lat, lon)` WGS84 centroids (the
order scikit-learn's haversine metric expects). The old projected filter was
wrong in both directions. At a 50 km buffer it left 1,101 training rows (9 of
them positive) whose haversine distance to a held-out tile was still below
50 km. After the fix `residual_train_within_buffer_total` is 0 at every buffer
in `buffer_validation.json`.

The nearest-positive baseline was recomputed with the same geographic
distance: ROC AUC 0.9585 instead of 0.9584 and average precision 0.1275
instead of 0.1348. The AUC barely moves; the average-precision change comes
from the slightly different ordering of near neighbours. The river-distance
baseline uses the stored `dist_to_river_m` and is unchanged.

## Distance baselines

| Score | ROC AUC | Average precision |
|---|---:|---:|
| River distance only (`-dist_to_river_m`) | 0.4675 | 0.0051 |
| Nearest training positive tile (`-haversine km`) | 0.9585 | 0.1275 |
| Full LightGBM (all features + 7 embedding PCs) | 0.8714 | 0.0528 |
| Embeddings only (7 PC features) | 0.6218 | 0.0085 |

The nearest-known-positive distance baseline is stronger than the full model on
both metrics. Distance to the nearest training positive is computed separately
inside every fold, using training-fold positive tiles only. This is a baseline
result, not an explanation of causes.

## Feature-group ablations

`without_X` removes that feature group while keeping the others and all seven
embedding PCs. Feature groups cover `BASE_FEATURES` exactly.

| Variant | ROC AUC | Average precision |
|---|---:|---:|
| full | 0.8714 | 0.0528 |
| without_embeddings | 0.8665 | 0.0514 |
| without_terrain | 0.8100 | 0.0195 |
| without_hydrology | 0.8674 | 0.0482 |
| without_soil | 0.7986 | 0.0236 |
| embeddings_only | 0.6218 | 0.0085 |

Terrain and soil groups have the largest marginal association with ranking
performance; the embedding PCs add little on top of the tabular features.
Ablation is not causal attribution.

## LightGBM with a leak-free distance feature

`full_plus_distance` adds one column, `dist_to_known_positive_km`, to the full
LightGBM model. For an evaluation tile it is the distance to the nearest
positive tile of the training fold. For a training positive it is the
leave-one-out distance to the nearest *other* positive (never its own label,
which would give distance zero); a training negative uses the nearest
training positive. Only training-fold labels enter either value.

| Model | ROC AUC | Average precision |
|---|---:|---:|
| Full LightGBM | 0.8714 | 0.0528 |
| Full LightGBM + distance feature | 0.9338 | 0.1131 |
| Nearest-positive baseline | 0.9585 | 0.1275 |

Per-fold values for the comparison (the same numbers are under `folds` in
`model_comparison.json`):

| Fold | Eval rows | Positive tiles | LightGBM AUC | LightGBM AP | + distance AUC | + distance AP | Nearest AUC | Nearest AP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12099 | 129 | 0.7961 | 0.0442 | 0.8938 | 0.1110 | 0.9254 | 0.1452 |
| 2 | 12167 | 38 | 0.8923 | 0.0670 | 0.9572 | 0.2073 | 0.9731 | 0.2071 |
| 3 | 12063 | 102 | 0.9536 | 0.1553 | 0.9636 | 0.2658 | 0.9804 | 0.2435 |
| 4 | 12106 | 23 | 0.8610 | 0.0112 | 0.8470 | 0.0406 | 0.9521 | 0.1602 |
| 5 | 12112 | 40 | 0.8437 | 0.0122 | 0.9203 | 0.0273 | 0.9354 | 0.0359 |

The distance feature improves on plain LightGBM in 4 of 5 folds by ROC AUC
(fold 4 is lower) and in all 5 folds by average precision. The nearest-positive
baseline still has the higher ROC AUC in all five folds; by average precision
it is higher in three folds, lower in two (fold 2 by 0.0003, fold 3 by 0.0223).
Even with the distance column the model does not beat the bare proximity
baseline.

## Buffer-zone sensitivity

For each fold, training tiles whose haversine distance to any held-out eval
tile is at most X km were removed before fitting that fold's PCA and model.
The eval set is unchanged. Buffers up to 50 km retrain LightGBM; 75-150 km are
baseline-only, as the proximity baseline is the quantity of interest there.
`python -m scripts.model.buffer_validation --baseline-only` reproduces the
baseline-only part into `buffer_validation_baseline_only.json` without any
LightGBM refits.

| Buffer, km | Kept positive tiles per fold | LightGBM AUC | LightGBM AP | Nearest-positive AUC | Nearest-positive AP |
|---:|---|---:|---:|---:|---:|
| 0 | 203/294/230/309/292 | 0.8714 | 0.0528 | 0.9585 | 0.1275 |
| 10 | 187/283/227/308/289 | 0.8786 | 0.0422 | 0.9530 | 0.1028 |
| 25 | 171/260/221/305/275 | 0.8665 | 0.0351 | 0.9474 | 0.0977 |
| 50 | 132/218/208/295/259 | 0.8628 | 0.0371 | 0.9413 | 0.0926 |
| 75 | 98/188/191/276/244 | — | — | 0.9321 | 0.0702 |
| 100 | 73/135/176/257/219 | — | — | 0.9215 | 0.0517 |
| 150 | 43/71/151/200/174 | — | — | 0.8976 | 0.0444 |

A 50 km buffer keeps 208,424 of 242,188 training rows across the five folds
(1,112 positives). The nearest-positive baseline stays above LightGBM at every
buffer where the model was retrained. The spatial-block split is therefore not
an independent evaluation of discovery: blocks cut through extended positive
clusters.

## Leave-one-region-out validation

`scripts/model/regional_validation.py` holds out an entire geographic region
instead of spatial blocks. The six `region_*` areas are the fixed 3×2 split of
the study area from the tile-building stage. For each region all of its
non-LiDAR tiles are scored by models fitted on the other five regions; PCA,
downsampling, the distance feature and the baseline use the training regions
only. The 76,291 non-LiDAR tiles (435 positives) are the same set as the
outer train + validation partitions.

| Region | Eval rows | Positive tiles | LightGBM AUC | Without embeddings AUC | + distance AUC | Nearest-positive AUC | LightGBM AP | + distance AP | Nearest AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| region_1 | 3492 | 188 | 0.7153 | 0.6770 | 0.7864 | 0.8596 | 0.1220 | 0.2141 | 0.2590 |
| region_2 | 9267 | 194 | 0.4472 | 0.4121 | 0.6272 | 0.7646 | 0.0187 | 0.0759 | 0.1107 |
| region_3 | 1579 | 0 | — | — | — | — | — | — | — |
| region_4 | 24721 | 50 | 0.9333 | 0.9141 | 0.9678 | 0.9662 | 0.0435 | 0.2404 | 0.3387 |
| region_5 | 32374 | 2 | 0.9924 | 0.9950 | 0.9999 | 0.9998 | 0.0063 | 0.3611 | 0.3409 |
| region_6 | 4858 | 1 | 0.3018 | 0.4476 | 0.3025 | 0.3830 | 0.0003 | 0.0003 | 0.0003 |

Only regions 1, 2 and 4 have enough positive tiles to interpret the ranking.
On region_1 and region_2 the nearest-positive baseline is clearly above every
model, and plain LightGBM is close to or below chance on region_2 (AUC 0.447).
On region_4 the distance-feature model and the baseline are effectively tied
(0.9678 vs 0.9662; 50 positives) and plain LightGBM is below them. Regions 5
and 6 have one or two positive tiles and their scores are not interpretable;
region_3 has no positive tiles and no ROC AUC is defined. Regional validation
does not support a claim that the model generalises better than proximity.
Per-region metrics are in `regional_validation.json`.

## Matched-only embedding check

Some unlabelled tiles have no verified embedding match (5,000 of the 60,547
training-partition rows, no positive tiles), so the all-rows comparison of
"with embeddings" and "without embeddings" also differs in coverage. The
matched-only experiment (`scripts/model/matched_only_validation.py`) restricts
training and evaluation to tiles with a verified match: 55,547 rows, the same
332 positive tiles.

| Variant on matched-only rows | ROC AUC | Average precision |
|---|---:|---:|
| full (13 features + 7 embedding PCs) | 0.8818 | 0.0572 |
| without_embeddings (13 features) | 0.8724 | 0.0521 |
| embeddings_only (7 PCs) | 0.6000 | 0.0085 |
| nearest-positive baseline | 0.9378 | 0.1376 |

With equal coverage the embedding PCs still add a small amount: +0.0094 ROC
AUC against 0.8818, compared with +0.0049 on all rows (0.8714 vs 0.8665).
They are better in 4 of 5 folds (fold 4: 0.9075 vs 0.9128); see the per-fold
table in `matched_only_validation.json`. The idea that the embedding gap is an
artefact of tile coverage is not supported: after restricting to matched tiles
the gap does not disappear. It remains small and far below the gap to the
nearest-positive baseline (0.9378 on the same matched rows).

The coverage indicator presented as a score (1 if the tile has a verified
embedding match, else 0) has ROC AUC 0.5415 and average precision 0.0060 on
all 60,547 training-partition rows (5,000 unmatched negatives). The bare fact
of availability has little ranking power. These are ranking metrics on
recorded-site labels, not causal attribution.

## Reproduce

```bash
python -m scripts.model.model_comparison
python -m scripts.model.buffer_validation
python -m scripts.model.buffer_validation --baseline-only
python -m scripts.model.regional_validation
python -m scripts.model.matched_only_validation
```

Each script reads `config.yaml` (section `analysis`), creates the output
directory and writes a JSON with pooled and per-fold metrics plus the
parameters of the experiment.
