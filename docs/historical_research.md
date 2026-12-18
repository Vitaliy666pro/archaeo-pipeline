# Historical research record (June 2025)

Source snapshot: `4cd31a7e6e60a939c35719de09eb17a8cb483fcd`.

The notebooks and saved outputs in `results/` are a historical competition
experiment, not results from the corrected pipeline. In the owner's private
working tree their SHA-256 checksums are recorded in `historical_artifacts.json`;
the public snapshot replaces that manifest with the number of checked
historical artifacts only, because the historical candidate filenames contain
LiDAR tile names that join to the source inventory and recover locations.
New runs must use a separate directory under `results/runs/`. Do not overwrite
or silently regenerate the historical artifacts.

## Saved model evaluation

Source: `notebooks/stg_2_0_train_model.ipynb`, code cell 3, saved outputs.
No model was retrained during this audit.

| Metric | Historical value |
|---|---:|
| Fold 1 ROC AUC | 0.6696 |
| Fold 2 ROC AUC | 0.8335 |
| Fold 3 ROC AUC | 0.5565 |
| Fold 4 ROC AUC | 0.5594 |
| Fold 5 ROC AUC | 0.5930 |
| Mean fold ROC AUC | 0.6424 |
| Pooled out-of-fold ROC AUC | 0.7185 |
| Random validation ROC AUC | 0.9327 |
| LiDAR-covered test ROC AUC | 0.8684 |

The historical implementation fits PCA before splitting data. The random
validation split is row-based, while preprocessing produces repeated tile IDs.
Labels denote recorded archaeological sites, not verified presence or absence.
These metrics cannot establish performance in unseen areas. The saved model
also differs from the notebook in at least one LightGBM training parameter.

## Candidate artifacts

| Historical artifact | Saved observation |
|---|---|
| candidates_top500.csv | 500 rows, 200 unique tiles, 295 exact duplicate rows |
| short_list.csv | 316 tile–LiDAR pairs, 19 unique coarse tiles |
| predicted/vision_verification.csv | 24 image sets, 5 YES and 19 NO responses |

The vision responses are model-generated hypotheses, not archaeological
confirmation. Known-site overlap, incomplete labels, differing image footprints,
and missing expert validation limit their interpretation.

## Data availability and publication

The checked-out `data/datasets.7z` is a Git LFS pointer to a 278,595,647-byte
archive; the actual archive was not available at audit time. External datasets,
geospatial dependencies, and API access are required for reproduction.
The historical data catalogue is `datasets_metadata.json`. Its source and
license entries must be verified before redistributing any raw data or imagery;
competition participation does not imply redistribution rights. Exact candidate
locations should not be released before archaeological sensitivity and
redistribution review. Do not copy the existing private Git history to a new
public repository: prior notebook outputs contained a credential.

## Next experiment

Measure the corrected pipeline separately with unique tile IDs, independent
spatial evaluation, fit-only-on-training PCA, explicit coordinate-system and
raster checks, and independently reviewed candidate imagery where available.
Record the code version, data versions, splits, parameters, and per-fold metrics
before comparing to these historical values.
