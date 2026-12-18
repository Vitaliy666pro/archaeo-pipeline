"""Small integration test for the actual LightGBM/PCA training functions."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("geopandas")
pytest.importorskip("lightgbm")

from scripts.model.train_model import (
    BASE_FEATURES,
    spatial_cross_validation,
    train_final_model,
)
from scripts.model.validation import model_features


def test_run_fold_training_and_final_model_on_tiny_dataset() -> None:
    rng = np.random.default_rng(42)
    embeddings = pd.DataFrame(rng.normal(size=(144, 8)))
    frame = pd.DataFrame(
        rng.normal(size=(144, len(BASE_FEATURES))),
        columns=BASE_FEATURES,
    )
    frame["match_id"] = embeddings.index
    frame["tile_id"] = np.arange(len(frame))
    frame["has_geoglyph"] = np.tile([0, 1], 72)
    frame["spatial_group"] = np.repeat(np.arange(12), 12)

    train, val = frame.iloc[:120], frame.iloc[120:]
    evaluation = spatial_cross_validation(train, embeddings)
    assert len(evaluation["folds"]) == 5
    assert evaluation["oof"]["rows"] == len(train)

    model, pca = train_final_model(train, val, embeddings)
    scores = model.predict_proba(model_features(val, BASE_FEATURES, embeddings, pca))
    assert pca.n_samples_ == len(train)
    assert scores.shape == (len(val), 2)
    assert np.isfinite(scores).all()


def test_model_run_with_compact_sidecar(tmp_path, monkeypatch) -> None:
    import json

    import geopandas as gpd
    import joblib
    import yaml
    from shapely.geometry import box

    from scripts.model.train_model import run_model

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    processed, raw, results = [tmp_path / name for name in ("processed", "raw", "results")]
    processed.mkdir()
    (raw / "datasets").mkdir(parents=True)
    n = 144
    embeddings = pd.DataFrame(rng.normal(size=(24, 8)), columns=[f"emb_{i}" for i in range(8)])
    embeddings.index.name = "match_id"
    embeddings.to_parquet(processed / "matched_embeddings.parquet")
    frame = pd.DataFrame(rng.normal(size=(n, len(BASE_FEATURES))), columns=BASE_FEATURES)
    frame["tile_id"] = np.arange(n)
    frame["match_id"] = np.arange(n) % len(embeddings)
    frame["n_geoglyphs"] = np.arange(n) % 2
    frame["has_geoglyph"] = frame["n_geoglyphs"].astype(bool)
    geometry = [box(-60 + i * .1, -8 + j * .1, -59.99 + i * .1, -7.99 + j * .1)
                for i in range(12) for j in range(12)]
    tiles = gpd.GeoDataFrame(frame, geometry=geometry, crs=4326).to_crs(3857)
    tiles.to_pickle(processed / "all_tiles_without_roads.pkl")
    pd.DataFrame({"filename": ["test.tif"], "min_lon": [-59.01], "max_lon": [-58.8],
                  "min_lat": [-8.1], "max_lat": [-6.8]}).to_csv(
        raw / "datasets/cms_brazil_lidar_tile_inventory.csv", index=False
    )
    config = tmp_path / "config.yaml"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    config.write_text(yaml.safe_dump({"raw_data_dir": str(raw), "processed_data_dir": str(processed),
                                      "results_dir": str(results), "metric_crs": "EPSG:3857",
                                      "mlflow": {"enabled": True, "tracking_uri": tracking_uri,
                                                 "experiment_name": "archaeo-test"}}))
    run_model(str(config))
    evaluation = json.loads((results / "evaluation.json").read_text())
    assert len(evaluation["folds"]) == 5
    assert evaluation["oof"]["rows"] + evaluation["validation"]["rows"] + evaluation["test"]["rows"] == n
    assert evaluation["test"]["rows"] == 24
    assert (results / "lightgbm_model.txt").is_file()
    pca = joblib.load(results / "embedding_pca.pkl")
    assert pca.n_samples_ == evaluation["oof"]["rows"]

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("archaeo-test")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.params["label_policy"] == "legacy"
    assert runs[0].data.metrics["validation_roc_auc"] == pytest.approx(
        evaluation["validation"]["roc_auc"]
    )
    assert runs[0].data.metrics["coverage_tiles"] == evaluation["embedding_coverage"]["tiles"]
    artifacts = client.list_artifacts(runs[0].info.run_id, "results")
    assert {"evaluation.json", "lightgbm_model.txt"} <= {
        artifact.path.rsplit("/", 1)[-1] for artifact in artifacts
    }
