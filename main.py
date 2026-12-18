"""Run the revised archaeo pipeline from the repository root."""

import argparse
import logging
from pathlib import Path

import yaml

from scripts.data_preprocessing.unpack_data import unpack_archives

log = logging.getLogger(__name__)


def main(skip_imagery: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path("config.yaml").read_text())
    output_dir = Path(config["results_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Existing results in {output_dir}; choose a new results_dir.")

    log.info("Unpacking raw data archives")
    unpack_archives()

    # Preflight the input archive before importing heavy geospatial dependencies.
    from scripts.data_preprocessing.combine_datasets import process_datasets
    from scripts.data_preprocessing.download_external_datasets import (
        download_all_kaggle_datasets,
    )
    from scripts.feature_engine.cut_roads import cut_roads
    from scripts.feature_engine.get_emb_pca import get_tile_embeddings
    from scripts.feature_engine.get_rivers_and_mountains import get_rivers_and_mountains
    from scripts.feature_engine.get_soil_features import get_soil_features
    from scripts.feature_engine.get_tiles_with_regions_and_sites import (
        get_tiles_with_reg_and_sites,
    )
    from scripts.model.train_model import run_model

    stages = [
        ("Combining known-site datasets", process_datasets),
        ("Downloading external datasets", lambda: download_all_kaggle_datasets(not skip_imagery)),
        ("Building and labelling tiles", get_tiles_with_reg_and_sites),
        ("Adding hydrology and terrain features", get_rivers_and_mountains),
        ("Adding soil features", get_soil_features),
        ("Matching satellite embeddings", get_tile_embeddings),
        ("Filtering modern roads", cut_roads),
        ("Training and evaluating LightGBM", run_model),
    ]
    for description, stage in stages:
        log.info("%s", description)
        stage()
    if not skip_imagery:
        from scripts.verification.download_predicted_s1_s2 import retrieve_tiles

        log.info("Retrieving LiDAR and satellite imagery")
        retrieve_tiles()
    log.info("Pipeline complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-imagery", action="store_true", help="Stop after model evaluation.")
    main(skip_imagery=parser.parse_args().skip_imagery)
