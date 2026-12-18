"""Download the Kaggle dataset revisions recorded by the historical notebook."""

import logging
import shutil
from pathlib import Path

import kagglehub

log = logging.getLogger(__name__)

RAW_DATASETS_DIR = Path("data/raw/datasets")

# Versions recorded in notebooks/stg_0_3_get_external_datasets.ipynb.
KAGGLE_DATASETS = {
    "fnands/nasa-amazon-lidar-2008-2018": 2,
    "fnands/major-tom-core-s2l1c-ssl4eo-amazonia-embeddings": 1,
    "ceeluna/hydrorivers-dataset": 1,
    "ceeluna/gedi-cluster0-2019-2021": 1,
}


def download_dataset(dataset_id: str, version: int, root: Path) -> None:
    """Copy one versioned dataset without modifying the KaggleHub cache."""
    handle = f"{dataset_id}/versions/{version}"
    destination = root / dataset_id.split("/")[-1]
    marker = destination / ".dataset_version"
    if marker.is_file() and marker.read_text().strip() == handle:
        log.info("Using existing dataset %s", handle)
        return
    if destination.exists():
        raise FileExistsError(
            f"Unverified dataset directory {destination}; move it aside or verify its version."
        )
    source = Path(kagglehub.dataset_download(handle))
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset download not found for {handle}")
    shutil.copytree(source, destination)
    marker.write_text(handle + "\n")
    log.info("Downloaded %s to %s", handle, destination)


def download_all_kaggle_datasets(include_imagery: bool = True) -> None:
    """The model needs the river dataset and embeddings; images are optional."""
    RAW_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    for dataset_id, version in KAGGLE_DATASETS.items():
        if not include_imagery and dataset_id in {
            "fnands/nasa-amazon-lidar-2008-2018", "ceeluna/gedi-cluster0-2019-2021"
        }:
            continue
        download_dataset(dataset_id, version, RAW_DATASETS_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_all_kaggle_datasets()
