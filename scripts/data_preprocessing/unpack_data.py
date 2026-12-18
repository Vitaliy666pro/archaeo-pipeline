"""
Script to unpack all .7z archives located in the `data/` directory and extract them into `data/raw/`.
Located at scripts/data_preprocessing/unpack_data.py
"""
import sys
from pathlib import Path


def validate_archive(archive: Path) -> None:
    """Fail before extraction if Git LFS has not materialized the archive."""
    with archive.open("rb") as file:
        header = file.read(128)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"{archive} is a Git LFS pointer, not a 7z archive. "
            "Run git lfs pull in the original clone and restore the archive."
        )
    if not header.startswith(b"7z\xbc\xaf\x27\x1c"):
        raise ValueError(f"{archive} is not a valid 7z archive.")


def unpack_archives(config_file: str = "config.yaml") -> None:
    """
    Read data_dir and raw_data_dir from config, unpack all .7z from data_dir to raw_data_dir.

    Args:
        config_file (str): Path to YAML config file.
    """
    import yaml

    # Load configuration
    config_path = Path(config_file)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = yaml.safe_load(config_path.read_text())

    # Directories
    data_dir = (Path.cwd() / cfg.get("data_dir", "data")).resolve()
    raw_dir = (Path.cwd() / cfg.get("raw_data_dir", "data/raw")).resolve()

    missing_hint = (
        " The source archive data/datasets.7z is not included in the public "
        "snapshot; restore it from the owner's data store (see README, "
        "'Setup and reproduction')."
    )
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}.{missing_hint}")

    # Find and unpack .7z archives
    archives = list(data_dir.glob("*.7z"))
    if not archives:
        raise FileNotFoundError(f"No .7z archives found in {data_dir}.{missing_hint}")

    for archive in archives:
        validate_archive(archive)

    import py7zr

    raw_dir.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        print(f"Extracting {archive.name} to {raw_dir}...")
        with py7zr.SevenZipFile(archive, mode="r") as z:
            z.extractall(path=raw_dir)

    print(f"All archives unpacked into {raw_dir}.")


if __name__ == '__main__':
    cfg_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    unpack_archives(cfg_file)
