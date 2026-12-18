from pathlib import Path

import pytest
import yaml

from scripts.data_preprocessing.unpack_data import unpack_archives, validate_archive


def test_rejects_lfs_pointer(tmp_path: Path) -> None:
    archive = tmp_path / "datasets.7z"
    archive.write_text("version https://git-lfs.github.com/spec/v1\nsize 100\n")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        validate_archive(archive)


def test_rejects_invalid_archive(tmp_path: Path) -> None:
    archive = tmp_path / "datasets.7z"
    archive.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="not a valid 7z archive"):
        validate_archive(archive)


def test_accepts_7z_signature(tmp_path: Path) -> None:
    archive = tmp_path / "datasets.7z"
    archive.write_bytes(b"7z\xbc\xaf\x27\x1c")
    validate_archive(archive)


def test_missing_archive_error_explains_the_public_snapshot(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"data_dir": "data", "raw_data_dir": "data/raw"})
    )
    with pytest.raises(FileNotFoundError, match="not included in the public snapshot"):
        unpack_archives("config.yaml")
