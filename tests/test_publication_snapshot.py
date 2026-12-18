"""The public snapshot must exclude local and location-sensitive data."""

import json
import re
from pathlib import Path

from scripts.publication_snapshot import audit_snapshot, build_snapshot


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _source_tree(root: Path) -> None:
    for name in (
        "README.md", "LICENSE", "config.yaml", "main.py", "environment.yml", "Dockerfile",
        "docker-compose.yml", "Makefile", ".gitignore", ".dockerignore",
        ".env.example", ".gitattributes", "datasets_metadata.json",
    ):
        _write(root / name)
    _write(root / "scripts" / "a.py", "print('ok')\n")
    _write(root / "docs" / "note.md", "safe doc\n")
    _write(root / "tests" / "test_a.py", "def test_a(): pass\n")
    _write(root / ".github" / "workflows" / "checks.yml", "name: checks\n")
    # Local, sensitive material that must not be copied.
    _write(root / "results" / "candidates_top500.csv", "tile_id,lon,lat\n1,-67.69,-9.76\n")
    _write(root / "data" / "raw.txt", "local data\n")
    _write(root / "notebooks" / "saved.ipynb", '{"cells": []}')
    fake_key = "sk-" + "this-is-not-a-real-key" + "123456"
    _write(root / ".env", f"OPENAI_API_KEY={fake_key}\n")


def test_snapshot_excludes_sensitive_and_local_material(tmp_path) -> None:
    source = tmp_path / "source"
    _source_tree(source)
    snapshot = build_snapshot(source, tmp_path / "public")
    assert (snapshot / "README.md").is_file()
    assert (snapshot / "scripts" / "a.py").is_file()
    assert not (snapshot / "results").exists()
    assert not (snapshot / "data").exists()
    assert not (snapshot / "notebooks").exists()
    assert not (snapshot / ".env").exists()
    report = audit_snapshot(snapshot)
    assert report["ok"], report


def test_audit_flags_a_secret_in_a_copied_file(tmp_path) -> None:
    source = tmp_path / "source"
    _source_tree(source)
    fake_key = "sk-" + "abcdefghijklmnopqrstuvwxyz" + "123456"
    _write(source / "docs" / "leak.md", f"key: {fake_key}\n")
    snapshot = build_snapshot(source, tmp_path / "public")
    report = audit_snapshot(snapshot)
    assert not report["ok"]
    assert report["secret_hits"]
    assert report["secret_hits"][0]["file"] == "docs/leak.md"


def test_snapshot_refuses_a_non_empty_destination(tmp_path) -> None:
    source = tmp_path / "source"
    _source_tree(source)
    destination = tmp_path / "public"
    destination.mkdir()
    (destination / "occupied").write_text("x")
    try:
        build_snapshot(source, destination)
    except FileExistsError:
        pass
    else:
        raise AssertionError("expected FileExistsError")


def test_real_repository_snapshot_passes_the_audit(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    private_manifest = (root / "docs/historical_artifacts.json").read_text()
    snapshot = build_snapshot(root, tmp_path / "public")
    report = audit_snapshot(snapshot)
    assert report["ok"], report
    assert not (snapshot / "results").exists()
    assert (snapshot / "LICENSE").is_file()
    results = snapshot / "docs/results/spatial_bins12"
    for name in (
        "evaluation.json",
        "model_comparison.json",
        "buffer_validation.json",
        "regional_validation.json",
        "matched_only_validation.json",
        "validation_robustness.json",
    ):
        assert (results / name).is_file(), name
    public_manifest = (snapshot / "docs/historical_artifacts.json").read_text()
    private_data = json.loads(private_manifest)
    public_data = json.loads(public_manifest)
    assert public_data["redacted"] is True
    assert "sha256" not in public_data
    assert not re.search(r"[A-Z]{3}_A\d+_\d{4}_(?:LAS|laz)_\d+", public_manifest)
    if "sha256" in private_data:
        assert public_manifest != private_manifest
        assert public_data["artifact_count"] == len(private_data["sha256"])
