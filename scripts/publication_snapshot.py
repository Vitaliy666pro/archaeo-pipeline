"""Build and audit a sanitized snapshot for a public repository.

The working tree contains local data, exact candidate coordinates, candidate
imagery and historical notebooks with saved outputs. None of that is copied:
the snapshot is built from an explicit code/docs/tests/configuration allowlist.
The old ``.git`` directory is not copied either (its history contains a
credential); create a fresh history in the snapshot directory.

Usage::

    python -m scripts.publication_snapshot /path/to/new/snapshot
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

PUBLIC_FILES = (
    "README.md",
    "LICENSE",
    "config.yaml",
    "main.py",
    "environment.yml",
    "Dockerfile",
    "docker-compose.yml",
    "Makefile",
    ".gitignore",
    ".dockerignore",
    ".env.example",
    ".gitattributes",
    "datasets_metadata.json",
)
PUBLIC_DIRS = (".github", "docs", "scripts", "tests")

# Paths that must never appear in a public snapshot.
SENSITIVE_PATTERNS = (
    re.compile(r"^data/"),
    re.compile(r"^results/"),
    re.compile(r"^notebooks/"),
    re.compile(r"^mlruns/"),
    re.compile(r"^mlflow\.db"),
    re.compile(r"(^|/)\.env$"),
    re.compile(r"(^|/)refactor\.patch$"),
)

SECRET_PATTERNS = {
    "openai-like key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    "aws access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "google api key": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
TEXT_SUFFIXES = {
    ".py", ".md", ".yml", ".yaml", ".toml", ".cfg", ".txt", ".json",
    ".csv", ".tsv", ".html", ".ipynb", ".sh", ".example", ".gitignore",
    ".dockerignore", ".gitattributes",
}
SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}


def _iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not (set(path.parts) & SKIP_DIR_NAMES):
            yield path


def build_snapshot(source: Path, destination: Path) -> Path:
    """Copy only the public allowlist into an empty/new destination."""
    source, destination = Path(source), Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Snapshot destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC_FILES:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(path)
        shutil.copy2(path, destination / name)
    for name in PUBLIC_DIRS:
        shutil.copytree(
            source / name,
            destination / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
    redact_historical_manifest(destination)
    return destination


HISTORICAL_MANIFEST = "docs/historical_artifacts.json"


def redact_historical_manifest(snapshot: Path) -> None:
    """Replace the detailed manifest by its count in a public snapshot.

    The private manifest lists historical candidate filenames whose LiDAR tile
    names can be joined to the source inventory and recover locations. The
    public snapshot keeps only the number of checked historical artifacts.
    """
    path = Path(snapshot) / HISTORICAL_MANIFEST
    if not path.is_file():
        return
    manifest = json.loads(path.read_text())
    count = (
        len(manifest["sha256"])
        if "sha256" in manifest
        else int(manifest.get("artifact_count", 0))
    )
    summary = {
        "redacted": True,
        "source_commit": manifest.get("source_commit"),
        "artifact_count": count,
        "note": (
            "The detailed path and SHA-256 manifest is kept in the private "
            "repository only: historical candidate filenames contain LiDAR "
            "tile names that can be joined to the source inventory to recover "
            "locations."
        ),
    }
    path.write_text(json.dumps(summary, indent=2) + "\n")


def audit_snapshot(snapshot: Path) -> dict:
    """Return credential hits and sensitive paths found in a snapshot."""
    snapshot = Path(snapshot)
    secret_hits = []
    sensitive_paths = []
    for path in _iter_files(snapshot):
        relative = path.relative_to(snapshot).as_posix()
        if any(pattern.search(relative) for pattern in SENSITIVE_PATTERNS):
            sensitive_paths.append(relative)
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            ".gitignore", ".dockerignore", ".gitattributes", ".env.example"
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                secret_hits.append(
                    {"file": relative, "kind": name, "offset": match.start()}
                )
    return {
        "ok": not secret_hits and not sensitive_paths,
        "secret_hits": secret_hits,
        "sensitive_paths": sensitive_paths,
        "files": sum(1 for _ in _iter_files(snapshot)),
    }


def main(destination: str, source: str = ".") -> int:
    snapshot = build_snapshot(Path(source), Path(destination))
    report = audit_snapshot(snapshot)
    print(
        f"snapshot: {snapshot} files={report['files']} "
        f"secret_hits={len(report['secret_hits'])} "
        f"sensitive_paths={len(report['sensitive_paths'])}"
    )
    for hit in report["secret_hits"]:
        # Do not print the matched credential value.
        print(f"  SECRET {hit['kind']} in {hit['file']}")
    for path in report["sensitive_paths"]:
        print(f"  SENSITIVE PATH {path}")
    if not report["ok"]:
        return 1
    print("Next: cd", snapshot, "&& git init && git add . && git commit -m 'Initial public snapshot'")
    print("Create a fresh Git history there; do not copy the old .git history.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    parser.add_argument("--source", default=".")
    args = parser.parse_args()
    raise SystemExit(main(args.destination, args.source))
