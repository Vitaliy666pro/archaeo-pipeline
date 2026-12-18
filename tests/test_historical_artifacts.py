import hashlib
import json
from pathlib import Path

import pytest


def test_historical_artifacts_stay_unchanged() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "docs/historical_artifacts.json").read_text())
    if "sha256" not in manifest:
        pytest.skip("historical artifact manifest is redacted in the public snapshot")
    missing = [name for name in manifest["sha256"] if not (root / name).is_file()]
    if missing:
        pytest.skip(
            f"{len(missing)} historical artifacts are local-only and not in this snapshot"
        )
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
