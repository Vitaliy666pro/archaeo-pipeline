"""Unit checks for the DeepSeek vision prompt and image triplet lookup."""

from scripts.verification.vision_verification import (
    build_messages,
    find_triplet,
    image_date,
)


def test_find_triplet_and_build_messages(tmp_path) -> None:
    tile_dir = tmp_path / "TILE_A"
    tile_dir.mkdir()
    (tile_dir / "TILE_A_lidar_hillshade.jpg").write_bytes(b"lidar")
    (tile_dir / "TILE_A_S1_2025-05-01.jpg").write_bytes(b"s1")
    (tile_dir / "TILE_A_S2_2025-05-01.jpg").write_bytes(b"s2")

    paths = find_triplet(tile_dir)
    assert paths is not None
    assert image_date(paths) == "2025-05-01"
    messages = build_messages(paths, "prompt")
    content = messages[0]["content"]
    assert content[0] == {"type": "text", "text": "prompt"}
    assert len(content) == 4
    assert all(part["image_url"]["url"].startswith("data:image/jpeg;base64,")
               for part in content[1:])


def test_find_triplet_returns_none_when_images_missing(tmp_path) -> None:
    tile_dir = tmp_path / "TILE_B"
    tile_dir.mkdir()
    (tile_dir / "TILE_B_some.jpg").write_bytes(b"x")
    assert find_triplet(tile_dir) is None
