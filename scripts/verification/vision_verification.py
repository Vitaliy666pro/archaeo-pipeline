"""Send candidate image triplets to a vision-capable chat model.

The default provider is DeepSeek (``deepseek-flash``, which accepts image
inputs). The original GPT-4.1 notebook is kept as the historical record.
"""

import argparse
import base64
import csv
import os
import time
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-flash"
FIELDS = [
    "tile", "model", "vision_verification", "reasoning_content",
    "response_id", "finish_reason", "prompt_tokens", "completion_tokens",
]

PROMPT = """You are an expert in verifying archaeological features via remote sensing. Below are three images of the same nominal area. They are not pixel-registered: the LiDAR hillshade can cover a different extent from the satellite crops, and the acquisition dates differ (Sentinel filename date: {date}; this is the configured search cutoff, not necessarily the scene date).

1) LiDAR hillshade composite (two sun angles + edge gradient)
2) Sentinel-1 SAR (VV)
3) Sentinel-2 true-color

Previously an ML model flagged this tile as an archaeological site. Your task is to verify **only what is visible**, without speculation.

Answer format:
[YES] if you clearly see a man-made earth structure (enclosure, mound, ditch, geoglyph) that:
 • has closed or linear geometry,
 • appears at leat in two images,
 • cannot be explained by roads, fields or natural erosion.

[NO] otherwise.

After the tag, include:
1) **Observation**: describe 1–2 concrete patterns seen in each image.
2) **Reasoning**: explain why these features exclude modern/natural causes.
3) **Uncertainty**: if any image is too noisy, note "Uncertain on [S1/S2] due to …" and default to NO.

If you lack direct access to the image, state this fact instead of guessing.
"""


def find_triplet(tile_dir: Path) -> Optional[tuple[Path, Path, Path]]:
    """Find LiDAR hillshade, Sentinel-1 and Sentinel-2 JPGs for one tile."""
    name = tile_dir.name
    lidar = tile_dir / f"{name}_lidar_hillshade.jpg"
    if not lidar.exists():
        lidar = tile_dir / f"{name}_lidar_hillshade_contrast.jpg"
    s1 = sorted(tile_dir.glob(f"{name}_S1_*.jpg"))
    s2 = sorted(tile_dir.glob(f"{name}_S2_*.jpg"))
    if not lidar.exists() or not s1 or not s2:
        return None
    return lidar, s1[0], s2[0]


def image_date(paths: tuple[Path, Path, Path]) -> str:
    """Read the date suffix in the Sentinel filename (the configured search cutoff)."""
    suffix = paths[1].stem.split("_S1_", 1)[-1]
    return suffix or "unknown"


def build_messages(paths: tuple[Path, Path, Path], prompt: str) -> list[dict]:
    """Build the multimodal chat message with three inline JPEG images."""
    content = [{"type": "text", "text": prompt}]
    for path in paths:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
        })
    return [{"role": "user", "content": content}]


def describe_triplet(paths, prompt, api_key, model=DEFAULT_MODEL, retries=3):
    """Call DeepSeek Chat Completions with three images; return the response fields."""
    payload = {
        "model": model,
        "messages": build_messages(paths, prompt),
        "temperature": 0,
        "max_tokens": 4000,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=300)
            if response.status_code == 429 or response.status_code >= 500:
                raise RuntimeError(f"HTTP {response.status_code}")
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            usage = data.get("usage") or {}
            return {
                "vision_verification": message.get("content") or "",
                "reasoning_content": message.get("reasoning_content") or "",
                "response_id": data.get("id", ""),
                "finish_reason": choice.get("finish_reason", ""),
                "prompt_tokens": usage.get("prompt_tokens", ""),
                "completion_tokens": usage.get("completion_tokens", ""),
            }
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == retries - 1:
                raise
            print(f"retry {attempt + 1}: {type(exc).__name__} after {exc}")
            time.sleep(5)
    raise RuntimeError("Vision API request failed")


def run(predicted_dir: Path, output_csv: Path, model: str, tile_names=None):
    """Verify selected tile folders and write one row per tile."""
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set in .env")
    tile_dirs = sorted(p for p in predicted_dir.iterdir() if p.is_dir())
    if tile_names:
        tile_dirs = [p for p in tile_dirs if p.name in set(tile_names)]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for tile_dir in tile_dirs:
        paths = find_triplet(tile_dir)
        if paths is None:
            print(f"[skip] {tile_dir.name}: no LiDAR/S1/S2 JPG triplet")
            continue
        prompt = PROMPT.format(date=image_date(paths))
        result = describe_triplet(paths, prompt, api_key, model=model)
        row = {"tile": tile_dir.name, "model": model, **result}
        rows.append(row)
        print(f"[{tile_dir.name}] {result['vision_verification'][:80]!r}")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicted-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tiles", nargs="*")
    args = parser.parse_args()
    run(args.predicted_dir, args.output, args.model, args.tiles)


if __name__ == "__main__":
    main()
