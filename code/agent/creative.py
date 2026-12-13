"""Cached extraction of concrete creative details from copy and available media."""

from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import llm
from .tools import inspect_creative


def _video_frames(video_path: Path) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return []
    digest = hashlib.sha256(video_path.read_bytes()).hexdigest()[:20]
    frame_dir = Path(__file__).resolve().parents[1] / ".cache" / "frames" / digest
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[Path] = []
    for index, timestamp in enumerate((0, 3, 6)):
        output = frame_dir / f"frame-{index}.jpg"
        if output.is_file():
            frame_paths.append(output)
            continue
        result = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-ss", str(timestamp), "-i", str(video_path), "-frames:v", "1", str(output)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and output.is_file():
            frame_paths.append(output)
    return frame_paths


def inspect_ad(ad_id: str, use_vlm: bool = True) -> dict[str, Any]:
    creative = json.loads(inspect_creative(ad_id))
    result: dict[str, Any] = {
        "source_id": creative["source_id"],
        "ad_id": ad_id,
        "ad_copy": creative["ad_copy"],
        "cta": creative["cta"],
        "media_path": creative["media_path"],
        "media_exists": creative["media_exists"],
        "visual_inspection": None,
    }
    if not use_vlm or not creative["media_exists"]:
        return result
    media_path = Path(creative["media_path"])
    full_path = Path(__file__).resolve().parents[2] / "dataset" / media_path
    suffix = full_path.suffix.lower()
    image_paths = [full_path] if suffix in {".jpg", ".jpeg", ".png"} else _video_frames(full_path) if suffix in {".mp4", ".mov"} else []
    if not image_paths:
        result["visual_inspection"] = {"status": "unavailable", "reason": "No supported frame extractor is available."}
        return result
    offsets = ", ".join(f"{second:02d}s" for second in (0, 3, 6)) if suffix in {".mp4", ".mov"} else "the original image"
    prompt = (
        f"Inspect the supplied media ({offsets}, in order). Return JSON with keys "
        "headline, offer, cta, opening_scene, on_screen_text, timestamped_moments, image_details. "
        "Use exact visible text where legible; use null rather than guessing. For video, timestamps are "
        "the supplied frame offsets from the original start. Do not infer performance or claim causality."
    )
    extracted = llm.complete_json(
        "You are a careful visual evidence extractor. Report only details directly visible in the media.",
        prompt,
        vision=True,
        image_paths=image_paths,
        max_tokens=700,
    )
    result["visual_inspection"] = {"status": "inspected", **extracted}
    return result
