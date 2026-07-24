"""Deterministic video preprocessing (ffprobe / ffmpeg only).

Allowed operations: validation, metadata, timestamps, frame/clip sampling,
resizing, encoding, thumbnails. This module performs NO detection,
classification, segmentation, tracking or visual inference of any kind —
all visual understanding comes exclusively from the VLM.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaValidationError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class VideoMetadata:
    duration_ms: int
    width: int
    height: int
    fps: float
    container: str
    video_codec: str


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaValidationError(
            "TOOLING_MISSING", f"{name} is required but was not found on PATH"
        )
    return path


def probe_video(path: str | Path) -> VideoMetadata:
    ffprobe = _require_tool("ffprobe")
    try:
        out = subprocess.run(
            [
                ffprobe, "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            capture_output=True, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired:
        raise MediaValidationError("PROBE_TIMEOUT", "ffprobe timed out reading the file")
    if out.returncode != 0:
        raise MediaValidationError(
            "UNREADABLE_MEDIA",
            f"ffprobe could not read the file: {out.stderr.decode(errors='replace')[:300]}",
        )
    try:
        data = json.loads(out.stdout)
    except json.JSONDecodeError:
        raise MediaValidationError("UNREADABLE_MEDIA", "ffprobe returned unparseable output")

    video_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise MediaValidationError("NO_VIDEO_STREAM", "the file contains no video stream")
    stream = video_streams[0]

    fmt = data.get("format", {})
    duration_s = float(fmt.get("duration") or stream.get("duration") or 0.0)
    if duration_s <= 0:
        raise MediaValidationError("INVALID_DURATION", "the video reports no duration")

    rate = stream.get("avg_frame_rate") or "0/1"
    try:
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    return VideoMetadata(
        duration_ms=int(duration_s * 1000),
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        fps=round(fps, 3),
        container=fmt.get("format_name", "unknown"),
        video_codec=stream.get("codec_name", "unknown"),
    )


def validate_video(path: str | Path, max_duration_seconds: float) -> VideoMetadata:
    meta = probe_video(path)
    if meta.duration_ms > max_duration_seconds * 1000:
        raise MediaValidationError(
            "DURATION_EXCEEDED",
            f"video is {meta.duration_ms/1000:.1f}s; the limit is {max_duration_seconds:.0f}s",
        )
    return meta


def sample_frames(
    path: str | Path,
    duration_ms: int,
    count: int,
    max_dimension: int,
) -> list[tuple[int, bytes]]:
    """Sample `count` JPEG frames at deterministic, evenly spaced timestamps.

    Returns [(timestamp_ms, jpeg_bytes), ...].
    """
    ffmpeg = _require_tool("ffmpeg")
    frames: list[tuple[int, bytes]] = []
    duration_s = duration_ms / 1000.0
    for i in range(count):
        ts = duration_s * (i + 0.5) / count
        # Bound the LONGEST edge to max_dimension while preserving aspect ratio
        # and never upscaling (force_original_aspect_ratio=decrease only shrinks).
        # A width-only cap would leave portrait videos with an oversized height.
        scale = (
            f"scale='min({max_dimension},iw)':'min({max_dimension},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
        out = subprocess.run(
            [
                ffmpeg, "-v", "error", "-ss", f"{ts:.3f}", "-i", str(path),
                "-frames:v", "1",
                "-vf", scale,
                "-f", "image2", "-c:v", "mjpeg", "pipe:1",
            ],
            capture_output=True, timeout=60, check=False,
        )
        if out.returncode != 0 or not out.stdout:
            raise MediaValidationError(
                "FRAME_EXTRACTION_FAILED",
                f"ffmpeg failed to extract a frame at {ts:.2f}s: "
                f"{out.stderr.decode(errors='replace')[:300]}",
            )
        frames.append((int(ts * 1000), out.stdout))
    return frames


def make_thumbnail(path: str | Path, duration_ms: int, max_dimension: int = 320) -> bytes:
    frames = sample_frames(path, duration_ms, count=1, max_dimension=max_dimension)
    return frames[0][1]
