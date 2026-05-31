from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator

import cv2

from .models import CropRegion, SampledFrame


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    return sorted(path for path in input_dir.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)


def video_fps(video_path: Path) -> float:
    """Return the video FPS, falling back to 30 FPS when metadata is missing."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        return cap.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        cap.release()


def iter_frames_by_stride(video_path: Path, frame_stride: int) -> Iterator[SampledFrame]:
    """Yield frames at a fixed frame stride for the coarse scan."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(frame_stride))
    frame_index = 0
    yielded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride == 0:
                yielded += 1
                yield SampledFrame(frame_index, frame_index / fps, frame)
            frame_index += 1
    finally:
        cap.release()

    if yielded == 0:
        raise RuntimeError(f"No frames could be sampled from video: {video_path}")


def read_frame_window(video_path: Path, center_index: int, radius_frames: int, stride: int) -> list[SampledFrame]:
    """Read a short local window after one seek.

    Seeking once and reading forward is much faster than seeking for every
    frame, especially for MP4 files.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = max(0, center_index - radius_frames)
    end = center_index + radius_frames
    stride = max(1, int(stride))
    frames: list[SampledFrame] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame_index = start
        while frame_index <= end:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame_index - start) % stride == 0:
                frames.append(SampledFrame(frame_index, frame_index / fps, frame))
            frame_index += 1
    finally:
        cap.release()
    return frames


def crop_frame(frame, crop: CropRegion | None):
    """Apply a configured crop, or return a full-frame copy for automatic mode."""
    height, width = frame.shape[:2]
    if crop is None:
        return frame.copy()

    if crop.width <= 0 or crop.height <= 0:
        raise ValueError(f"Crop width and height must be positive: {crop}")
    if crop.x < 0 or crop.y < 0 or crop.x + crop.width > width or crop.y + crop.height > height:
        raise ValueError(f"Crop {crop} is outside frame bounds {width}x{height}")
    return frame[crop.y : crop.y + crop.height, crop.x : crop.x + crop.width].copy()
