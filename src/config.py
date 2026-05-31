from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import AppConfig, CropRegion, VideoConfig


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _video_config_from_dict(data: dict[str, Any]) -> VideoConfig:
    crop_data = data.get("crop")
    crop = CropRegion.from_dict(crop_data) if crop_data else None
    multipliers = data.get("threshold_multipliers", (2.5, 3.0, 3.5, 4.0))
    return VideoConfig(
        crop=crop,
        white_bottom=bool(data.get("white_bottom", True)),
        sample_interval_seconds=float(data.get("sample_interval_seconds", 0.75)),
        coarse_frame_stride=None if data.get("coarse_frame_stride") is None else int(data["coarse_frame_stride"]),
        refine_frame_stride=int(data.get("refine_frame_stride", 3)),
        refine_window_seconds=float(data.get("refine_window_seconds", 1.25)),
        repair_window_seconds=float(data.get("repair_window_seconds", 2.0)),
        max_repair_splits=int(data.get("max_repair_splits", 8)),
        stable_frames_required=int(data.get("stable_frames_required", 2)),
        change_threshold=float(data.get("change_threshold", 8.0)),
        threshold_multipliers=tuple(float(value) for value in multipliers),
        auto_localization_output_size=int(data.get("auto_localization_output_size", 720)),
        auto_localization_min_confidence=float(data.get("auto_localization_min_confidence", 0.45)),
        stable_grid=bool(data.get("stable_grid", True)),
        min_changed_squares=int(data.get("min_changed_squares", 2)),
        confidence_margin=float(data.get("confidence_margin", 8.0)),
        min_move_score=float(data.get("min_move_score", 6.0)),
        debug_sample_stride=int(data.get("debug_sample_stride", 20)),
    )


def load_config(path: Path | None) -> AppConfig:
    default_dict = asdict(VideoConfig())
    if path is None:
        return AppConfig(defaults=_video_config_from_dict(default_dict), videos={})

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    defaults_raw = _merge_dicts(default_dict, raw.get("defaults", {}))
    defaults = _video_config_from_dict(defaults_raw)
    videos: dict[str, VideoConfig] = {}
    for video_name, override in raw.get("videos", {}).items():
        videos[video_name] = _video_config_from_dict(_merge_dicts(defaults_raw, override))
    return AppConfig(defaults=defaults, videos=videos)


def config_for_video(app_config: AppConfig, video_path: Path) -> VideoConfig:
    return app_config.videos.get(video_path.name, app_config.defaults)
