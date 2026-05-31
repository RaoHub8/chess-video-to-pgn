from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CropRegion:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CropRegion":
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclass(frozen=True)
class VideoConfig:
    crop: CropRegion | None = None
    white_bottom: bool = True
    sample_interval_seconds: float = 0.75
    coarse_frame_stride: int | None = None
    refine_frame_stride: int = 3
    refine_window_seconds: float = 1.25
    repair_window_seconds: float = 2.0
    max_repair_splits: int = 8
    stable_frames_required: int = 2
    change_threshold: float = 8.0
    threshold_multipliers: tuple[float, ...] = (2.5, 3.0, 3.5, 4.0)
    auto_localization_output_size: int = 720
    auto_localization_min_confidence: float = 0.45
    stable_grid: bool = True
    min_changed_squares: int = 2
    confidence_margin: float = 8.0
    min_move_score: float = 6.0
    debug_sample_stride: int = 20


@dataclass(frozen=True)
class AppConfig:
    defaults: VideoConfig
    videos: dict[str, VideoConfig]


@dataclass(frozen=True)
class BoardGrid:
    x: int
    y: int
    size: int
    white_bottom: bool = True

    @property
    def square_size(self) -> float:
        return self.size / 8.0


@dataclass(frozen=True)
class BoardExtractionState:
    mode: str
    confidence: float
    grid: BoardGrid | None = None
    transform: Any | None = None
    output_size: int = 720
    reason: str = ""
    debug_image: Any | None = None
    original_frame: Any | None = None
    candidate_debug_image: Any | None = None
    rectified_debug_image: Any | None = None


@dataclass(frozen=True)
class BoardLocalization:
    board_img: Any
    confidence: float
    corners: Any | None = None
    transform: Any | None = None
    annotated_frame: Any | None = None
    candidate_frame: Any | None = None
    candidate_scores: tuple[tuple[float, Any], ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_seconds: float
    frame: Any


@dataclass(frozen=True)
class BoardSample:
    sample_index: int
    frame_index: int
    timestamp_seconds: float
    board_img: Any


@dataclass(frozen=True)
class Transition:
    start: BoardSample
    end: BoardSample
    pass_name: str
    stable_count: int = 0


@dataclass(frozen=True)
class MoveDecision:
    status: str
    message: str
    move_uci: str | None = None
    san: str | None = None
    score: float | None = None
    margin: float | None = None
    changed_squares: tuple[str, ...] = ()
    candidate_squares: tuple[str, ...] = ()
    candidate_moves: tuple[str, ...] = ()
    pass_name: str = "pass3"
    rejection_reason: str | None = None
    repaired: bool = False


@dataclass(frozen=True)
class OutputPaths:
    output_dir: Path
    debug_dir: Path
    crops_dir: Path
    annotated_dir: Path
    logs_dir: Path
    localization_dir: Path
