from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import chess

from .grid import square_to_cell
from .models import MoveDecision, OutputPaths


def prepare_output_paths(output_dir: Path, debug_dir: Path, video_stem: str) -> OutputPaths:
    paths = OutputPaths(
        output_dir=output_dir,
        debug_dir=debug_dir / video_stem,
        crops_dir=debug_dir / video_stem / "crops",
        annotated_dir=debug_dir / video_stem / "annotated",
        logs_dir=debug_dir / video_stem / "logs",
        localization_dir=debug_dir / video_stem / "localization",
    )
    for path in [paths.output_dir, paths.debug_dir, paths.crops_dir, paths.annotated_dir, paths.logs_dir, paths.localization_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_crop(path: Path, image) -> None:
    cv2.imwrite(str(path), image)


def save_annotated(path: Path, board_img, decision: MoveDecision, white_bottom: bool) -> None:
    annotated = board_img.copy()
    h, w = annotated.shape[:2]
    sq_h = h / 8.0
    sq_w = w / 8.0
    color = (0, 255, 0) if decision.status == "accepted" else (0, 165, 255)

    for square_name in decision.changed_squares:
        square = chess.parse_square(square_name)
        row, col = square_to_cell(square, white_bottom)
        x0, y0 = int(col * sq_w), int(row * sq_h)
        x1, y1 = int((col + 1) * sq_w), int((row + 1) * sq_h)
        cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)

    label = f"{decision.status}: {decision.san or decision.move_uci or ''}"
    cv2.putText(annotated, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), annotated)


class MoveLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.handle,
            fieldnames=[
                "sample_index",
                "frame_index",
                "timestamp_seconds",
                "status",
                "san",
                "uci",
                "score",
                "margin",
                "changed_squares",
                "candidate_squares",
                "candidate_moves",
                "pass_name",
                "repaired",
                "rejection_reason",
                "message",
            ],
        )
        self.writer.writeheader()

    def write(self, sample_index: int, frame_index: int, timestamp_seconds: float, decision: MoveDecision) -> None:
        self.writer.writerow(
            {
                "sample_index": sample_index,
                "frame_index": frame_index,
                "timestamp_seconds": f"{timestamp_seconds:.3f}",
                "status": decision.status,
                "san": decision.san or "",
                "uci": decision.move_uci or "",
                "score": "" if decision.score is None else f"{decision.score:.3f}",
                "margin": "" if decision.margin is None else f"{decision.margin:.3f}",
                "changed_squares": " ".join(decision.changed_squares),
                "candidate_squares": " ".join(decision.candidate_squares),
                "candidate_moves": " ".join(decision.candidate_moves),
                "pass_name": decision.pass_name,
                "repaired": str(decision.repaired).lower(),
                "rejection_reason": decision.rejection_reason or "",
                "message": decision.message,
            }
        )
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class UnresolvedLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict[str, object]] = []

    def add(self, sample_index: int, frame_index: int, timestamp_seconds: float, decision: MoveDecision) -> None:
        self.records.append(
            {
                "sample_index": sample_index,
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                "status": decision.status,
                "changed_squares": list(decision.changed_squares),
                "candidate_squares": list(decision.candidate_squares),
                "candidate_moves": list(decision.candidate_moves),
                "score": decision.score,
                "margin": decision.margin,
                "pass_name": decision.pass_name,
                "repaired": decision.repaired,
                "rejection_reason": decision.rejection_reason,
                "message": decision.message,
            }
        )

    def write(self) -> None:
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(self.records, handle, indent=2)


def write_summary(paths: OutputPaths, summary: dict[str, object]) -> None:
    json_path = paths.logs_dir / "summary.json"
    csv_path = paths.logs_dir / "summary.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
