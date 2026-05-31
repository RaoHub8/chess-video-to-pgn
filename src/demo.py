from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

import chess.pgn
import cv2
import numpy as np

from .config import config_for_video, load_config
from .grid import detect_board_grid, extract_board
from .localization import localize_board
from .video import crop_frame, list_videos


def _first_frame(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read first frame from {video_path}")
        return frame
    finally:
        cap.release()


def _fit_image(image, size: tuple[int, int]):
    width, height = size
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _text_panel(title: str, body: str, size: tuple[int, int] = (640, 360)) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 248, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (210, 210, 210), 1)
    cv2.putText(panel, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    y = 70
    for line in body.splitlines():
        wrapped = textwrap.wrap(line, width=64) or [""]
        for chunk in wrapped:
            cv2.putText(panel, chunk, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 35), 1, cv2.LINE_AA)
            y += 22
            if y > height - 18:
                return panel
    return panel


def _captioned(image, caption: str, size: tuple[int, int] = (640, 360)) -> np.ndarray:
    body = _fit_image(image, (size[0], size[1] - 42))
    canvas = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    canvas[: body.shape[0], : body.shape[1]] = body
    cv2.rectangle(canvas, (0, 0), (size[0] - 1, size[1] - 1), (210, 210, 210), 1)
    cv2.putText(canvas, caption, (16, size[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


def _read_image_or_panel(path: Path, title: str) -> np.ndarray:
    if path.exists():
        image = cv2.imread(str(path))
        if image is not None:
            return image
    return _text_panel(title, f"Missing image:\n{path}", size=(640, 360))


def _first_matching_video(input_dir: Path, video_stem: str) -> Path | None:
    for video_path in list_videos(input_dir):
        if video_path.stem == video_stem:
            return video_path
    return None


def _processed_video_stems(output_dir: Path, debug_dir: Path) -> list[str]:
    pgn_stems = {path.stem for path in output_dir.glob("*.pgn")}
    debug_stems = {
        path.name
        for path in debug_dir.iterdir()
        if path.is_dir() and (path / "logs" / "summary.json").exists()
    }
    return sorted(pgn_stems & debug_stems)


def _first_annotated_move(debug_dir: Path, video_stem: str) -> Path | None:
    annotated_dir = debug_dir / video_stem / "annotated"
    if not annotated_dir.exists():
        return None
    accepted = sorted(annotated_dir.glob("*_accepted.jpg"))
    if accepted:
        return accepted[0]
    examples = sorted(annotated_dir.glob("*.jpg"))
    return examples[0] if examples else None


def _pgn_snippet(pgn_path: Path) -> str:
    if not pgn_path.exists():
        return "PGN not found."
    text = pgn_path.read_text(encoding="utf-8").strip()
    return text[:900] + ("..." if len(text) > 900 else "")


def _summary_text(summary: dict[str, object]) -> str:
    keys = [
        "video",
        "board_detection_mode",
        "localization_confidence",
        "moves_detected",
        "legal_moves",
        "unresolved_count",
        "castling_count",
        "promotion_count",
        "repair_pass_resolutions",
        "processing_time_seconds",
    ]
    return "\n".join(f"{key}: {summary.get(key, '')}" for key in keys)


SUMMARY_FIELDS = [
    "video",
    "board_detection_mode",
    "localization_confidence",
    "moves_detected",
    "legal_moves",
    "unresolved_count",
    "castling_count",
    "promotion_count",
    "repair_pass_resolutions",
    "processing_time_seconds",
]


SUMMARY_LABELS = [
    "Video",
    "Mode",
    "Conf.",
    "Transitions",
    "Legal",
    "Unresolved",
    "Castles",
    "Promos",
    "Repairs",
    "Seconds",
]


def _load_summary(debug_dir: Path, video_stem: str) -> dict[str, object]:
    path = debug_dir / video_stem / "logs" / "summary.json"
    if not path.exists():
        return {"video": f"{video_stem}.mp4", "status": "summary missing"}
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_summary(summary: dict[str, object], video_stem: str) -> dict[str, object]:
    row = {field: summary.get(field, "") for field in SUMMARY_FIELDS}
    if not row["video"]:
        row["video"] = f"{video_stem}.mp4"
    return row


def _summary_markdown(rows: list[dict[str, object]]) -> str:
    header = "| " + " | ".join(SUMMARY_LABELS) + " |"
    divider = "| " + " | ".join("---" for _ in SUMMARY_LABELS) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(field, "")) for field in SUMMARY_FIELDS) + " |")
    return "\n".join([header, divider, *body]) + "\n"


def _summary_table_image(rows: list[dict[str, object]]) -> np.ndarray:
    col_widths = [190, 230, 95, 135, 95, 140, 105, 105, 105, 115]
    row_h = 42
    header_h = 48
    width = sum(col_widths)
    height = header_h + max(1, len(rows)) * row_h
    image = np.full((height, width, 3), 250, dtype=np.uint8)
    x = 0
    for label, col_w in zip(SUMMARY_LABELS, col_widths):
        cv2.rectangle(image, (x, 0), (x + col_w, header_h), (235, 235, 235), -1)
        cv2.rectangle(image, (x, 0), (x + col_w, height - 1), (210, 210, 210), 1)
        cv2.putText(image, label, (x + 8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 35), 1, cv2.LINE_AA)
        x += col_w

    for r, row in enumerate(rows):
        y0 = header_h + r * row_h
        bg = (255, 255, 255) if r % 2 == 0 else (246, 248, 250)
        cv2.rectangle(image, (0, y0), (width - 1, y0 + row_h), bg, -1)
        x = 0
        for field, col_w in zip(SUMMARY_FIELDS, col_widths):
            value = str(row.get(field, ""))
            if field in {"localization_confidence", "processing_time_seconds"} and value not in {"", "None"}:
                try:
                    value = f"{float(value):.3f}"
                except ValueError:
                    pass
            wrapped = textwrap.shorten(value, width=max(8, col_w // 10), placeholder="...")
            cv2.putText(image, wrapped, (x + 8, y0 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.rectangle(image, (x, y0), (x + col_w, y0 + row_h), (220, 220, 220), 1)
            x += col_w
    return image


def _write_summary_artifacts(summary_dir: Path, rows: list[dict[str, object]]) -> None:
    (summary_dir / "summary_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (summary_dir / "summary_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (summary_dir / "summary_metrics.md").write_text(_summary_markdown(rows), encoding="utf-8")
    cv2.imwrite(str(summary_dir / "summary_table.png"), _summary_table_image(rows))


def _validate_pgn(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"pgn": path.name, "valid": False, "moves": 0, "message": "PGN missing"}
    with path.open("r", encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    if game is None:
        return {"pgn": path.name, "valid": False, "moves": 0, "message": "No PGN game found"}
    board = game.board()
    move_count = 0
    for move in game.mainline_moves():
        if move not in board.legal_moves:
            return {
                "pgn": path.name,
                "valid": False,
                "moves": move_count,
                "message": f"Illegal move {move.uci()} after {move_count} legal moves",
            }
        board.push(move)
        move_count += 1
    return {"pgn": path.name, "valid": True, "moves": move_count, "message": "Legal replay"}


def _write_validation_artifacts(notes_dir: Path, output_dir: Path, stems: list[str]) -> None:
    records = [_validate_pgn(output_dir / f"{stem}.pgn") for stem in stems]
    (notes_dir / "pgn_validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    lines = ["# PGN Validation", ""]
    for record in records:
        status = "PASS" if record["valid"] else "FAIL"
        lines.append(f"- {status}: `{record['pgn']}` replays {record['moves']} legal move(s). {record['message']}")
    (notes_dir / "pgn_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_demo_notebook(notes_dir: Path) -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Chess Video PGN Demo Viewer\n",
                    "\n",
                    "This notebook displays the generated demo screenshots/montages, prints the summary table, and validates PGNs with python-chess.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import pandas as pd\n",
                    "import chess.pgn\n",
                    "from IPython.display import Image, display, Markdown\n",
                    "\n",
                    "def find_project_root(start: Path) -> Path:\n",
                    "    for path in [start, *start.parents]:\n",
                    "        if (path / 'outputs').exists() and (path / 'demo').exists():\n",
                    "            return path\n",
                    "    return start\n",
                    "\n",
                    "PROJECT = find_project_root(Path.cwd())\n",
                    "DEMO = PROJECT / 'demo'\n",
                    "OUTPUTS = PROJECT / 'outputs'\n",
                    "summary = pd.read_csv(DEMO / 'summary' / 'summary_metrics.csv')\n",
                    "summary\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "for image_path in sorted((DEMO / 'montage').glob('*_pipeline_montage.jpg')):\n",
                    "    display(Markdown(f'## {image_path.stem.replace(\"_pipeline_montage\", \"\")}'))\n",
                    "    display(Image(filename=str(image_path)))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def validate_pgn(path: Path):\n",
                    "    with path.open(encoding='utf-8') as handle:\n",
                    "        game = chess.pgn.read_game(handle)\n",
                    "    board = game.board()\n",
                    "    count = 0\n",
                    "    for move in game.mainline_moves():\n",
                    "        if move not in board.legal_moves:\n",
                    "            return {'pgn': path.name, 'valid': False, 'moves': count, 'message': f'Illegal move {move.uci()}'}\n",
                    "        board.push(move)\n",
                    "        count += 1\n",
                    "    return {'pgn': path.name, 'valid': True, 'moves': count, 'message': 'Legal replay'}\n",
                    "\n",
                    "pd.DataFrame(validate_pgn(path) for path in sorted(OUTPUTS.glob('*.pgn')))\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (notes_dir / "demo_viewer.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def _board_views(video_path: Path, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original = _first_frame(video_path)
    if config.crop is not None:
        crop = crop_frame(original, config.crop)
        grid = detect_board_grid(crop, config.white_bottom)
        board = extract_board(crop, grid)
        board_region = crop.copy()
        cv2.rectangle(board_region, (grid.x, grid.y), (grid.x + grid.size, grid.y + grid.size), (0, 255, 0), 3)
        return original, board_region, board

    localization = localize_board(original, config.auto_localization_output_size)
    board_region = localization.annotated_frame if localization.annotated_frame is not None else original
    return original, board_region, localization.board_img


def generate_demo_artifacts(
    input_dir: Path,
    output_dir: Path,
    debug_dir: Path,
    demo_dir: Path,
    config_path: Path | None,
) -> None:
    app_config = load_config(config_path)
    screenshots_dir = demo_dir / "screenshots"
    montage_dir = demo_dir / "montage"
    summary_dir = demo_dir / "summary"
    notes_dir = demo_dir / "notes"
    for path in [demo_dir, screenshots_dir, montage_dir, summary_dir, notes_dir]:
        path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    stems = _processed_video_stems(output_dir, debug_dir)
    if not stems:
        raise RuntimeError(f"No processed videos found from {output_dir} and {debug_dir}")

    for stem in stems:
        video_path = _first_matching_video(input_dir, stem)
        if video_path is None:
            raise FileNotFoundError(f"Could not find source video for processed output: {stem}")
        config = config_for_video(app_config, video_path)
        summary = _load_summary(debug_dir, video_path.stem)
        normalized_summary = _normalize_summary(summary, video_path.stem)
        rows.append(normalized_summary)
        original, board_region, rectified = _board_views(video_path, config)
        pgn_text = _pgn_snippet(output_dir / f"{video_path.stem}.pgn")
        summary_text = _summary_text(normalized_summary)
        annotated_path = _first_annotated_move(debug_dir, video_path.stem)
        annotated = (
            _read_image_or_panel(annotated_path, "Annotated move example")
            if annotated_path is not None
            else _text_panel("Annotated move example", "No annotated move image found.")
        )

        original_panel = _captioned(original, "Original input frame")
        board_panel = _captioned(board_region, "Board crop or automatic localization")
        rectified_panel = _captioned(rectified, "Rectified 8x8 board")
        annotated_panel = _captioned(annotated, "Annotated move example")
        pgn_panel = _text_panel("PGN output snippet", pgn_text)
        summary_panel = _text_panel("Summary metrics", summary_text)
        validation_panel = _text_panel(
            "Validation",
            f"{video_path.name}\nPGN replay validation: see REVIEW.md and notebook validation cell.\n"
            "Only legal moves are written to the PGN.",
        )

        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_original_frame.jpg"), original_panel)
        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_board_region.jpg"), board_panel)
        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_rectified_board.jpg"), rectified_panel)
        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_annotated_move.jpg"), annotated_panel)
        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_pgn_snippet.png"), pgn_panel)
        cv2.imwrite(str(screenshots_dir / f"{video_path.stem}_summary_row.png"), summary_panel)

        top = np.hstack([original_panel, board_panel, rectified_panel])
        bottom = np.hstack([annotated_panel, pgn_panel, summary_panel])
        montage = np.vstack([top, bottom])
        cv2.imwrite(str(montage_dir / f"{video_path.stem}_pipeline_montage.jpg"), montage)

    _write_summary_artifacts(summary_dir, rows)
    _write_validation_artifacts(notes_dir, output_dir, stems)
    _write_demo_notebook(notes_dir)
    (notes_dir / "demo_notes.md").write_text(
        "# Demo Artifact Notes\n\n"
        "The assignment requires only a short demo video or screenshots. The screenshots and montages in `demo/` "
        "are sufficient evidence for the final submission because they show the pipeline end to end for every "
        "processed video.\n\n"
        "- `*_original_frame.jpg` shows the source video frame used for visual context.\n"
        "- `*_board_region.jpg` shows either the configured crop and detected grid or the automatic localization result.\n"
        "- `*_rectified_board.jpg` shows the normalized 8x8 board image passed into the move pipeline.\n"
        "- `*_annotated_move.jpg` shows an accepted or unresolved move overlay from the existing debug output.\n"
        "- `*_pgn_snippet.png` shows the generated PGN text.\n"
        "- `*_summary_row.png` shows the per-video metrics from `summary.json`.\n"
        "- `montage/*_pipeline_montage.jpg` combines these stages into one compact submission image.\n\n"
        "`demo/summary/summary_metrics.csv`, `.json`, `.md`, and `summary_table.png` provide the consolidated metrics "
        "requested for review. `demo/notes/pgn_validation.md` records python-chess replay validation for the PGNs.\n\n"
        "The demo generation is deterministic and reproducible. It reuses the already generated PGNs and debug images, "
        "does not train or load any ML model, and does not add new inference behavior. The core extraction pipeline, "
        "move inference logic, board localization logic, PGN generation logic, and output formats remain unchanged.\n\n"
        "Open `demo/notes/demo_viewer.ipynb` to view the montage images inline, print the summary table, and validate "
        "the generated PGNs with python-chess inside a notebook.\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create submission-ready demo screenshots and montages.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--debug_dir", required=True, type=Path)
    parser.add_argument("--demo_dir", default=Path("demo"), type=Path)
    parser.add_argument("--config", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    generate_demo_artifacts(args.input_dir, args.output_dir, args.debug_dir, args.demo_dir, args.config)
    print(f"[OK] demo artifacts written to {args.demo_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
