from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import config_for_video, load_config
from .pipeline import process_video
from .video import list_videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert 2D chess-board video panels into PGN files.")
    parser.add_argument("--input_dir", required=True, type=Path, help="Folder containing chess game videos.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Folder for generated PGN files.")
    parser.add_argument("--debug_dir", required=True, type=Path, help="Folder for crops, annotations, and logs.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config with per-video crop settings.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    app_config = load_config(args.config)
    videos = list_videos(args.input_dir)
    if not videos:
        print(f"No supported videos found in {args.input_dir}", file=sys.stderr)
        return 2

    failures = 0
    for video_path in videos:
        config = config_for_video(app_config, video_path)
        if config.crop is None:
            print(f"[WARN] {video_path.name}: no crop configured; using automatic board localization.", file=sys.stderr)
        try:
            pgn_path = process_video(video_path, args.output_dir, args.debug_dir, config)
            print(f"[OK] {video_path.name} -> {pgn_path}")
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {video_path.name}: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
