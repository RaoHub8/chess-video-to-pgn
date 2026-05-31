# Engineering Review

## Architecture

The project is organized as a deterministic, rule-based pipeline:

- `src/cli.py`: command-line entry point.
- `src/config.py`: JSON config loading and per-video overrides.
- `src/video.py`: OpenCV video access, stride sampling, and crop validation.
- `src/localization.py`: automatic fallback board localization and rectification.
- `src/grid.py`: board/grid extraction and square-level image differencing.
- `src/multipass.py`: coarse scan, refined temporal windows, stability checks, and repair attempts.
- `src/inference.py`: legal move matching with `python-chess`, including castling and promotion handling.
- `src/pipeline.py`: orchestration, PGN generation, debug artifacts, and per-video summaries.
- `src/debug.py`: CSV/JSON logs and image artifact writing.

## Review Notes

- Removed the first-version `iter_sampled_frames` helper because the current multipass pipeline uses frame-stride sampling.
- Removed an unused `white_bottom` parameter from `changed_square_names`.
- Added clarifying docstrings and type hints in video, grid, and localization helpers.
- Verified that configuration fields are used by the current pipeline.
- Verified CLI arguments: `--input_dir`, `--output_dir`, `--debug_dir`, and optional `--config`.
- Verified `requirements.txt` covers the source code and notebook table display.

## Key Design Decisions

- Configured crop mode is preferred for known assignment videos and preserves reproducibility.
- Automatic localization is a fallback only when no crop is configured.
- The pipeline does not classify piece images or use ML. It compares square-level board changes and accepts only legal moves.
- PGNs contain only accepted legal moves. Unresolved transitions are written to `unresolved.json`.
- `summary.json` and `summary.csv` provide per-video audit metrics.

## Known Limitations

- If a move is missed, later board state can diverge and cause additional unresolved transitions.
- The rule-based visual differencing can struggle with low contrast, animations, overlays, or fast transitions.
- Automatic localization is deterministic but not guaranteed for arbitrary layouts.
- Promotion piece resolution is conservative and may leave ambiguous cases unresolved.
- Runtime is relatively high because the pipeline resamples and repairs temporal windows.

## Future Improvements

- Add per-video crop calibration helpers to make configuring the 2D panel faster.
- Cache decoded/rectified frame windows to reduce runtime.
- Add optional resume support for long batch runs.
- Add a small validation utility command that summarizes PGN legality and logs in one step.
- Improve late-game resilience by introducing a conservative board-state reconciliation step.

## Processed Video Results

All five videos present in the workspace were processed with:

```powershell
python -m src.cli --input_dir . --output_dir outputs --debug_dir debug --config configs\example_config.json
```

All generated PGNs were validated with `python-chess`.

| Video | Detection Mode | Localization Confidence | Moves Detected | Legal Moves | Unresolved Count | Castling Count | Promotion Count | Repair Pass Resolutions | Processing Time Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| game_1.mp4 | configured_crop | 1.0 | 57 | 57 | 0 | 1 | 0 | 0 | 176.920 |
| game_2.mp4 | configured_crop | 1.0 | 127 | 81 | 46 | 1 | 0 | 0 | 701.042 |
| game_3.mp4 | configured_crop | 1.0 | 37 | 28 | 9 | 1 | 0 | 0 | 170.683 |
| game_4.mp4 | configured_crop | 1.0 | 59 | 28 | 31 | 1 | 0 | 0 | 402.751 |
| game_5.mp4 | configured_crop | 1.0 | 45 | 22 | 23 | 0 | 0 | 0 | 291.454 |

## Validation Results

- `game_1.pgn`: valid, 57 legal moves.
- `game_2.pgn`: valid, 81 legal moves.
- `game_3.pgn`: valid, 28 legal moves.
- `game_4.pgn`: valid, 28 legal moves.
- `game_5.pgn`: valid, 22 legal moves.

Unresolved transition details are available in `debug/<video>/logs/unresolved.json`.
