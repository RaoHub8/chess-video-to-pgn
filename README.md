# Chess Video PGN Converter

This project converts videos of chess games into PGN files by reading a 2D board/state panel. It does not attempt 3D board detection.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python -m src.cli --input_dir <videos> --output_dir <outputs> --debug_dir <debug> --config configs/example_config.json
```

Raw input videos are intentionally not required in the repository because they are large and can sit near GitHub file-size limits. To rerun extraction, place the videos in any local or Drive folder and pass that folder as `--input_dir`. The generated `outputs/`, `debug/`, and `demo/` folders are included for review of the completed run.

The config file is JSON. Set one crop per video if the 2D board panel appears in different locations:

```json
{
  "videos": {
    "game_1.mp4": {
      "crop": { "x": 0, "y": 541, "width": 720, "height": 719 },
      "white_bottom": true
    }
  }
}
```

## Supported Modes

### Configured Crop Mode

Configured crop mode is recommended for known assignment videos. If `crop` is present for a video, the converter uses that rectangle exactly, then runs the existing crop/grid/move-inference pipeline. This is the most reproducible mode.

### Automatic Board Localization Mode

If no crop is configured, the converter falls back to deterministic OpenCV board localization. It searches for the largest board-like square region using edges, quadrilateral contours, geometry checks, and 8x8 grid cues. If a board is found, it computes a perspective transform and normalizes the board to a square image before continuing through the same move extraction pipeline.

Automatic mode requires no model training and no neural network. It is intended as a fallback for unseen 2D videos, not as a replacement for configured crops on known inputs.

## Pipeline

1. Open each video with OpenCV.
2. Sample frames at a fixed time interval.
3. Use the configured crop when present, or automatically localize and rectify the board when no crop is configured.
4. Detect a square grid inside configured crops, or use the rectified automatic board image directly.
5. Pass 1: run a coarse scan to find stable board transitions.
6. Pass 2: resample each transition in a tighter window with a smaller frame stride.
7. Pass 3: compare square-level differences with every legal `python-chess` move.
8. Try explicit castling patterns before generic move matching.
9. Resolve promotions from legal promotion candidates, preferring queen only when the same from/to promotion group remains.
10. Repair unresolved transitions with wider temporal smoothing and multiple thresholds.
11. Write only accepted legal SAN moves to PGN.
12. Save debug crops, annotated board images, CSV logs, and unresolved JSON records.

## Outputs

- `<outputs>/<video>.pgn`: legal PGN containing accepted moves only.
- `<debug>/<video>/crops/`: sampled cropped board images.
- `<debug>/<video>/annotated/`: changed-square overlays.
- `<debug>/<video>/logs/moves.csv`: decision log with statuses and confidence scores.
- `<debug>/<video>/logs/unresolved.json`: ambiguous or unresolved transitions for manual review.
- `<debug>/<video>/logs/summary.json`: per-video summary metrics.
- `<debug>/<video>/logs/summary.csv`: same summary metrics in CSV form.
- `<debug>/<video>/localization/`: automatic board localization debug images.

## Demo Artifacts

After running the pipeline, create submission-ready screenshots and montages:

```powershell
python -m src.demo --input_dir . --output_dir outputs --debug_dir debug --demo_dir demo --config configs/example_config.json
```

This writes:

- `demo/screenshots/`: original frame, board region, rectified board, annotated move, PGN snippet, and summary row images.
- `demo/montage/`: one compact pipeline montage per video.
- `demo/summary/`: consolidated summary metrics as CSV, JSON, Markdown, and a table image.
- `demo/notes/demo_notes.md`: short explanation for submission materials.
- `demo/notes/pgn_validation.md`: python-chess replay validation summary.
- `demo/notes/demo_viewer.ipynb`: lightweight notebook that displays montages inline, prints the summary table, and validates PGNs.

The demo command reuses existing `outputs/` and `debug/` artifacts. It does not change move inference, board localization, PGN generation, or output formats.

## Error Handling

The CLI reports and logs:

- missing input folders or unreadable videos
- crop rectangles outside frame bounds
- low-confidence automatic board localization
- frame sampling failures
- ambiguous move inference
- visual changes that do not match any legal move
- legal-move candidates with weak confidence
- castling candidates without valid castling rights
- promotion candidates that cannot be legally resolved

Uncertain moves are not guessed silently. They are logged as `ambiguous` or `unresolved`, and the PGN only includes accepted legal moves.

If a complete reconstruction is not possible, the converter still exports the longest legal partial PGN it can build. The PGN headers include `ConversionStatus` and `AcceptedMoves`, while omitted transitions are listed in `unresolved.json`.

## Assumptions and Limitations

- The video contains a usable 2D board panel.
- The starting position is the standard chess starting position.
- The board orientation is configured with `white_bottom`.
- This first version is rule-based and does not classify piece images.
- If a move is missed, later moves may also become unresolved because the internal chess board can diverge from the video.
- Promotions may be unresolved if legality and board context cannot reduce the candidates safely.
- 3D board detection is intentionally out of scope.

## Accuracy Tuning

Useful config fields:

- `coarse_frame_stride`: fixed frame stride for pass 1. Leave `null` to derive it from `sample_interval_seconds`.
- `refine_frame_stride`: smaller stride used inside transition windows.
- `stable_frames_required`: number of post-transition frames that must remain stable before a move is considered.
- `change_threshold`: minimum top-changed-squares board-change score for a transition.
- `threshold_multipliers`: repair-pass square-change thresholds to try.
- `max_repair_splits`: maximum local split points tested during repair for each unresolved transition.
- `auto_localization_output_size`: square size used for automatic board rectification.
- `auto_localization_min_confidence`: confidence threshold used to flag low-confidence localization.

## Sample

`samples/sample_game.pgn` is included as a small example of the PGN output format. Real outputs are generated under the `--output_dir` you pass to the CLI.
