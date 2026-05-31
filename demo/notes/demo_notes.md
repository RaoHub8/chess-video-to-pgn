# Demo Artifact Notes

The assignment requires only a short demo video or screenshots. The screenshots and montages in `demo/` are sufficient evidence for the final submission because they show the pipeline end to end for every processed video.

- `*_original_frame.jpg` shows the source video frame used for visual context.
- `*_board_region.jpg` shows either the configured crop and detected grid or the automatic localization result.
- `*_rectified_board.jpg` shows the normalized 8x8 board image passed into the move pipeline.
- `*_annotated_move.jpg` shows an accepted or unresolved move overlay from the existing debug output.
- `*_pgn_snippet.png` shows the generated PGN text.
- `*_summary_row.png` shows the per-video metrics from `summary.json`.
- `montage/*_pipeline_montage.jpg` combines these stages into one compact submission image.

`demo/summary/summary_metrics.csv`, `.json`, `.md`, and `summary_table.png` provide the consolidated metrics requested for review. `demo/notes/pgn_validation.md` records python-chess replay validation for the PGNs.

The demo generation is deterministic and reproducible. It reuses the already generated PGNs and debug images, does not train or load any ML model, and does not add new inference behavior. The core extraction pipeline, move inference logic, board localization logic, PGN generation logic, and output formats remain unchanged.

Open `demo/notes/demo_viewer.ipynb` to view the montage images inline, print the summary table, and validate the generated PGNs with python-chess inside a notebook.
