# Demo Flow

1. Put the five chess videos in one input folder.
2. Copy `configs/example_config.json` and adjust each video's `crop` rectangle so it covers only the 2D board panel.
3. Run:

```powershell
python -m src.cli --input_dir . --output_dir outputs --debug_dir debug --config configs/example_config.json
```

4. Inspect:

- `outputs/<video>.pgn` for accepted legal SAN moves.
- `debug/<video>/crops/` for sampled board crops.
- `debug/<video>/annotated/` for changed-square overlays.
- `debug/<video>/logs/moves.csv` for accepted, ambiguous, unresolved, and no-change decisions.

