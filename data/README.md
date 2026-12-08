# Dataset, Synthetic Paths, and Frozen Split

This project separates **development (`dev`)** clips from **held-out (`held_out`)** evaluation clips in the frozen manifest [clips.csv](clips.csv). Parameters for the baseline and adaptive stabilizers were verified only on `dev` clips and remain fixed during final evaluation in issue #6.

## Reproduce the entire dataset

Run the preparation script from the repository root with the virtual environment active (requires `ffmpeg` on `PATH` for real clips):

```sh
python scripts/prepare_dataset.py --manifest data/clips.csv
```

Use `--synthetic-only` to generate and verify only the procedural clips, or `--split dev` / `--split held_out` to prepare one split. Generated MP4s and JSON ground-truth files are written under `outputs/` and raw downloads are cached under `data/raw/` (both git-ignored).

For [the follow-up real split](followup_real_clips.csv), preparation verifies the raw download hash and records the source, trim, and output hash beside each new MP4 in a `.source.json` file. Keep that file with the prepared video. The benchmarks also recognize the exact prepared bytes recorded in the original real smoothing run. If a prepared file fails validation, rerun preparation for that manifest with `--force`.

## Synthetic camera trajectories (`generate_fixture.py`)

All synthetic clips render a procedural 320 × 240 textured scene at 24 fps (`--frames`, default 96 for `dev` and 120 for `held_out`). Each run writes an MP4 and an adjacent JSON file storing `intended_path`, `noisy_path`, `seed`, `scenario`, and `shake_scale`. Setting `--shake-scale 0` produces zero-shake clips where `noisy_path == intended_path` for metric sanity checks.

| Clip ID | Split | Scenario | Seed | Frames | Shake scale | Intended motion and shake |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `syn_pan_dev` | `dev` | `pan_start_stop` | 471 | 96 | 1.0 | 24 px horizontal pan over the middle 50% with x/y sinusoidal shake (`±5 px`, `±3 px`). |
| `syn_stationary_eval` | `held_out` | `stationary_shake` | 1401 | 120 | 1.0 | Zero intended motion (`I`) with dual-frequency x/y shake and `±0.012 rad` roll jitter. |
| `syn_steady_pan_eval` | `held_out` | `steady_pan` | 1402 | 120 | 1.0 | Constant-velocity pan (`0.35 px/frame` x, `-0.08 px/frame` y) with x/y and `±0.010 rad` roll jitter. |
| `syn_alternating_pan_eval` | `held_out` | `alternating_pan` | 1403 | 120 | 1.0 | Intentional step-speed transitions between `0.15` and `0.60 px/frame` across four quarters plus x/y/roll shake. |
| `syn_pan_start_stop_eval` | `held_out` | `pan_start_stop` | 1404 | 120 | 1.15 | 24 px horizontal pan with start/stop transitions at frames 30 and 90 and stronger `1.15×` shake. |

Example command for an individual scenario:

```sh
python generate_fixture.py outputs/clips/syn_alternating_pan_eval.mp4 \
  --scenario alternating_pan --seed 1403 --frames 120 --shake-scale 1.0
```

## Real development and held-out clips

Real clips are standardized to **640 × 360** at constant **30 fps** with audio removed using aspect-preserving scaling and center cropping (`scale=640:360:force_original_aspect_ratio=increase,crop=640:360,fps=30`). None of the real clips have ground-truth trajectories, so issue #6 evaluates them using independent background feature tracks, tracking coverage, retained area, and runtime.

### Sources and licenses

- **Shakiness-QuAD v1** (`Walking_1`, `Parallax_2`, `Rotation_5`, `Walking_3`, `Parallax_3`, `Running_3`) by Borhen-Eddine Dakkar, Azeddine Beghdadi, Stefania Colonnese, Naveed Iqbal, and Azzedine Zerguine (© 2024). The Mendeley Data landing page specifies CC BY 4.0 and the bundled `readme.txt` specifies educational and research use with attribution. [Dataset DOI](https://doi.org/10.17632/zndt65jb5s.1)
- **Wikimedia Commons clips:**
  - *Roncesvalles Ave crossing at Galley Ave, PXO Type A lights flashing, July 2026.webm* by Qviri, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).
  - *Oats Street city bound train through ped crossing N.webm* by Orderinchaos, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0).

### Clip inventory (`dev` and `held_out`)

| Clip ID | Split | Scenario | Original metadata | Prepared range (640 × 360 @ 30 fps) | Role in evaluation |
| --- | --- | --- | --- | --- | --- |
| `real_walking_dev` | `dev` | `walking` | `Walking_1.mp4`: 1920 × 1080, ~30 fps, 240 frames | frames 0–239 (240 frames) | Development baseline for walking bounce and forward progress. |
| `real_parallax_dev` | `dev` | `parallax` | `Parallax_2.mp4`: 1280 × 720, 30 fps, 216 frames | frames 0–215 (216 frames) | Development check for near/far depth motion differences. |
| `real_stationary_eval` | `held_out` | `stationary_handheld` | `Roncesvalles...webm`: 1920 × 1080, 29.83 fps | frames 0–239 (240 frames) | Held-out stationary handheld street view with small passing traffic. |
| `real_pan_eval` | `held_out` | `pan` | `Rotation_5.mp4`: 1280 × 720, 30 fps, 240 frames | frames 0–239 (240 frames) | Held-out deliberate horizontal street sweep testing pan preservation. |
| `real_walking_eval` | `held_out` | `walking` | `Walking_3.mp4`: 1280 × 720, 30 fps, 240 frames | frames 0–239 (240 frames) | Held-out nighttime walking shot testing repeated bounce attenuation. |
| `real_parallax_eval` | `held_out` | `parallax` | `Parallax_3.mp4`: 1280 × 720, 30 fps, 240 frames | frames 0–239 (240 frames) | Held-out multi-depth fence, prop, and storefront parallax stress clip. |
| `real_blur_eval` | `held_out` | `motion_blur` | `Running_3.mp4`: 1280 × 720, 30 fps, 226 frames | frames 0–225 (226 frames) | Held-out low-light running sequence with severe motion blur. |
| `real_foreground_eval` | `held_out` | `moving_foreground` | `Oats Street...webm`: 1920 × 1440 (4:3), 30 fps | frames 0–239 (240 frames) | Held-out train crossing >50% of the frame, testing global RANSAC capture. |
