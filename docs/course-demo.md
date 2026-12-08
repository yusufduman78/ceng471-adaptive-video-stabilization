# CENG471 live demonstration

The demonstration uses the application's same similarity transform, crop policy, and fixed, constant, adaptive, and direction-persistence paths. The street walk is the primary live input. The courtyard provides a second example in which the original background motion had lower measured acceleration.

## Setup

From the exported source directory or a checkout of the indicated release revision, install the pinned versions.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install matplotlib==3.9.4 pytest==8.4.2
python -m pytest -q
```

The submission package includes the two prepared demo inputs under `source/outputs/followup-clips/`. To prepare the complete real evaluation split from the documented sources, install FFmpeg and run the following command.

```sh
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
```

Benchmark commands read the source commit from Git or from `SOURCE_REVISION.txt` inside the exported source. For an offline check of the evaluation runner, use `python scripts/compare_end_to_end.py --split dev`. The default output is `outputs/end-to-end-dev`. A successful rerun publishes the new results together and preserves the previous result in a sibling directory.

## Run in class

```sh
python scripts/run_course_demo.py \
  --input outputs/followup-clips/walk_street.mp4 \
  --output-dir outputs/course-demo/street
```

| Time | Action | Explain |
| --- | --- | --- |
| 0:00–0:20 | Play the input briefly and start the command. | The camera operator is walking. We want to reduce shake while retaining camera movement and image area. |
| 0:20–0:50 | Open `tracking.png`. | The marks show sample LK correspondences. The global robust fit uses the full surviving set. A track describes image motion and can come from foreground or background. |
| 0:50–1:20 | Open `trajectories.png`. | The top chart shows the horizontal image-center displacement of the estimated and smoothed paths. The bottom shows the adaptive short-window weights and the 30% control. The plotted paths precede crop attenuation. |
| 1:20–1:50 | Play `comparison.mp4`, then open `metrics.csv`. | Watch a building edge across all four panels. The video uses a common viewport. The CSV gives the actual crop and processing time of each full individual output. |

The four-panel MP4 shows the input, fixed, adaptive, and direction-persistence outputs. The 30/70 blend also renders to its own MP4. The displayed input is cropped to the common viewport for visual comparison. Repeat the command with `walk_courtyard.mp4` and a distinct output directory to show the failure example. Use the [end-to-end study](end-to-end-study.md) for reproducible SIFT estimates and the measured equal-crop results. A single live run's elapsed seconds are a demonstration diagnostic.

The original CLI can also run a single method on a new clip.

```sh
python stabilize.py outputs/followup-clips/walk_street.mp4 \
  --mode constant --output outputs/street-constant.mp4 \
  --diagnostics outputs/street-constant.json
```

The algorithm accepts short single-shot, constant-frame-rate MP4s with even dimensions. To generate an offline fixture with known camera movement, run `python generate_fixture.py outputs/synthetic-pan.mp4` and use that file as the input. The bundled recordings are `Walking_4.mp4` and `Walking_2.mp4` from Shakiness-QuAD v1, Dakkar et al. (2024), CC BY 4.0. The prepared excerpts use 640 × 360 pixels, 30 fps, and silent audio. The demo modifies them through stabilization and crop-resize. [Source dataset](https://doi.org/10.17632/zndt65jb5s.1)
