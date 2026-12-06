# Adaptive Video Stabilization Using Image Processing Techniques

CENG471 Introduction to Image Processing · Fall 2026–2027

Yusuf Duman · Individual project · ID22

## Objective

Reduce unwanted camera shake in handheld videos while preserving intentional motion such as panning. The planned Python and OpenCV application will take a video file and produce a stabilized video, along with a side-by-side comparison and evaluation metrics.

Track implementation decisions, commits, and experimental evidence in the [project tracker](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/issues/1).

## Where to start

The first milestone is a command-line tool that takes a short MP4 and produces a stabilized MP4 and a side-by-side comparison. Start with a fixed-window moving average so the adaptive method has a baseline that uses the same motion estimates, warping, and crop policy. Project documentation, command help, report, and slides will be written in English.

| Target | Milestone | Completion evidence |
| --- | --- | --- |
| December 2 | Fixed-window baseline | Stabilized and side-by-side MP4s from a short synthetic clip. |
| December 7 | Adaptive smoothing | Both modes run on identical inputs, with a deterministic check on a synthetic pan with shake. |
| December 11 | Evaluation | Comparison table, trajectory plots, representative frames, and documented failure cases. |
| December 15 | Report and demo rehearsal | Draft PDF, slides, and a live run from the documented setup. |
| December 16 | Final package | Verified runnable submission and a recorded Git revision. |

See the [implementation plan](docs/superpowers/plans/2026-11-27-video-stabilization.md) for commands, checks, and experiment design.

## Run fixed and adaptive stabilization

Use Python 3.9–3.13. Input is a short, single-shot, constant-frame-rate MP4 with even dimensions. The tool produces silent MP4s and preserves the input frame rate and frame size in the stabilized output.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_fixture.py outputs/synthetic-pan.mp4
python stabilize.py outputs/synthetic-pan.mp4 --output outputs/fixed.mp4 \
  --comparison outputs/fixed-comparison.mp4 --diagnostics outputs/fixed.json
python stabilize.py outputs/synthetic-pan.mp4 --mode adaptive --output outputs/adaptive.mp4 \
  --comparison outputs/adaptive-comparison.mp4 --diagnostics outputs/adaptive.json
```

The comparison shows the input on the left and the stabilized output on the right. Both modes use a 90% minimum retained image area by default. The fixed smoother uses a radius of 0.25 seconds. The adaptive smoother can blend that with a 0.125-second radius when the motion changes. A common centered crop within each run keeps its framing consistent. The diagnostics record the motion path, applied corrections, and adaptive decisions. See the [adaptive method and development results](docs/adaptive-smoothing.md).

The newer smoothers are available through the same tool: `--mode kalman-l1` (the Kalman → L1 hybrid), `--mode adaptive-kalman`, `--mode kalman`, `--mode l1` (corner-constrained L1 optimal path), and `--mode gaussian`. They use the frozen settings in [stabilizer/methods.py](stabilizer/methods.py), and `tests/test_methods.py` checks those settings against the calibration records.

Install `pytest==8.4.2` and run `python -m pytest -q` to verify the baseline.

## Demo web app

A local web page lets you upload a clip or pick a sample, choose a smoother and a crop, and compare the original with the stabilized result. It offers side-by-side, wipe, and frame-by-frame views, along with camera-motion charts and downloads. It needs `ffmpeg` with libx264 on `PATH` and uses only the standard library on top of the project's dependencies:

```sh
python -m webapp.server        # http://127.0.0.1:8472
```

Uploads are converted to constant-frame-rate H.264. The first 30 s are kept, at most 960 px wide. Phone `.mov` and HEVC files work. The camera motion is estimated once per upload, so trying another smoother only repeats smoothing, cropping, and rendering. Files are kept under `outputs/webapp/`. The server listens on 127.0.0.1 only.

## Proposed method

1. Detect trackable features and use Lucas–Kanade optical flow to match them across consecutive frames.
2. Estimate global motion with a robust partial affine transform and accumulate the frame-to-frame motion to obtain a camera trajectory.
3. Implement a fixed-window smoothing baseline. Compare it with an adaptive variant that adjusts smoothing strength based on sustained motion and short-term jitter.
4. Compute the correction from the original and smoothed trajectories, warp the frames, and attenuate the corrections as needed to meet the same minimum retained image area in both modes, and record the actual crop.

## Evaluation plan

Compare the input, fixed-window baseline, and adaptive variant on the same clips. Include stationary handheld shots, deliberate pans, walking footage, and clips with motion blur or moving foreground objects. Use synthetic clips with known camera motion to evaluate how much intended motion is retained.

Record a residual jitter metric, retained image area, and processing time per frame. Log clip sources and licenses, frame ranges, and settings so the comparisons can be reproduced.

The [held-out evaluation](docs/results.md) includes the protocol, results, and reproduction commands.

The [motion correspondence study](docs/motion-matcher-study.md) compares pyramidal Lucas–Kanade and ORB using the same camera-motion fit, smoother, and crop rule.

The [end-to-end study](docs/end-to-end-study.md) compares the selected smoothing and geometry combinations and measures their sensitivity to the available crop.

The [direction-persistence study](docs/direction-persistence-study.md) tests the experimental `--mode adaptive-persistence` on deliberate pans, returns, and slow shake.

The [course demo](docs/course-demo.md) includes installation and a live walkthrough of tracking, trajectory smoothing, and the stabilized output.

## What the comparisons selected

| Stage | Alternatives evaluated |
| --- | --- |
| Point correspondence | Shi–Tomasi with pyramidal Lucas–Kanade and ORB with Hamming matching. Both feed the same robust similarity fit. |
| Geometry | Translation only, similarity, and full affine. All use the same LK correspondences. |
| Smoothing | Nine configurations across the studies. These include two fixed radii, three constant blends, the original adaptive rule, its longer-context control, direction persistence, and a published Gaussian adaptation. |

Five stabilization pipelines were compared end to end under a common 90% retained-area floor, with the uncorrected input as a reference. Pyramidal LK gave lower background jitter than ORB on seven of eight recorded clips and used less motion-estimation time. Similarity performed close to affine on the regular known-motion cases and preserves uniform scale. Affine gave a large improvement on the two designed shear probes.

The application defaults to LK, similarity, and the long fixed window. It measured 0.1746 px/frame² mean background jitter on the real split. The development-calibrated 30/70 blend measured 0.1748 px/frame² and lowered mean target error to 0.367 px on the regular synthetic clips. The experimental direction-persistence rule scales the short-window weight by net displacement over distance traveled. It improved stationary-shake rejection over the original adaptive rule and preserved clean transitions better than a constant control matched to its average short-window weight. The longer-context original rule produced lower full-clip and clean-transition errors on that split. [End-to-end results](docs/end-to-end-study.md) · [Direction persistence and controls](docs/direction-persistence-study.md)

## Course submission

**Deadline:** December 17, 2026.

- [ ] Technical report as a PDF of at least 15 pages. Analyze related work, explain the algorithms and their parameters, document the dataset, and interpret the measured results and limitations.
- [ ] Runnable source code, dependency and execution instructions, and datasets or links needed to reproduce the experiments.
- [ ] Presentation slides, at least 10 minutes of face-to-face presentation, a 5-minute Q&A, and a live application demo that shows the input, intermediate stages, and output.
- [ ] Cite external sources and identify any reused or adapted code. Document individual contributions and learning outcomes. Provide the repository link and an identifiable submission revision.
- [ ] Be prepared to explain the algorithms, code, dependencies, datasets, and results. The course guidelines assign a grade of zero when a student cannot demonstrate sufficient technical understanding.

## Related work

The [literature review notes](docs/literature-review.md) track the starting papers, questions to investigate, and how the evidence informs the baseline, adaptive method, and experiments.
