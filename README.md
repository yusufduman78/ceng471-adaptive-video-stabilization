# Adaptive Video Stabilization Using Image Processing Techniques

CENG471 Introduction to Image Processing · Fall 2026–2027

Yusuf Duman · Individual project · ID22

This offline stabilizer removes camera shake from handheld video and keeps intended motion such as pans, starts, and stops. It tracks Shi–Tomasi corners with pyramidal Lucas–Kanade optical flow and fits one similarity transform per frame pair with RANSAC. It chains these into a camera path, smooths the path, and renders every frame through one shared crop that keeps at least 90% of the picture.

The default smoother is a **Kalman → L1 hybrid**. A light Kalman (Rauch–Tung–Striebel) pass proposes a smooth target. An L1-optimal linear program then fits still, constant-speed, and easing segments close to that target. The program also constrains the crop window to stay inside every frame and bounds the correction zoom to ±2%.

## Quick start

Use Python 3.9–3.13 and FFmpeg with libx264 on `PATH`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q                      # 93 tests
python -m webapp.server                  # demo at http://127.0.0.1:8472
```

The demo page takes an uploaded clip or one of the bundled samples. It compares the original with the stabilized result side by side, with a wipe view, frame by frame, or on motion charts. It also reports shake reduction, kept area, and shrunk frames. The samples are read from `outputs/nus-clips/` and `outputs/followup-clips/` when those clips are present.

The command-line tool writes one stabilized file:

```sh
python stabilize.py input.mp4 --output stable.mp4 --mode kalman-l1 \
  --comparison side-by-side.mp4 --diagnostics run.json
```

| `--mode` | Smoother |
| --- | --- |
| `kalman-l1` | Kalman → L1 hybrid (final method) |
| `adaptive-kalman` | Kalman whose process noise rises when the camera accelerates |
| `kalman` | Constant-velocity Kalman with an RTS backward pass |
| `l1` | Corner-constrained L1 optimal path |
| `gaussian` | Gaussian-weighted path |
| `fixed`, `constant`, `adaptive`, `adaptive-persistence` | Earlier moving-average rules, kept for the recorded studies (`fixed` is the default so that older commands reproduce) |

The frozen settings live in [stabilizer/methods.py](stabilizer/methods.py). `tests/test_methods.py` checks them against the calibration records.

## Results

All settings were chosen on 19 development clips, then frozen and pushed before each test set was opened.

| Test | Kalman | Kalman → L1 hybrid |
| --- | --- | --- |
| Sealed synthetic batch 1, transition-window error (20 clips) | 0.189 px | 0.128 px |
| Sealed synthetic batch 2, transition-window error (20 clips) | 0.252 px | 0.163 px |
| NUS benchmark, median shake left (24 clips) | 79% | 47% |
| NUS cropping score | 0.951 | 0.950 |
| NUS shrunk frames per clip | about 96 | about 1 |

The hybrid is weaker on long steady pans, quick rotations, and scenes with strong parallax. The [zoom-bound record](docs/zoom-bound/README.md) explains a loophole found in self-review and the full re-measurement after fixing it. The report gives every result with its revision.

The [presentation comparisons](docs/sota/README.md) include a classical baseline on eight clips and a paired comparison with FuSta author outputs on four clips. The supplement provides per-clip results, input hashes, and the replay commands.

## Repository layout

| Path | Content |
| --- | --- |
| `stabilizer/` | Motion estimation, path smoothers, L1 program, crop and renderer, metrics |
| `stabilize.py` | Command-line entry point |
| `webapp/` | Local demo web app |
| `scripts/` | Study runners, data preparation, viewers |
| `tests/` | Unit and regression tests |
| `data/` | Clip manifests with sources, licenses, and hashes |
| `docs/` | Study write-ups and recorded measurements (CSV and JSON with revisions) |
| `report/` | Report manuscript, renderer, figure generator, defense notes |
| `presentation/` | Slide deck generator and the script that renders its GIFs |

## Report and slides

```sh
python presentation/make_media.py                 # GIFs from the real pipeline
node presentation/build_slides.js                 # needs `npm install` in presentation/
python report/make_figures.py                     # needs matplotlib
python report/render_report.py --repo . --output outputs/report/CENG471-Report.pdf   # needs reportlab
```

## Studies

- [Held-out evaluation](docs/results.md) of the first fixed and adaptive smoothers
- [Motion correspondence](docs/motion-matcher-study.md): pyramidal LK and ORB
- [Geometric models](docs/geometric-model-study.md): translation, similarity, and affine
- [End-to-end pipeline and crop sensitivity](docs/end-to-end-study.md)
- [Direction persistence](docs/direction-persistence-study.md)
- Classic smoothers, the hybrid, and the adaptive Kalman: [calibration and sealed tests](docs/hybrid/), [second sealed batch](docs/adaptive-kalman/), [NUS](docs/nus/), [re-measurement after the zoom bound](docs/zoom-bound/README.md)
- [Literature review](docs/literature-review.md)

## Data

The synthetic clips are generated by `generate_fixture.py` and the study scripts. Real clips come from Shakiness-QuAD v1 (CC BY 4.0) and Wikimedia Commons. The NUS clips come from the NUS stabilization data set of Liu et al. (2013), via the copy linked from the NNDVS project; no license is stated, so they are used only for course evaluation. The manifests in `data/` record sources, licenses, and SHA-256 hashes. Raw downloads go to `data/raw/` and generated files go to `outputs/`, and git ignores both.

## Course submission

The course package uses the 15-slide SOTA Sade deck presented in class, the English report, this source, and the demo instructions. The report source and the [comparison results](docs/sota/README.md) are tracked here.
