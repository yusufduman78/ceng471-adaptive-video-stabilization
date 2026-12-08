"""Run every smoother on the real held-out clips and score the rendered videos.

Real clips have no known intended path, so the outputs are scored with the
standard metrics of Liu et al. (2013) via stabilizer.standard_metrics:
cropping (higher keeps more of the picture), distortion (1 = no stretching),
and stability (share of low-frequency motion energy, higher is steadier).
Stability is a ratio, so it cannot tell a nearly still output with small
residual noise from a shaky one. The project's own absolute measure is
therefore reported too: background jitter, the RMS acceleration (px/frame^2)
of independent SIFT tracks inside hand-marked background regions, after the
correction (stabilizer.evaluation, as in the earlier real-clip studies).

Every setting is the one frozen on synthetic development cases (320x240, 24 fps)
and is applied unchanged, with time-based settings converted to each clip's
frame rate. Nothing is tuned on these clips.

Usage: python scripts/compare_real_standard_metrics.py docs/real-standard-metrics [--videos DIR]
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_geometric_models import read_video
from scripts.prepare_dataset import load_manifest
from scripts.study_io import source_revision
from stabilize import write_video
from stabilizer.classic_smoothers import smooth_adaptive_kalman, smooth_gaussian, smooth_kalman
from stabilizer.evaluation import MIN_TRACKS, background_triples, measure_background, rms
from stabilizer.end_to_end import PRIMARY_FLOOR, fit_path, required_corrections
from stabilizer.geometric_study import frame_correspondences
from stabilizer.l1_path import smooth_kalman_l1, smooth_l1_corners
from stabilizer.render import constrain_corrections
from stabilizer.standard_metrics import measure_videos
from stabilizer.trajectory import correction_matrices

MANIFESTS = (Path("data/clips.csv"), Path("data/followup_real_clips.csv"))
REGIONS = (Path("data/background_regions.json"), Path("data/followup_real_regions.json"))
METHODS = ("original", "fixed", "constant", "adaptive", "gaussian", "kalman", "adaptive_kalman",
           "l1_corners", "kalman_l1")


def frozen_settings():
    hybrid = json.loads(Path("docs/hybrid/calibration.json").read_text())["chosen"]
    adaptive = json.loads(Path("docs/adaptive-kalman/calibration.json").read_text())["chosen"]
    q, p = (float(part.split("=")[1]) for part in hybrid["hybrid"].split(","))
    return {
        "constant_weight": round(json.loads(Path("docs/smoothing/run.json").read_text())["chosen_weight"], 6),
        "gaussian_sigma_seconds": float(hybrid["gaussian_sigma_frames"]) / 24,
        "kalman_process_noise": float(hybrid["kalman_process_noise"]),
        "l1_corner_proximity": float(hybrid["l1_corner_proximity"]),
        "hybrid_process_noise": q, "hybrid_proximity": p,
        "adaptive_kalman": {key: float(value) for key, value in (part.split("=") for part in adaptive.split(","))},
        "crop_floor": PRIMARY_FLOOR,
    }


def required(path, valid, method, fps, size, settings):
    if method == "original":
        return np.repeat(np.eye(3)[None], len(path), axis=0)
    if method in ("fixed", "constant", "adaptive"):
        return required_corrections(path, valid, method, fps, size, settings["constant_weight"])
    desired = {
        "gaussian": lambda: smooth_gaussian(path, settings["gaussian_sigma_seconds"] * fps),
        "kalman": lambda: smooth_kalman(path, settings["kalman_process_noise"], fps),
        "adaptive_kalman": lambda: smooth_adaptive_kalman(path, fps, **settings["adaptive_kalman"]),
        "l1_corners": lambda: smooth_l1_corners(path, size, settings["l1_corner_proximity"]),
        "kalman_l1": lambda: smooth_kalman_l1(path, size, fps, settings["hybrid_process_noise"],
                                              settings["hybrid_proximity"]),
    }[method]()
    return correction_matrices(path, desired)


def real_clips():
    rows = [row for manifest in MANIFESTS for row in load_manifest(manifest)
            if row["split"] == "held_out" and not row["truth_path"]]
    missing = [row["path"] for row in rows if not Path(row["path"]).exists()]
    if missing:
        raise FileNotFoundError(f"Prepare the real clips first (scripts/prepare_dataset.py): {missing}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--videos", type=Path, default=Path("outputs/real-standard-metrics"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    settings = frozen_settings()
    regions = {}
    for path in REGIONS:
        regions.update(json.loads(path.read_text()))
    rows = []
    for clip in real_clips():
        source = Path(clip["path"])
        width, height, fps = int(clip["width"]), int(clip["height"]), float(clip["fps"])
        frames = read_video(source, int(clip["frame_count"]))
        path, valid = fit_path(frame_correspondences(frames), "similarity")
        triples = list(background_triples(source, len(frames), regions[clip["clip_id"]]))
        applied, clip_rows = {}, []
        for method in METHODS:
            started = perf_counter()
            corrections, crop, strengths = constrain_corrections(
                required(path, valid, method, fps, (width, height), settings), width, height,
                1.0 if method == "original" else settings["crop_floor"])
            smoothing_ms = (perf_counter() - started) * 1000
            target = args.videos / clip["clip_id"] / f"{method}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_video(source, target, None, width, height, fps, corrections, crop)
            left, top, right, bottom = crop
            scores = measure_videos(source, target)
            applied[method] = corrections
            clip_rows.append({"clip_id": clip["clip_id"], "scenario": clip["scenario"], "method": method,
                         "retained_area": round((right - left) * (bottom - top) / (width * height), 6),
                         "attenuated_frames": int(np.count_nonzero(strengths < 1)),
                         "rejected_steps": int(np.count_nonzero(~valid)),
                         **{key: (round(value, 6) if isinstance(value, float) else value)
                            for key, value in scores.items()},
                         "smoothing_ms": round(smoothing_ms, 1)})
        traces, counts, _ = measure_background(triples, applied)
        coverage = float(np.mean(counts[1:-1] >= MIN_TRACKS))
        for row in clip_rows:
            jitter = rms(traces[row["method"]])
            row["background_jitter_px_per_frame2"] = float("nan") if jitter is None else round(jitter, 6)
            row["tracking_coverage"] = round(coverage, 4)
            print(row["clip_id"], row["method"], f"jitter {row['background_jitter_px_per_frame2']:.3f}",
                  f"stability {row['stability']:.3f}", f"cropping {row['cropping']:.3f}", flush=True)
        rows += clip_rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def mean(method, key):
        values = [r[key] for r in rows if r["method"] == method and not np.isnan(r[key])]
        return round(float(np.mean(values)), 4)

    summary = {
        "revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "settings": settings,
        "clips": sorted({r["clip_id"] for r in rows}),
        "note": "timing columns (smoothing_ms) are informational and machine-dependent",
        "means": {m: {key: mean(m, key) for key in ("background_jitter_px_per_frame2", "stability", "stability_x", "stability_y",
                                                   "stability_rotation", "cropping", "distortion",
                                                   "retained_area", "attenuated_frames")}
                  for m in METHODS},
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
