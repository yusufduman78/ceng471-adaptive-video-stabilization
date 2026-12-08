"""One-time test of the second smoothing round on the 20 fresh held-out cases.

Settings come from docs/hybrid/calibration.json (development cases only) and,
for the original project methods, from docs/smoothing/run.json. Nothing here is
tuned. Run it once, after the settings are committed.

Usage: python scripts/compare_fresh_holdout.py docs/hybrid
"""
import csv
import json
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_fixture import FPS, HEIGHT, WIDTH
from scripts.compare_smoothing import write_pair
from scripts.study_io import source_revision
from stabilizer.classic_smoothers import smooth_gaussian, smooth_kalman
from stabilizer.l1_path import smooth_kalman_l1, smooth_l1, smooth_l1_corners
from stabilizer.smoothing_study import (apply_correction, error_signals, load_cases, motion_paths, point_rms,
                                        smoother_paths)

SIZE = (WIDTH, HEIGHT)
METHODS = ("original", "fixed_long", "constant", "adaptive", "gaussian", "kalman", "l1", "l1_corners", "kalman_l1")


def frozen_settings():
    calibration = json.loads(Path("docs/hybrid/calibration.json").read_text())
    chosen = calibration["chosen"]
    q, p = (float(part.split("=")[1]) for part in chosen["hybrid"].split(","))
    return {
        "calibration_revision": calibration["revision"],
        "constant_weight": round(json.loads(Path("docs/smoothing/run.json").read_text())["chosen_weight"], 6),
        "gaussian_sigma_frames": float(chosen["gaussian_sigma_frames"]),
        "kalman_process_noise": float(chosen["kalman_process_noise"]),
        "l1_corner_proximity": float(chosen["l1_corner_proximity"]),
        "hybrid_process_noise": q, "hybrid_proximity": p,
    }


def paths_for(estimated, rejected, settings):
    old = smoother_paths(estimated, rejected, settings["constant_weight"])
    return {
        "original": old["original"], "fixed_long": old["fixed_long"], "constant": old["constant"],
        "adaptive": old["adaptive"],
        "gaussian": smooth_gaussian(estimated, settings["gaussian_sigma_frames"]),
        "kalman": smooth_kalman(estimated, settings["kalman_process_noise"], FPS),
        "l1": smooth_l1(estimated, SIZE),
        "l1_corners": smooth_l1_corners(estimated, SIZE, settings["l1_corner_proximity"]),
        "kalman_l1": smooth_kalman_l1(estimated, SIZE, FPS, settings["hybrid_process_noise"],
                                      settings["hybrid_proximity"]),
    }


def main(output_dir, cases_path=Path("data/fresh_cases.csv"), name="fresh_holdout"):
    cv2.setNumThreads(1)
    output_dir = Path(output_dir)
    settings = frozen_settings()
    cases = [case for case in load_cases(cases_path) if case["split"] == "held_out"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            truth, noisy, windows = motion_paths(case)
            estimated, rejected = write_pair(Path(tmp) / case["clip_id"], case, truth, noisy)["noisy"]
            for method, trajectory in paths_for(estimated, rejected, settings).items():
                actual, area, attenuated = apply_correction(estimated, trajectory, noisy, 0.90)
                error = error_signals(truth, actual, truth)["target_rms_px"]
                for window, start, stop in windows:
                    rows.append({"clip_id": case["clip_id"], "motion": case["motion"], "method": method,
                                 "window": window, "target_rms_px": round(point_rms(error[start:stop + 1]), 6),
                                 "retained_area": round(area, 6), "attenuated_frames": attenuated})
            print(case["clip_id"], flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def mean(method, full):
        values = [r["target_rms_px"] for r in rows if r["method"] == method and (r["window"] == "full") == full]
        return round(float(np.mean(values)), 4)

    full_by_clip = {}
    for r in rows:
        if r["window"] == "full":
            full_by_clip.setdefault(r["clip_id"], {})[r["method"]] = r["target_rms_px"]
    summary = {
        "revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "crop_floor": 0.90, "settings": settings,
        "cases": [case["clip_id"] for case in cases],
        "mean_target_rms_px": {m: {"full": mean(m, True), "transitions": mean(m, False)} for m in METHODS},
        "beats_kalman_clips": {m: sum(c[m] < c["kalman"] for c in full_by_clip.values())
                               for m in METHODS if m != "kalman"},
        "best_method_per_clip": {cid: min(c, key=c.get) for cid, c in full_by_clip.items()},
    }
    (output_dir / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    for method in METHODS:
        print(f"{method:12s} full {summary['mean_target_rms_px'][method]['full']:.3f}"
              f"  transitions {summary['mean_target_rms_px'][method]['transitions']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
