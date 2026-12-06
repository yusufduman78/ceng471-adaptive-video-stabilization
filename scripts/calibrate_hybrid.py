"""Development-only calibration for the second smoothing round (19 cases).

Every method gets its single setting chosen on the same 19 development cases:
the 4 original ones in data/smoothing_cases.csv and the 15 in
data/fresh_cases.csv. The Gaussian and Kalman settings are recalibrated here so
they are not at a disadvantage against the hybrid, which has two settings. No
held-out case is opened.

Usage: python scripts/calibrate_hybrid.py docs/hybrid/calibration.json
"""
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
from stabilizer.l1_path import smooth_kalman_l1, smooth_l1_corners
from stabilizer.smoothing_study import apply_correction, error_signals, load_cases, motion_paths, point_rms

CASE_FILES = (Path("data/smoothing_cases.csv"), Path("data/fresh_cases.csv"))
SIZE = (WIDTH, HEIGHT)


def development_cases():
    return [case for path in CASE_FILES for case in load_cases(path) if case["split"] == "dev"]


def estimate_all(cases):
    data = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:
            truth, noisy, windows = motion_paths(case)
            estimated, _ = write_pair(Path(tmp) / case["clip_id"], case, truth, noisy)["noisy"]
            data.append((truth, noisy, estimated, windows))
    return data


def score(data, make):
    """Mean target RMS over full clips (the selection metric) and over transition windows."""
    full, transitions = [], []
    for truth, noisy, estimated, windows in data:
        actual, _, _ = apply_correction(estimated, make(estimated), noisy, 0.90)
        error = error_signals(truth, actual, truth)["target_rms_px"]
        for name, start, stop in windows:
            (full if name == "full" else transitions).append(point_rms(error[start:stop + 1]))
    return [round(float(np.mean(full)), 4), round(float(np.mean(transitions)), 4)]


def main(output):
    cv2.setNumThreads(1)
    cases = development_cases()
    data = estimate_all(cases)
    record = {
        "revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "fps": FPS, "crop_floor": 0.90,
        "metric": "[mean target RMS over full clips, mean over transition windows] (px); full clips select",
        "cases": [case["clip_id"] for case in cases],
        "gaussian_sigma_frames": {float(s): score(data, lambda e, s=s: smooth_gaussian(e, s))
                                  for s in np.round(np.arange(1.0, 8.01, 0.5), 2)},
        "kalman_process_noise": {q: score(data, lambda e, q=q: smooth_kalman(e, q, FPS))
                                 for q in (5.0, 10.0, 15.0, 25.1, 40.0, 60.0, 100.0, 250.0)},
        "l1_corner_proximity": {p: score(data, lambda e, p=p: smooth_l1_corners(e, SIZE, p))
                                for p in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)},
        "hybrid": {f"q={q},p={p}": score(data, lambda e, q=q, p=p: smooth_kalman_l1(e, SIZE, FPS, q, p))
                   for q in (25.1, 60.0, 100.0, 250.0, 1000.0, 4000.0) for p in (1.0, 2.0, 3.0, 5.0)},
    }
    record["chosen"] = {name: min(record[name], key=lambda key: record[name][key][0])
                        for name in ("gaussian_sigma_frames", "kalman_process_noise", "l1_corner_proximity", "hybrid")}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(record, indent=1) + "\n")
    for name, key in record["chosen"].items():
        print(name, key, record[name][key])


if __name__ == "__main__":
    main(sys.argv[1])
