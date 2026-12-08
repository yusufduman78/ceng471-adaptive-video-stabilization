"""Development-only calibration of the Gaussian sigma and Kalman process noise."""
import json
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_smoothing import write_pair
from stabilizer.smoothing_study import load_cases, motion_paths, apply_correction, error_signals, point_rms, fixed_paths
from stabilizer.trajectory import similarity_matrices
from stabilizer.classic_smoothers import smooth_gaussian, smooth_kalman
from stabilizer.l1_path import L1_ROTATION_SHARE, PAPER_WEIGHTS, smooth_l1
from generate_fixture import FPS, HEIGHT, WIDTH
from scripts.study_io import source_revision

cv2.setNumThreads(1)
cases = [c for c in load_cases(Path("data/smoothing_cases.csv")) if c["split"] == "dev"]
data = []
with tempfile.TemporaryDirectory() as tmp:
    for case in cases:
        truth, noisy, _ = motion_paths(case)
        estimated, _ = write_pair(Path(tmp) / case["clip_id"], case, truth, noisy)["noisy"]
        data.append((case["clip_id"], truth, noisy, estimated))

def score(make):
    per = []
    for _, truth, noisy, est in data:
        actual, _, _ = apply_correction(est, make(est), noisy, 0.90)
        per.append(point_rms(error_signals(truth, actual, truth)["target_rms_px"]))
    return float(np.mean(per)), [round(v, 3) for v in per]

out = {"revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
       "numpy": np.__version__, "fps": FPS, "crop_floor": 0.90, "metric": "mean target RMS (px), development cases only",
       "cases": [d[0] for d in data]}
out["fixed_long"] = score(lambda e: similarity_matrices(fixed_paths(e)[1]))
out["constant_0.30"] = score(lambda e: similarity_matrices(fixed_paths(e)[1] + 0.30 * (fixed_paths(e)[0] - fixed_paths(e)[1])))
sigmas = np.round(np.arange(1.0, 8.01, 0.25), 2)
out["gaussian"] = {float(s): score(lambda e, s=s: smooth_gaussian(e, s)) for s in sigmas}
qs = [float(f"{q:.3g}") for q in np.logspace(1, 6, 26)]
out["kalman"] = {q: score(lambda e, q=q: smooth_kalman(e, q, FPS)) for q in qs}
proximities = [0.0, 0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
out["l1"] = {"weights": PAPER_WEIGHTS, "rotation_share": L1_ROTATION_SHARE,
             "by_proximity": {p: score(lambda e, p=p: smooth_l1(e, (WIDTH, HEIGHT), 0.90, L1_ROTATION_SHARE, PAPER_WEIGHTS, p))
                              for p in proximities}}
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
best_s = min(out["gaussian"], key=lambda s: out["gaussian"][s][0])
best_q = min(out["kalman"], key=lambda q: out["kalman"][q][0])
print("fixed_long", out["fixed_long"]); print("constant", out["constant_0.30"])
print("gaussian best sigma", best_s, out["gaussian"][best_s])
for s in (2.0, 3.0, 3.75, 4.0, 5.0, 6.0): print("  sigma", s, out["gaussian"][s][0])
print("kalman best q", best_q, out["kalman"][best_q])
for q in qs[::3]: print("  q", q, round(out["kalman"][q][0], 4))
best_p = min(out["l1"]["by_proximity"], key=lambda p: out["l1"]["by_proximity"][p][0])
print("l1 best proximity", best_p, out["l1"]["by_proximity"][best_p])
