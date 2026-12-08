"""Development-only calibration of the adaptive Kalman (19 cases, as in calibrate_hybrid.py).

Usage: python scripts/calibrate_adaptive_kalman.py docs/adaptive-kalman/calibration.json
"""
import json
import platform
import sys
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_fixture import FPS
from scripts.calibrate_hybrid import development_cases, estimate_all, score
from scripts.study_io import source_revision
from stabilizer.classic_smoothers import smooth_adaptive_kalman, smooth_kalman

CALM = (3.0, 5.0, 7.0, 10.0)
MOVING = (100.0, 200.0, 400.0, 800.0)
ACCELERATION_PX = (0.02, 0.04, 0.05, 0.07, 0.1)


def main(output):
    cv2.setNumThreads(1)
    cases = development_cases()
    data = estimate_all(cases)
    grid = {f"calm={c},moving={m},acceleration_px={a}":
            score(data, lambda e, c=c, m=m, a=a: smooth_adaptive_kalman(e, FPS, c, m, a))
            for c, m, a in product(CALM, MOVING, ACCELERATION_PX)}
    record = {
        "revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "fps": FPS, "crop_floor": 0.90,
        "metric": "[mean target RMS over full clips, mean over transition windows] (px); full clips select",
        "cases": [case["clip_id"] for case in cases],
        "kalman_25.1_reference": score(data, lambda e: smooth_kalman(e, 25.1, FPS)),
        "adaptive_kalman": grid,
        "chosen": min(grid, key=lambda key: grid[key][0]),
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(record, indent=1) + "\n")
    print("reference kalman", record["kalman_25.1_reference"])
    print("chosen", record["chosen"], grid[record["chosen"]])
    for key in sorted(grid, key=lambda k: grid[k][0])[:6]:
        print("  ", key, grid[key])


if __name__ == "__main__":
    main(sys.argv[1])
