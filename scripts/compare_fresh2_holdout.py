"""One-time test of the adaptive Kalman on the second sealed batch (20 cases).

The adaptive Kalman was designed after the first fresh batch had been opened,
so it is tested here on data/fresh2_cases.csv, next to the frozen methods of
the second round for comparison. Settings come from
docs/adaptive-kalman/calibration.json and docs/hybrid/calibration.json
(development cases only). Run it once, after the settings are committed.

Usage: python scripts/compare_fresh2_holdout.py docs/adaptive-kalman
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.compare_fresh_holdout as base
from generate_fixture import FPS
from stabilizer.classic_smoothers import smooth_adaptive_kalman

base.METHODS = ("original", "constant", "adaptive", "gaussian", "kalman", "adaptive_kalman", "l1_corners", "kalman_l1")
first_round_paths = base.paths_for
first_round_settings = base.frozen_settings


def frozen_settings():
    settings = first_round_settings()
    calibration = json.loads(Path("docs/adaptive-kalman/calibration.json").read_text())
    settings["adaptive_kalman_calibration_revision"] = calibration["revision"]
    settings["adaptive_kalman"] = {key: float(value) for key, value in
                                   (part.split("=") for part in calibration["chosen"].split(","))}
    return settings


def paths_for(estimated, rejected, settings):
    paths = first_round_paths(estimated, rejected, settings)
    paths["adaptive_kalman"] = smooth_adaptive_kalman(estimated, FPS, **settings["adaptive_kalman"])
    return {method: paths[method] for method in base.METHODS}


if __name__ == "__main__":
    base.frozen_settings, base.paths_for = frozen_settings, paths_for
    base.main(sys.argv[1], Path("data/fresh2_cases.csv"), "fresh2_holdout")
