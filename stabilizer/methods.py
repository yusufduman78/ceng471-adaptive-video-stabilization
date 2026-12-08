"""One registry of camera-path smoothers with their frozen settings.

Every method turns an estimated first-to-current camera path into the
desired (smoothed) path. The command-line tool and the demo web app both use
this registry, so they run exactly the settings reported in the studies.
tests/test_methods.py checks these values against the calibration records.
"""
import numpy as np

from stabilizer.classic_smoothers import smooth_adaptive_kalman, smooth_gaussian, smooth_kalman
from stabilizer.l1_path import smooth_kalman_l1, smooth_l1_corners
from stabilizer.smoothing_study import RADII_SECONDS
from stabilizer.trajectory import smooth_adaptive, smooth_constant, smooth_fixed

# Second-round development calibration (docs/hybrid/calibration.json and
# docs/adaptive-kalman/calibration.json), 19 synthetic cases at 24 fps.
SETTINGS = {
    "constant_weight": 0.30,                       # docs/smoothing/run.json
    "gaussian_sigma_seconds": 5.5 / 24,
    "kalman_process_noise": 25.1,
    "adaptive_kalman": {"calm": 3.0, "moving": 100.0, "acceleration_px": 0.02},
    "l1_corner_proximity": 5.0,
    "hybrid_process_noise": 250.0,
    "hybrid_proximity": 3.0,
}


def _radii(count, fps):
    return [min(round(fps * seconds), count - 1) for seconds in RADII_SECONDS]


def _fixed(path, valid, fps, size):
    return smooth_fixed(path, _radii(len(path), fps)[1])


def _constant(path, valid, fps, size):
    short, long = _radii(len(path), fps)
    return smooth_constant(path, short, long, SETTINGS["constant_weight"])


def _first_adaptive(path, valid, fps, size):
    short, long = _radii(len(path), fps)
    trend = max(2, round(fps * RADII_SECONDS[1]))
    desired, _ = smooth_adaptive(path, short, long, trend, size, fps, valid_steps=valid)
    return desired


METHODS = {
    "kalman_l1": {
        "label": "Kalman → L1 hybrid",
        "summary": "A light Kalman pass removes shake, then L1 splits the motion into still, steady, and easing "
                   "pieces inside the crop. Best at pan starts and stops; plans the crop, so frames are rarely shrunk.",
        "smooth": lambda path, valid, fps, size: smooth_kalman_l1(
            path, size, fps, SETTINGS["hybrid_process_noise"], SETTINGS["hybrid_proximity"]),
    },
    "adaptive_kalman": {
        "label": "Adaptive Kalman",
        "summary": "Two Kalman passes: smooth hard where the camera is steady, follow closely where it starts, "
                   "stops, or turns. Lowest average error on the synthetic tests.",
        "smooth": lambda path, valid, fps, size: smooth_adaptive_kalman(path, fps, **SETTINGS["adaptive_kalman"]),
    },
    "kalman": {
        "label": "Kalman (RTS)",
        "summary": "Constant-velocity Kalman filter with a backward smoothing pass. A strong classic baseline.",
        "smooth": lambda path, valid, fps, size: smooth_kalman(path, SETTINGS["kalman_process_noise"], fps),
    },
    "l1": {
        "label": "L1 optimal path",
        "summary": "Linear program after Grundmann et al. (2011) with the crop-corner rule; prefers still, "
                   "constant-speed, and easing segments.",
        "smooth": lambda path, valid, fps, size: smooth_l1_corners(path, size, SETTINGS["l1_corner_proximity"]),
    },
    "gaussian": {
        "label": "Gaussian",
        "summary": "Weighted moving average with bell-curve weights (Matsushita et al. 2006).",
        "smooth": lambda path, valid, fps, size: smooth_gaussian(path, SETTINGS["gaussian_sigma_seconds"] * fps),
    },
    "fixed": {
        "label": "Fixed window",
        "summary": "Plain moving average over ±0.25 s. The project's starting point.",
        "smooth": _fixed,
    },
    "constant": {
        "label": "Constant blend",
        "summary": "Fixed blend of a short and a long moving average (weight 0.30).",
        "smooth": _constant,
    },
    "adaptive": {
        "label": "First adaptive rule",
        "summary": "The project's first adaptive rule: switches between short and long averages by motion.",
        "smooth": _first_adaptive,
    },
}
DEFAULT_METHOD = "kalman_l1"


def smooth_path(method, path, valid, fps, size):
    """Desired camera path for `method`. `valid` marks reliable frame-to-frame steps."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}.")
    return METHODS[method]["smooth"](path, np.asarray(valid, dtype=bool), fps, size)
