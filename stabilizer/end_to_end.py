"""Compose the evaluated LK, geometry, smoothing, and crop stages."""
import cv2
import numpy as np

from stabilizer.affine_geometry import affine_interpolator, smooth_affine, smooth_affine_blend
from stabilizer.geometric_models import FITTERS
from stabilizer.geometric_study import frame_correspondences
from stabilizer.render import constrain_corrections, similarity_interpolator
from stabilizer.smoothing_study import RADII_SECONDS, fixed_paths
from stabilizer.trajectory import compose_path, correction_matrices, similarity_matrices, smooth_adaptive, smooth_fixed


CONFIGURATIONS = {
    "fixed": ("similarity", "fixed"),
    "adaptive": ("similarity", "adaptive"),
    "constant": ("similarity", "constant"),
    "affine_fixed": ("affine", "fixed"),
    "affine_constant": ("affine", "constant"),
}
PRIMARY_FLOOR = 0.90
SENSITIVITY_FLOORS = (0.85, PRIMARY_FLOOR, 0.95, 0.98)
SENSITIVITY_CASES = ("test_abrupt_burst", "shear_b", "walk_street", "walk_courtyard")
PREVIEW_CASES = ("test_abrupt_burst", "shear_b", "walk_street", "walk_courtyard")
TIMED_CASES = ("walk_street", "walk_courtyard")


def fit_path(pairs, geometry):
    fit = FITTERS[geometry]
    cv2.setRNGSeed(471)
    steps, valid = zip(*(fit(*pair) if pair is not None else (np.eye(3), False) for pair in pairs))
    return compose_path(steps), np.asarray(valid)


def required_corrections(path, valid, mode, fps, size, weight):
    geometry, smoother = CONFIGURATIONS[mode]
    short, long = (min(round(fps * seconds), len(path) - 1) for seconds in RADII_SECONDS)
    if geometry == "affine":
        desired = (smooth_affine(path, long) if smoother == "fixed"
                   else smooth_affine_blend(path, short, long, weight))
    elif smoother == "fixed":
        desired = smooth_fixed(path, long)
    elif smoother == "constant":
        short_params, long_params = fixed_paths(path, fps)
        desired = similarity_matrices(long_params + weight * (short_params - long_params))
    else:
        trend = max(2, round(fps * RADII_SECONDS[1]))
        desired, _ = smooth_adaptive(path, short, long, trend, size, fps, valid_steps=valid)
    return correction_matrices(path, desired)


def crop_corrections(required, mode, size, floor):
    geometry, _ = CONFIGURATIONS[mode]
    interpolator = affine_interpolator if geometry == "affine" else similarity_interpolator
    return constrain_corrections(required, *size, floor, interpolator=interpolator)


def evaluate_corrections(frames, fps, floors, weight):
    """Share LK and fitted paths across full-clip accuracy comparisons."""
    height, width = frames[0].shape[:2]
    size = (width, height)
    pairs = frame_correspondences(frames)
    paths = {geometry: fit_path(pairs, geometry) for geometry in ("similarity", "affine")}
    original = (np.repeat(np.eye(3)[None], len(frames), axis=0), (0, 0, width, height), np.ones(len(frames)))
    outputs = {floor: {"original": original} for floor in floors}
    rejections = {"original": None}
    for mode, (geometry, _) in CONFIGURATIONS.items():
        path, valid = paths[geometry]
        rejections[mode] = int(np.count_nonzero(~valid))
        required = required_corrections(path, valid, mode, fps, size, weight)
        for floor, modes in outputs.items():
            modes[mode] = crop_corrections(required, mode, size, floor)
    return outputs, rejections


def shared_crop(outputs):
    """Intersect all valid crop boxes for a matched-area display."""
    boxes = np.asarray([values[1] for values in outputs.values()])
    return tuple(int(value) for value in np.r_[boxes[:, :2].max(axis=0), boxes[:, 2:].min(axis=0)])
