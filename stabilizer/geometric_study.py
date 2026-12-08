"""Known frame geometry and isolated shared-correspondence measurement."""
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from generate_fixture import FPS, HEIGHT, WIDTH
from stabilizer.affine_geometry import affine_interpolator, smooth_affine
from stabilizer.evaluation import project
from stabilizer.geometric_models import FITTERS
from stabilizer.motion import track_correspondences
from stabilizer.render import constrain_corrections, similarity_interpolator, warp_and_crop
from stabilizer.trajectory import compose_path, correction_matrices, similarity_matrices, smooth_fixed


FRAME_COUNT = 120


def known_paths(case):
    """Build centered single-axis perturbations around a shared intended pan."""
    operation = case["operation"]
    frame = np.arange(FRAME_COUNT)
    progress = np.clip((frame - 24) / 72, 0, 1)
    target_params = np.zeros((FRAME_COUNT, 4))
    target_params[:, 0] = 24 * progress
    edge = np.minimum(1, np.minimum(frame, frame[-1] - frame) / 8)
    phase = 2 * np.pi * float(case["frequency_hz"]) * frame / FPS + float(case["phase"])
    jitter = float(case["amplitude"]) * edge * np.sin(phase)
    noisy_params = target_params.copy()
    if operation == "translation":
        noisy_params[:, 0] += jitter
        noisy_params[:, 1] -= 0.55 * jitter
    elif operation == "roll":
        noisy_params[:, 2] = jitter
    elif operation == "zoom":
        noisy_params[:, 3] = jitter
    elif operation != "shear":
        raise ValueError(f"Unsupported test operation {operation}.")
    intended, noisy = similarity_matrices(target_params), similarity_matrices(noisy_params)
    if operation == "shear":
        noisy[:, 0, 1] = jitter
    center = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
    noisy[:, :2, 2] += center - noisy[:, :2, :2] @ center
    return intended, noisy


def frame_correspondences(frames):
    """Acquire one immutable sequence of LK point pairs for every fit."""
    grays = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames)
    previous = next(grays)
    pairs = []
    for current in grays:
        pairs.append(track_correspondences(previous, current))
        previous = current
    return pairs


def fit_all(pairs):
    steps, accepted, timings = {}, {}, {}
    for mode, fit in FITTERS.items():
        elapsed = []
        for _ in range(3):
            cv2.setRNGSeed(471)
            start = perf_counter()
            output = [fit(*pair) if pair is not None else (np.eye(3), False) for pair in pairs]
            elapsed.append((perf_counter() - start) * 1000 / len(pairs))
        steps[mode] = np.stack([item[0] for item in output])
        accepted[mode] = np.array([item[1] for item in output])
        timings[mode] = median(elapsed)
    return steps, accepted, timings


def prepare_corrections(steps, width, height, fps, floor, *, mode):
    path = compose_path(steps)
    radius = min(round(fps * 0.25), len(path) - 1)
    if mode == "affine":
        desired = smooth_affine(path, radius)
        interpolator = affine_interpolator
    else:
        desired = smooth_fixed(path, radius)
        interpolator = similarity_interpolator
    required = correction_matrices(path, desired)
    return constrain_corrections(required, width, height, floor, interpolator=interpolator)


def grid_rms(first, second, width, height):
    x, y = np.meshgrid(np.linspace(0.15, 0.85, 5) * (width - 1),
                       np.linspace(0.15, 0.85, 5) * (height - 1))
    grid = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    error = project(first, grid) - project(second, grid)
    return float(np.sqrt(np.mean(np.sum(error ** 2, axis=-1))))


def measure_warp_ms(frames, corrections, crop):
    samples = []
    for _ in range(3):
        start = perf_counter()
        for frame, correction in zip(frames, corrections):
            warp_and_crop(frame, correction, crop, two_pass=True)
        samples.append((perf_counter() - start) * 1000 / len(frames))
    return median(samples)
