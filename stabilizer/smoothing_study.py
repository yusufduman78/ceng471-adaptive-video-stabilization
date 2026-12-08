"""Controlled synthetic motion and trajectory replay for comparing smoothers."""
import csv

import numpy as np

from generate_fixture import FPS, HEIGHT, WIDTH
from scripts.study_io import safe_case_id
from stabilizer.evaluation import project
from stabilizer.render import constrain_corrections
from stabilizer.trajectory import (
    correction_matrices, path_parameters, similarity_matrices, smooth_adaptive, smooth_fixed,
)


FRAME_COUNT = 128
RADII_SECONDS = (0.125, 0.25)
RADII = tuple(round(FPS * seconds) for seconds in RADII_SECONDS)
CROP_FLOORS = (0.85, 0.90, 0.95)
METHODS = ("original", "fixed_short", "fixed_long", "constant", "constant_guarded", "adaptive")
MOTIONS = {"stationary", "steady_pan", "abrupt_pan", "gradual_pan", "roll_zoom"}
PATTERNS = {"tone", "mixed", "burst", "chirp"}


def load_cases(path):
    with path.open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    splits = {"dev", "held_out"}
    if {case["split"] for case in cases} != splits:
        raise ValueError("The case list needs development and held-out splits.")
    for field in ("clip_id", "texture_seed", "shake_seed"):
        if len({case[field] for case in cases}) != len(cases):
            raise ValueError(f"Every {field} must be unique.")
    for case in cases:
        if not safe_case_id(case["clip_id"]):
            raise ValueError(f"Invalid clip ID {case['clip_id']!r}.")
        if case["motion"] not in MOTIONS or case["pattern"] not in PATTERNS:
            raise ValueError(f"Unknown motion or shake pattern in {case['clip_id']}.")
        frequency = float(case["frequency_hz"])
        amplitude = float(case["amplitude_px"])
        if not 0 < frequency * 1.4 < FPS / 2 or not 0 <= amplitude < 20:
            raise ValueError(f"Shake frequency or amplitude out of range in {case['clip_id']}.")
    return cases


def _centered_transform(parameters):
    path = similarity_matrices(parameters)
    center = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
    path[:, :2, 2] += center - path[:, :2, :2] @ center
    return path


def motion_paths(case):
    """Return intended and perturbed transforms and truth-defined transition windows."""
    frame = np.arange(FRAME_COUNT)
    parameters = np.zeros((FRAME_COUNT, 4))
    motion = case["motion"]
    ramp = np.clip((frame - 32) / 64, 0, 1)
    ease = ramp ** 2 * (3 - 2 * ramp)
    events = []
    if motion == "steady_pan":
        parameters[:, 0] = frame * 0.30
    elif motion in ("abrupt_pan", "gradual_pan"):
        motion_fraction = ramp if motion == "abrupt_pan" else ease
        parameters[:, 0] = motion_fraction * 33
        parameters[:, 1] = motion_fraction * -7
        events = [("pan_start", 32), ("pan_stop", 96)]
        if motion == "gradual_pan":
            events.append(("peak_velocity", 64))
    elif motion == "roll_zoom":
        parameters[:, 2] = 0.078 * ease
        parameters[:, 3] = 0.075 * ease
        events = [("roll_zoom_start", 32), ("roll_zoom_stop", 96)]

    amplitude = float(case["amplitude_px"])
    frequency = float(case["frequency_hz"])
    time = frame / FPS
    phases = np.random.default_rng(int(case["shake_seed"])).uniform(0, 2 * np.pi, 3)
    pattern = case["pattern"]
    cycles = frequency * time
    if pattern == "chirp":
        cycles = frequency * (0.60 * time + 0.40 * time**2 / time[-1])
    shake = np.sin(2 * np.pi * cycles[:, None] * [1.0, 0.83, 0.68] + phases)
    if pattern == "mixed":
        shake += 0.40 * np.sin(2 * np.pi * (0.55 * frequency) * time[:, None] + phases[::-1])
    envelope = np.sin(np.pi / 2 * np.minimum(1, np.minimum(frame, frame[-1] - frame) / 8)) ** 2
    if pattern == "burst":
        center = np.random.default_rng(int(case["shake_seed"]) + 1).uniform(43, 84)
        envelope *= 0.20 + 0.80 * np.exp(-0.5 * ((frame - center) / 10) ** 2)
    jitter = np.zeros_like(parameters)
    jitter[:, :3] = amplitude * envelope[:, None] * shake * [1.0, 0.65, 0.0016]

    radius = round(0.25 * FPS)
    windows = [("full", 0, FRAME_COUNT - 1)]
    for name, center in sorted(events, key=lambda event: event[1]):
        windows.append((name, center - radius, center + radius))
    return _centered_transform(parameters), _centered_transform(parameters + jitter), windows


def fixed_paths(estimated, fps=FPS):
    radii = (min(round(fps * seconds), len(estimated) - 1) for seconds in RADII_SECONDS)
    return tuple(path_parameters(smooth_fixed(estimated, radius)) for radius in radii)


def smoother_paths(estimated, rejected, weight, *, frame_size=(WIDTH, HEIGHT), fps=FPS):
    short, long = fixed_paths(estimated, fps)
    radii = (min(round(fps * seconds), len(estimated) - 1) for seconds in RADII_SECONDS)
    trend_radius = max(2, round(fps * RADII_SECONDS[1]))
    valid = np.ones(len(estimated) - 1, dtype=bool)
    valid[np.asarray(rejected, dtype=int) - 1] = False
    adaptive, details = smooth_adaptive(
        estimated, *radii, trend_radius, frame_size, fps, valid_steps=valid
    )
    return {
        "original": estimated,
        "fixed_short": similarity_matrices(short),
        "fixed_long": similarity_matrices(long),
        "constant": similarity_matrices(long + weight * (short - long)),
        "constant_guarded": similarity_matrices(
            long + weight * details["supported_frames"][:, None] * (short - long)
        ),
        "adaptive": adaptive,
    }


def apply_correction(estimated, trajectory, truth, floor):
    corrected = correction_matrices(estimated, trajectory)
    applied, crop, strengths = constrain_corrections(corrected, WIDTH, HEIGHT, floor)
    left, top, right, bottom = crop
    return applied @ truth, (right - left) * (bottom - top) / (WIDTH * HEIGHT), int((strengths < 1).sum())


def error_signals(clean_output, noisy_output, intended):
    """Split known total error into clean intent distortion and shake response."""
    x, y = np.meshgrid(np.linspace(0.15, 0.85, 5) * (WIDTH - 1),
                       np.linspace(0.15, 0.85, 5) * (HEIGHT - 1))
    grid = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    clean, noisy, goal = (project(path, grid) for path in (clean_output, noisy_output, intended))
    return {
        "target_rms_px": noisy - goal,
        "clean_distortion_rms_px": clean - goal,
        "shake_response_rms_px": noisy - clean,
    }


def point_rms(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors ** 2, axis=-1))))
