"""Generate an MP4 with reproducible, known image motion."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT, FPS = 320, 240, 24
SCENARIOS = ("stationary_shake", "steady_pan", "alternating_pan", "pan_start_stop")


def _similarity_path(dx, dy, angle):
    """Build first-to-frame 3x3 similarity transforms with unit scale."""
    matrices = np.repeat(np.eye(3)[None], len(dx), axis=0)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    matrices[:, 0, 0] = cosine
    matrices[:, 0, 1] = -sine
    matrices[:, 0, 2] = dx
    matrices[:, 1, 0] = sine
    matrices[:, 1, 1] = cosine
    matrices[:, 1, 2] = dy
    return matrices


def _build_paths(frame_count, scenario, shake_scale):
    frames = np.arange(frame_count, dtype=float)
    intended = np.repeat(np.eye(3)[None], frame_count, axis=0)

    if scenario == "pan_start_stop":
        progress = np.linspace(0, 1, frame_count)
        intended[:, 0, 2] = 24 * np.clip((progress - 0.25) / 0.5, 0, 1)
        noisy = intended.copy()
        if shake_scale != 1.0:
            noisy[:, 0, 2] += shake_scale * 5 * np.sin(np.pi * frames / 2)
            noisy[:, 1, 2] += shake_scale * 3 * np.sin(2 * np.pi * frames / 5)
        else:
            noisy[:, 0, 2] += 5 * np.sin(np.pi * frames / 2)
            noisy[:, 1, 2] += 3 * np.sin(2 * np.pi * frames / 5)
        return intended, noisy

    if scenario == "stationary_shake":
        dx = shake_scale * (4.5 * np.sin(np.pi * frames / 2) + 2.0 * np.sin(2 * np.pi * frames / 7))
        dy = shake_scale * (3.5 * np.sin(2 * np.pi * frames / 5) + 1.5 * np.sin(2 * np.pi * frames / 3))
        angle = shake_scale * 0.012 * np.sin(2 * np.pi * frames / 6)
        return intended, _similarity_path(dx, dy, angle)

    if scenario == "steady_pan":
        intended[:, 0, 2] = 0.35 * frames
        intended[:, 1, 2] = -0.08 * frames
        dx = intended[:, 0, 2] + shake_scale * 4.5 * np.sin(np.pi * frames / 2)
        dy = intended[:, 1, 2] + shake_scale * 3.0 * np.sin(2 * np.pi * frames / 5)
        angle = shake_scale * 0.010 * np.sin(2 * np.pi * frames / 6)
        return intended, _similarity_path(dx, dy, angle)

    if scenario == "alternating_pan":
        steps = np.arange(max(0, frame_count - 1))
        quarters = (4 * steps) // max(1, frame_count - 1)
        speeds = np.where((quarters % 2) == 0, 0.15, 0.60)
        if frame_count > 1:
            intended[1:, 0, 2] = np.cumsum(speeds)
        dx = intended[:, 0, 2] + shake_scale * 4.0 * np.sin(np.pi * frames / 2)
        dy = shake_scale * 2.5 * np.sin(2 * np.pi * frames / 5)
        angle = shake_scale * 0.008 * np.sin(2 * np.pi * frames / 6)
        return intended, _similarity_path(dx, dy, angle)

    raise ValueError(f"Unsupported synthetic scenario: {scenario}")


def fixture_frames(seed, frame_count, scenario="pan_start_stop", shake_scale=1.0):
    """Render textured synthetic frames alongside intended and noisy trajectories."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Scenario must be one of {SCENARIOS}, got {scenario!r}.")
    if not math.isfinite(shake_scale) or shake_scale < 0:
        raise ValueError("Shake scale must be finite and nonnegative.")

    intended, noisy = _build_paths(frame_count, scenario, float(shake_scale))
    return render_trajectory(seed, noisy), intended, noisy


def render_trajectory(seed, path):
    """Render a deterministic textured scene under a sequence of transforms."""
    max_shift = float(np.max(np.abs(path[:, :2, 2]))) if len(path) else 0.0
    max_angle = float(np.max(np.abs(np.arctan2(path[:, 1, 0], path[:, 0, 0])))) if len(path) else 0.0
    rot_reach = math.hypot(WIDTH, HEIGHT) * 0.5 * math.sin(max_angle)
    margin = 60 if (max_shift + rot_reach) <= 52 else math.ceil(max_shift + rot_reach) + 12

    random = np.random.default_rng(seed)
    scene_width, scene_height = WIDTH + 2 * margin, HEIGHT + 2 * margin
    background = np.full((scene_height, scene_width, 3), (34, 48, 58), dtype=np.uint8)
    for _ in range(230):
        x, y = random.integers([0, 0], [scene_width, scene_height]).tolist()
        w, h = random.integers(5, 25, size=2).tolist()
        color = tuple(random.integers(65, 255, size=3).tolist())
        cv2.rectangle(background, (x, y), (x + w, y + h), color, -1)

    viewport = np.array([[1.0, 0.0, -margin], [0.0, 1.0, -margin], [0.0, 0.0, 1.0]])
    return [
        cv2.warpAffine(background, (transform @ viewport)[:2], (WIDTH, HEIGHT))
        for transform in path
    ]


def write_fixture(output, seed=471, frame_count=96, scenario="pan_start_stop", shake_scale=1.0, truth_output=None):
    """Write a synthetic MP4 fixture and its ground-truth trajectory JSON."""
    frames, intended, noisy = fixture_frames(seed, frame_count, scenario=scenario, shake_scale=shake_scale)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise ValueError(f"Could not open MP4 output {output}.")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    truth_path = Path(truth_output) if truth_output is not None else output.with_suffix(".json")
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth = {
        "seed": seed,
        "scenario": scenario,
        "frame_count": frame_count,
        "shake_scale": float(shake_scale),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "intended_path": intended.tolist(),
        "noisy_path": noisy.tolist(),
    }
    truth_path.write_text(json.dumps(truth, indent=2) + "\n")
    return truth_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=471)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--scenario", choices=SCENARIOS, default="pan_start_stop")
    parser.add_argument("--shake-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.frames < 2 or args.seed < 0 or args.output.suffix.lower() != ".mp4":
        parser.error("Use an MP4 output, a nonnegative seed, and at least two frames.")
    if not math.isfinite(args.shake_scale) or args.shake_scale < 0:
        parser.error("Shake scale must be finite and nonnegative.")

    try:
        write_fixture(args.output, seed=args.seed, frame_count=args.frames, scenario=args.scenario, shake_scale=args.shake_scale)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
