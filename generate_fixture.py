"""Generate an MP4 with reproducible, known image motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT, FPS = 320, 240, 24


def fixture_frames(seed, frame_count):
    random = np.random.default_rng(seed)
    margin = 60
    scene_width, scene_height = WIDTH + 2 * margin, HEIGHT + 2 * margin
    background = np.full((scene_height, scene_width, 3), (34, 48, 58), dtype=np.uint8)
    for _ in range(230):
        x, y = random.integers([0, 0], [scene_width, scene_height]).tolist()
        w, h = random.integers(5, 25, size=2).tolist()
        color = tuple(random.integers(65, 255, size=3).tolist())
        cv2.rectangle(background, (x, y), (x + w, y + h), color, -1)

    frames = np.arange(frame_count)
    progress = np.linspace(0, 1, frame_count)
    intended = np.repeat(np.eye(3)[None], frame_count, axis=0)
    intended[:, 0, 2] = 24 * np.clip((progress - 0.25) / 0.5, 0, 1)
    noisy = intended.copy()
    noisy[:, 0, 2] += 5 * np.sin(np.pi * frames / 2)
    noisy[:, 1, 2] += 3 * np.sin(2 * np.pi * frames / 5)
    viewport = np.array([[1., 0., -margin], [0., 1., -margin], [0., 0., 1.]])
    rendered = [
        cv2.warpAffine(background, (transform @ viewport)[:2], (WIDTH, HEIGHT))
        for transform in noisy
    ]
    return rendered, intended, noisy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=471)
    parser.add_argument("--frames", type=int, default=96)
    args = parser.parse_args()
    if args.frames < 2 or args.seed < 0 or args.output.suffix.lower() != ".mp4":
        parser.error("Use an MP4 output, a nonnegative seed, and at least two frames.")

    frames, intended, noisy = fixture_frames(args.seed, args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            parser.error(f"Could not open MP4 output {args.output}.")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    truth = {"seed": args.seed, "fps": FPS, "width": WIDTH, "height": HEIGHT,
             "intended_path": intended.tolist(), "noisy_path": noisy.tolist()}
    args.output.with_suffix(".json").write_text(json.dumps(truth, indent=2) + "\n")


if __name__ == "__main__":
    main()
