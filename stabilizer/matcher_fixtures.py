"""Frozen synthetic frame pairs for the #13 correspondence comparison."""

import cv2
import numpy as np

from generate_fixture import FPS, HEIGHT, WIDTH, render_trajectory
from stabilizer.trajectory import similarity_matrices


FRAME_COUNT = 120
CASE_NAMES = ("ordinary-pan", "large-jump", "blur", "low-texture", "moving-foreground")
TEXTURE_SEED = 5312
FOREGROUND_SEED = 5313

# All cases start with a 24 px pan over frames 24–96, then hold position.
# Observed camera shake adds a 2.2 px horizontal 3.7 Hz tone and a 1.6 px
# vertical 5.1 Hz tone, tapered over the first and last eight frames.
# A jump's coordinates are destination frame, horizontal increment, and
# vertical increment. Offset changes persist until the next jump.
JUMPS = ((24, 38, -6), (48, -35, 9), (74, -37, 4), (99, 34, -7))
BLUR_INTERVAL = (38, 81)
LOW_TEXTURE_INTERVAL = (38, 81)
FOREGROUND_INTERVAL = (27, 97)


def _camera_paths(large_jumps):
    frame = np.arange(FRAME_COUNT)
    intended = np.zeros((FRAME_COUNT, 4))
    intended[:, 0] = 24 * np.clip((frame - 24) / 72, 0, 1)

    noisy = intended.copy()
    time = frame / FPS
    envelope = np.sin(
        (np.pi / 2) * np.minimum(1, np.minimum(frame, frame[-1] - frame) / 8)
    ) ** 2
    noisy[:, 0] += envelope * 2.2 * np.sin(2 * np.pi * 3.7 * time + 0.33)
    noisy[:, 1] += envelope * 1.6 * np.sin(2 * np.pi * 5.1 * time + 1.07)

    if large_jumps:
        for destination, dx, dy in JUMPS:
            noisy[destination:, :2] += [dx, dy]
    return similarity_matrices(intended), similarity_matrices(noisy)


def _foreground_tile():
    # A 120 × 144 opaque patch has a fixed non-repeating texture.
    width, height = 120, 144
    random = np.random.default_rng(FOREGROUND_SEED)
    tile = np.full((height, width, 3), (85, 91, 107), dtype=np.uint8)
    for _ in range(46):
        x, y = random.integers((0, 0), (width, height)).tolist()
        w, h = random.integers(3, 18, size=2).tolist()
        color = tuple(random.integers(52, 248, size=3).tolist())
        cv2.rectangle(tile, (x, y), (x + w, y + h), color, -1)
    return tile


def matcher_case(name):
    """Return BGR frames, intended/actual 3×3 paths, and stressed pair mask.

    Both paths map initial frame coordinates into the specified frame.
    Pair mask index i describes the transition from frames i to i + 1.
    Content-only stress marks pairs touching an altered frame, including
    interval entry and exit. Large jumps mark only the four jump pairs.
    """
    if name not in CASE_NAMES:
        raise ValueError(f"Unknown matcher case {name!r}.")

    clean, noisy = _camera_paths(name == "large-jump")
    frames = render_trajectory(TEXTURE_SEED, noisy)
    altered = np.zeros(FRAME_COUNT, dtype=bool)

    if name == "large-jump":
        stress_pairs = np.zeros(FRAME_COUNT - 1, dtype=bool)
        for destination, _, _ in JUMPS:
            stress_pairs[destination - 1] = True
        return frames, clean, noisy, stress_pairs

    if name == "blur":
        first, stop = BLUR_INTERVAL
        # Average across 17 horizontal pixels to erase high-frequency edges.
        kernel = np.full((1, 17), 1 / 17, dtype=np.float32)
        for index in range(first, stop):
            frames[index] = cv2.filter2D(frames[index], -1, kernel)
        altered[first:stop] = True

    if name == "low-texture":
        first, stop = LOW_TEXTURE_INTERVAL
        # Preserve low-frequency shading at 11% contrast around gray 122.
        for index in range(first, stop):
            blurred = cv2.GaussianBlur(frames[index], (0, 0), 13)
            frames[index] = cv2.addWeighted(blurred, 0.11, blurred, 0, 0.89 * 122)
        altered[first:stop] = True

    if name == "moving-foreground":
        first, stop = FOREGROUND_INTERVAL
        tile = _foreground_tile()
        height, width = tile.shape[:2]
        top = 49
        # Move smoothly from beyond the left border to beyond the right border.
        for index in range(first, stop):
            left = round(-width + (WIDTH + width) * (index - first) / (stop - first - 1))
            x0, x1 = max(0, left), min(WIDTH, left + width)
            if x0 < x1:
                frames[index][top:top + height, x0:x1] = tile[:, x0 - left:x1 - left]
                altered[index] = True

    return frames, clean, noisy, altered[:-1] | altered[1:]
