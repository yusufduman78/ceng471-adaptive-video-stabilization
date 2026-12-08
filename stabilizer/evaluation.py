"""Metrics independent of the stabilization motion estimates."""
import cv2
import numpy as np


MODES = ("original", "fixed", "adaptive")
MIN_TRACKS = 8


def rms(values):
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite ** 2))) if finite.size else None


def project(transforms, points):
    """Apply frame transforms to shared or per-frame homogeneous row points."""
    return (points @ np.swapaxes(transforms, -1, -2))[..., :2]


def synthetic_errors(intended, noisy, corrections, width, height, fps):
    """Per-frame grid RMS and windows around changes in intended motion."""
    x, y = np.meshgrid(
        np.linspace(0.15, 0.85, 5) * (width - 1),
        np.linspace(0.15, 0.85, 5) * (height - 1),
    )
    grid = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    target = project(intended, grid)
    positions = {mode: project(applied @ noisy, grid) for mode, applied in corrections.items()}
    errors = {mode: np.sqrt(np.mean(np.sum((points - target) ** 2, axis=2), axis=1))
              for mode, points in positions.items()}
    center = grid[len(grid) // 2]
    paths = {mode: points[:, len(grid) // 2] - center[:2] for mode, points in positions.items()}
    paths["target"] = target[:, len(grid) // 2] - center[:2]

    velocity = np.diff(paths["target"], axis=0)
    changes = np.flatnonzero(np.linalg.norm(np.diff(velocity, axis=0), axis=1) > 1e-6) + 1
    radius = round(0.25 * fps)
    windows = [("full", 0, len(intended) - 1)]
    for group in np.split(changes, np.flatnonzero(np.diff(changes) > 1) + 1):
        if not len(group):
            continue
        before, after = velocity[group[0] - 1], velocity[group[-1]]
        kind = "pan_start" if np.linalg.norm(before) < 1e-6 else (
            "pan_stop" if np.linalg.norm(after) < 1e-6 else "speed_change"
        )
        index = int(round(np.mean(group)))
        windows.append((kind, max(0, index - radius), min(len(intended) - 1, index + radius)))
    return errors, paths, windows


def _localize(frame, detector, regions):
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for left, top, right, bottom in regions:
        mask[round(top * height):round(bottom * height), round(left * width):round(right * width)] = 255
    pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(pixels, mask)
    points = np.array([keypoint.pt for keypoint in keypoints], dtype=float).reshape(-1, 2)
    return points, descriptors


def _match(matcher, source, target):
    if source is None or target is None or min(len(source), len(target)) < 2:
        return {}
    forward = matcher.knnMatch(source, target, k=2)
    reverse = matcher.knnMatch(target, source, k=1)
    return {first.trainIdx: first.queryIdx for first, second in forward
            if first.distance < 0.75 * second.distance
            and reverse[first.trainIdx][0].trainIdx == first.queryIdx}


def background_triples(path, count, regions):
    """Chain independent SIFT matches across consecutive input frame triples."""
    capture = cv2.VideoCapture(str(path))
    detector = cv2.SIFT_create(nfeatures=700)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    try:
        history = []
        for index in range(count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not read frame {index} of {path}.")
            points, descriptors = _localize(frame, detector, regions)
            links = _match(matcher, history[-1][1], descriptors) if history else {}
            if len(history) == 2:
                previous, middle = history
                chains = [(middle[2][mid], mid, last) for last, mid in links.items()
                          if mid in middle[2]]
                if chains:
                    first_indices, mid_indices, last_indices = np.array(chains).T
                    first_points = previous[0][first_indices]
                    middle_points = middle[0][mid_indices]
                    last_points = points[last_indices]
                    # A SIFT location may produce several descriptor orientations.
                    _, distinct = np.unique(np.rint(middle_points), axis=0, return_index=True)
                    xy = np.stack((first_points[distinct], middle_points[distinct], last_points[distinct]))
                    yield index - 1, np.concatenate((xy, np.ones((*xy.shape[:-1], 1))), axis=2)
                history.pop(0)
            history.append((points, descriptors, links))
    finally:
        capture.release()


def background_motion(path, corrections, regions):
    """Measure median point acceleration and track coverage before crop-resize."""
    count = len(corrections["original"])
    return measure_background(background_triples(path, count, regions), corrections)


def measure_background(triples, corrections, *, viewport=None, output_size=None):
    """Evaluate common SIFT triples, optionally restricted to a shared output crop."""
    count = len(corrections["original"])
    traces = {mode: np.full(count, np.nan) for mode in corrections}
    horizontal = {mode: np.full(count, np.nan) for mode in corrections}
    counts = np.zeros(count, dtype=int)
    for frame, points in triples:
        counts[frame] = points.shape[1]
        if counts[frame] < MIN_TRACKS:
            continue
        projected = {mode: project(applied[frame - 1:frame + 2], points)
                     for mode, applied in corrections.items()}
        if viewport is not None:
            left, top, right, bottom = viewport
            visible = np.logical_and.reduce([
                np.all((xy >= [left, top]) & (xy <= [right - 1, bottom - 1]), axis=(0, 2))
                for xy in projected.values()
            ])
            counts[frame] = np.count_nonzero(visible)
            if counts[frame] < MIN_TRACKS:
                continue
            scale = np.asarray(output_size) / [right - left, bottom - top]
            projected = {mode: xy[:, visible] * scale for mode, xy in projected.items()}
        for mode, xy in projected.items():
            acceleration = xy[2] - 2 * xy[1] + xy[0]
            traces[mode][frame] = np.median(np.linalg.norm(acceleration, axis=1))
            horizontal[mode][frame] = np.median((xy[2, :, 0] - xy[0, :, 0]) / 2)
    return traces, counts, horizontal
