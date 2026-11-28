import math

import cv2
import numpy as np


def _center_crop(width, height, scale):
    crop_width = max(1, math.ceil(width * scale))
    crop_height = max(1, math.ceil(height * scale))
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return left, top, left + crop_width, top + crop_height


def _fits(inverses, crop, width, height):
    left, top, right, bottom = crop
    corners = np.array([[left, right - 1, right - 1, left],
                        [top, top, bottom - 1, bottom - 1], [1, 1, 1, 1]])
    sources = (inverses @ corners)[..., :2, :]
    return np.all(sources >= 0.0, axis=(-2, -1)) & np.all(
        sources <= np.array([[width - 1], [height - 1]]), axis=(-2, -1)
    )


def constrain_corrections(corrections, width, height, minimum_area):
    """Fit a common centered crop, shrinking individual corrections when necessary."""
    budget_crop = _center_crop(width, height, math.sqrt(minimum_area))
    applied = corrections.copy()
    strengths = np.ones(len(corrections))
    identity = np.eye(3)

    for index in np.flatnonzero(~_fits(np.linalg.inv(applied), budget_crop, width, height)):
        # Interpolate the rotation and scale continuously toward identity.
        transform = corrections[index]
        angle = math.atan2(transform[1, 0], transform[0, 0])
        log_scale = math.log(math.hypot(transform[0, 0], transform[1, 0]))
        low, high = 0.0, 1.0
        applied[index] = identity
        for _ in range(20):
            strength = (low + high) / 2
            scale = math.exp(strength * log_scale)
            cosine = scale * math.cos(strength * angle)
            sine = scale * math.sin(strength * angle)
            x, y = strength * transform[:2, 2]
            candidate = np.array([[cosine, -sine, x], [sine, cosine, y], [0, 0, 1]])
            if _fits(np.linalg.inv(candidate), budget_crop, width, height):
                low = strength
                applied[index] = candidate
            else:
                high = strength
        strengths[index] = low

    inverses = np.linalg.inv(applied)
    low, high = math.sqrt(minimum_area), 1.0
    crop = budget_crop
    full = _center_crop(width, height, 1.0)
    if np.all(_fits(inverses, full, width, height)):
        return applied, full, strengths
    for _ in range(20):
        scale = (low + high) / 2
        candidate = _center_crop(width, height, scale)
        if np.all(_fits(inverses, candidate, width, height)):
            low, crop = scale, candidate
        else:
            high = scale
    return applied, crop, strengths


def warp_and_crop(frame, correction, crop):
    height, width = frame.shape[:2]
    warped = cv2.warpAffine(frame, correction[:2], (width, height))
    left, top, right, bottom = crop
    return cv2.resize(warped[top:bottom, left:right], (width, height))
