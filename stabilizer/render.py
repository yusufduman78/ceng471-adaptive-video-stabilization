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


def similarity_interpolator(transform):
    """Return a function that attenuates a similarity correction toward identity."""
    angle = math.atan2(transform[1, 0], transform[0, 0])
    log_scale = math.log(math.hypot(transform[0, 0], transform[1, 0]))

    def interpolate(strength):
        scale = math.exp(strength * log_scale)
        cosine = scale * math.cos(strength * angle)
        sine = scale * math.sin(strength * angle)
        x, y = strength * transform[:2, 2]
        return np.array([[cosine, -sine, x], [sine, cosine, y], [0, 0, 1]])

    return interpolate


def constrain_corrections(corrections, width, height, minimum_area, *, interpolator=similarity_interpolator):
    """Fit a common centered crop, shrinking individual corrections when necessary."""
    budget_crop = _center_crop(width, height, math.sqrt(minimum_area))
    applied = corrections.copy()
    strengths = np.ones(len(corrections))
    identity = np.eye(3)

    for index in np.flatnonzero(~_fits(np.linalg.inv(applied), budget_crop, width, height)):
        interpolate = interpolator(corrections[index])
        low, high = 0.0, 1.0
        applied[index] = identity
        for _ in range(20):
            strength = (low + high) / 2
            candidate = interpolate(strength)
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


def crop_to_frame(crop, width, height):
    """The affine map that takes the crop rectangle to the full output frame.

    It uses the same pixel-center convention as cv2.resize, so composing it with
    a correction gives the same geometry as warping, cropping, and resizing.
    """
    left, top, right, bottom = crop
    scale_x, scale_y = width / (right - left), height / (bottom - top)
    return np.array([[scale_x, 0.0, (0.5 - left) * scale_x - 0.5],
                     [0.0, scale_y, (0.5 - top) * scale_y - 0.5],
                     [0.0, 0.0, 1.0]])


def warp_and_crop(frame, correction, crop, *, two_pass=False):
    """Apply the correction and the crop in one resampling step.

    Warping and then resizing the crop interpolates every pixel twice, and two
    bilinear passes blur fine detail visibly. One Lanczos pass keeps most of it.
    `two_pass=True` keeps the earlier warp-then-resize renderer, which produced
    the results recorded before the single-pass change.
    """
    height, width = frame.shape[:2]
    if two_pass:
        left, top, right, bottom = crop
        warped = cv2.warpAffine(frame, correction[:2], (width, height))
        return cv2.resize(warped[top:bottom, left:right], (width, height))
    combined = crop_to_frame(crop, width, height) @ correction
    return cv2.warpAffine(frame, combined[:2], (width, height), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REPLICATE)
