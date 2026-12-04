"""Smooth and attenuate orientation-preserving affine transforms."""

import numpy as np

from stabilizer.trajectory import _centered_mean


def _affine_parameters(path):
    """Encode an affine path as translation, rotation and symmetric log stretch."""
    if path.ndim != 3 or path.shape[1:] != (3, 3) or len(path) == 0:
        raise ValueError("Expected a nonempty sequence of 3×3 affine transforms.")
    if not np.isfinite(path).all() or not np.allclose(path[:, 2], [0, 0, 1], rtol=0, atol=1e-9):
        raise ValueError("Expected finite affine transforms with last row [0, 0, 1].")

    linear = path[:, :2, :2]
    left, singular_values, right_t = np.linalg.svd(linear)
    rotation = left @ right_t
    if np.any(singular_values <= 0) or np.any(np.linalg.det(rotation) <= 0):
        raise ValueError("Expected invertible, orientation-preserving affine transforms.")

    # A = R S, with S = V diag(sigma) V.T. Exponentiating the smoothed log stretch preserves positive scales.
    log_stretch = right_t.swapaxes(-1, -2) @ (np.log(singular_values)[..., :, None] * right_t)
    angle = np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
    return np.column_stack([
        path[:, 0, 2], path[:, 1, 2], angle,
        log_stretch[:, 0, 0], log_stretch[:, 0, 1], log_stretch[:, 1, 1],
    ])


def _affine_matrices(parameters):
    x, y, angle, stretch_xx, stretch_xy, stretch_yy = parameters.T
    log_stretch = np.column_stack([stretch_xx, stretch_xy, stretch_xy, stretch_yy]).reshape(-1, 2, 2)
    log_scales, axes = np.linalg.eigh(log_stretch)
    stretch = (axes * np.exp(log_scales)[:, None, :]) @ axes.swapaxes(-1, -2)

    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.column_stack([cosine, -sine, sine, cosine]).reshape(-1, 2, 2)
    path = np.repeat(np.eye(3)[None], len(parameters), axis=0)
    path[:, :2, :2] = rotation @ stretch
    path[:, :2, 2] = np.column_stack([x, y])
    return path


def smooth_affine(path, radius):
    """Apply the shared centered moving average to affine path parameters."""
    if radius < 0:
        raise ValueError("Smoothing radius must be nonnegative.")
    path = np.asarray(path, dtype=float)
    parameters = _affine_parameters(path)
    return _affine_matrices(_centered_mean(parameters, radius)) if radius else path.copy()


def smooth_affine_blend(path, short_radius, long_radius, short_weight):
    """Blend two centered averages in affine polar coordinates."""
    if short_radius < 0 or long_radius < 0:
        raise ValueError("Smoothing radii must be nonnegative.")
    if not 0 <= short_weight <= 1:
        raise ValueError("Short-window weight must lie in [0, 1].")
    if short_weight == 0:
        return smooth_affine(path, long_radius)
    if short_weight == 1:
        return smooth_affine(path, short_radius)

    parameters = _affine_parameters(np.asarray(path, dtype=float))
    short = _centered_mean(parameters, short_radius)
    long = _centered_mean(parameters, long_radius)
    return _affine_matrices(long + short_weight * (short - long))


def affine_interpolator(transform):
    """Return a callable interpolating from identity (0) to the affine transform (1)."""
    target = np.array(transform, dtype=float, copy=True)
    parameters = _affine_parameters(target[None])

    def interpolate(strength):
        if not 0 <= strength <= 1:
            raise ValueError("Affine correction strength must lie in [0, 1].")
        if strength == 0:
            return np.eye(3)
        if strength == 1:
            return target.copy()
        return _affine_matrices(parameters * strength)[0]

    return interpolate
