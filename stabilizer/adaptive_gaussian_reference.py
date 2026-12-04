"""Adaptive Gaussian comparison adapted from Souza and Pedrini (2018), §3.4.

Source: https://doi.org/10.1186/s13640-018-0277-7
The exponentiation mentioned after Eq. 8 is unspecified and omitted here.
"""
import numpy as np

from stabilizer.trajectory import path_parameters, similarity_matrices, smooth_fixed


def _weights(offsets, sigma):
    return np.exp(-0.5 * np.square(offsets / sigma))


def _local_average(values, sigmas, radius):
    """Use the available centered samples, renormalizing at either endpoint."""
    result = np.empty_like(values)
    for index, sigma in enumerate(sigmas):
        samples = np.arange(max(0, index - radius), min(len(values), index + radius + 1))
        result[index] = np.average(values[samples], weights=_weights(samples - index, sigma))
    return result


def smooth_gaussian_reference(path, frame_size, fps):
    """Smooth x/y/rotation using per-channel sigmas on the shared similarity path."""
    path = np.asarray(path, dtype=float)
    width, height = frame_size
    if not len(path) or not np.isfinite([width, height, fps]).all() or min(width, height, fps) <= 0:
        raise ValueError("Expected a nonempty path, positive frame size and positive frame rate.")
    parameters = path_parameters(path)
    count = len(path)
    context = max(1, round(2 * fps))  # Eq. 4–7 use two seconds total.
    # Nearest odd output window to M = n / 3 - 1; round even ties upward.
    radius = max(0, int(np.floor((count / 3 - 1) / 2)))
    # The original study smooths x, y, and rotation. Use the project's fixed
    # 0.25 s reference on log-scale for compatibility with its similarity fit.
    result = path_parameters(smooth_fixed(path, min(round(.25 * fps), count - 1)))
    for column, extent in enumerate((width, height, np.pi / 6)):
        values = parameters[:, column]
        # Project adaptation: magnitudes of parameter increments make the rule
        # symmetric for left/right and clockwise/counterclockwise movement.
        increments = np.abs(np.diff(values, prepend=values[0]))
        sigmas = np.empty(count)
        for index in range(count):
            first = index - context // 2
            samples = np.arange(max(first, 0), min(first + context, count))
            local = np.abs(values[samples])
            mean = np.mean(local)
            cv = min(np.std(local) / mean, .9) if mean > 0 else 0.0
            weights = _weights(samples - index, fps * (1 - cv))
            # Eq. 5 excludes the center from the numerator only.
            off_center = samples != index
            motion = np.dot(weights[off_center], increments[samples[off_center]]) / weights.sum()
            ratio = np.clip((1 - motion / extent) ** 2, .4, 1.)
            sigmas[index] = .5 + (40 - .5) * (ratio - .4) / (1 - .4)
        # The paper specifies sigma=5 frames for smoothing the sigma schedule.
        # Truncate this kernel at three standard deviations and normalize it.
        sigmas = _local_average(sigmas, np.full(count, 5.), 15)
        result[:, column] = _local_average(values, sigmas, radius)
    return similarity_matrices(result)
