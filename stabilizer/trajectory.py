import numpy as np


def compose_path(transforms):
    """Return first-to-current transforms, including identity for the first frame."""
    path = [np.eye(3)]
    for transform in transforms:
        path.append(transform @ path[-1])
    return np.stack(path)


def path_parameters(path):
    return np.column_stack([
        path[:, 0, 2], path[:, 1, 2],
        np.unwrap(np.arctan2(path[:, 1, 0], path[:, 0, 0])),
        np.log(np.hypot(path[:, 0, 0], path[:, 1, 0])),
    ])


def similarity_matrices(parameters):
    x, y, angle, log_scale = parameters.T
    scale = np.exp(log_scale)
    cosine, sine = scale * np.cos(angle), scale * np.sin(angle)
    matrices = np.repeat(np.eye(3)[None], len(parameters), axis=0)
    matrices[:, 0, :] = np.column_stack([cosine, -sine, x])
    matrices[:, 1, :] = np.column_stack([sine, cosine, y])
    return matrices


def _centered_mean(values, radius):
    if radius == 0:
        return values.copy()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    width = 2 * radius + 1
    sums = np.vstack([np.zeros(values.shape[1]), np.cumsum(padded, axis=0)])
    return (sums[width:] - sums[:-width]) / width


def smooth_fixed(path, radius):
    """Smooth translation, unwrapped angle, and log-scale with edge padding."""
    if radius == 0:
        return path.copy()
    return similarity_matrices(_centered_mean(path_parameters(path), radius))


def smooth_adaptive(path, short_radius, long_radius, trend_radius, frame_size, fps, valid_steps=None):
    """Favor a shorter window near a change in velocity supported by both sides."""
    parameters = path_parameters(path)
    width, height = frame_size
    diagonal = np.hypot(width, height)
    center = np.array([(width - 1) / 2, (height - 1) / 2, 1])
    center_motion = (path @ center)[:, :2] - center[:2]
    # Rotation and scale change move outer image points by roughly r * delta.
    motion = np.column_stack([center_motion, parameters[:, 2:] * (diagonal / 2)])
    velocities = np.diff(motion, axis=0)
    if valid_steps is None:
        valid_steps = np.ones(len(velocities), dtype=bool)
    valid_steps = np.asarray(valid_steps, dtype=bool)

    trend, fluctuation, transition = np.zeros((3, len(path)))
    supported = np.zeros(len(path), dtype=bool)
    for index in range(len(path)):
        span = min(trend_radius, index, len(velocities) - index)
        if span < max(2, (trend_radius + 1) // 2):
            continue
        before = slice(index - span, index)
        after = slice(index, index + span)
        left = velocities[before][valid_steps[before]]
        right = velocities[after][valid_steps[after]]
        minimum = max(2, (span + 1) // 2)
        if min(len(left), len(right)) < minimum:
            continue

        left_mean, right_mean = left.mean(axis=0), right.mean(axis=0)
        trend[index] = np.linalg.norm((left_mean + right_mean) / 2)
        transition[index] = np.linalg.norm(right_mean - left_mean)
        residuals = np.vstack([left - left_mean, right - right_mean])
        fluctuation[index] = np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))
        supported[index] = True

    # Ignore tiny velocity differences in a way that scales with image size and fps.
    noise_floor = 0.012 * diagonal / fps
    weight = transition / (transition + fluctuation + noise_floor)
    weight_radius = min(short_radius // 2, len(path) - 1)
    weight = np.clip(_centered_mean(weight[:, None], weight_radius)[:, 0], 0, 1)
    weight[~supported] = 0
    short = _centered_mean(parameters, min(short_radius, len(path) - 1))
    long = _centered_mean(parameters, min(long_radius, len(path) - 1))
    smoothed = long + weight[:, None] * (short - long)
    return similarity_matrices(smoothed), {
        "short_window_weights": weight,
        "trend_px_per_frame": trend,
        "fluctuation_px_per_frame": fluctuation,
        "transition_px_per_frame": transition,
        "supported_frames": supported,
        "noise_floor_px_per_frame": noise_floor,
    }


def correction_matrices(original, smoothed):
    return smoothed @ np.linalg.inv(original)
