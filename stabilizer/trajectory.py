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


def smooth_fixed(path, radius):
    """Smooth translation, unwrapped angle, and log-scale with edge padding."""
    if radius == 0:
        return path.copy()
    parameters = path_parameters(path)
    padded = np.pad(parameters, ((radius, radius), (0, 0)), mode="edge")
    width = 2 * radius + 1
    sums = np.vstack([np.zeros(4), np.cumsum(padded, axis=0)])
    return similarity_matrices((sums[width:] - sums[:-width]) / width)


def correction_matrices(original, smoothed):
    return smoothed @ np.linalg.inv(original)
