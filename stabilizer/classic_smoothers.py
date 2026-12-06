"""Classic camera-path smoothers: Gaussian weighting and a Kalman (RTS) smoother.

Both work on the same four path parameters as the moving-average smoothers in
`stabilizer.trajectory` (x shift, y shift, unwrapped angle, log scale) and
return first-to-current similarity transforms, so the shared correction and
crop code can use them unchanged.

Gaussian smoothing follows the path-smoothing step of Matsushita et al. (2006):
each frame becomes a weighted average of its neighbours, with weights that fall
off as a bell curve of temporal distance.

The Kalman smoother models each parameter as a position that moves with a
slowly changing velocity (a constant-velocity model). A forward Kalman pass
uses only past frames. The Rauch-Tung-Striebel (RTS) backward pass then also
uses future frames, which removes the lag of the forward pass. The project's
other smoothers are centered, so RTS is the comparable offline version.
"""
import numpy as np

from stabilizer.trajectory import path_parameters, similarity_matrices


# Frozen after development-only calibration (scripts/calibrate_classic_smoothers.py,
# record in docs/classic-smoothers/calibration.json). Held-out cases were not used.
GAUSSIAN_SIGMA_SECONDS = 5 / 24     # 5 frames at 24 fps
KALMAN_PROCESS_NOISE = 25.1         # q / r with time in seconds


# ---------------------------------------------------------------------------
# Gaussian
# ---------------------------------------------------------------------------

def gaussian_weights(sigma):
    """Normalized bell-curve weights for offsets -3*sigma .. +3*sigma."""
    radius = max(1, int(np.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    return weights / weights.sum()


def gaussian_smooth_values(values, sigma):
    """Smooth each column with a centered Gaussian, repeating the edge frames."""
    values = np.asarray(values, dtype=float)
    if sigma <= 0:
        return values.copy()
    weights = gaussian_weights(sigma)
    radius = len(weights) // 2
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, column], weights, mode="valid")
                     for column in range(values.shape[1])], axis=1)


def smooth_gaussian(path, sigma_frames):
    """Gaussian-smoothed similarity path. sigma_frames is the bell-curve width."""
    return similarity_matrices(gaussian_smooth_values(path_parameters(path), sigma_frames))


# ---------------------------------------------------------------------------
# Kalman / RTS
# ---------------------------------------------------------------------------

def _model(dt, process_noise):
    """Constant-velocity transition and white-acceleration process noise."""
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    noise = process_noise * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    return transition, noise


def kalman_smooth_series(measurements, process_noise, dt=1.0, *, causal=False):
    """Kalman-filter one series, then run the RTS backward pass unless causal.

    Measurement noise is fixed at 1, so `process_noise` is the ratio
    q / r: larger values trust the measurements more and smooth less. It may be
    one number or one value per frame (the adaptive Kalman uses the latter).
    """
    z = np.asarray(measurements, dtype=float)
    count = len(z)
    per_frame = np.broadcast_to(np.asarray(process_noise, dtype=float), (count,))
    transition, unit_noise = _model(dt, 1.0)
    observe = np.array([1.0, 0.0])

    predicted_state = np.zeros((count, 2))
    predicted_cov = np.zeros((count, 2, 2))
    state = np.zeros((count, 2))
    cov = np.zeros((count, 2, 2))

    x = np.array([z[0], 0.0])
    p = np.diag([1.0, 1e3])  # start at the first measurement, velocity unknown
    for index in range(count):
        if index:
            x = transition @ x
            p = transition @ p @ transition.T + per_frame[index] * unit_noise
        predicted_state[index], predicted_cov[index] = x, p
        innovation_var = observe @ p @ observe + 1.0
        gain = p @ observe / innovation_var
        x = x + gain * (z[index] - observe @ x)
        p = p - np.outer(gain, observe @ p)
        state[index], cov[index] = x, p

    if causal:
        return state[:, 0]

    smoothed = state.copy()
    for index in range(count - 2, -1, -1):
        back_gain = cov[index] @ transition.T @ np.linalg.inv(predicted_cov[index + 1])
        smoothed[index] = state[index] + back_gain @ (smoothed[index + 1] - predicted_state[index + 1])
    return smoothed[:, 0]


def kalman_smooth_values(values, process_noise, dt=1.0, *, causal=False):
    values = np.asarray(values, dtype=float)
    return np.stack([kalman_smooth_series(values[:, column], process_noise, dt, causal=causal)
                     for column in range(values.shape[1])], axis=1)


def smooth_kalman(path, process_noise, fps, *, causal=False):
    """Kalman-smoothed similarity path, with time measured in seconds."""
    return similarity_matrices(kalman_smooth_values(path_parameters(path), process_noise, 1.0 / fps, causal=causal))


# ---------------------------------------------------------------------------
# Adaptive Kalman (process noise that changes with the motion)
# ---------------------------------------------------------------------------
# Frozen after development-only calibration on 19 cases
# (scripts/calibrate_adaptive_kalman.py, docs/adaptive-kalman/calibration.json).
ADAPTIVE_CALM_NOISE = 3.0
ADAPTIVE_MOVING_NOISE = 100.0
ADAPTIVE_ACCELERATION_PX = 0.02     # px per frame^2 at which the moving setting is reached
ADAPTIVE_SPREAD_FRAMES = 4.0


def adaptive_process_noise(parameters, calm, moving, acceleration_px, fps, spread_frames=ADAPTIVE_SPREAD_FRAMES):
    """Per-frame q from how sharply the camera changes speed.

    A calm first pass (q = calm) gives a shake-free estimate of the motion. The
    acceleration of its x/y shift, in px per frame squared, is mapped to a
    0..1 "change" score that saturates at acceleration_px and is spread over
    nearby frames with a Gaussian. q then moves from calm (score 0) to moving
    (score 1) on a log scale.
    """
    first = kalman_smooth_values(parameters, calm, 1.0 / fps)
    acceleration = np.abs(np.gradient(np.gradient(first[:, :2], axis=0), axis=0)).max(axis=1)
    change = np.clip(acceleration / acceleration_px, 0, 1)
    change = gaussian_smooth_values(change[:, None], spread_frames)[:, 0]
    return calm * (moving / calm) ** change


def smooth_adaptive_kalman(path, fps, calm=ADAPTIVE_CALM_NOISE, moving=ADAPTIVE_MOVING_NOISE,
                           acceleration_px=ADAPTIVE_ACCELERATION_PX):
    """Two-pass Kalman (RTS): smooth hard where the camera is steady and trust the
    measurements more where it starts, stops, or turns."""
    parameters = path_parameters(path)
    noise = adaptive_process_noise(parameters, calm, moving, acceleration_px, fps)
    return similarity_matrices(kalman_smooth_values(parameters, noise, 1.0 / fps))
