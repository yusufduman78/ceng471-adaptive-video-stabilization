import numpy as np
import pytest

from stabilizer.classic_smoothers import (
    gaussian_smooth_values, gaussian_weights, kalman_smooth_series, smooth_gaussian, smooth_kalman,
)
from stabilizer.trajectory import path_parameters, similarity_matrices

FPS = 24


def test_gaussian_weights_are_a_normalized_symmetric_bell():
    weights = gaussian_weights(2.0)
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(weights, weights[::-1])
    assert weights.argmax() == len(weights) // 2


def test_gaussian_keeps_a_straight_pan_and_removes_alternating_shake():
    frames = np.arange(96, dtype=float)
    pan = 0.5 * frames
    shake = np.where(frames % 2 == 0, 2.0, -2.0)
    smoothed = gaussian_smooth_values(np.column_stack([pan + shake]), 3.0)[:, 0]
    middle = slice(12, -12)  # away from the clip edges
    # Cutting the bell at 3 sigma leaves about 0.1% of the 2 px shake.
    np.testing.assert_allclose(smoothed[middle], pan[middle], atol=0.01)


def test_kalman_follows_a_constant_velocity_pan_exactly():
    pan = 0.4 * np.arange(120)
    # Only the first frames move slightly while the unknown starting velocity is learned.
    np.testing.assert_allclose(kalman_smooth_series(pan, 50.0, 1 / FPS), pan, atol=0.01)


def test_rts_removes_the_lag_of_the_forward_filter():
    frames = np.arange(160)
    ramp = np.clip((frames - 40) / 40, 0, 1) * 30  # pan starts at 40 and stops at 80
    causal = kalman_smooth_series(ramp, 1.0, 1 / FPS, causal=True)
    rts = kalman_smooth_series(ramp, 1.0, 1 / FPS)
    during_pan = slice(45, 80)
    assert np.mean(ramp[during_pan] - causal[during_pan]) > 1.0  # forward pass trails behind
    assert abs(np.mean(ramp[during_pan] - rts[during_pan])) < 0.2 * np.mean(ramp[during_pan] - causal[during_pan])


def test_more_process_noise_means_less_smoothing():
    rng = np.random.default_rng(7)
    noisy = rng.normal(0, 1, 200)
    residual = [np.std(noisy - kalman_smooth_series(noisy, q, 1 / FPS)) for q in (1.0, 100.0, 1e5)]
    assert residual[0] > residual[1] > residual[2]


@pytest.mark.parametrize("smoother", [
    lambda path: smooth_gaussian(path, 3.0),
    lambda path: smooth_kalman(path, 50.0, FPS),
])
def test_smoothers_return_similarity_paths_and_keep_a_still_camera(smoother):
    parameters = np.zeros((40, 4))
    parameters[:, 0] = 5.0
    parameters[:, 2] = 0.02
    still = similarity_matrices(parameters)
    result = smoother(still)
    assert result.shape == still.shape
    np.testing.assert_allclose(path_parameters(result), parameters, atol=1e-9)
