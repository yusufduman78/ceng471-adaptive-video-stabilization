import numpy as np
import pytest

from stabilizer.l1_path import (
    center_parameters, crop_bounds, from_center_parameters, l1_smooth_series, smooth_l1,
)
from stabilizer.trajectory import similarity_matrices

SIZE = (320, 240)


def test_l1_never_leaves_the_allowed_band():
    rng = np.random.default_rng(3)
    shaky = np.cumsum(rng.normal(0, 1, 120))
    smoothed = l1_smooth_series(shaky, 4.0)
    assert np.all(np.abs(smoothed - shaky) <= 4.0 + 1e-6)


def test_l1_turns_shake_around_a_still_camera_into_a_still_camera():
    frames = np.arange(100)
    shake = 3.0 * np.where(frames % 2 == 0, 1.0, -1.0)
    smoothed = l1_smooth_series(10.0 + shake, 4.0)
    np.testing.assert_allclose(np.diff(smoothed), 0, atol=1e-6)   # velocity exactly zero


def test_l1_splits_a_shaky_start_stop_pan_into_flat_and_straight_pieces():
    frames = np.arange(120)
    intended = np.clip((frames - 40) / 40, 0, 1) * 40        # still, pan, still
    shake = 1.5 * np.sin(2 * np.pi * frames / 3.1)
    smoothed = l1_smooth_series(intended + shake, 3.0)
    # Every frame belongs to a still (velocity 0), constant-speed (acceleration 0),
    # or ease (jerk 0) piece. Each difference is checked where it is defined.
    velocity, acceleration, jerk = (np.abs(np.diff(smoothed, order))[:len(frames) - 3] for order in (1, 2, 3))
    in_a_piece = (velocity < 1e-6) | (acceleration < 1e-6) | (jerk < 1e-6)
    assert np.mean(in_a_piece) > 0.95
    assert np.max(np.abs(smoothed - intended)) < 3.0


def test_center_parameters_round_trip():
    parameters = np.column_stack([np.linspace(0, 12, 30), np.linspace(0, -5, 30),
                                  np.linspace(0, 0.05, 30), np.linspace(0, 0.04, 30)])
    path = similarity_matrices(parameters)
    np.testing.assert_allclose(from_center_parameters(center_parameters(path, SIZE), SIZE), path, atol=1e-9)


def test_pure_rotation_does_not_move_the_center():
    angle = np.deg2rad(5)
    center = np.array([(SIZE[0] - 1) / 2, (SIZE[1] - 1) / 2])
    rotation = np.eye(3)
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    rotation[:2, 2] = center - rotation[:2, :2] @ center
    shift_x, shift_y, measured_angle, _ = center_parameters(rotation[None], SIZE)[0]
    assert shift_x == pytest.approx(0, abs=1e-9) and shift_y == pytest.approx(0, abs=1e-9)
    assert measured_angle == pytest.approx(angle)


def test_crop_bounds_split_the_margin():
    bounds = crop_bounds((640, 360), 0.90, 0.25)
    margin_x = (1 - np.sqrt(0.90)) / 2 * 640
    assert bounds[0] == pytest.approx(0.75 * margin_x)
    assert bounds[2] * np.hypot(640, 360) / 2 == pytest.approx(0.25 * (1 - np.sqrt(0.90)) / 2 * 360)


def test_smooth_l1_keeps_a_still_camera_still():
    parameters = np.zeros((40, 4))
    parameters[:, 0] = 6.0
    still = similarity_matrices(parameters)
    np.testing.assert_allclose(smooth_l1(still, SIZE, rotation_share=0.25), still, atol=1e-6)


# ---------------------------------------------------------------------------
# Corner-constrained L1 and the Kalman -> L1 hybrid
# ---------------------------------------------------------------------------
from stabilizer.l1_path import corner_jacobians, smooth_kalman_l1, smooth_l1_corners  # noqa: E402
from stabilizer.render import constrain_corrections  # noqa: E402
from stabilizer.trajectory import correction_matrices  # noqa: E402


def shaky_still_path(amplitude=6.0, angle=0.0):
    frames = np.arange(60)
    parameters = np.zeros((60, 4))
    parameters[:, 0] = amplitude * np.sin(2 * np.pi * frames / 5.3)
    parameters[:, 1] = 0.6 * amplitude * np.cos(2 * np.pi * frames / 4.1)
    parameters[:, 2] = angle * np.sin(2 * np.pi * frames / 6.7)
    return similarity_matrices(parameters)


def test_corner_jacobian_matches_a_pure_shift():
    corners, jacobian = corner_jacobians(np.repeat(np.eye(3)[None], 3, axis=0), SIZE)
    # Moving the new path right by 1 px reads every corner 1 px further left in the source.
    np.testing.assert_allclose(jacobian[0, :4, 0], -1.0, atol=1e-6)
    np.testing.assert_allclose(jacobian[0, 4:, 0], 0.0, atol=1e-6)


@pytest.mark.parametrize("angle", [0.0, 0.02])
def test_corner_rule_means_the_renderer_never_has_to_shrink_a_correction(angle):
    path = shaky_still_path(7.0, angle)
    smoothed = smooth_l1_corners(path, SIZE)
    _, _, strengths = constrain_corrections(correction_matrices(path, smoothed), *SIZE, 0.90)
    assert np.all(strengths == 1.0)


def test_corner_l1_uses_the_whole_margin_for_a_shift_only_shake():
    # A 7 px shake does not fit the old split margin (75% of 8 px) but fits the corner rule.
    path = shaky_still_path(7.0)
    new = center_parameters(smooth_l1_corners(path, SIZE), SIZE)
    assert np.ptp(new[:, 0]) < 0.5


def test_hybrid_keeps_a_still_camera_still_and_follows_a_pan():
    parameters = np.zeros((80, 4))
    parameters[:, 0] = 0.4 * np.arange(80)
    pan = similarity_matrices(parameters)
    np.testing.assert_allclose(center_parameters(smooth_kalman_l1(pan, SIZE, 24), SIZE),
                               center_parameters(pan, SIZE), atol=0.05)


def correction_zoom(path, smoothed):
    return np.exp(center_parameters(correction_matrices(path, smoothed), SIZE)[:, 3]) - 1


def test_corner_l1_cannot_zoom_in_to_make_a_large_shake_fit():
    # A 30 px shake is far beyond the 8 px margin of a 90% crop at 320x240.
    path = shaky_still_path(30.0)
    unbounded = correction_zoom(path, smooth_l1_corners(path, SIZE, max_zoom=None))
    assert unbounded.max() > 0.05                     # the corner rule alone allows zooming in
    for smoothed in (smooth_l1_corners(path, SIZE), smooth_kalman_l1(path, SIZE, 24)):
        assert np.abs(correction_zoom(path, smoothed)).max() <= 0.02 + 1e-6
