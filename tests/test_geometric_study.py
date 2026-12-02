import cv2
import numpy as np

from stabilizer.affine_geometry import affine_interpolator, smooth_affine
from stabilizer.geometric_models import fit_affine, fit_translation
from stabilizer.geometric_study import grid_rms, known_paths
from stabilizer.motion import estimate_motion, fit_similarity, track_correspondences
from stabilizer.render import constrain_corrections, warp_and_crop
from stabilizer.trajectory import similarity_matrices, smooth_fixed


def test_translation_consensus_rejects_displaced_tracks():
    rng = np.random.default_rng(471)
    points = rng.uniform(10, 150, (35, 2)).astype(np.float32)
    observed = points + np.array([3, -4], dtype=np.float32)
    observed[-10:] += 25
    value, valid = fit_translation(points, observed)
    assert valid
    np.testing.assert_allclose(value[:2, 2], [3, -4], atol=1e-5)
    np.testing.assert_array_equal(value[:2, :2], np.eye(2))


def test_affine_fitting_preserves_real_shear():
    x, y = np.meshgrid([20., 90., 170., 220.], [20., 60., 120., 170.])
    points = np.stack((x.ravel(), y.ravel()), axis=1).astype(np.float32)
    observed = points @ np.array([[1.03, 0.09], [0.0, 0.97]]).T + [2., -3.]
    affine, valid = fit_affine(points, observed.astype(np.float32))
    assert valid
    np.testing.assert_allclose(affine, [[1.03, .09, 2], [0, .97, -3], [0, 0, 1]],
                               atol=1e-5)


def test_affine_attenuation_preserves_shear_and_valid_crop():
    target = np.array([[1.0, 0.15, -9.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    interpolate = affine_interpolator(target)
    np.testing.assert_array_equal(interpolate(0), np.eye(3))
    np.testing.assert_array_equal(interpolate(1), target)
    assert all(np.linalg.det(interpolate(weight)) > 0 for weight in np.linspace(0, 1, 11))
    corrected, bounds, strength = constrain_corrections(
        target[None], 160, 120, 0.95, interpolator=affine_interpolator
    )
    assert 0 < strength[0] < 1
    assert corrected[0, 0, 1] > 0
    left, top, right, bottom = bounds
    assert (right - left) * (bottom - top) / (160 * 120) >= .95
    white = np.full((120, 160, 3), 255, dtype=np.uint8)
    np.testing.assert_array_equal(warp_and_crop(white, corrected[0], bounds), white)


def test_affine_smoothing_reduces_to_similarity_for_uniform_stretch():
    params = np.column_stack([np.linspace(0, 2, 15), np.zeros(15),
                              np.linspace(2.9, 3.4, 15), np.linspace(-.03, .05, 15)])
    path = similarity_matrices(params)
    np.testing.assert_allclose(smooth_affine(path, 3), smooth_fixed(path, 3), atol=1e-12)


def test_centered_roll_changes_the_grid_even_when_center_is_fixed():
    case = dict(operation="roll", amplitude=".04", frequency_hz="4.3", phase=".8")
    intended, noisy = known_paths(case)
    center = np.array([159.5, 119.5, 1])
    np.testing.assert_allclose(intended @ center, noisy @ center)
    assert grid_rms(intended, noisy, 320, 240) > 0.5


def test_shared_similarity_fit_matches_normal_pipeline():
    rng = np.random.default_rng(94)
    previous = rng.integers(0, 256, (160, 220), dtype=np.uint8)
    current = cv2.warpAffine(previous, np.float32([[1, 0, 4], [0, 1, -2]]), (220, 160))
    matches = track_correspondences(previous, current)
    assert matches is not None
    expected, accepted = estimate_motion(previous, current)
    actual, valid = fit_similarity(*matches)
    assert accepted and valid
    np.testing.assert_array_equal(expected, actual)
