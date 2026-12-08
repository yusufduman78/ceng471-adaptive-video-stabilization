import cv2
import numpy as np

from stabilizer.geometric_study import grid_rms
from stabilizer.matcher_fixtures import HEIGHT, WIDTH, matcher_case
from stabilizer.motion import MIN_TRACKS, fit_similarity_with_support
from stabilizer.orb_motion import orb_correspondences


def test_orb_recovers_known_displacement():
    rng = np.random.default_rng(302)
    frame = rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    expected = np.float32([[1, 0, 31], [0, 1, -6], [0, 0, 1]])
    shifted = cv2.warpAffine(frame, expected[:2], (WIDTH, HEIGHT))
    matches, = orb_correspondences([frame, shifted])
    transform, accepted, inliers = fit_similarity_with_support(*matches)
    assert accepted and inliers >= MIN_TRACKS
    assert grid_rms(transform, expected, WIDTH, HEIGHT) < 0.5


def test_low_support_uses_the_same_rejection_fallback():
    blank = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    assert orb_correspondences([blank, blank]) == [None]
    points = np.column_stack([np.arange(1, 5), np.arange(1, 5)]).astype(np.float32)
    transform, accepted, inliers = fit_similarity_with_support(points, points + 3)
    assert not accepted and inliers == 0
    np.testing.assert_array_equal(transform, np.eye(3))


def test_stress_pair_indices_match_truth_jumps():
    frames, _, observed, stress = matcher_case("large-jump")
    displacement = np.linalg.norm(np.diff(observed[:, :2, 2], axis=0), axis=1)
    assert len(frames) == len(stress) + 1
    assert stress.sum() == 4
    np.testing.assert_array_equal(stress, displacement > 30)
