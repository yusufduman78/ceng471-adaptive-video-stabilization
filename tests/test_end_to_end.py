import numpy as np

from stabilizer.affine_geometry import smooth_affine_blend
from stabilizer.end_to_end import required_corrections
from stabilizer.evaluation import MIN_TRACKS, measure_background
from stabilizer.smoothing_study import smoother_paths
from stabilizer.trajectory import correction_matrices, similarity_matrices


def sample_path():
    t = np.arange(24)
    return similarity_matrices(np.column_stack([.3 * t, .4 * np.sin(t), .02 * np.sin(t), .01 * np.cos(t)]))


def test_similarity_settings_match_previous_smoothing_replay():
    path = sample_path()
    valid = np.ones(len(path) - 1, dtype=bool)
    valid[15] = False
    previous = smoother_paths(path, [16], .3, frame_size=(320, 240), fps=24)
    for mode in ("fixed", "adaptive", "constant"):
        target = previous["fixed_long" if mode == "fixed" else mode]
        actual = required_corrections(path, valid, mode, 24, (320, 240), .3)
        np.testing.assert_allclose(actual, correction_matrices(path, target), atol=1e-12)


def test_affine_blend_agrees_with_similarity_on_uniform_transforms():
    path = sample_path()
    expected = smoother_paths(path, [], .3)["constant"]
    np.testing.assert_allclose(smooth_affine_blend(path, 3, 6, .3), expected, atol=1e-12)


def test_matched_viewport_keeps_only_tracks_visible_in_every_mode():
    points = np.ones((3, MIN_TRACKS + 1, 3))
    points[..., :2] = [20, 20]
    points[:, -1, 0] = 79
    original = np.repeat(np.eye(3)[None], 3, axis=0)
    warped = original.copy()
    warped[2, 0, 2] = 2
    signals, counts, _ = measure_background(
        [(1, points)], {"original": original, "warped": warped}, viewport=(10, 10, 80, 90), output_size=(140, 80),
    )
    assert counts[1] == MIN_TRACKS
    assert signals["original"][1] == 0
    assert signals["warped"][1] == 4
