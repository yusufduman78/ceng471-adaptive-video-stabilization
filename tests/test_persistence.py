import numpy as np

from stabilizer.trajectory import _direction_persistence, similarity_matrices, smooth_adaptive


def test_direction_persistence_distinguishes_a_pan_from_a_return():
    forward = np.repeat([[1.0, 0.0]], 8, axis=0)
    returning = forward.copy()
    returning[4:] *= -1
    valid = np.ones(8, dtype=bool)
    forward_ratio, supported = _direction_persistence(forward, valid, 4)
    return_ratio, _ = _direction_persistence(returning, valid, 4)
    assert supported[4]
    assert forward_ratio[4] == 1.0
    assert return_ratio[4] == 0.0


def test_direction_persistence_uses_long_smoother_without_track_support():
    path = similarity_matrices(np.column_stack([np.arange(13), np.zeros((13, 3))]))
    valid = np.zeros(12, dtype=bool)
    _, signals = smooth_adaptive(path, 3, 6, 4, (320, 240), 24, valid, direction_radius=8)
    assert not signals["direction_supported"].any()
    assert np.all(signals["short_window_weights"] == 0)


def test_direction_persistence_reduces_short_weights_on_supported_oscillation():
    frames = np.arange(120)
    x = 4 * np.sin(2 * np.pi * 1.8 * frames / 24)
    path = similarity_matrices(np.column_stack([x, np.zeros((len(x), 3))]))
    _, original = smooth_adaptive(path, 3, 6, 6, (320, 240), 24)
    _, persistent = smooth_adaptive(path, 3, 6, 6, (320, 240), 24, direction_radius=16)
    support = persistent["direction_supported"]
    assert support.any()
    assert (persistent["short_window_weights"][support].mean()
            < 0.5 * original["short_window_weights"][support].mean())
