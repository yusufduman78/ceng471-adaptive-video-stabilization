import json
import subprocess
import sys

import cv2
import numpy as np

from stabilizer.trajectory import similarity_matrices, smooth_adaptive


def path_from_steps(steps):
    parameters = np.zeros((len(steps) + 1, 4))
    parameters[1:, 0] = np.cumsum(steps)
    return similarity_matrices(parameters)


def adaptive(path, valid_steps=None):
    return smooth_adaptive(
        path, short_radius=3, long_radius=6, trend_radius=6, frame_size=(320, 240),
        fps=24, valid_steps=valid_steps,
    )


def test_diagnostic_detects_speed_jitter_with_constant_direction():
    _, steady = adaptive(path_from_steps(np.full(60, 3)))
    _, jitter = adaptive(path_from_steps(np.tile([1, 5], 30)))
    interior = slice(12, -12)
    np.testing.assert_allclose(steady["trend_px_per_frame"][interior], 3)
    np.testing.assert_allclose(jitter["trend_px_per_frame"][interior], 3)
    np.testing.assert_allclose(steady["fluctuation_px_per_frame"][interior], 0)
    np.testing.assert_allclose(jitter["fluctuation_px_per_frame"][interior], 2)


def test_transitions_prefer_short_window():
    path = path_from_steps(np.repeat([0, 3, 0], 30))
    _, diagnostics = adaptive(path)
    weights = diagnostics["short_window_weights"]
    assert weights[30] > 0.6 and weights[60] > 0.6
    assert weights[45] == 0
    assert np.all((0 <= weights) & (weights <= 1))


def test_stationary_and_short_paths_remain_finite():
    for length in (1, 2, 60):
        path = np.repeat(np.eye(3)[None], length, axis=0)
        smoothed, diagnostics = adaptive(path)
        np.testing.assert_allclose(smoothed, path)
        np.testing.assert_array_equal(diagnostics["short_window_weights"], np.zeros(length))


def test_unreliable_steps_are_excluded_from_transition():
    path = path_from_steps(np.repeat([0, 3, 0], 30))
    valid_steps = np.ones(len(path) - 1, dtype=bool)
    valid_steps[20:40] = False
    _, diagnostics = adaptive(path, valid_steps)
    assert diagnostics["short_window_weights"][30] == 0
    assert np.all(np.isfinite(diagnostics["fluctuation_px_per_frame"]))


def test_short_edge_context_does_not_trigger_adaptation():
    _, diagnostics = adaptive(path_from_steps(np.tile([1, 5], 15)))
    assert not diagnostics["supported_frames"][2]
    assert diagnostics["short_window_weights"][2] == 0
    assert diagnostics["supported_frames"][3]


def test_cli_uses_same_motion_estimates_and_crop_budget(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, check=True)

    source = tmp_path / "input.mp4"
    run("generate_fixture.py", source, "--frames", 48)
    reports = []
    for mode in ("fixed", "adaptive"):
        video = tmp_path / f"{mode}.mp4"
        diagnostic = tmp_path / f"{mode}.json"
        run("stabilize.py", source, "--mode", mode, "--output", video,
            "--diagnostics", diagnostic, "--min-retained-area", 0.95)
        reports.append(json.loads(diagnostic.read_text()))
        capture = cv2.VideoCapture(str(video))
        try:
            assert capture.isOpened()
            assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 48
        finally:
            capture.release()
    fixed, adapted = reports
    np.testing.assert_allclose(adapted["estimated_path"], fixed["estimated_path"])
    assert fixed["minimum_retained_area"] == adapted["minimum_retained_area"] == 0.95
    assert min(fixed["retained_area"], adapted["retained_area"]) >= 0.95
    assert len(adapted["adaptive"]["short_window_weights"]) == 48
