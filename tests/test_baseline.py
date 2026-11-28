import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from generate_fixture import fixture_frames
from stabilizer.motion import estimate_motion
from stabilizer.render import constrain_corrections, warp_and_crop
from stabilizer.trajectory import (
    compose_path,
    correction_matrices,
    smooth_fixed,
)


def test_fixture_has_known_reproducible_motion():
    frames, intended, noisy = fixture_frames(seed=471, frame_count=60)
    other_frames, _, _ = fixture_frames(seed=471, frame_count=60)
    np.testing.assert_array_equal(frames[12], other_frames[12])
    assert len(frames) == len(intended) == len(noisy) == 60
    np.testing.assert_allclose(noisy[0], np.eye(3))
    assert intended[30, 0, 2] > intended[10, 0, 2]
    assert np.any(intended != noisy)


def test_estimate_known_translation_and_report_flat_frames():
    frame = np.random.default_rng(471).integers(0, 256, (160, 220), dtype=np.uint8)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 6], [0, 1, -3]]), (220, 160))
    estimate, valid = estimate_motion(frame, moved)
    assert valid
    np.testing.assert_allclose(estimate[:2, 2], [6, -3], atol=1)

    flat = np.zeros_like(frame)
    estimate, valid = estimate_motion(flat, flat)
    assert not valid
    np.testing.assert_array_equal(estimate, np.eye(3))


def test_path_composes_and_correction_maps_to_smoothed_coordinates():
    shift = np.array([[1, 0, 6], [0, 1, 0], [0, 0, 1]])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    path = compose_path([shift, rotation])
    np.testing.assert_array_equal(path[2], rotation @ shift)
    smoothed = smooth_fixed(path, radius=1)
    np.testing.assert_allclose(correction_matrices(path, smoothed) @ path, smoothed)


def test_tight_crop_budget_attenuates_correction_without_borders():
    correction = np.array([[[1., 0., 23.], [0., 1., -8.], [0., 0., 1.]]])
    applied, crop, strengths = constrain_corrections(correction, 100, 80, 0.95)
    assert 0 <= strengths[0] < 1
    left, top, right, bottom = crop
    assert (right - left) * (bottom - top) / 8000 >= 0.95
    frame = np.full((80, 100, 3), 255, dtype=np.uint8)
    assert np.min(warp_and_crop(frame, applied[0], crop)) == 255


def run_cli(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def video_shape(path):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        shapes = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            shapes.append(frame.shape[:2])
        return fps, shapes
    finally:
        capture.release()


@pytest.mark.parametrize("frame_count", [2, 96])
def test_cli_preserves_frames_and_reduces_fixture_error(tmp_path, frame_count):
    source, output, comparison, diagnostics = [
        tmp_path / name for name in ["input.mp4", "fixed.mp4", "compare.mp4", "fixed.json"]
    ]
    generated = run_cli("generate_fixture.py", source, "--frames", frame_count)
    assert generated.returncode == 0, generated.stderr
    result = run_cli("stabilize.py", source, "--output", output,
                     "--comparison", comparison, "--diagnostics", diagnostics)
    assert result.returncode == 0, result.stderr
    assert video_shape(output) == (24.0, [(240, 320)] * frame_count)
    assert video_shape(comparison) == (24.0, [(240, 640)] * frame_count)
    log = json.loads(diagnostics.read_text())
    truth = json.loads(source.with_suffix(".json").read_text())
    assert log["retained_area"] >= 0.9
    if frame_count > 2:
        noisy = np.array(truth["noisy_path"])
        intended = np.array(truth["intended_path"])
        applied = np.array(log["applied_corrections"])
        point = [160, 120, 1]
        input_error = np.mean(np.sum(((noisy - intended) @ point)[:, :2] ** 2, axis=1))
        output_error = np.mean(
            np.sum((((applied @ noisy) - intended) @ point)[:, :2] ** 2, axis=1)
        )
        assert output_error < input_error


def test_cli_rejects_missing_input(tmp_path):
    result = run_cli("stabilize.py", tmp_path / "missing.mp4",
                     "--output", tmp_path / "output.mp4")
    assert result.returncode != 0
    assert "input" in result.stderr.lower()
