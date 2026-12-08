import cv2
import numpy as np

from generate_fixture import fixture_frames
from stabilizer.evaluation import background_motion, rms, synthetic_errors


def test_grid_metric_measures_known_motion_and_exact_correction():
    _, intended, noisy = fixture_frames(18, 32, scenario="pan_start_stop")
    identity = np.broadcast_to(np.eye(3), intended.shape)
    corrected = intended @ np.linalg.inv(noisy)
    errors, _, windows = synthetic_errors(
        intended, noisy, {"original": identity, "corrected": corrected}, 320, 240, 24
    )
    assert rms(errors["original"]) > 1
    np.testing.assert_allclose(errors["corrected"], 0, atol=1e-12)
    assert [name for name, _, _ in windows] == ["full", "pan_start", "pan_stop"]


def test_zero_shake_with_identity_has_no_grid_error():
    _, intended, noisy = fixture_frames(9, 12, scenario="steady_pan", shake_scale=0)
    identity = np.broadcast_to(np.eye(3), intended.shape)
    errors, _, windows = synthetic_errors(
        intended, noisy, {"original": identity}, 320, 240, 24
    )
    assert rms(errors["original"]) == 0
    assert windows == [("full", 0, 11)]


def test_trackless_video_yields_missing_metric(tmp_path):
    path = tmp_path / "flat.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 120))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.full((120, 160, 3), 127, dtype=np.uint8))
    finally:
        writer.release()
    identity = np.broadcast_to(np.eye(3), (4, 3, 3))
    result, counts, horizontal = background_motion(path, {"original": identity}, [[0, 0, 1, 1]])
    assert rms(result["original"]) is None
    assert not counts.any()
    assert np.isnan(horizontal["original"]).all()
