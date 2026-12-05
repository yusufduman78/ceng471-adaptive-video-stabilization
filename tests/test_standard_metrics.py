import cv2
import numpy as np
import pytest

from stabilizer.standard_metrics import (
    cropping_score,
    distortion_score,
    low_frequency_ratio,
    measure_videos,
    stability_score,
    stretch_ratio,
)


def translations(xs, ys=None):
    ys = np.zeros_like(xs) if ys is None else ys
    matrices = np.repeat(np.eye(3)[None], len(xs), axis=0)
    matrices[:, 0, 2], matrices[:, 1, 2] = xs, ys
    return matrices


def zoom(scale, width=320, height=240):
    """Scale about the frame center, like the stabilizer's crop-and-resize."""
    cx, cy = width / 2, height / 2
    return np.array([[scale, 0, cx * (1 - scale)], [0, scale, cy * (1 - scale)], [0, 0, 1.0]])


def test_slow_motion_is_stable_and_alternating_shake_is_not():
    t = np.arange(180)
    slow = np.sin(2 * np.pi * 2 * t / 180)          # two cycles over the clip -> 3rd component
    shake = np.where(t % 2 == 0, 1.0, -1.0)         # flips every frame -> highest frequency
    assert low_frequency_ratio(slow) == pytest.approx(1.0, abs=1e-9)
    assert low_frequency_ratio(shake) == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(low_frequency_ratio(np.full(180, 3.0)))  # no variation: undefined, not perfect


def test_stability_reports_the_worst_component():
    t = np.arange(180)
    smooth_x = np.sin(2 * np.pi * 2 * t / 180)
    shaky_y = np.where(t % 2 == 0, 0.5, -0.5)
    score, components = stability_score(translations(smooth_x, shaky_y))
    assert components["x"] == pytest.approx(1.0, abs=1e-9)
    assert components["y"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(components["rotation"])
    assert score == pytest.approx(0.0, abs=1e-9)


def test_similarity_keeps_shape_and_stretch_lowers_distortion():
    angle, scale = np.deg2rad(30), 1.2
    similarity = np.eye(3)
    similarity[:2, :2] = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    stretch = np.diag([1.1, 0.9, 1.0])
    assert stretch_ratio(similarity) == pytest.approx(1.0)
    assert distortion_score([similarity, stretch]) == pytest.approx(0.9 / 1.1)


def test_cropping_matches_the_zoom_factor():
    assert cropping_score([zoom(1 / 0.95)] * 4) == pytest.approx(0.95)
    assert cropping_score([np.eye(3)]) == pytest.approx(1.0)


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


def textured_frames(count, width=320, height=240):
    rng = np.random.default_rng(471)
    base = cv2.GaussianBlur(rng.integers(0, 256, (height * 2, width * 2), dtype=np.uint8), (0, 0), 2.0)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    frames = []
    for index in range(count):
        x, y = 40 + 3 * np.sin(index), 30 + 2 * np.cos(1.7 * index)
        shift = np.float32([[1, 0, -x], [0, 1, -y]])
        frames.append(cv2.warpAffine(base, shift, (width, height)))
    return frames


@pytest.mark.parametrize("transform, cropping, distortion", [
    (zoom(1 / 0.95), 0.95, 1.0),
    (np.array([[1.08, 0.0, -12.8], [0.0, 0.96, 4.8], [0, 0, 1.0]]), 1 / np.sqrt(1.08 * 0.96), 0.96 / 1.08),
])
def test_video_scores_recover_a_known_warp(tmp_path, transform, cropping, distortion):
    inputs = textured_frames(12)
    outputs = [cv2.warpAffine(frame, transform[:2], (320, 240), borderMode=cv2.BORDER_REFLECT) for frame in inputs]
    write_video(tmp_path / "in.mp4", inputs)
    write_video(tmp_path / "out.mp4", outputs)
    scores = measure_videos(tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert scores["frames"] == 12
    assert scores["unmatched_frame_pairs"] == 0
    assert scores["cropping"] == pytest.approx(cropping, abs=0.01)
    assert scores["distortion"] == pytest.approx(distortion, abs=0.01)
