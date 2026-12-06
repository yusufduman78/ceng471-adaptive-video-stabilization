import json
import shutil

import cv2
import numpy as np
import pytest

from webapp import pipeline

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def shaky_clip(path, count=24, width=320, height=240):
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur(rng.integers(0, 256, (height * 2, width * 2), dtype=np.uint8), (0, 0), 2.0)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height))
    for index in range(count):
        shift = np.float32([[1, 0, -60 - 4 * np.sin(2.1 * index)], [0, 1, -50 - 3 * np.cos(1.7 * index)]])
        writer.write(cv2.warpAffine(base, shift, (width, height)))
    writer.release()


def test_prepare_and_run_write_playable_results(tmp_path):
    shaky_clip(tmp_path / "input.mp4")
    upload = tmp_path / "upload"
    upload.mkdir()
    stages = []
    meta = pipeline.prepare(tmp_path / "input.mp4", upload, lambda stage, progress: stages.append(stage))
    assert meta["frames"] == 24 and (meta["width"], meta["height"]) == (320, 240)

    run = upload / "runs" / "one"
    run.mkdir(parents=True)
    result = pipeline.run(upload, run, "kalman_l1", 0.90, lambda stage, progress: stages.append(stage))
    assert {"prepare", "track", "smooth", "crop", "render"} <= set(stages)
    assert result["kept_area"] >= 0.90 and result["shake_after"] < 0.5 * result["shake_before"]
    assert json.loads((run / "result.json").read_text())["method"] == "kalman_l1"
    capture = cv2.VideoCapture(str(run / "stabilized.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 24
    capture.release()
    assert (run / "side_by_side.mp4").stat().st_size > 0
