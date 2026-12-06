import json
from pathlib import Path

import numpy as np
import pytest

from stabilizer.methods import METHODS, SETTINGS, smooth_path
from stabilizer.trajectory import similarity_matrices


def test_registry_matches_the_calibration_records():
    hybrid = json.loads(Path("docs/hybrid/calibration.json").read_text())["chosen"]
    adaptive = json.loads(Path("docs/adaptive-kalman/calibration.json").read_text())["chosen"]
    assert SETTINGS["gaussian_sigma_seconds"] == pytest.approx(float(hybrid["gaussian_sigma_frames"]) / 24)
    assert SETTINGS["kalman_process_noise"] == float(hybrid["kalman_process_noise"])
    assert SETTINGS["l1_corner_proximity"] == float(hybrid["l1_corner_proximity"])
    assert hybrid["hybrid"] == f"q={SETTINGS['hybrid_process_noise']},p={SETTINGS['hybrid_proximity']}"
    assert adaptive == ",".join(f"{k}={v}" for k, v in SETTINGS["adaptive_kalman"].items())
    weight = json.loads(Path("docs/smoothing/run.json").read_text())["chosen_weight"]
    assert SETTINGS["constant_weight"] == pytest.approx(weight)


@pytest.mark.parametrize("method", list(METHODS))
def test_every_method_keeps_a_still_camera_still(method):
    parameters = np.zeros((48, 4))
    parameters[:, 0] = 4.0
    still = similarity_matrices(parameters)
    result = smooth_path(method, still, np.ones(47, dtype=bool), 24.0, (320, 240))
    np.testing.assert_allclose(result, still, atol=1e-5)
