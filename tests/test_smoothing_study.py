from pathlib import Path

import numpy as np

from stabilizer.smoothing_study import (
    FRAME_COUNT, apply_correction, error_signals, load_cases, motion_paths, point_rms,
    smoother_paths,
)


def test_paired_error_distinguishes_distortion_from_injected_shake():
    target = np.repeat(np.eye(3)[None], 8, axis=0)
    clean_output = target.copy()
    clean_output[:, 0, 2] = 2
    noisy_output = clean_output.copy()
    noisy_output[:, 1, 2] = 3
    signals = error_signals(clean_output, noisy_output, target)
    assert point_rms(signals["clean_distortion_rms_px"]) == 2
    assert point_rms(signals["shake_response_rms_px"]) == 3
    np.testing.assert_allclose(
        signals["target_rms_px"],
        signals["clean_distortion_rms_px"] + signals["shake_response_rms_px"],
    )


def test_smoothing_fixtures_are_deterministic_and_have_disjoint_seeds():
    cases = load_cases(Path("data/smoothing_cases.csv"))
    assert sum(case["split"] == "dev" for case in cases) == 4
    assert sum(case["split"] == "held_out" for case in cases) == 12
    reference = next(case for case in cases if case["clip_id"] == "test_roll_zoom_slow")
    clean, noisy, windows = motion_paths(reference)
    _, repeated, _ = motion_paths(reference)
    _, new_phase, _ = motion_paths({**reference, "shake_seed": "7541"})
    assert clean.shape == noisy.shape == (FRAME_COUNT, 3, 3)
    np.testing.assert_allclose(noisy[0], np.eye(3))
    np.testing.assert_array_equal(noisy, repeated)
    assert not np.allclose(noisy, new_phase)
    assert windows == [("full", 0, 127), ("roll_zoom_start", 26, 38), ("roll_zoom_stop", 90, 102)]


def test_zero_shake_pair_and_same_crop_contract():
    cases = load_cases(Path("data/smoothing_cases.csv"))
    clean, noisy, _ = motion_paths(next(case for case in cases if case["amplitude_px"] == "0.0"))
    np.testing.assert_array_equal(clean, noisy)
    for output in smoother_paths(clean, [], 0.30).values():
        corrected, area, _ = apply_correction(clean, output, clean, 0.95)
        assert area >= 0.95
        assert point_rms(error_signals(corrected, corrected, clean)["shake_response_rms_px"]) == 0


def test_constant_endpoints_match_the_fixed_windows():
    clean, noisy, _ = motion_paths(
        load_cases(Path("data/smoothing_cases.csv"))[1]
    )
    zero = smoother_paths(noisy, [], 0)
    one = smoother_paths(noisy, [], 1)
    np.testing.assert_allclose(zero["constant"], zero["fixed_long"])
    np.testing.assert_allclose(one["constant"], one["fixed_short"])
    np.testing.assert_allclose(one["constant_guarded"][0], one["fixed_long"][0])
