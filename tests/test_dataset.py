import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from generate_fixture import fixture_frames
from scripts.prepare_dataset import load_manifest, validate_manifest


SCENARIOS = ("stationary_shake", "steady_pan", "alternating_pan", "pan_start_stop")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_synthetic_scenarios_produce_valid_distinct_trajectories(scenario):
    frames, intended, noisy = fixture_frames(
        seed=1401, frame_count=48, scenario=scenario, shake_scale=1.0
    )
    assert len(frames) == len(intended) == len(noisy) == 48
    assert all(frame.shape == (240, 320, 3) for frame in frames)
    np.testing.assert_allclose(intended[0], np.eye(3))
    np.testing.assert_allclose(noisy[0], np.eye(3))
    assert not np.allclose(intended, noisy)

    dx = np.diff(intended[:, 0, 2])
    if scenario == "stationary_shake":
        np.testing.assert_allclose(intended, np.repeat(np.eye(3)[None], 48, axis=0))
    elif scenario == "steady_pan":
        assert dx[0] > 0
        np.testing.assert_allclose(dx, dx[0])
    elif scenario == "alternating_pan":
        q1, q2, q3, q4 = np.mean(dx[:12]), np.mean(dx[12:24]), np.mean(dx[24:36]), np.mean(dx[36:])
        assert q1 > 0 and q3 > 0
        assert q2 > 2.0 * q1
        assert q4 > 2.0 * q3
        np.testing.assert_allclose(q1, q3, rtol=0.1)
    elif scenario == "pan_start_stop":
        np.testing.assert_allclose(intended[:12, 0, 2], 0.0)
        assert intended[-1, 0, 2] > 0
        np.testing.assert_allclose(intended[-12:, 0, 2], intended[-1, 0, 2])
        default_frames, default_intended, default_noisy = fixture_frames(seed=471, frame_count=60)
        explicit_frames, explicit_intended, explicit_noisy = fixture_frames(
            seed=471, frame_count=60, scenario="pan_start_stop", shake_scale=1.0
        )
        np.testing.assert_array_equal(default_frames[20], explicit_frames[20])
        np.testing.assert_array_equal(default_intended, explicit_intended)
        np.testing.assert_array_equal(default_noisy, explicit_noisy)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_zero_shake_scale_matches_intended_path(scenario):
    _, intended, noisy = fixture_frames(
        seed=99, frame_count=32, scenario=scenario, shake_scale=0.0
    )
    np.testing.assert_allclose(noisy, intended)


def test_generate_fixture_cli_records_scenario_metadata(tmp_path):
    output = tmp_path / "alt.mp4"
    result = subprocess.run(
        [
            sys.executable,
            "generate_fixture.py",
            str(output),
            "--scenario",
            "alternating_pan",
            "--seed",
            "1403",
            "--frames",
            "32",
            "--shake-scale",
            "1.0",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 32
    finally:
        capture.release()
    truth = json.loads(output.with_suffix(".json").read_text())
    assert truth["scenario"] == "alternating_pan"
    assert truth["seed"] == 1403
    assert truth["frame_count"] == 32
    assert truth["shake_scale"] == 1.0
    assert len(truth["intended_path"]) == len(truth["noisy_path"]) == 32


def test_frozen_manifest_schema_and_split_integrity():
    manifest_path = Path("data/clips.csv")
    rows = load_manifest(manifest_path)
    validate_manifest(rows)

    dev_rows = [row for row in rows if row["split"] == "dev"]
    held_out_rows = [row for row in rows if row["split"] == "held_out"]
    assert len(dev_rows) == 3
    assert len(held_out_rows) == 10

    held_syn = [row for row in held_out_rows if row["truth_path"]]
    held_real = [row for row in held_out_rows if not row["truth_path"]]
    assert {row["scenario"] for row in held_syn} == set(SCENARIOS)
    assert {row["scenario"] for row in held_real} == {
        "stationary_handheld",
        "pan",
        "walking",
        "parallax",
        "motion_blur",
        "moving_foreground",
    }

    dev_seeds = {row["seed"] for row in dev_rows if row["seed"]}
    held_seeds = {row["seed"] for row in held_out_rows if row["seed"]}
    assert dev_seeds.isdisjoint(held_seeds)

    dev_urls = {row["source_url"] for row in dev_rows if row["source_url"]}
    held_urls = {row["source_url"] for row in held_out_rows if row["source_url"]}
    assert dev_urls.isdisjoint(held_urls)
    assert all(url.startswith("https://") for url in held_urls)


def test_prepare_dataset_generates_and_verifies_synthetic_entries(tmp_path):
    manifest = tmp_path / "clips.csv"
    fieldnames = [
        "clip_id",
        "path",
        "split",
        "scenario",
        "truth_path",
        "width",
        "height",
        "fps",
        "frame_start",
        "frame_end",
        "frame_count",
        "seed",
        "shake_scale",
        "source_name",
        "license",
        "source_url",
    ]
    rows = [
        {
            "clip_id": "syn_stat",
            "path": str(tmp_path / "syn_stat.mp4"),
            "split": "held_out",
            "scenario": "stationary_shake",
            "truth_path": str(tmp_path / "syn_stat.json"),
            "width": "320",
            "height": "240",
            "fps": "24",
            "frame_start": "0",
            "frame_end": "23",
            "frame_count": "24",
            "seed": "1501",
            "shake_scale": "1.0",
            "source_name": "Procedural fixture",
            "license": "Project coursework",
            "source_url": "",
        },
        {
            "clip_id": "syn_alt",
            "path": str(tmp_path / "syn_alt.mp4"),
            "split": "held_out",
            "scenario": "alternating_pan",
            "truth_path": str(tmp_path / "syn_alt.json"),
            "width": "320",
            "height": "240",
            "fps": "24",
            "frame_start": "0",
            "frame_end": "23",
            "frame_count": "24",
            "seed": "1502",
            "shake_scale": "0.0",
            "source_name": "Procedural fixture",
            "license": "Project coursework",
            "source_url": "",
        },
    ]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    result = subprocess.run(
        [sys.executable, "scripts/prepare_dataset.py", "--manifest", str(manifest), "--synthetic-only"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert len(summary["verified"]) == 2
    for row in rows:
        assert Path(row["path"]).is_file()
        assert Path(row["truth_path"]).is_file()
