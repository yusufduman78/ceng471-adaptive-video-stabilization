import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.compare_real_smoothing import validate_real_split
from scripts.prepare_dataset import load_manifest
from stabilizer.smoothing_study import smoother_paths
from stabilizer.trajectory import smooth_fixed


def test_followup_real_manifest_has_distinct_sources_and_regions():
    followup = load_manifest(Path("data/followup_real_clips.csv"))
    original = load_manifest(Path("data/clips.csv"))
    regions = json.loads(Path("data/followup_real_regions.json").read_text())
    validate_real_split(followup, original, regions)
    count = Counter(row["scenario"] for row in followup)
    assert all(count[scene] >= 2 for scene in ("pan", "walking", "parallax"))
    assert count["running_stress"] >= 1
    assert all(len(row["source_sha256"]) == 64 for row in followup)
    followup[0]["source_url"] = next(row["source_url"] for row in original if row["source_url"])
    with pytest.raises(ValueError, match="original split"):
        validate_real_split(followup, original, regions)


def test_real_replay_uses_seconds_not_synthetic_frame_count():
    estimated = np.broadcast_to(np.eye(3), (27, 3, 3)).copy()
    estimated[:, 0, 2] = np.sin(np.arange(len(estimated)) / 2)
    replay = smoother_paths(estimated, [], 0.30, frame_size=(640, 360), fps=30)
    np.testing.assert_allclose(replay["fixed_short"], smooth_fixed(estimated, 4))
    np.testing.assert_allclose(replay["fixed_long"], smooth_fixed(estimated, 8))
    np.testing.assert_array_equal(replay["original"], estimated)
