import json
from pathlib import Path

import pytest

from scripts.prepare_dataset import load_manifest, preparation_identity, verified_real_inputs, verify_prepared_source
from scripts.study_io import sha256, source_revision, study_output
from stabilize import write_video


def test_failed_run_preserves_previous_evidence(tmp_path):
    existing = tmp_path / "study"
    existing.mkdir()
    (existing / "run.json").write_text('{"split": "held_out"}')
    (existing / "timings.csv").write_text("held_out only")

    with pytest.raises(RuntimeError, match="failed"):
        with study_output(existing, []) as staging:
            (staging / "run.json").write_text('{"split": "dev"}')
            raise RuntimeError("measurement failed")

    assert json.loads((existing / "run.json").read_text())["split"] == "held_out"
    assert (existing / "timings.csv").read_text() == "held_out only"
    with study_output(existing, []) as staging:
        (staging / "run.json").write_text('{"split": "dev"}')
    assert json.loads((existing / "run.json").read_text())["split"] == "dev"
    assert not (existing / "timings.csv").exists()
    assert next(tmp_path.glob("study-previous-*/results/timings.csv")).read_text() == "held_out only"


def test_preserve_source_when_output_paths_collide(tmp_path):
    source = tmp_path / "shot-original.mp4"
    source.write_bytes(b"original video")
    with pytest.raises(ValueError, match="contains input"):
        with study_output(tmp_path, [source]):
            pytest.fail("an output may not take ownership of an input directory")
    with pytest.raises(ValueError, match="distinct paths"):
        write_video(source, source, None, 320, 240, 24, [], (0, 0, 320, 240))
    assert source.read_bytes() == b"original video"


def test_verify_prepared_source_rejects_replacement_or_trim_change(tmp_path):
    row = load_manifest(Path("data/followup_real_clips.csv"))[0]
    path = tmp_path / "shot.mp4"
    row["path"] = str(path)
    path.write_bytes(b"correct prepared bytes")
    proof = dict(preparation=preparation_identity(row), sha256=sha256(path))
    path.with_suffix(".source.json").write_text(json.dumps(proof))
    assert verify_prepared_source(row) == proof["sha256"]

    with pytest.raises(ValueError, match="source and trim"):
        verify_prepared_source({**row, "frame_start": "999"})
    path.write_bytes(b"another prepared clip")
    with pytest.raises(ValueError, match="source and trim"):
        verify_prepared_source(row)
    with pytest.raises(ValueError, match="at least three"):
        verified_real_inputs([{**row, "frame_count": "1"}])


def test_source_revision_reads_an_exported_revision(tmp_path):
    expected = "c" * 40
    (tmp_path / "SOURCE_REVISION.txt").write_text(expected + "\n")
    assert source_revision(tmp_path) == expected
