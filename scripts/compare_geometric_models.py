"""Compare shape models using matched LK tracks, common smoothing, and measured crop."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_fixture import FPS, HEIGHT, WIDTH, render_trajectory
from scripts.prepare_dataset import load_manifest, validate_manifest, verified_real_inputs, verify_clip
from scripts.study_io import safe_case_id, source_revision, study_output
from stabilize import write_video
from stabilizer.evaluation import MIN_TRACKS, background_motion, rms
from stabilizer.geometric_study import (
    fit_all, frame_correspondences, grid_rms, known_paths, measure_warp_ms, prepare_corrections,
)


CROP_FLOOR = 0.90


def read_video(path, count):
    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        for _ in range(count):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Could not decode all {count} frames from {path}.")
            frames.append(frame)
    finally:
        reader.release()
    return frames


def write_synthetic(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    try:
        if not writer.isOpened():
            raise ValueError(f"Could not encode {path}.")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def render_examples(path, crop_by_mode, corrections, output_dir, name, width, height, fps):
    boxes = np.array(list(crop_by_mode.values()))
    common = tuple(np.r_[boxes[:, :2].max(axis=0), boxes[:, 2:].min(axis=0)].tolist())
    for mode, applied in corrections.items():
        write_video(path, output_dir / f"{name}-{mode}.mp4", None, width, height, fps, applied, common)


def compare(name, scenario, path, frames, fps, *, truth=None, regions=None, preview=None):
    height, width = frames[0].shape[:2]
    pairs = frame_correspondences(frames)
    steps, accepted, fit_ms = fit_all(pairs)
    common_valid = np.logical_and.reduce(list(accepted.values()))
    availability = float(np.mean([pair is not None for pair in pairs]))
    count = len(frames)
    corrections = {"original": np.repeat(np.eye(3)[None], count, axis=0)}
    crops = {"original": (0, 0, width, height)}
    strengths = {"original": np.ones(count)}
    for mode, frame_steps in steps.items():
        corrections[mode], crops[mode], strengths[mode] = prepare_corrections(
            frame_steps, width, height, fps, CROP_FLOOR, mode=mode
        )

    coverage, tracks, jitter = None, None, {}
    intended, noisy, true_steps = (None, None, None)
    if truth is not None:
        intended, noisy = truth
        true_steps = noisy[1:] @ np.linalg.inv(noisy[:-1])
    else:
        signals, counts, _ = background_motion(path, corrections, regions)
        coverage = float(np.mean(counts[1:-1] >= MIN_TRACKS))
        tracks = float(np.median(counts[1:-1]))
        jitter = {mode: rms(values) for mode, values in signals.items()}

    rows = []
    for mode, applied in corrections.items():
        left, top, right, bottom = crops[mode]
        modeled = mode != "original"
        step_error = grid_rms(steps[mode], true_steps, width, height) if modeled and truth is not None else None
        matched_error = grid_rms(steps[mode][common_valid], true_steps[common_valid], width, height) if (
            modeled and truth is not None and common_valid.any()
        ) else None
        target_error = grid_rms(applied @ noisy, intended, width, height) if truth is not None else None
        singular_values = np.linalg.svd(applied[:, :2, :2], compute_uv=False)
        rows.append(dict(
            clip_id=name, scenario=scenario, mode=mode, fps=fps, frames=count,
            grid_fit_rms_px=step_error, common_accepted_fit_rms_px=matched_error,
            grid_target_rms_px=target_error, background_jitter_px_per_frame2=jitter.get(mode),
            background_tracking_coverage=coverage, median_background_tracks=tracks,
            shared_lk_availability=availability, common_acceptance_fraction=float(common_valid.mean()),
            rejected_pairs=int(np.count_nonzero(~accepted[mode])) if modeled else None,
            retained_area=(right - left) * (bottom - top) / (width * height),
            attenuated_frames=int(np.count_nonzero(strengths[mode] < 1)),
            correction_anisotropy_p95=float(np.quantile(singular_values[:, 0] / singular_values[:, 1], 0.95)),
            minimum_correction_determinant=float(np.linalg.det(applied[:, :2, :2]).min()),
            fit_median_ms_per_pair=fit_ms.get(mode),
            warp_median_ms_per_frame=measure_warp_ms(frames, applied, crops[mode]) if modeled else None,
        ))
    if preview is not None:
        render_examples(path, crops, corrections, preview, name, width, height, fps)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/geometric_cases.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/followup_real_clips.csv"))
    parser.add_argument("--regions", type=Path, default=Path("data/followup_real_regions.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/geometric-study"))
    parser.add_argument("--render", action="append", default=[], metavar="CLIP_ID")
    args = parser.parse_args()
    with args.cases.open(newline="") as stream:
        synthetic = list(csv.DictReader(stream))
    real = load_manifest(args.manifest)
    validate_manifest(real)
    regions = json.loads(args.regions.read_text())
    ids = [row["clip_id"] for row in synthetic + real]
    if not all(safe_case_id(name) for name in ids) or len(ids) != len(set(ids)) or set(args.render) - set(ids):
        parser.error("Expected unique case IDs and render IDs from the study.")

    revision = source_revision()
    prepared_hashes = verified_real_inputs(real)
    with study_output(args.output_dir, [args.cases, args.manifest, args.regions, *(row['path'] for row in real)]) as output_dir:
        cv2.setNumThreads(1)
        record = dict(
            revision=revision, python=platform.python_version(), opencv=cv2.__version__,
            platform=platform.platform(), crop_floor=CROP_FLOOR, smoothing_radius_seconds=0.25,
            cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            real_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            background_regions_sha256=hashlib.sha256(args.regions.read_bytes()).hexdigest(),
            synthetic_cases=[row["clip_id"] for row in synthetic],
            real_cases=[row["clip_id"] for row in real], prepared_real_sha256=prepared_hashes,
        )
        (output_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        results = []
        for row in synthetic:
            name = row["clip_id"]
            print(f"Measuring {name}", flush=True)
            truth = known_paths(row)
            path = output_dir / f"{name}-input.mp4"
            write_synthetic(path, render_trajectory(int(row["texture_seed"]), truth[1]))
            frames = read_video(path, len(truth[0]))
            results.extend(compare(name, row["operation"], path, frames, FPS, truth=truth,
                                   preview=output_dir if name in args.render else None))
        for row in real:
            name = row["clip_id"]
            print(f"Measuring {name}", flush=True)
            path = Path(row["path"])
            verify_clip(path, int(row["width"]), int(row["height"]), float(row["fps"]), int(row["frame_count"]))
            frames = read_video(path, int(row["frame_count"]))
            results.extend(compare(name, row["scenario"], path, frames, float(row["fps"]),
                                   regions=regions[name],
                                   preview=output_dir if name in args.render else None))
        with (output_dir / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
