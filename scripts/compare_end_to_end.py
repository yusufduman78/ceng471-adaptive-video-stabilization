"""Evaluate selected stabilization pipelines and a shared crop-floor sweep."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import write_table
from generate_fixture import FPS, HEIGHT, WIDTH, render_trajectory
from scripts.compare_geometric_models import read_video, write_synthetic
from scripts.compare_real_smoothing import validate_real_split
from scripts.plot_end_to_end import plot_crop_sensitivity
from scripts.prepare_dataset import load_manifest, verified_real_inputs, verify_clip
from scripts.study_io import sha256, source_revision, study_output
from stabilize import write_video
from stabilizer.end_to_end import (
    CONFIGURATIONS, PREVIEW_CASES, PRIMARY_FLOOR, SENSITIVITY_CASES, SENSITIVITY_FLOORS, TIMED_CASES,
    crop_corrections, evaluate_corrections, fit_path, required_corrections, shared_crop,
)
from stabilizer.evaluation import MIN_TRACKS, background_triples, measure_background, rms
from stabilizer.geometric_study import frame_correspondences, known_paths
from stabilizer.render import warp_and_crop
from stabilizer.smoothing_study import RADII_SECONDS, error_signals, load_cases, motion_paths, point_rms


SMOOTHING_CASES = Path("data/smoothing_cases.csv")
GEOMETRIC_CASES = Path("data/geometric_cases.csv")
REAL_MANIFEST = Path("data/followup_real_clips.csv")
REAL_REGIONS = Path("data/followup_real_regions.json")
CALIBRATION = Path("docs/smoothing/run.json")
TIMING_REPEATS = 3
MODE_LABELS = {
    "original": "Original", "fixed": "Similarity + fixed", "adaptive": "Similarity + adaptive",
    "constant": "Similarity + constant", "affine_fixed": "Affine + fixed", "affine_constant": "Affine + constant",
}


def floors_for(clip_id, split):
    return SENSITIVITY_FLOORS if split == "held_out" and clip_id in SENSITIVITY_CASES else (PRIMARY_FLOOR,)


def area(crop, size):
    left, top, right, bottom = crop
    return (right - left) * (bottom - top) / (size[0] * size[1])


def mode_row(clip, family, scenario, mode, fps, size, floor, values, rejected):
    corrections, crop, strengths = values
    singular = np.linalg.svd(corrections[:, :2, :2], compute_uv=False)
    return dict(
        clip_id=clip, family=family, scenario=scenario, mode=mode, fps=fps, frames=len(corrections),
        crop_floor=floor, retained_area=area(crop, size), attenuated_frames=int(np.count_nonzero(strengths < 1)),
        rejected_steps=rejected, anisotropy_p95=float(np.quantile(singular[:, 0] / singular[:, 1], .95)),
        clean_retained_area=None, clean_attenuated_frames=None, clean_rejected_steps=None,
        target_rms_px=None, clean_distortion_rms_px=None, shake_response_rms_px=None,
        background_jitter_px_per_frame2=None, tracking_coverage=None, background_net_x_px=None,
        equal_crop_area=None, equal_crop_jitter_px_per_frame2=None, equal_crop_coverage=None,
    )


def render_preview(clip_dir, source, clip_id, fps, frames, primary, credit, frame_index):
    height, width = frames[0].shape[:2]
    crop = shared_crop(primary)
    figure = Figure(figsize=(9.8, 4.1), layout="constrained")
    figure.suptitle(f"{clip_id.replace('_', ' ').title()} · Frame {frame_index} · {area(crop, (width, height)):.2%} common area")
    for axis, (mode, (corrections, _, _)) in zip(figure.subplots(2, 3).flat, primary.items()):
        target = clip_dir / f"{mode}-equal-crop.mp4"
        write_video(source, target, None, width, height, fps, corrections, crop)
        still = warp_and_crop(frames[frame_index], corrections[frame_index], crop, two_pass=True)
        axis.imshow(cv2.cvtColor(still, cv2.COLOR_BGR2RGB))
        axis.set_title(MODE_LABELS[mode], fontsize=9)
        axis.set_axis_off()
    figure.get_layout_engine().set(rect=(0, .04, 1, .96))
    figure.text(.5, .012, credit, ha="center", fontsize=7)
    figure.savefig(clip_dir / "equal-crop-frames.png", dpi=150)


def synthetic_case(case, family, split, truth, clip_dir, weight, preview):
    name = case["clip_id"]
    clip_dir.mkdir(parents=True, exist_ok=True)
    intended, noisy, windows = truth
    paths = {label: clip_dir / f"{label}.mp4" for label in ("clean", "noisy")}
    for label, trajectory in (("clean", intended), ("noisy", noisy)):
        write_synthetic(paths[label], render_trajectory(int(case["texture_seed"]), trajectory))
    floors = floors_for(name, split)
    clean_frames = read_video(paths["clean"], len(intended))
    clean_outputs, clean_rejected = evaluate_corrections(clean_frames, FPS, floors, weight)
    frames = read_video(paths["noisy"], len(noisy))
    noisy_outputs, rejected = evaluate_corrections(frames, FPS, floors, weight)
    summary, transitions = [], []
    for floor, modes in noisy_outputs.items():
        for mode, values in modes.items():
            clean_correction, clean_crop, clean_strengths = clean_outputs[floor][mode]
            signals = error_signals(clean_correction @ intended, values[0] @ noisy, intended)
            row = mode_row(name, family, case.get("motion", "shear"), mode, FPS, (WIDTH, HEIGHT), floor,
                           values, rejected[mode])
            row.update(clean_retained_area=area(clean_crop, (WIDTH, HEIGHT)),
                       clean_attenuated_frames=int(np.count_nonzero(clean_strengths < 1)),
                       clean_rejected_steps=clean_rejected[mode])
            for window, first, last in windows:
                metrics = {key: point_rms(vectors[first:last + 1]) for key, vectors in signals.items()}
                if window == "full":
                    summary.append({**row, **metrics})
                else:
                    transitions.append(dict(clip_id=name, family=family, mode=mode, crop_floor=floor,
                                            event=window, first_frame=first, last_frame=last, **metrics))
    if preview:
        index = windows[1][1] + round(.25 * FPS) if len(windows) > 1 else len(noisy) // 2
        render_preview(clip_dir, paths["noisy"], name, FPS, frames, noisy_outputs[PRIMARY_FLOOR],
                       "Procedural camera motion and scene texture", index)
    return summary, transitions, {label: sha256(path) for label, path in paths.items()}


def real_case(entry, regions, clip_dir, weight, preview):
    name, source = entry["clip_id"], Path(entry["path"])
    width, height, count = (int(entry[key]) for key in ("width", "height", "frame_count"))
    fps = float(entry["fps"])
    size = (width, height)
    verify_clip(source, width, height, fps, count)
    frames = read_video(source, count)
    floors = floors_for(name, "held_out")
    outputs, rejected = evaluate_corrections(frames, fps, floors, weight)
    triples = list(background_triples(source, count, regions))
    all_corrections = {(floor, mode): result[0] for floor, modes in outputs.items() for mode, result in modes.items()}
    all_corrections["original"] = outputs[PRIMARY_FLOOR]["original"][0]
    traces, counts, horizontal = measure_background(triples, all_corrections)
    coverage = float(np.mean(counts[1:-1] >= MIN_TRACKS))
    primary = outputs[PRIMARY_FLOOR]
    equal = shared_crop(primary)
    if name in TIMED_CASES:
        matched, matched_counts, _ = measure_background(
            triples, {mode: values[0] for mode, values in primary.items()}, viewport=equal, output_size=size,
        )
        matched_coverage = float(np.mean(matched_counts[1:-1] >= MIN_TRACKS))

    rows = []
    for floor, modes in outputs.items():
        for mode, values in modes.items():
            samples = horizontal[floor, mode]
            row = mode_row(name, "real", entry["scenario"], mode, fps, size, floor, values, rejected[mode])
            row.update(background_jitter_px_per_frame2=rms(traces[floor, mode]), tracking_coverage=coverage,
                       background_net_x_px=float(np.nansum(samples)) if np.isfinite(samples).any() else None)
            if floor == PRIMARY_FLOOR and name in TIMED_CASES:
                row.update(equal_crop_area=area(equal, size), equal_crop_jitter_px_per_frame2=rms(matched[mode]),
                           equal_crop_coverage=matched_coverage)
            rows.append(row)
    if preview:
        clip_dir.mkdir(parents=True, exist_ok=True)
        render_preview(clip_dir, source, name, fps, frames, primary,
                       f"{entry['source_name']} · {entry['license']}", count // 2)
    return rows


def time_real_clip(entry, temp_dir, weight):
    name, source = entry["clip_id"], Path(entry["path"])
    width, height, count = (int(entry[key]) for key in ("width", "height", "frame_count"))
    fps = float(entry["fps"])
    size = (width, height)
    modes = tuple(CONFIGURATIONS)
    timings = {mode: [] for mode in modes}
    with TemporaryDirectory(dir=temp_dir) as temporary:
        for repetition in range(TIMING_REPEATS):
            for mode in modes if repetition % 2 == 0 else modes[::-1]:
                target = Path(temporary) / f"{mode}.mp4"
                start = perf_counter()
                pairs = frame_correspondences(read_video(source, count))
                path, valid = fit_path(pairs, CONFIGURATIONS[mode][0])
                needed = required_corrections(path, valid, mode, fps, size, weight)
                corrections, crop, _ = crop_corrections(needed, mode, size, PRIMARY_FLOOR)
                write_video(source, target, None, width, height, fps, corrections, crop)
                timings[mode].append((perf_counter() - start) * 1_000 / count)
        for mode in modes:
            verify_clip(Path(temporary) / f"{mode}.mp4", width, height, fps, count)
    return [dict(clip_id=name, mode=mode, median_ms_per_frame=median(samples),
                 **{f"trial_{i}_ms_per_frame": value for i, value in enumerate(samples, start=1)})
            for mode, samples in timings.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "held_out"), default="held_out")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--render", action="store_true", help="Render the four preselected held-out examples.")
    args = parser.parse_args()
    cv2.setNumThreads(0)
    calibration = json.loads(CALIBRATION.read_text())
    weight = calibration["chosen_weight"]
    cases = [(case, "smoothing", motion_paths(case)) for case in load_cases(SMOOTHING_CASES)
             if case["split"] == args.split]
    if args.split == "held_out":
        with GEOMETRIC_CASES.open(newline="") as stream:
            for case in csv.DictReader(stream):
                if case["operation"] == "shear":
                    intended, noisy = known_paths(case)
                    radius = round(.25 * FPS)
                    windows = [("full", 0, len(intended) - 1),
                               ("pan_start", 24 - radius, 24 + radius), ("pan_stop", 96 - radius, 96 + radius)]
                    cases.append((case, "shear", (intended, noisy, windows)))
    revision = source_revision()
    real, regions, real_hashes = [], {}, {}
    real_hashes_match = None
    inputs = [SMOOTHING_CASES, GEOMETRIC_CASES, REAL_MANIFEST, REAL_REGIONS, CALIBRATION]
    if args.split == "held_out":
        real = load_manifest(REAL_MANIFEST)
        regions = json.loads(REAL_REGIONS.read_text())
        validate_real_split(real, load_manifest(Path("data/clips.csv")), regions)
        real_hashes = verified_real_inputs(real)
        expected_hashes = json.loads(Path("docs/matcher-study/run.json").read_text())["prepared_real_sha256"]
        real_hashes_match = real_hashes == expected_hashes
        inputs.extend(entry["path"] for entry in real)
    default = "outputs/end-to-end-dev" if args.split == "dev" else "outputs/end-to-end"
    with study_output(args.output_dir or Path(default), inputs) as output_dir:
        rows, events, timings, synthetic_hashes = [], [], [], {}
        for case, family, truth in cases:
            name = case["clip_id"]
            print(f"Evaluating {name}", flush=True)
            summary, transitions, hashes = synthetic_case(
                case, family, args.split, truth, output_dir / name, weight,
                preview=args.render and name in PREVIEW_CASES,
            )
            rows.extend(summary)
            events.extend(transitions)
            synthetic_hashes[name] = hashes
        if args.split == "held_out":
            for entry in real:
                name = entry["clip_id"]
                print(f"Evaluating {name}", flush=True)
                rows.extend(real_case(entry, regions[name], output_dir / name, weight,
                                      preview=args.render and name in PREVIEW_CASES))
            for entry in real:
                if entry["clip_id"] in TIMED_CASES:
                    print(f"Timing {entry['clip_id']}", flush=True)
                    timings.extend(time_real_clip(entry, output_dir, weight))
            write_table(output_dir / "timings.csv", timings, list(timings[0]))
            plot_crop_sensitivity(output_dir / "crop-sensitivity.png", rows)
        write_table(output_dir / "measurements.csv", rows, list(rows[0]))
        write_table(output_dir / "transitions.csv", events, list(events[0]))
        record = dict(
            revision=revision, split=args.split,
            python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__, platform=platform.platform(),
            opencv_threads=cv2.getNumThreads(), timing_repeats=TIMING_REPEATS, timed_cases=TIMED_CASES,
            configurations=CONFIGURATIONS, crop_floor=PRIMARY_FLOOR, sensitivity_floors=SENSITIVITY_FLOORS,
            sensitivity_cases=SENSITIVITY_CASES, short_weight=weight, radii_seconds=RADII_SECONDS,
            calibration_revision=calibration["revision"],
            definition_sha256={str(path): sha256(path) for path in
                               (SMOOTHING_CASES, GEOMETRIC_CASES, REAL_MANIFEST, REAL_REGIONS, CALIBRATION)},
            prepared_real_sha256=real_hashes, prepared_real_hashes_match_issue_13=real_hashes_match,
            generated_synthetic_sha256=synthetic_hashes,
        )
        (output_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
