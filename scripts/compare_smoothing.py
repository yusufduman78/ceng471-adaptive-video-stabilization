"""Run the paired synthetic smoothing study and save its per-window measurements."""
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
from scripts.study_io import source_revision, study_output
from stabilize import scan_video
from stabilizer.smoothing_study import (
    CROP_FLOORS, METHODS, RADII, apply_correction, error_signals, fixed_paths, load_cases,
    motion_paths, point_rms, smoother_paths,
)
from stabilizer.trajectory import similarity_matrices


def write_pair(clip_dir, case, clean, noisy):
    clip_dir.mkdir(parents=True, exist_ok=True)
    frames = render_trajectory(int(case["texture_seed"]), np.concatenate((clean, noisy)))
    result = {}
    for mode, images in (("clean", frames[:len(clean)]), ("noisy", frames[len(clean):])):
        path = clip_dir / f"{mode}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        try:
            if not writer.isOpened():
                raise ValueError(f"Could not write {path}.")
            for frame in images:
                writer.write(frame)
        finally:
            writer.release()
        cv2.setRNGSeed(471)
        _, _, _, estimate, invalid = scan_video(path)
        if len(estimate) != len(clean):
            raise ValueError(f"Unexpected frame count in {path}.")
        result[mode] = estimate, invalid
    return result


def calibrate(cases):
    weights = np.linspace(0, 1, 21)
    scores = []
    for weight in weights:
        clip_scores = []
        for truth, noisy, estimated, short, long in cases:
            blended = similarity_matrices(long + weight * (short - long))
            actual, _, _ = apply_correction(estimated, blended, noisy, 0.90)
            clip_scores.append(point_rms(error_signals(truth, actual, truth)["target_rms_px"]))
        scores.append(float(np.mean(clip_scores)))
    best = int(np.argmin(scores))
    return float(weights[best]), [{"weight": float(w), "mean_target_rms_px": score}
                                 for w, score in zip(weights, scores)]


def evaluate_case(case, clip_dir, weight):
    clean, noisy, windows = motion_paths(case)
    estimates = write_pair(clip_dir, case, clean, noisy)
    clean_estimate, clean_rejected = estimates["clean"]
    noisy_estimate, noisy_rejected = estimates["noisy"]
    clean_paths = smoother_paths(clean_estimate, clean_rejected, weight)
    noisy_paths = smoother_paths(noisy_estimate, noisy_rejected, weight)
    rows = []
    for floor in CROP_FLOORS:
        for mode in METHODS:
            if mode == "original":
                clean_out, noisy_out, area, clean_area, attenuated = clean, noisy, 1.0, 1.0, 0
            else:
                clean_out, clean_area, _ = apply_correction(clean_estimate, clean_paths[mode], clean, floor)
                noisy_out, area, attenuated = apply_correction(noisy_estimate, noisy_paths[mode], noisy, floor)
            signals = error_signals(clean_out, noisy_out, clean)
            for window, first, last in windows:
                metrics = {name: point_rms(vectors[first:last + 1]) for name, vectors in signals.items()}
                rows.append(dict(clip_id=case["clip_id"], motion=case["motion"], mode=mode,
                                 minimum_area=floor, retained_area=area, clean_retained_area=clean_area,
                                 attenuated_frames=attenuated, rejected_steps=len(noisy_rejected),
                                 window=window, first_frame=first, last_frame=last, **metrics))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/smoothing_cases.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoothing-study"))
    args = parser.parse_args()
    cases = load_cases(args.cases)

    revision = source_revision()
    with study_output(args.output_dir, (args.cases,)) as output_dir:
        cv2.setNumThreads(1)
        calibration = []
        for case in (case for case in cases if case["split"] == "dev"):
            truth, noisy, _ = motion_paths(case)
            estimates = write_pair(output_dir / case["clip_id"], case, truth, noisy)
            estimated, _ = estimates["noisy"]
            calibration.append((truth, noisy, estimated, *fixed_paths(estimated)))
        weight, scores = calibrate(calibration)
        # Persist the chosen weight and its source before opening held-out footage.
        settings = dict(
            revision=revision,
            cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
            fps=FPS, radii_frames=RADII, crop_floors=CROP_FLOORS, chosen_weight=weight,
            calibration=scores, development=[case["clip_id"] for case in cases if case["split"] == "dev"],
            holdout=[case["clip_id"] for case in cases if case["split"] == "held_out"],
        )
        (output_dir / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
        print(f"Development-selected short-window weight: {weight:.2f}", flush=True)
        rows = []
        for case in (case for case in cases if case["split"] == "held_out"):
            print(f"Replaying {case['clip_id']}", flush=True)
            rows.extend(evaluate_case(case, output_dir / case["clip_id"], weight))
        with (output_dir / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
