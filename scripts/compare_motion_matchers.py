"""Compare pyramidal LK and ORB using the same similarity fit and crop policy."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import median

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_geometric_models import CROP_FLOOR, read_video, render_examples
from scripts.prepare_dataset import load_manifest, validate_manifest, verified_real_inputs, verify_clip
from scripts.study_io import source_revision, study_output
from stabilizer.evaluation import MIN_TRACKS as MIN_BACKGROUND_TRACKS
from stabilizer.evaluation import background_motion, rms
from stabilizer.geometric_study import grid_rms, prepare_corrections
from stabilizer.matcher_fixtures import CASE_NAMES, FPS, matcher_case
from stabilizer.matcher_study import TIMING_REPEATS, measure_matchers
from stabilizer.motion import MIN_TRACKS, REPROJECTION_THRESHOLD
from stabilizer.orb_motion import ORB_FEATURES, ORB_RATIO


OPENCV_THREAD_REQUEST = 0


def selected_rms(values, mask):
    return rms(values[mask]) if np.any(mask) else None


def compare(name, scenario, frames, fps, *, truth=None, source=None, regions=None, preview=None):
    height, width = frames[0].shape[:2]
    count = len(frames)
    measured = measure_matchers(frames)
    common_accepted = np.logical_and.reduce([d["accepted"] for d in measured.values()])
    applied = {"original": np.repeat(np.eye(3)[None], count, axis=0)}
    crops = {"original": (0, 0, width, height)}
    strengths = {"original": np.ones(count)}
    for mode, fit in measured.items():
        applied[mode], crops[mode], strengths[mode] = prepare_corrections(
            fit["steps"], width, height, fps, CROP_FLOOR, mode="similarity"
        )

    coverage, jitter = None, {}
    if truth is None:
        traces, counts, _ = background_motion(source, applied, regions)
        coverage = float(np.mean(counts[1:-1] >= MIN_BACKGROUND_TRACKS))
        jitter = {mode: rms(trace) for mode, trace in traces.items()}
    else:
        intended, noisy, stress = truth
        true_steps = noisy[1:] @ np.linalg.inv(noisy[:-1])

    rows, stress_rows = [], []
    for mode, corrections in applied.items():
        left, top, right, bottom = crops[mode]
        row = dict(
            clip_id=name, scenario=scenario, mode=mode, frames=count, fps=fps,
            grid_fit_rms_px=None, common_accepted_fit_rms_px=None,
            stress_fit_rms_px=None, stress_accepted_pairs=None, stress_pairs=None,
            grid_target_rms_px=None, pair_availability=None, median_candidates_when_available=None,
            median_ransac_inlier_ratio_when_available=None, rejected_pairs=None, motion_median_ms_per_pair=None,
            background_jitter_px_per_frame2=jitter.get(mode), background_tracking_coverage=coverage,
            retained_area=(right - left) * (bottom - top) / (width * height),
            attenuated_frames=int(np.count_nonzero(strengths[mode] < 1)),
        )
        if truth is not None:
            row["grid_target_rms_px"] = grid_rms(corrections @ noisy, intended, width, height)
        if mode in measured:
            fit = measured[mode]
            available = fit["candidates"] >= MIN_TRACKS
            row.update(
                pair_availability=float(available.mean()),
                median_candidates_when_available=median(fit["candidates"][available]) if available.any() else None,
                median_ransac_inlier_ratio_when_available=median(
                    fit["inliers"][available] / fit["candidates"][available]
                ) if available.any() else None,
                rejected_pairs=int(np.count_nonzero(~fit["accepted"])),
                motion_median_ms_per_pair=fit["motion_ms_per_pair"],
            )
            if truth is not None:
                errors = np.array([grid_rms(observed, known, width, height)
                                   for observed, known in zip(fit["steps"], true_steps)])
                row.update(
                    grid_fit_rms_px=rms(errors), common_accepted_fit_rms_px=selected_rms(errors, common_accepted),
                    stress_fit_rms_px=selected_rms(errors, stress),
                    stress_accepted_pairs=int(np.count_nonzero(stress & fit["accepted"])),
                    stress_pairs=int(stress.sum()),
                )
                for pair in np.flatnonzero(stress):
                    stress_rows.append(dict(
                        clip_id=name, mode=mode, frame=int(pair + 1), grid_fit_rms_px=errors[pair],
                        candidates=int(fit["candidates"][pair]), ransac_inliers=int(fit["inliers"][pair]),
                        accepted=bool(fit["accepted"][pair]),
                    ))
        rows.append(row)
    if preview is not None:
        render_examples(source, crops, applied, preview, name, width, height, fps)
    return rows, stress_rows


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/followup_real_clips.csv"))
    parser.add_argument("--regions", type=Path, default=Path("data/followup_real_regions.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/matcher-study"))
    parser.add_argument("--render", action="append", default=[], metavar="REAL_CLIP_ID")
    args = parser.parse_args()
    real = load_manifest(args.manifest)
    validate_manifest(real)
    regions = json.loads(args.regions.read_text())
    real_ids = [row["clip_id"] for row in real]
    if set(args.render) - set(real_ids):
        parser.error("--render must use an ID from the real manifest.")

    revision = source_revision()
    prepared_hashes = verified_real_inputs(real)
    with study_output(args.output_dir, [args.manifest, args.regions, *(row['path'] for row in real)]) as output_dir:
        # The macOS GCD backend ignores positive thread counts.
        cv2.setNumThreads(OPENCV_THREAD_REQUEST)
        rows, stress_rows = [], []
        for name in CASE_NAMES:
            print(f"Measuring {name}", flush=True)
            frames, intended, noisy, stress = matcher_case(name)
            summary, stress_detail = compare(name, name, frames, FPS, truth=(intended, noisy, stress))
            rows.extend(summary)
            stress_rows.extend(stress_detail)
        for entry in real:
            name = entry["clip_id"]
            print(f"Measuring {name}", flush=True)
            path = Path(entry["path"])
            count, fps = int(entry["frame_count"]), float(entry["fps"])
            verify_clip(path, int(entry["width"]), int(entry["height"]), fps, count)
            summary, _ = compare(
                name, entry["scenario"], read_video(path, count), fps, source=path, regions=regions[name],
                preview=output_dir if name in args.render else None,
            )
            rows.extend(summary)

        record = dict(
            revision=revision,
            python=platform.python_version(), opencv=cv2.__version__, platform=platform.platform(),
            opencv_thread_request=OPENCV_THREAD_REQUEST, opencv_threads=cv2.getNumThreads(),
            timing_repeats=TIMING_REPEATS, rng_seed=471,
            crop_floor=CROP_FLOOR, smoothing_radius_seconds=0.25, similarity_reprojection_px=REPROJECTION_THRESHOLD,
            similarity_min_inliers=MIN_TRACKS, orb_features=ORB_FEATURES, orb_ratio=ORB_RATIO,
            real_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            background_regions_sha256=hashlib.sha256(args.regions.read_bytes()).hexdigest(),
            prepared_real_sha256=prepared_hashes, synthetic_cases=list(CASE_NAMES), real_cases=real_ids,
        )
        (output_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        write_rows(output_dir / "measurements.csv", rows)
        write_rows(output_dir / "stress-pairs.csv", stress_rows)


if __name__ == "__main__":
    main()
