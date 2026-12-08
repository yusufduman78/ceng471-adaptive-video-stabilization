"""Replay frozen smoothers and measure independent background motion on real clips."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_dataset import _raw_extension, load_manifest, validate_manifest, verified_real_inputs, verify_clip
from scripts.study_io import sha256, source_revision, study_output
from stabilize import scan_video, write_video
from stabilizer.evaluation import MIN_TRACKS, background_motion, rms
from stabilizer.render import constrain_corrections
from stabilizer.smoothing_study import RADII_SECONDS, smoother_paths
from stabilizer.trajectory import correction_matrices


FLOOR = 0.90


def validate_real_split(rows, original_rows, regions):
    validate_manifest(rows)
    if any(row["split"] != "held_out" or row["truth_path"] for row in rows):
        raise ValueError("The follow-up manifest must contain only held-out real clips.")
    urls = [row["source_url"] for row in rows]
    if len(set(urls)) != len(urls) or set(urls) & {row["source_url"] for row in original_rows}:
        raise ValueError("The follow-up clip sources must be distinct from each other and the original split.")
    if set(regions) != {row["clip_id"] for row in rows}:
        raise ValueError("Provide background regions for every clip and no extra clips.")
    for clip_id, boxes in regions.items():
        if not boxes or any(len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and
                                                  0 <= box[1] < box[3] <= 1)
                            for box in boxes):
            raise ValueError(f"Invalid normalized background regions in {clip_id}.")


def run_clip(row, regions, short_weight, output_dir, render):
    clip_id = row["clip_id"]
    source = Path(row["path"])
    count = int(row["frame_count"])
    if count < 3:
        raise ValueError(f"At least three decoded frames are required in {clip_id}.")
    verify_clip(source, int(row["width"]), int(row["height"]), float(row["fps"]), count)
    cv2.setRNGSeed(471)
    width, height, fps, estimated, rejected = scan_video(source)
    paths = smoother_paths(estimated, rejected, short_weight, frame_size=(width, height), fps=fps)
    full_crop = (0, 0, width, height)
    corrections = {"original": np.repeat(np.eye(3)[None], count, axis=0)}
    crops = {"original": full_crop}
    attenuations = {"original": 0}
    for mode, trajectory in paths.items():
        if mode == "original":
            continue
        correction, crop, strengths = constrain_corrections(
            correction_matrices(estimated, trajectory), width, height, FLOOR
        )
        corrections[mode], crops[mode] = correction, crop
        attenuations[mode] = int(np.count_nonzero(strengths < 1))
    traces, counts, horizontal = background_motion(source, corrections, regions)
    coverage = float(np.count_nonzero(counts >= MIN_TRACKS) / (count - 2))
    results = []
    for mode, applied in corrections.items():
        left, top, right, bottom = crops[mode]
        net = horizontal[mode]
        results.append(dict(
            clip_id=clip_id, scenario=row["scenario"], mode=mode,
            background_jitter_px_per_frame2=rms(traces[mode]),
            tracking_coverage=coverage, median_background_tracks=float(np.median(counts[1:-1])),
            net_background_x_px=float(np.nansum(net)) if np.isfinite(net).any() else None,
            retained_area=(right - left) * (bottom - top) / (width * height),
            attenuated_frames=attenuations[mode], rejected_steps=len(rejected),
        ))
        if render and mode in ("fixed_long", "constant", "adaptive"):
            write_video(source, output_dir / f"{clip_id}-{mode}.mp4", None,
                        width, height, fps, applied, crops[mode])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/followup_real_clips.csv"))
    parser.add_argument("--regions", type=Path, default=Path("data/followup_real_regions.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--calibration", type=Path, default=Path("docs/smoothing/run.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/real-smoothing"))
    parser.add_argument("--render", action="append", default=[], metavar="CLIP_ID",
                        help="Write MP4s for a selected real clip.")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    regions = json.loads(args.regions.read_text())
    validate_real_split(rows, load_manifest(Path("data/clips.csv")), regions)
    if set(args.render) - regions.keys():
        parser.error("Render IDs must belong to the follow-up manifest.")
    for row in rows:
        clip_id = row["clip_id"]
        raw = args.raw_dir / (clip_id + _raw_extension(row["source_url"]))
        if sha256(raw) != row["source_sha256"]:
            raise ValueError(f"Raw source hash does not match the frozen manifest for {clip_id}.")
    calibration = json.loads(args.calibration.read_text())
    short_weight = float(calibration["chosen_weight"])
    if not 0 <= short_weight <= 1:
        raise ValueError("The frozen short-window weight must be between zero and one.")

    revision = source_revision()
    prepared_hashes = verified_real_inputs(rows)
    with study_output(args.output_dir, [args.manifest, args.regions, args.calibration, args.raw_dir, *(row['path'] for row in rows)]) as output_dir:
        cv2.setNumThreads(1)
        run = dict(
            revision=revision,
            python=platform.python_version(), opencv=cv2.__version__,
            calibration_revision=calibration["revision"], short_window_weight=short_weight,
            minimum_retained_area=FLOOR, radii_seconds=RADII_SECONDS,
            manifest_sha256=sha256(args.manifest), regions_sha256=sha256(args.regions),
            calibration_sha256=sha256(args.calibration),
            prepared_input_sha256=prepared_hashes,
        )
        (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        results = []
        for row in rows:
            clip_id = row["clip_id"]
            print(f"Replaying {clip_id}", flush=True)
            results.extend(run_clip(row, regions[clip_id], short_weight, output_dir,
                                    render=clip_id in args.render))
        with (output_dir / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
