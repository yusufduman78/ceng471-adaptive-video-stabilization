"""Calibrate a direction-persistence smoother and test it on frozen paths."""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import write_table
from scripts.compare_geometric_models import read_video
from scripts.prepare_dataset import load_manifest, validate_manifest, verified_real_inputs, verify_clip
from scripts.study_io import sha256, source_revision, study_output
from stabilizer.adaptive_gaussian_reference import smooth_gaussian_reference
from stabilizer.end_to_end import fit_path, shared_crop
from stabilizer.evaluation import MIN_TRACKS, background_motion, rms
from stabilizer.geometric_study import frame_correspondences
from stabilizer.persistence_fixtures import HEIGHT, WIDTH, cases, paths
from stabilizer.render import constrain_corrections, warp_and_crop
from stabilizer.smoothing_study import error_signals, point_rms
from stabilizer.trajectory import correction_matrices, path_parameters, similarity_matrices, smooth_adaptive, smooth_fixed


FLOOR = .90
CONTEXTS = (.35, .50, .65, .80)
REAL_MANIFEST = Path("data/followup_real_clips.csv")
REGIONS = Path("data/followup_real_regions.json")
TEXTURES = {
    "dev": ("pan_fence", "parallax_facade"),
    "held_out": ("pan_hewlett", "pan_colonnade", "parallax_lights"),
}


def adaptive(estimate, fps, size, *, longer_context=None, persistence=None):
    path, valid = estimate
    radius = max(2, round(fps * (longer_context or .25)))
    return smooth_adaptive(path, round(fps * .125), round(fps * .25), radius, size, fps, valid,
                           direction_radius=max(2, round(fps * persistence)) if persistence else None)


def smoothers(estimate, fps, size, context, matched_weight):
    path, _ = estimate
    long = smooth_fixed(path, round(fps * .25))
    short = path_parameters(smooth_fixed(path, round(fps * .125)))
    long_parameters = path_parameters(long)
    delta = short - long_parameters
    return {
        "original": path, "fixed": long,
        "constant_30": similarity_matrices(long_parameters + .30 * delta),
        "adaptive": adaptive(estimate, fps, size)[0],
        "adaptive_longer": adaptive(estimate, fps, size, longer_context=context)[0],
        "matched_constant": similarity_matrices(long_parameters + matched_weight * delta),
        "persistence": adaptive(estimate, fps, size, persistence=context)[0],
        "gaussian_reference": smooth_gaussian_reference(path, size, fps),
    }


def render_paths(source, transforms):
    height, width = source.shape[:2]
    viewport = np.array([[1, 0, -(width - WIDTH) / 2], [0, 1, -(height - HEIGHT) / 2], [0, 0, 1]])
    return [cv2.warpAffine(source, (transform @ viewport)[:2], (WIDTH, HEIGHT)) for transform in transforms]


def estimate_path(frames):
    return fit_path(frame_correspondences(frames), "similarity")


def corrections(estimated, desired, size):
    return constrain_corrections(correction_matrices(estimated, desired), *size, FLOOR)


def apply_smoothers(estimated, desired, size):
    output = {mode: corrections(estimated, path, size) for mode, path in desired.items() if mode != "original"}
    identity = np.repeat(np.eye(3)[None], len(estimated), axis=0)
    return {"original": (identity, (0, 0, *size), np.ones(len(estimated))), **output}


def prepare(split, sources):
    for case in cases(split):
        texture_ids = TEXTURES[split]
        texture = texture_ids[case["seed"] % len(texture_ids)]
        source = sources[texture]
        intended, noisy, windows = paths(case)
        estimates = tuple(estimate_path(render_paths(source, path)) for path in (intended, noisy))
        yield {**case, "texture": texture}, intended, noisy, windows, estimates


def calibrate(development):
    trials = []
    for context in CONTEXTS:
        scores, weights = [], []
        for case, intended, noisy, _, (_, estimate) in development:
            target, signals = adaptive(estimate, case["fps"], (WIDTH, HEIGHT), persistence=context)
            applied, _, _ = corrections(estimate[0], target, (WIDTH, HEIGHT))
            scores.append(point_rms(error_signals(intended, applied @ noisy, intended)["target_rms_px"]))
            weights.append(float(signals["short_window_weights"].mean()))
        trials.append(dict(context_seconds=context, mean_target_rms_px=float(np.mean(scores)),
                           mean_short_weight=float(np.mean(weights))))
    return min(trials, key=lambda trial: trial["mean_target_rms_px"]), trials


def area(crop, size):
    left, top, right, bottom = crop
    return (right - left) * (bottom - top) / (size[0] * size[1])


def evaluate_synthetic(clips, context, weight, sources, output_dir):
    rows, windows = [], []
    size = (WIDTH, HEIGHT)
    for case, intended, noisy, events, (clean, shaken) in clips:
        fps = case["fps"]
        desired_clean = smoothers(clean, fps, size, context, weight)
        desired_shaken = smoothers(shaken, fps, size, context, weight)
        applied = apply_smoothers(shaken[0], desired_shaken, size)
        clean_outputs = apply_smoothers(clean[0], desired_clean, size)
        direction = np.array([np.cos(case["direction_rad"]), np.sin(case["direction_rad"])])
        center = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2, 1])
        for mode, (actual, crop, strengths) in applied.items():
            clean_actual, _, _ = clean_outputs[mode]
            stabilized = actual @ noisy
            metrics = error_signals(clean_actual @ intended, stabilized, intended)
            rows.append(dict(**case, mode=mode, retained_area=area(crop, size),
                             attenuated_frames=int(np.count_nonzero(strengths < 1)),
                             rejected_steps=int(np.count_nonzero(~shaken[1])),
                             **{name: point_rms(vector) for name, vector in metrics.items()}))
            delta = ((stabilized - intended) @ center)[:, :2] @ direction
            for window, first, last in events:
                signed_error = float(delta[last] - delta[first]) if window in ("pan", "return") else None
                windows.append(dict(**case, mode=mode, window=window, first_frame=first, last_frame=last,
                                    signed_displacement_error_px=signed_error,
                                    **{name: point_rms(vector[first:last + 1]) for name, vector in metrics.items()}))
        if case["clip_id"] == "held_out_pan_2":
            frames = render_paths(sources[case["texture"]], noisy)
            save_preview(output_dir / "comparison.mp4", frames, fps, applied)
    return rows, windows


def save_preview(path, frames, fps, applied):
    selected = {mode: applied[mode] for mode in ("original", "fixed", "adaptive", "persistence")}
    viewport = shared_crop(selected)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * WIDTH, 2 * HEIGHT))
    try:
        if not writer.isOpened():
            raise ValueError(f"Could not encode {path}.")
        for index, frame in enumerate(frames):
            panels = []
            for mode, (warps, _, _) in selected.items():
                panel = warp_and_crop(frame, warps[index], viewport, two_pass=True)
                cv2.rectangle(panel, (0, 0), (WIDTH, 27), (25, 23, 22), -1)
                cv2.putText(panel, mode.replace("_", " ").title(), (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))
    finally:
        writer.release()


def real_measurements(entries, regions, context, weight):
    rows = []
    for entry in entries:
        clip, source = entry["clip_id"], Path(entry["path"])
        print(f"Measuring real footage {clip}", flush=True)
        width, height, count = (int(entry[key]) for key in ("width", "height", "frame_count"))
        fps, size = float(entry["fps"]), (width, height)
        verify_clip(source, width, height, fps, count)
        estimated = estimate_path(read_video(source, count))
        desired = smoothers(estimated, fps, size, context, weight)
        applied = apply_smoothers(estimated[0], desired, size)
        traces, counts, horizontal = background_motion(source, {mode: data[0] for mode, data in applied.items()},
                                                      regions[clip])
        coverage = float(np.mean(counts[1:-1] >= MIN_TRACKS))
        for mode, trace in traces.items():
            _, crop, strengths = applied[mode]
            motion = horizontal[mode]
            rows.append(dict(clip_id=clip, mode=mode, background_jitter_px_per_frame2=rms(trace),
                             background_net_x_px=float(np.nansum(motion)) if np.isfinite(motion).any() else None,
                             tracking_coverage=coverage, retained_area=area(crop, size),
                             attenuated_frames=int(np.count_nonzero(strengths < 1))))
    return rows


def frequency_response():
    rows = []
    for fps in (24, 30):
        for hz in (.8, 1.1, 1.55, 1.8, 2.15, 2.5, 3.1, 3.5):
            for seconds in (.125, .25):
                taps = 2 * round(seconds * fps) + 1
                phase = np.pi * hz / fps
                gain = abs(np.sin(taps * phase) / (taps * np.sin(phase)))
                rows.append(dict(fps=fps, frequency_hz=hz, radius_seconds=seconds, frames=taps, gain=float(gain)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/direction-persistence"))
    args = parser.parse_args()

    revision = source_revision()
    entries = load_manifest(REAL_MANIFEST)
    validate_manifest(entries)
    prepared_hashes = verified_real_inputs(entries)
    with study_output(args.output_dir, [REAL_MANIFEST, REGIONS, *(row['path'] for row in entries)]) as output_dir:
        cv2.setNumThreads(0)
        regions = json.loads(REGIONS.read_text())
        sources = {row["clip_id"]: read_video(Path(row["path"]), 1)[0] for row in entries
                   if any(row["clip_id"] in group for group in TEXTURES.values())}
        print("Calibrating on development paths", flush=True)
        development = list(prepare("dev", sources))
        selected, trials = calibrate(development)
        metadata = dict(
            revision=revision,
            platform=platform.platform(), python=platform.python_version(), opencv=cv2.__version__,
            crop_floor=FLOOR, textures=TEXTURES, calibration=trials, selected=selected,
            real_manifest_sha256=sha256(REAL_MANIFEST), regions_sha256=sha256(REGIONS),
            prepared_real_sha256=prepared_hashes,
        )
        (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        context, weight = selected["context_seconds"], selected["mean_short_weight"]
        print(f"Frozen context per side {context:.2f} seconds, matched short weight {weight:.4f}", flush=True)
        held_out = list(prepare("held_out", sources))
        synthetic, windows = evaluate_synthetic(development + held_out, context, weight, sources, output_dir)
        for filename, table in (("synthetic", synthetic), ("windows", windows), ("frequency-response", frequency_response())):
            write_table(output_dir / f"{filename}.csv", table, list(table[0]))
        real = real_measurements(entries, regions, context, weight)
        write_table(output_dir / "real.csv", real, list(real[0]))


if __name__ == "__main__":
    main()
