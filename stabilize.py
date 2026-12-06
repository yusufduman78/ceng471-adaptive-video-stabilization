"""Stabilize a short single-shot MP4 with any of the project's camera-path smoothers."""
import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from stabilizer.methods import smooth_path
from stabilizer.motion import estimate_motion
from stabilizer.render import constrain_corrections, warp_and_crop
from stabilizer.trajectory import compose_path, correction_matrices, smooth_adaptive, smooth_constant, smooth_fixed


def scan_video(source):
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read input video {source}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input video has no valid frame rate.")
        height, width = frame.shape[:2]
        if width % 2 or height % 2:
            raise ValueError("Use even input dimensions for MP4 encoding.")

        previous = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        transforms, invalid = [], []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError("Input video changes frame size.")
            current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            transform, valid = estimate_motion(previous, current)
            transforms.append(transform)
            if not valid:
                invalid.append(len(transforms))
            previous = current
        return width, height, fps, compose_path(transforms), invalid
    finally:
        capture.release()


def stage_output(stack, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as temporary:
        path = Path(temporary.name)
    stack.callback(path.unlink, missing_ok=True)
    return path


def write_video(source, output, comparison, width, height, fps, corrections, crop):
    source = Path(source)
    for target in (output, comparison):
        if target is None:
            continue
        target = Path(target)
        if target.resolve() == source.resolve() or (target.exists() and source.exists() and target.samefile(source)):
            raise ValueError("Use distinct paths for the source video and output.")
    with ExitStack() as resources:
        capture = cv2.VideoCapture(str(source))
        resources.callback(capture.release)
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), codec, fps, (width, height))
        resources.callback(writer.release)
        if not writer.isOpened():
            raise ValueError("Could not initialize the stabilized MP4 writer.")
        comparison_writer = None
        if comparison is not None:
            comparison_writer = cv2.VideoWriter(str(comparison), codec, fps, (2 * width, height))
            resources.callback(comparison_writer.release)
            if not comparison_writer.isOpened():
                raise ValueError("Could not initialize the comparison MP4 writer.")

        for correction in corrections:
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError("Input video changed or could not be decoded during rendering.")
            stabilized = warp_and_crop(frame, correction, crop)
            writer.write(stabilized)
            if comparison_writer is not None:
                comparison_writer.write(np.concatenate([frame, stabilized], axis=1))


REGISTRY_MODES = {"kalman-l1": "kalman_l1", "adaptive-kalman": "adaptive_kalman", "kalman": "kalman",
                  "l1": "l1", "gaussian": "gaussian"}


def stabilize(args):
    width, height, fps, original, invalid = scan_video(args.input)
    radius = min(round(args.radius_seconds * fps), len(original) - 1)
    diagnostics_settings = {}
    if args.mode != "fixed":
        short_radius = min(round(args.short_radius_seconds * fps), len(original) - 1)
        diagnostics_settings["short_radius_frames"] = short_radius
    if args.mode in REGISTRY_MODES:
        valid_steps = np.ones(len(original) - 1, dtype=bool)
        valid_steps[np.asarray(invalid, dtype=int) - 1] = False
        smoothed = smooth_path(REGISTRY_MODES[args.mode], original, valid_steps, fps, (width, height))
        diagnostics_settings["method"] = REGISTRY_MODES[args.mode]
    elif args.mode == "constant":
        smoothed = smooth_constant(original, short_radius, radius)
        diagnostics_settings["short_window_weight"] = 0.30
    elif args.mode in ("adaptive", "adaptive-persistence"):
        trend_radius = max(2, round(args.trend_radius_seconds * fps))
        valid_steps = np.ones(len(original) - 1, dtype=bool)
        valid_steps[np.asarray(invalid, dtype=int) - 1] = False
        direction_radius = None
        if args.mode == "adaptive-persistence":
            direction_radius = max(2, round(args.direction_radius_seconds * fps))
            diagnostics_settings["direction_radius_frames"] = direction_radius
        smoothed, signals = smooth_adaptive(
            original, short_radius, radius, trend_radius, (width, height), fps, valid_steps,
            direction_radius=direction_radius,
        )
        diagnostics_settings.update({
            "trend_radius_frames": trend_radius,
            "adaptive": {name: np.asarray(values).tolist() for name, values in signals.items()},
        })
    else:
        smoothed = smooth_fixed(original, radius)
    corrections = correction_matrices(original, smoothed)
    applied, crop, strengths = constrain_corrections(
        corrections, width, height, args.min_retained_area
    )
    left, top, right, bottom = crop
    area = (right - left) * (bottom - top) / (width * height)
    summary = {
        "mode": args.mode, "fps": fps, "frame_count": len(original), "width": width, "height": height,
        "radius_frames": radius, "minimum_retained_area": args.min_retained_area,
        "retained_area": area, "crop_xyxy": crop, "invalid_motion_frames": invalid,
        "attenuated_frames": int(np.count_nonzero(strengths < 1)),
    }
    with ExitStack() as temporary:
        output = stage_output(temporary, args.output)
        comparison = stage_output(temporary, args.comparison) if args.comparison else None
        write_video(args.input, output, comparison, width, height, fps, applied, crop)
        pairs = [(output, args.output)]
        if comparison is not None:
            pairs.append((comparison, args.comparison))
        if args.diagnostics is not None:
            diagnostics = stage_output(temporary, args.diagnostics)
            details = {
                **summary, **diagnostics_settings,
                "estimated_path": original.tolist(), "smoothed_path": smoothed.tolist(),
                "applied_corrections": applied.tolist(), "correction_strengths": strengths.tolist(),
            }
            diagnostics.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
            pairs.append((diagnostics, args.diagnostics))
        for path, target in pairs:
            path.replace(target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--mode", choices=["fixed", "constant", "adaptive", "adaptive-persistence", *REGISTRY_MODES],
                        default="fixed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="Optional side-by-side MP4.")
    parser.add_argument("--diagnostics", type=Path, help="Optional JSON with per-frame transforms.")
    parser.add_argument("--radius-seconds", type=float, default=0.25,
                        help="Fixed radius or adaptive long radius (default 0.25).")
    parser.add_argument("--short-radius-seconds", type=float, default=0.125,
                        help="Short smoothing radius for blended modes (default 0.125).")
    parser.add_argument("--trend-radius-seconds", type=float, default=0.25,
                        help="Adaptive velocity context per side (default 0.25).")
    parser.add_argument("--direction-radius-seconds", type=float, default=0.65,
                        help="Direction persistence context per side (default 0.65).")
    parser.add_argument("--min-retained-area", type=float, default=0.90)
    args = parser.parse_args()
    video_paths = [args.input, args.output, args.comparison]
    if any(path.suffix.lower() != ".mp4" for path in video_paths if path is not None):
        parser.error("Use .mp4 for input and video output paths.")
    if args.diagnostics is not None and args.diagnostics.suffix.lower() != ".json":
        parser.error("Use .json for the diagnostics path.")
    paths = [path.resolve() for path in [*video_paths, args.diagnostics] if path is not None]
    if len(paths) != len(set(paths)):
        parser.error("Use distinct input and output paths.")
    if not 0 < args.min_retained_area <= 1:
        parser.error("Minimum retained area must be in (0, 1].")
    if not math.isfinite(args.radius_seconds) or args.radius_seconds < 0:
        parser.error("Smoothing radius must be finite and nonnegative.")
    if args.mode in ("constant", "adaptive", "adaptive-persistence"):
        if not 0 <= args.short_radius_seconds <= args.radius_seconds:
            parser.error("Short radius must be between zero and the long radius.")
    if args.mode in ("adaptive", "adaptive-persistence"):
        if not math.isfinite(args.trend_radius_seconds) or args.trend_radius_seconds <= 0:
            parser.error("Adaptive trend radius must be positive and finite.")
    if args.mode == "adaptive-persistence":
        if not math.isfinite(args.direction_radius_seconds) or args.direction_radius_seconds < args.trend_radius_seconds:
            parser.error("Direction radius must be finite and at least as long as the trend radius.")
    try:
        summary = stabilize(args)
    except (ValueError, OSError, OverflowError, cv2.error, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
