"""Compare the two stabilizers on the frozen held-out split."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from matplotlib.figure import Figure

from scripts.prepare_dataset import load_manifest, validate_manifest, verify_clip
from scripts.study_io import source_revision, study_output
from stabilize import stabilize
from stabilizer.evaluation import MIN_TRACKS, MODES, background_motion, rms, synthetic_errors


SETTINGS = dict(radius_seconds=0.25, short_radius_seconds=0.125,
                trend_radius_seconds=0.25, min_retained_area=0.90)
COLORS = dict(original="#65758b", fixed="#2364a2", adaptive="#b94e25", target="#172b42")


def read_json(path):
    return json.loads(Path(path).read_text())


def run_modes(source, clip_dir, count, repetitions):
    measurements = {mode: [] for mode in MODES[1:]}
    runs = {mode: SimpleNamespace(input=source, mode=mode, comparison=None,
                                 output=clip_dir / f"{mode}.mp4", diagnostics=None, **SETTINGS)
            for mode in measurements}
    for trial in range(repetitions):
        order = tuple(runs) if trial % 2 == 0 else tuple(reversed(runs))
        for mode in order:
            cv2.setRNGSeed(471)
            start = perf_counter()
            summary = stabilize(runs[mode])
            elapsed = perf_counter() - start
            if summary["frame_count"] != count:
                raise ValueError(f"Expected {count} frames of {source}.")
            measurements[mode].append(elapsed * 1000 / count)

    diagnostics = {}
    for mode, args in runs.items():
        args.diagnostics = clip_dir / f"{mode}.json"
        cv2.setRNGSeed(471)
        stabilize(args)
        diagnostics[mode] = read_json(args.diagnostics)
    if not np.allclose(diagnostics["fixed"]["estimated_path"],
                       diagnostics["adaptive"]["estimated_path"], atol=1e-9, rtol=0):
        raise ValueError(f"Motion estimates differ for {source}.")
    return diagnostics, measurements


def plot_clip(path, title, fps, panels, windows=()):
    figure = Figure(figsize=(9, 2.5 * len(panels)), layout="constrained")
    axes = figure.subplots(len(panels), 1, sharex=True)
    for axis, (signals, label) in zip(axes, panels):
        for mode, values in signals.items():
            time = np.arange(len(values)) / fps
            axis.plot(time, values, color=COLORS.get(mode), label=mode, linewidth=1.1,
                      linestyle="--" if mode == "target" else "-")
        for _, first, last in windows:
            axis.axvspan(first / fps, last / fps, color="#ecca70", alpha=0.28)
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
        if len(signals) > 1:
            axis.legend(loc="upper right", ncol=4, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle(title)
    figure.savefig(path, dpi=135)


def save_frames(clip_dir, row, source, index):
    image = Figure(figsize=(10, 3.4), layout="constrained")
    for axis, (mode, path) in zip(image.subplots(1, 3), [
        ("Original", source), ("Fixed", clip_dir / "fixed.mp4"),
        ("Adaptive", clip_dir / "adaptive.mp4"),
    ]):
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise ValueError(f"Could not read representative frame {index} of {path}.")
        axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axis.set_title(mode)
        axis.set_axis_off()
    image.suptitle(f"{row['clip_id']}   |   frame {index}", fontsize=11)
    image.text(0.5, 0.015, f"{row['source_name']}  •  {row['license']}  •  Educational comparison",
               ha="center", fontsize=7)
    image.savefig(clip_dir / "frames.png", dpi=135)


def evaluate_clip(row, output_dir, regions, repetitions):
    clip_id, source = row["clip_id"], Path(row["path"])
    width, height, count = (int(row[key]) for key in ("width", "height", "frame_count"))
    fps = float(row["fps"])
    verify_clip(source, width, height, fps, count)
    clip_dir = output_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    diagnostics, measurements = run_modes(source, clip_dir, count, repetitions)
    corrections = {"original": np.repeat(np.eye(3)[None], count, axis=0)}
    corrections.update({mode: np.array(data["applied_corrections"])
                        for mode, data in diagnostics.items()})

    windows, transition_rows, net_x = (), [], {}
    if row["truth_path"]:
        truth = read_json(row["truth_path"])
        intended, noisy = (np.asarray(truth[key]) for key in ("intended_path", "noisy_path"))
        if intended.shape != (count, 3, 3) or intended.shape != noisy.shape:
            raise ValueError(f"Synthetic paths do not match {source}.")
        metric_name = "grid_rms_error_px"
        traces, paths, windows = synthetic_errors(intended, noisy, corrections, width, height, fps)
        for name, first, last in windows[1:]:
            for mode in MODES:
                transition_rows.append(dict(clip_id=clip_id, event=name, first_frame=first,
                                            last_frame=last, mode=mode,
                                            grid_rms_error_px=rms(traces[mode][first:last + 1])))
        coverage = median_tracks = None
        plot_secondary = {mode: path[:, 0] for mode, path in paths.items()}
        frame = (windows[1][1] + windows[1][2]) // 2 if len(windows) > 1 else count // 2
        panels = [(traces, "Grid error (px)"), (plot_secondary, "Center X (px)")]
    else:
        metric_name = "background_jitter_px_per_frame2"
        if count < 3:
            raise ValueError("Real-video evaluation needs at least three frames.")
        traces, counts, horizontal = background_motion(source, corrections, regions[clip_id])
        coverage = float(np.count_nonzero(counts >= MIN_TRACKS) / (count - 2))
        median_tracks = float(np.median(counts[1:-1]))
        cumulative = {}
        for mode, samples in horizontal.items():
            valid = np.isfinite(samples)
            net_x[mode] = float(np.nansum(samples)) if valid.any() else None
            cumulative[mode] = np.where(valid, np.nancumsum(samples), np.nan)
        frame = count // 2
        panels = [(traces, "Jitter (px/frame²)"),
                  (cumulative, "Background X (px)"),
                  ({"Background triplets": counts}, "Matched points")]

    plot_clip(clip_dir / "metrics.png", clip_id, fps, panels, windows[1:])
    save_frames(clip_dir, row, source, frame)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    rows = []
    for mode in MODES:
        data = diagnostics.get(mode, {})
        samples = measurements.get(mode, [])
        rows.append(dict(clip_id=clip_id, scenario=row["scenario"], mode=mode,
                         frame_count=count, metric=metric_name, value=rms(traces[mode]),
                         tracking_coverage=coverage, median_background_tracks=median_tracks,
                         background_net_x_px=net_x.get(mode),
                         retained_area=data.get("retained_area", 1.0),
                         attenuated_frames=data.get("attenuated_frames", 0),
                         rejected_motion_steps=len(data.get("invalid_motion_frames", [])),
                         median_ms_per_frame=median(samples) if samples else None))
    return rows, transition_rows, dict(input_sha256=digest.hexdigest(), timing_ms_per_frame=measurements)


def write_table(path, rows, fields):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/clips.csv"))
    parser.add_argument("--regions", type=Path, default=Path("data/background_regions.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--clip", action="append", help="Held-out clip ID for a targeted run.")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("The number of timed repetitions must be positive.")
    cv2.setNumThreads(1)
    manifest = load_manifest(args.manifest)
    validate_manifest(manifest)
    held_out = [row for row in manifest if row["split"] == "held_out"]
    selected = set(args.clip or [row["clip_id"] for row in held_out])
    clips = [row for row in held_out if row["clip_id"] in selected]
    if not clips or selected != {row["clip_id"] for row in clips}:
        parser.error("Choose clip IDs from the held-out split.")
    regions = read_json(args.regions)

    revision = source_revision()
    with study_output(args.output_dir, [args.manifest, args.regions, *(row['path'] for row in clips),
                                       *(row['truth_path'] for row in clips if row['truth_path'])]) as output_dir:
        metrics, transitions, runs = [], [], {}
        for row in clips:
            print(f"Evaluating {row['clip_id']}", flush=True)
            try:
                result, changes, metadata = evaluate_clip(row, output_dir, regions, args.repetitions)
            except (KeyError, ValueError, OSError, cv2.error) as error:
                parser.exit(1, f"{row['clip_id']}: {error}\n")
            metrics.extend(result)
            transitions.extend(changes)
            runs[row["clip_id"]] = metadata

        write_table(output_dir / "results.csv", metrics, list(metrics[0]))
        write_table(output_dir / "transitions.csv", transitions,
                    ["clip_id", "event", "first_frame", "last_frame", "mode", "grid_rms_error_px"])
        cpu = platform.processor()
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        metadata = dict(
            git_revision=revision,
            python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
            platform=platform.platform(), processor=cpu, opencv_threads=cv2.getNumThreads(),
            manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            regions_sha256=hashlib.sha256(args.regions.read_bytes()).hexdigest(),
            settings=SETTINGS, timing_repetitions=args.repetitions,
            included_all_held_out=len(clips) == len(held_out), runs=runs,
        )
        (output_dir / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
