"""Run the live stabilization demo and save all observable stages."""
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_geometric_models import read_video
from stabilize import stabilize
from stabilizer.motion import track_correspondences
from stabilizer.render import warp_and_crop


MODES = {
    "fixed": ("Fixed", "#277396"),
    "constant": ("30/70 blend", "#8b6997"),
    "adaptive": ("Adaptive", "#bd5d31"),
    "adaptive-persistence": ("Direction persistence", "#176a54"),
}
SETTINGS = dict(radius_seconds=.25, short_radius_seconds=.125, trend_radius_seconds=.25,
                direction_radius_seconds=.65, min_retained_area=.90)


def run_modes(source, output_dir):
    records, details = [], {}
    for mode in MODES:
        diagnostics = output_dir / f"{mode}.json"
        args = SimpleNamespace(input=source, output=output_dir / f"{mode}.mp4",
                               diagnostics=diagnostics, comparison=None, mode=mode, **SETTINGS)
        cv2.setRNGSeed(471)
        start = perf_counter()
        result = stabilize(args)
        record = dict(mode=mode, fps=result["fps"], frames=result["frame_count"],
                      retained_area=result["retained_area"], attenuated_frames=result["attenuated_frames"],
                      rejected_pairs=len(result["invalid_motion_frames"]), elapsed_s=perf_counter() - start)
        records.append(record)
        details[mode] = json.loads(diagnostics.read_text())
        print(f"{MODES[mode][0]} completed in {record['elapsed_s']:.2f} s", flush=True)
    baseline = details["fixed"]["estimated_path"]
    if any(not np.allclose(baseline, data["estimated_path"], atol=1e-9, rtol=0) for data in details.values()):
        raise ValueError("The demo modes produced different input camera estimates.")
    with (output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return details


def tracking_plot(path, previous, current, index):
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (previous, current)]
    matches = track_correspondences(*gray)
    figure = Figure(figsize=(10, 4.1), layout="constrained")
    axes = figure.subplots(1, 2)
    for position, (axis, frame) in enumerate(zip(axes, (previous, current))):
        axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axis.set_title(f"Frame {index + position}")
        axis.set_axis_off()
    if matches is not None:
        start, end = (points[::max(1, len(points) // 45)] for points in matches)
        axes[0].scatter(*start.T, s=12, color="#fcb64d", edgecolors="#252c35", linewidths=.4)
        axes[1].scatter(*end.T, s=12, color="#47e1c2", edgecolors="#252c35", linewidths=.4)
        axes[1].quiver(*start.T, *(end - start).T, color="#fcb64d", angles="xy", scale_units="xy", scale=1,
                       width=.004, headwidth=4)
    count = 0 if matches is None else len(matches[0])
    figure.suptitle(f"Lucas–Kanade matches before the global fit  |  {count} valid point pairs", fontsize=13)
    figure.savefig(path, dpi=135)


def trajectory_plot(path, details):
    first = details["fixed"]
    center = np.array([(first["width"] - 1) / 2, (first["height"] - 1) / 2, 1])
    seconds = np.arange(first["frame_count"]) / first["fps"]
    input_x = (np.asarray(first["estimated_path"]) @ center)[:, 0] - center[0]
    figure = Figure(figsize=(10, 6), layout="constrained")
    position, decision = figure.subplots(2, 1, sharex=True)
    position.plot(seconds, input_x, color="#667380", linewidth=1, label="Estimated input")
    for mode, (label, color) in MODES.items():
        values = details[mode]
        camera_x = (np.asarray(values["smoothed_path"]) @ center)[:, 0] - center[0]
        position.plot(seconds, camera_x, label=label, color=color, linewidth=1)
        if "adaptive" in values:
            decision.plot(seconds, values["adaptive"]["short_window_weights"], label=label, color=color)
    decision.axhline(.30, color=MODES["constant"][1], linestyle=":", label="30/70 blend")
    position.set_ylabel("Center X displacement (px)")
    decision.set_ylabel("Weight on short window")
    decision.set_xlabel("Time (s)")
    decision.set_ylim(-.02, 1.02)
    for axis in (position, decision):
        axis.grid(alpha=.25)
        axis.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=135)


def write_comparison(path, frames, details):
    fixed = details["fixed"]
    width, height = fixed["width"], fixed["height"]
    selected = ("fixed", "adaptive", "adaptive-persistence")
    boxes = np.array([details[mode]["crop_xyxy"] for mode in selected])
    crop = tuple(np.r_[boxes[:, :2].max(axis=0), boxes[:, 2:].min(axis=0)].tolist())
    corrections = [np.asarray(details[mode]["applied_corrections"]) for mode in selected]
    labels = ["Input", *(MODES[mode][0] for mode in selected)]
    identity = np.eye(3)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fixed["fps"], (width * 2, height * 2))
    try:
        if not writer.isOpened():
            raise ValueError(f"Could not create {path}.")
        for index, frame in enumerate(frames):
            panels = []
            for label, transform in zip(labels, [identity, *(series[index] for series in corrections)]):
                tile = warp_and_crop(frame, transform, crop)
                cv2.rectangle(tile, (0, 0), (width, 27), (21, 29, 37), -1)
                cv2.putText(tile, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .56, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(tile)
            writer.write(np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))
    finally:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() in {(args.output_dir / f"{stem}.mp4").resolve() for stem in (*MODES, "comparison")}:
        parser.error("Use an input path distinct from the demo outputs.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(0)
    details = run_modes(args.input, args.output_dir)
    count = details["fixed"]["frame_count"]
    if count < 2:
        parser.error("The live demo requires at least two input frames.")
    frames = read_video(args.input, count)
    index = min(count // 2, count - 2)
    tracking_plot(args.output_dir / "tracking.png", frames[index], frames[index + 1], index)
    trajectory_plot(args.output_dir / "trajectories.png", details)
    write_comparison(args.output_dir / "comparison.mp4", frames, details)
    print(f"Demo outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
