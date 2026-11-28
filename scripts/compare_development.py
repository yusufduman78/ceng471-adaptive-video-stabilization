"""Plot paired stabilization diagnostics and print a development comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def numeric_array(data, key, shape):
    values = np.asarray(data[key], dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{key} must contain finite values with shape {shape}.")
    return values


def run_summary(data):
    strengths = numeric_array(data, "correction_strengths", (data["frame_count"],))
    return {
        "retained_area": data["retained_area"],
        "attenuated_frames": data["attenuated_frames"],
        "minimum_applied_strength": float(strengths.min()),
        "mean_applied_strength": float(strengths.mean()),
        "invalid_motion_frames": len(data["invalid_motion_frames"]),
    }


def paired_diagnostics(fixed, adaptive):
    if fixed["mode"] != "fixed" or adaptive["mode"] != "adaptive":
        raise ValueError("Provide fixed diagnostics first and adaptive diagnostics second.")
    for key in ("frame_count", "fps", "minimum_retained_area"):
        if fixed[key] != adaptive[key]:
            raise ValueError(f"Both runs must have the same {key}.")
    for key in ("width", "height"):
        if fixed.get(key) != adaptive.get(key):
            raise ValueError(f"Both runs must have the same {key}.")
    count = fixed["frame_count"]
    fps = fixed["fps"]
    if count < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Diagnostics need at least one frame and a positive frame rate.")
    shape = (count, 3, 3)
    estimate = numeric_array(fixed, "estimated_path", shape)
    other_estimate = numeric_array(adaptive, "estimated_path", shape)
    if not np.allclose(estimate, other_estimate, rtol=0, atol=1e-6):
        raise ValueError("Both runs must use the same estimated motion path.")
    return estimate, {
        "Fixed": numeric_array(fixed, "applied_corrections", shape),
        "Adaptive": numeric_array(adaptive, "applied_corrections", shape),
    }


def synthetic_summary(positions, intended, fps):
    """Measure center-point RMS and windows within 0.25 s of pan starts and stops."""
    moving = np.linalg.norm(np.diff(intended, axis=0), axis=1) > 1e-6
    count = len(intended)
    radius = max(1, int(round(0.25 * fps)))
    transitions = []
    transition_frames = (np.flatnonzero(moving[1:] != moving[:-1]) + 1).tolist()
    for frame in transition_frames:
        label = "pan start" if moving[frame] else "pan stop"
        transitions.append((label, max(0, frame - radius), min(count, frame + radius + 1)))
    windows = []
    for label, first, stop in [("full clip", 0, count), *transitions]:
        errors = {}
        for mode, track in positions.items():
            difference = track[first:stop] - intended[first:stop]
            errors[mode] = float(np.sqrt(np.mean(np.sum(difference**2, axis=1))))
        windows.append({"window": label, "frames_inclusive": [first, stop - 1],
                        "rms_center_error_px": errors})
    return windows, transitions


def plot_report(output, times, positions, tracked_point, synthetic, transitions, fixed, adaptive):
    figure = Figure(figsize=(10.5, 8.5), layout="constrained")
    axes = figure.subplots(4, 1, sharex=True)
    colors = {"Input": "#8a94a6", "Fixed": "#377eb8", "Adaptive": "#ad541e", "Intended": "#253545"}
    for coordinate, axis in enumerate(axes[:2]):
        reference = positions["Input"][0, coordinate]
        for label, track in positions.items():
            axis.plot(times, track[:, coordinate] - reference,
                      label=label, color=colors[label], linewidth=1.15,
                      linestyle="--" if label == "Intended" else "-")
        for _, first, stop in transitions:
            axis.axvspan(times[first], times[stop - 1], color="#f0d58f", alpha=0.35)
        axis.set_ylabel(("Horizontal" if coordinate == 0 else "Vertical") + " (px)")
    axes[0].legend(loc="upper left", ncol=4)
    plotted = "Synthetic motion from known transforms" if synthetic else "Motion from paired estimates"
    figure.suptitle(f"{plotted} at the {tracked_point}\n"
                    "Paths relative to the initial input point, before crop-resize", fontsize=12)

    for label, data in (("Fixed", fixed), ("Adaptive", adaptive)):
        axes[2].plot(times, data["correction_strengths"], color=colors[label],
                     label=f"{label} correction strength • {data['retained_area']:.1%} retained")
    signals = adaptive.get("adaptive") or {}
    if "short_window_weights" in signals:
        weights = numeric_array(signals, "short_window_weights", (len(times),))
        axes[2].plot(times, weights, color="#537b54", linestyle="--", label="Short-window weight")
    axes[2].set_ylabel("Fraction")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(loc="best", ncol=2, fontsize=8)

    for name, label in (("trend_px_per_frame", "Trend"), ("fluctuation_px_per_frame", "Fluctuation"),
                        ("transition_px_per_frame", "Transition")):
        if name in signals:
            axes[3].plot(times, numeric_array(signals, name, (len(times),)), label=label)
    if axes[3].lines:
        axes[3].legend(loc="best", ncol=3, fontsize=8)
    else:
        axes[3].text(0.5, 0.5, "Adaptive motion signals unavailable",
                     transform=axes[3].transAxes, ha="center", va="center")
    axes[3].set_ylabel("Motion (px/frame)")
    axes[3].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(alpha=0.22)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path, help="Diagnostics from the fixed-window run.")
    parser.add_argument("adaptive", type=Path, help="Diagnostics from the adaptive run.")
    parser.add_argument("--truth", type=Path, help="Optional JSON from generate_fixture.py.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the diagnostic SVG or PNG.")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".svg", ".png"}:
        parser.error("Use an .svg or .png plot output.")
    try:
        fixed = json.loads(args.fixed.read_text())
        adaptive = json.loads(args.adaptive.read_text())
        estimate, corrections = paired_diagnostics(fixed, adaptive)
        count, fps = fixed["frame_count"], fixed["fps"]
        times = np.arange(count) / fps
        source = estimate
        dimensions = fixed
        truth = None
        if args.truth is not None:
            truth = json.loads(args.truth.read_text())
            if truth["fps"] != fps:
                raise ValueError("Synthetic truth must use the same fps as the diagnostics.")
            if any(key in fixed and fixed[key] != truth[key] for key in ("width", "height")):
                raise ValueError("Synthetic truth must use the input frame dimensions.")
            source = numeric_array(truth, "noisy_path", estimate.shape)
            dimensions = truth

        has_dimensions = "width" in dimensions and "height" in dimensions
        point = ([(dimensions["width"] - 1) / 2, (dimensions["height"] - 1) / 2, 1]
                 if has_dimensions else [0, 0, 1])
        tracked_point = "image center" if has_dimensions else "coordinate origin"
        positions = {"Input": (source @ point)[:, :2]}
        for label, applied in corrections.items():
            positions[label] = (applied @ source @ point)[:, :2]
        summary = {
            "frame_count": count, "fps": fps, "tracked_point": tracked_point,
            "minimum_retained_area": fixed["minimum_retained_area"],
            "fixed": run_summary(fixed), "adaptive": run_summary(adaptive),
        }
        transitions = []
        if truth is not None:
            intended = (numeric_array(truth, "intended_path", estimate.shape) @ point)[:, :2]
            summary["synthetic_error_windows"], transitions = synthetic_summary(positions, intended, fps)
            positions["Intended"] = intended
        plot_report(args.output, times, positions, tracked_point, truth is not None,
                    transitions, fixed, adaptive)
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
