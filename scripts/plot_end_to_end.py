"""Report figures for the end-to-end video stabilization study."""

import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def plot_crop_sensitivity(path, rows):
    """Save the crop-floor sweep for two synthetic and two real clips."""
    cases = (
        ("test_abrupt_burst", "Abrupt pan with shake burst", "target_rms_px", "Target RMS error (px)"),
        ("shear_b", "Shear perturbation", "target_rms_px", "Target RMS error (px)"),
        ("walk_street", "Street walk", "background_jitter_px_per_frame2", "Background jitter (px/frame²)"),
        ("walk_courtyard", "Courtyard walk", "background_jitter_px_per_frame2", "Background jitter (px/frame²)"),
    )
    styles = {
        "original": ("Original", "#475569", ":", None),
        "fixed": ("Similarity + fixed", "#2166ac", "-", "o"),
        "adaptive": ("Similarity + adaptive", "#bd4b12", "-", "D"),
        "constant": ("Similarity + constant", "#007a59", "-", "s"),
        "affine_fixed": ("Affine + fixed", "#2166ac", "--", "^"),
        "affine_constant": ("Affine + constant", "#007a59", "--", "v"),
    }
    floors = (85, 90, 95, 98)
    metrics = {clip_id: metric for clip_id, _, metric, _ in cases}
    values = {}
    for row in rows:
        clip_id, mode = row["clip_id"], row["mode"]
        if clip_id not in metrics or mode not in styles:
            continue
        value = row.get(metrics[clip_id])
        if value is None or value == "":
            continue
        value = float(value)
        if not math.isfinite(value):
            continue
        floor = round(100 * float(row["crop_floor"])) if mode != "original" else None
        if mode == "original" or floor in floors:
            key = clip_id, mode, floor
            if key in values and not math.isclose(values[key], value, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(f"Conflicting crop-sensitivity measurements for {key}.")
            values[key] = value

    figure = Figure(figsize=(10, 7.3), facecolor="white")
    axes = figure.subplots(2, 2, sharex=True)
    figure.subplots_adjust(left=0.11, right=0.98, top=0.79, bottom=0.14, hspace=0.34, wspace=0.34)
    figure.suptitle("Effect of the minimum retained image area", x=0.11, y=0.967,
                    ha="left", fontsize=18, fontweight="semibold", color="#172334")
    figure.text(0.11, 0.918, "Higher floors restrict how much the stabilizer can correct.",
                color="#3d4a5c", fontsize=10)
    used = set()
    for index, (axis, (clip_id, title, _, ylabel)) in enumerate(zip(axes.flat, cases)):
        context = "Synthetic" if index < 2 else "Real footage"
        axis.set_title(f"{context}  ·  {title}", loc="left", fontsize=10.5, pad=8,
                       fontweight="semibold", color="#172334")
        for mode, (_, color, linestyle, marker) in styles.items():
            if mode == "original":
                baseline = values.get((clip_id, mode, None))
                if baseline is not None:
                    axis.axhline(baseline, color=color, linestyle=linestyle, linewidth=1.5)
                    used.add(mode)
                continue
            scores = [values.get((clip_id, mode, floor), math.nan) for floor in floors]
            if any(math.isfinite(score) for score in scores):
                axis.plot(floors, scores, color=color, linestyle=linestyle, marker=marker,
                          markersize=4.5, markerfacecolor="white", linewidth=1.5)
                used.add(mode)
        if not axis.has_data():
            axis.text(0.5, 0.5, "No measurements", transform=axis.transAxes,
                      ha="center", va="center", color="#64748b")
        axis.set_ylabel(ylabel, fontsize=9)
        axis.set_xlim(84, 99)
        axis.set_ylim(bottom=0)
        axis.set_xticks(floors, [f"{floor}%" for floor in floors])
        axis.grid(axis="y", color="#e5eaf1", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#c4ccd6")
        axis.tick_params(length=3, colors="#354458", labelsize=9)

    handles = [
        Line2D([], [], color=color, linestyle=linestyle, marker=marker, markerfacecolor="white",
               markersize=5, linewidth=1.5, label=label)
        for mode, (label, color, linestyle, marker) in styles.items() if mode in used
    ]
    if handles:
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10, 0.895),
                      ncols=3, frameon=False, fontsize=9)
    figure.supxlabel("Minimum retained image area", y=0.071, fontsize=10, color="#172334")
    figure.text(0.11, 0.029, "The horizontal dotted line shows the original clip. Actual retained area may exceed the floor.",
                fontsize=8, color="#3d4a5c")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=210)
