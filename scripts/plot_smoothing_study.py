"""Plot brief summaries from the paired synthetic smoothing study."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.measurements.open(newline="") as stream:
        primary = [row for row in csv.DictReader(stream)
                   if row["window"] == "full" and float(row["minimum_area"]) == 0.90]
    modes = ["fixed_short", "fixed_long", "constant", "adaptive"]
    names = ["Short fixed", "Long fixed", "Constant blend", "Adaptive blend"]
    colors = ["#9aa8b8", "#627b9c", "#23648b", "#b4572d"]
    metrics = [
        ("Target-path error", "target_rms_px"),
        ("Motion change on clean input", "clean_distortion_rms_px"),
        ("Response to added shake", "shake_response_rms_px"),
    ]
    figure = Figure(figsize=(10, 4.1), facecolor="#ffffff", layout="constrained")
    for index, (title, metric) in enumerate(metrics):
        axis = figure.add_subplot(1, 3, index + 1)
        values = [mean(float(row[metric]) for row in primary if row["mode"] == mode)
                  for mode in modes]
        bars = axis.barh(names, values, color=colors, height=0.55)
        axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.25)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("RMS (px)")
        axis.grid(axis="x", alpha=0.19)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=9)
    count = len({row["clip_id"] for row in primary})
    figure.suptitle(f"{count} unseen synthetic cases · 90% minimum retained area\n"
                    "Lower values are better within each panel", fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=155)


if __name__ == "__main__":
    main()
