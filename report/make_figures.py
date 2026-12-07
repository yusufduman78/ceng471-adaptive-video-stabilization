"""Figures for the final report, written to docs/figures/.

Charts are drawn from the recorded measurements in docs/zoom-bound/. Stills come
from outputs/presentation-media/ (presentation/make_media.py) and are stored as
JPEG so the report stays small.

Usage: python report/make_figures.py
"""
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
MEDIA = ROOT / "outputs/presentation-media"
INK, MUTED, GRID = "#14252F", "#46606D", "#D9E3E6"
OURS, KALMAN, OTHER, INPUT = "#D08A1E", "#16645E", "#8A9BA8", "#C2453D"
LABELS = {"gaussian": "Gaussian", "kalman": "Kalman (RTS)", "adaptive_kalman": "Adaptive Kalman",
          "l1_corners": "L1 corners", "kalman_l1": "Kalman → L1", "original": "Input", "fixed": "Fixed window",
          "constant": "30/70 blend", "adaptive": "First adaptive rule"}
COLORS = {"kalman_l1": OURS, "kalman": KALMAN, "original": INPUT}

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False})


def stills():
    for name in ("ransac_inliers", "flow_arrows", "virtual_camera", "crop_budget", "compare_running", "zoom_fix",
                 "path_smoothing", "demo_app"):
        source = MEDIA / f"{name}.png"
        with Image.open(source) as image:
            image = image.convert("RGB")
            if image.width > 2000:
                image = image.resize((2000, round(image.height * 2000 / image.width)), Image.LANCZOS)
            image.save(OUT / f"{name}.jpg", quality=86)


def synthetic():
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for axis, (title, path) in zip(axes, (("Sealed batch 1 (20 clips)", "fresh_holdout.json"),
                                          ("Sealed batch 2 (20 clips)", "fresh2_holdout.json"))):
        scores = json.loads((ROOT / "docs/zoom-bound" / path).read_text())["mean_target_rms_px"]
        methods = ["gaussian", "kalman", "adaptive_kalman", "l1_corners", "kalman_l1"]
        y = np.arange(len(methods))
        for yy, m in zip(y, methods):
            color = COLORS.get(m, OTHER)
            if m not in scores:
                axis.text(0.005, yy, "not tested in this batch", va="center", fontsize=8, color=MUTED, style="italic")
                continue
            axis.barh(yy - 0.19, scores[m]["transitions"], 0.36, color=color,
                      label="transition windows" if yy == 0 else None)
            axis.barh(yy + 0.19, scores[m]["full"], 0.36, color=color, alpha=0.4, label="whole clip" if yy == 0 else None)
            axis.text(scores[m]["transitions"] + 0.008, yy - 0.19, f"{scores[m]['transitions']:.3f}", va="center",
                      fontsize=8, color=INK)
        axis.set_yticks(y, [LABELS[m] for m in methods])
        axis.invert_yaxis()
        axis.set_title(title, loc="left")
        axis.set_xlabel("target RMS error (px), lower is better")
        axis.grid(axis="x", color=GRID, lw=0.6)
        axis.set_axisbelow(True)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(OUT / "synthetic_sealed.png", dpi=220)
    plt.close(figure)


def nus():
    rows = list(csv.DictReader((ROOT / "docs/zoom-bound/nus/measurements.csv").open()))
    jitter = defaultdict(dict)
    for row in rows:
        jitter[row["clip_id"]][row["method"]] = float(row["whole_frame_jitter_px_per_frame2"])
    methods = ["fixed", "gaussian", "kalman", "constant", "adaptive", "adaptive_kalman", "l1_corners", "kalman_l1"]
    left = {m: 100 * np.median([jitter[c][m] / jitter[c]["original"] for c in jitter]) for m in methods}
    methods.sort(key=lambda m: -left[m])
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    axis = axes[0]
    y = np.arange(len(methods))
    axis.barh(y, [left[m] for m in methods], color=[COLORS.get(m, OTHER) for m in methods])
    for yy, m in zip(y, methods):
        axis.text(left[m] + 1, yy, f"{left[m]:.0f}%", va="center", fontsize=8, color=INK)
    axis.set_yticks(y, [LABELS[m] for m in methods])
    axis.set_xlim(0, 100)
    axis.set_xlabel("shake left, median % of input")
    axis.set_title("All 24 clips", loc="left")
    axis.grid(axis="x", color=GRID, lw=0.6)
    axis.set_axisbelow(True)

    axis = axes[1]
    by_category = defaultdict(list)
    for row in rows:
        by_category[(row["category"], row["method"])].append(float(row["whole_frame_jitter_px_per_frame2"]))
    categories = ["Regular", "Zooming", "Crowd", "Parallax", "Running", "QuickRotation"]
    shown = ["original", "kalman", "kalman_l1"]
    x = np.arange(len(categories))
    for offset, m in zip((-0.27, 0, 0.27), shown):
        axis.bar(x + offset, [np.mean(by_category[(c, m)]) for c in categories], 0.26,
                 color=COLORS.get(m, OTHER), label=LABELS[m])
    axis.set_xticks(x, ["Regular", "Zoom", "Crowd", "Parallax", "Running", "Quick\nrotation"], fontsize=8)
    axis.set_ylabel("whole-frame jitter (px/frame²)")
    axis.set_title("By NUS category (mean of 4 clips)", loc="left")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(OUT / "nus_results.png", dpi=220)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stills()
    synthetic()
    nus()
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
