"""Shared helpers for the report figures. Reads the project repository, never writes to it."""
import os, sys, csv
from pathlib import Path
import cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
REPO = Path(os.environ["CENG471_REPO"]) if "CENG471_REPO" in os.environ else next(p for p in (HERE.parent, HERE.parent.parent/"3-Kod") if (p/"stabilizer").is_dir())
sys.path.insert(0, str(REPO)); sys.dont_write_bytecode = True
os.chdir(REPO)
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e4e4e4"
HYB, KAL, L1, INP, OTH = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#c9c9c9"
NAME = {"kalman_l1": "Hybrid", "kalman": "Kalman", "l1_corners": "Corner L1", "original": "Input",
        "gaussian": "Gaussian", "adaptive_kalman": "Adaptive Kalman", "fixed": "Fixed window",
        "constant": "30/70 blend", "adaptive": "First adaptive rule"}
COL = {"kalman_l1": HYB, "kalman": KAL, "l1_corners": L1, "original": INP}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": MUTED, "axes.labelsize": 8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5, "svg.fonttype": "path", "savefig.dpi": 260,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "mathtext.fontset": "stix"})
def grid(ax, axis="y"): ax.grid(axis=axis, color=GRID, lw=.6)
def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=.03)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=.03, dpi=110); plt.close(fig); print(name)
def rows(path): return list(csv.DictReader(open(REPO / path)))
def frames(path, n=None):
    cap = cv2.VideoCapture(str(path)); out = []
    while n is None or len(out) < n:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    return out
def rgb(f): return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
def show(ax, f):
    ax.imshow(f, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
def clip(name):
    for d in ("nus-clips", "followup-clips", "clips"):
        p = REPO / "outputs" / d / f"{name}.mp4"
        if p.exists(): return p
    raise FileNotFoundError(name)
def path_of(fr):
    from stabilizer.geometric_study import frame_correspondences
    from stabilizer.end_to_end import fit_path
    return fit_path(frame_correspondences(fr), "similarity")
