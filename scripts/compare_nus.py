"""Run every smoother on the NUS subset and score it with the standard metrics.

Same procedure as scripts/compare_real_standard_metrics.py: frozen settings,
nothing tuned, each output rendered and scored with cropping, distortion, and
stability (Liu et al. 2013, the metrics introduced with this dataset). NUS has
no hand-marked background regions, so jitter is measured over the whole frame
(inside a 2% border). Moving people and parallax therefore enter that number,
especially in the Crowd and Parallax categories.

Usage: python scripts/compare_nus.py docs/nus [--videos outputs/nus-results]
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_geometric_models import read_video
from scripts.compare_real_standard_metrics import METHODS, frozen_settings, required
from scripts.study_io import source_revision
from stabilize import write_video
from stabilizer.end_to_end import fit_path
from stabilizer.evaluation import MIN_TRACKS, background_triples, measure_background, rms
from stabilizer.geometric_study import frame_correspondences
from stabilizer.render import constrain_corrections
from stabilizer.standard_metrics import measure_videos

MANIFEST = Path("data/nus_clips.csv")
WHOLE_FRAME = [[0.02, 0.02, 0.98, 0.98]]
SCORES = ("stability", "stability_x", "stability_y", "stability_rotation", "cropping", "distortion",
          "whole_frame_jitter_px_per_frame2", "retained_area", "attenuated_frames")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--videos", type=Path, default=Path("outputs/nus-results"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    settings = frozen_settings()
    clips = list(csv.DictReader(MANIFEST.open()))
    rows = []
    for clip in clips:
        source = Path(clip["path"])
        width, height, fps = int(clip["width"]), int(clip["height"]), float(clip["fps"])
        frames = read_video(source, int(clip["frame_count"]))
        path, valid = fit_path(frame_correspondences(frames), "similarity")
        triples = list(background_triples(source, len(frames), WHOLE_FRAME))
        applied, clip_rows = {}, []
        for method in METHODS:
            corrections, crop, strengths = constrain_corrections(
                required(path, valid, method, fps, (width, height), settings), width, height,
                1.0 if method == "original" else settings["crop_floor"])
            target = args.videos / clip["clip_id"] / f"{method}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_video(source, target, None, width, height, fps, corrections, crop)
            left, top, right, bottom = crop
            applied[method] = corrections
            clip_rows.append({"clip_id": clip["clip_id"], "category": clip["category"], "method": method,
                              "retained_area": round((right - left) * (bottom - top) / (width * height), 6),
                              "attenuated_frames": int(np.count_nonzero(strengths < 1)),
                              "rejected_steps": int(np.count_nonzero(~valid)),
                              **{k: (round(v, 6) if isinstance(v, float) else v)
                                 for k, v in measure_videos(source, target).items()}})
        traces, counts, _ = measure_background(triples, applied)
        for row in clip_rows:
            jitter = rms(traces[row["method"]])
            row["whole_frame_jitter_px_per_frame2"] = float("nan") if jitter is None else round(jitter, 6)
            row["tracking_coverage"] = round(float(np.mean(counts[1:-1] >= MIN_TRACKS)), 4)
            print(row["clip_id"], row["method"], f"stability {row['stability']:.3f}",
                  f"jitter {row['whole_frame_jitter_px_per_frame2']:.3f}", flush=True)
        rows += clip_rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def mean(selected, key):
        values = [r[key] for r in selected if not np.isnan(r[key])]
        return round(float(np.mean(values)), 4) if values else None

    categories = sorted({r["category"] for r in rows})
    summary = {
        "revision": source_revision(), "python": platform.python_version(), "opencv": cv2.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "settings": settings,
        "clips": [c["clip_id"] for c in clips],
        "means": {m: {k: mean([r for r in rows if r["method"] == m], k) for k in SCORES} for m in METHODS},
        "by_category": {c: {m: {k: mean([r for r in rows if r["method"] == m and r["category"] == c], k)
                                for k in ("stability", "whole_frame_jitter_px_per_frame2", "retained_area")}
                            for m in METHODS} for c in categories},
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
