"""Build a local web page that plays every smoother's output on the real clips side by side.

Reads the rendered videos from scripts/compare_real_standard_metrics.py
(outputs/real-standard-metrics/<clip>/<method>.mp4), converts them to H.264 so
browsers can play them, and writes outputs/real-viewer/index.html with the
measurements from docs/real-standard-metrics/measurements.csv. The page is
static: open it through any local web server, for example

    python scripts/build_real_viewer.py
    python -m http.server 8471 --directory outputs/real-viewer

For the NUS subset:

    python scripts/build_real_viewer.py --manifest data/nus_clips.csv --videos outputs/nus-results \
        --measurements docs/nus/measurements.csv --output outputs/nus-viewer

Requires ffmpeg with libx264 on PATH.
"""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_real_standard_metrics import MANIFESTS, METHODS
from scripts.prepare_dataset import load_manifest

LABELS = {
    "original": "Original", "fixed": "Fixed window", "constant": "Constant blend",
    "adaptive": "First adaptive rule", "gaussian": "Gaussian", "kalman": "Kalman",
    "adaptive_kalman": "Adaptive Kalman", "l1_corners": "L1 (corner rule)", "kalman_l1": "Kalman → L1 hybrid",
}
TEMPLATE = Path(__file__).with_name("real_viewer.html")


def convert(job):
    source, target = job
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(target)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=Path("outputs/real-standard-metrics"))
    parser.add_argument("--measurements", type=Path, default=Path("docs/real-standard-metrics/measurements.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/real-viewer"))
    parser.add_argument("--manifest", type=Path, help="Plain CSV clip list (for example data/nus_clips.csv) "
                        "instead of the project's real-clip manifests.")
    args = parser.parse_args()

    if args.manifest:
        manifest = {row["clip_id"]: {**row, "scenario": row.get("scenario") or row["category"]}
                    for row in csv.DictReader(args.manifest.open())}
    else:
        manifest = {row["clip_id"]: row for path in MANIFESTS for row in load_manifest(path)}
    measured = {}
    for row in csv.DictReader(args.measurements.open()):
        measured.setdefault(row["clip_id"], {})[row["method"]] = row

    jobs, clips = [], []
    for clip_id, methods in measured.items():
        info = manifest[clip_id]
        entry = {"id": clip_id, "scenario": info["scenario"], "source": info["source_name"],
                 "license": info["license"], "url": info["source_url"], "fps": float(info["fps"]),
                 "methods": []}
        for method in METHODS:
            row = methods[method]
            video = Path("videos") / clip_id / f"{method}.mp4"
            jobs.append((args.videos / clip_id / f"{method}.mp4", args.output / video))
            entry["methods"].append({
                "key": method, "label": LABELS[method], "video": video.as_posix(),
                "jitter": float(row.get("background_jitter_px_per_frame2") or row["whole_frame_jitter_px_per_frame2"]), "coverage": float(row["tracking_coverage"]),
                "stability": float(row["stability"]), "retained_area": float(row["retained_area"]),
                "attenuated": int(row["attenuated_frames"]),
            })
        clips.append(entry)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(convert, jobs))
    page = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps({"clips": clips}))
    (args.output / "index.html").write_text(page)
    print(f"Wrote {args.output / 'index.html'} with {len(clips)} clips and {len(jobs)} videos.")


if __name__ == "__main__":
    main()
