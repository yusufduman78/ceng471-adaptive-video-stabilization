"""Replay the presentation's classical and published-output video comparisons."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stabilizer.standard_metrics import measure_videos  # noqa: E402


def frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        output = []
        while True:
            ok, frame = capture.read()
            if not ok:
                return output
            output.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()


SIFT = cv2.SIFT_create(nfeatures=1500)
BF = cv2.BFMatcher()


def describe(image):
    return SIFT.detectAndCompute(image, None)


def homography(a, b):
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None
    good = [m for m, n in (p for p in BF.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.7 * n.distance]
    if len(good) < 10:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return matrix


def paper_style(input_path, output_path):
    inp, out = frames(input_path), frames(output_path)
    count = min(len(inp), len(out))
    if count < 3:
        raise ValueError(f"Need at least three paired frames: {input_path}, {output_path}")
    if out[0].shape != inp[0].shape:
        out = [cv2.resize(f, (inp[0].shape[1], inp[0].shape[0]), interpolation=cv2.INTER_AREA) for f in out]
    feats_in = [describe(f) for f in inp[:count]]
    feats_out = [describe(f) for f in out[:count]]
    crop, dist, path, steps = [], [], [], []
    pt = np.eye(3)
    for i in range(count):
        m = homography(feats_in[i], feats_out[i])
        if m is not None:
            scale = np.sqrt(m[0, 1] ** 2 + m[0, 0] ** 2)
            crop.append(min(1.0, 1 / scale))
            w = np.sort(np.abs(np.linalg.eigvals(m[:2, :2])))[::-1]
            dist.append(w[1] / w[0])
        if i + 1 < count:
            step = homography(feats_out[i], feats_out[i + 1])
            if step is None:
                step = np.eye(3)
            steps.append(step)
            pt = pt @ step
            path.append(pt.copy())
    trans = np.array([np.hypot(p[0, 2], p[1, 2]) for p in path])
    rot = np.array([np.degrees(np.arctan2(p[1, 0], p[0, 0])) for p in path])

    def low(signal):
        energy = np.abs(np.fft.fft(signal)) ** 2
        energy = np.delete(energy, 0)[: (len(signal) - 1) // 2]
        return float(energy[:5].sum() / energy.sum()) if energy.sum() > 0 else float("nan")

    ss_t, ss_r = low(trans), low(rot)
    shifts = np.array([[s[0, 2], s[1, 2]] for s in steps])
    accel = np.diff(shifts, axis=0)
    jitter = float(np.sqrt(np.mean(np.sum(accel ** 2, axis=1)))) if len(accel) else float("nan")
    return {"paper_cropping": float(np.mean(crop)) if crop else float("nan"),
            "paper_distortion": float(np.min(dist)) if dist else float("nan"),
            "paper_stability": (ss_t + ss_r) / 2, "paper_stability_t": ss_t, "paper_stability_r": ss_r,
            "output_jitter_px_per_frame2": jitter}


def ffmpeg(source, target, crf, *filters):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source), *filters,
         "-an", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(target)],
        check=True,
    )


def stabilize(source, target, mode):
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, str(REPO / "stabilize.py"), str(source),
         "--mode", mode, "--output", str(target)],
        cwd=REPO, check=True, stdout=subprocess.DEVNULL,
    )
    return time.perf_counter() - start


def score(study, clip, source, output_dir):
    cv2.setNumThreads(1)
    folder = output_dir / clip
    folder.mkdir(parents=True, exist_ok=True)
    input_video = folder / "input.mp4"

    if study == "classical":
        deshake = folder / "ffmpeg_deshake.mp4"
        kalman = folder / "kalman.mp4"
        hybrid = folder / "kalman-l1.mp4"
        ffmpeg(source, input_video, 18)
        ffmpeg(source, deshake, 18, "-vf", "deshake")
        stabilize(source, kalman, "kalman")
        stabilize(source, hybrid, "kalman-l1")
        reference = source
        videos = {"input": input_video, "ffmpeg_deshake": deshake,
                  "kalman": kalman, "kalman-l1": hybrid}
    else:
        fusta = folder / "fusta.mp4"
        hybrid = folder / "ours.mp4"
        ffmpeg(source, input_video, 16, "-vf", "crop=640:360:0:0")
        ffmpeg(source, fusta, 16, "-vf", "crop=640:360:650:0")
        seconds = stabilize(input_video, hybrid, "kalman-l1")
        reference = input_video
        videos = {"input": input_video, "fusta": fusta, "ours": hybrid}

    rows = []
    for method, video in videos.items():
        row = {"clip": clip, "method": method}
        project = measure_videos(reference, video)
        row.update({f"project_{key}": project[key] for key in ("cropping", "distortion", "stability")})
        row.update(paper_style(reference, video))
        rows.append(row)

    input_jitter = rows[0]["output_jitter_px_per_frame2"]
    for row in rows:
        jitter = row["output_jitter_px_per_frame2"]
        row["jitter_left"] = jitter / input_jitter if input_jitter > 0 else float("nan")
    if study == "fusta":
        rows[-1]["ours_seconds"] = seconds
    print(f"{study}: {clip} complete", flush=True)
    return rows


def save(study, rows, folder):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / f"{study}-measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    means = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        averages = {
            key: float(np.nanmean([row[key] for row in selected]))
            for key in selected[0] if key not in ("clip", "method")
        }
        averages["median_jitter_left"] = float(np.nanmedian([row["jitter_left"] for row in selected]))
        means[method] = averages
    summary = {"clips": list(dict.fromkeys(row["clip"] for row in rows)), "means": means}
    (folder / f"{study}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("classical", "fusta"))
    parser.add_argument("--clips", nargs="+", metavar="CLIP", help="Run only these clip IDs.")
    parser.add_argument("--data-root", type=Path, default=REPO,
                        help="Directory containing the input paths listed in docs/sota/inputs.csv.")
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/sota")
    parser.add_argument("--allow-different-inputs", action="store_true",
                        help="Allow an approximate replay with a different input encoding.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of clips to score in parallel.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    with (REPO / "docs/sota/inputs.csv").open(newline="") as stream:
        inputs = {row["clip"]: row for row in csv.DictReader(stream) if row["study"] == args.study}
    clips = list(dict.fromkeys(args.clips)) if args.clips else list(inputs)
    folder = args.output_dir.resolve() / args.study
    tasks = []
    for clip in clips:
        if clip not in inputs:
            parser.error(f"unknown {args.study} clip: {clip}")
        row = inputs[clip]
        source = (args.data_root / row["path_from_repo"]).resolve()
        if not source.is_file():
            parser.error(f"missing {source}; see docs/sota/README.md")
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            if not args.allow_different_inputs:
                parser.error(f"input SHA-256 mismatch: {source}")
            print(f"Approximate replay: input SHA-256 mismatch: {source}", file=sys.stderr)
        tasks.append((args.study, clip, source, folder))

    if args.jobs == 1:
        results = [score(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(score, *task) for task in tasks]
            results = [future.result() for future in futures]
    save(args.study, [row for clip_rows in results for row in clip_rows], folder)


if __name__ == "__main__":
    main()
