"""Prepare and verify the synthetic and real video evaluation dataset."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generate_fixture import SCENARIOS, write_fixture


REQUIRED_COLUMNS = (
    "clip_id",
    "path",
    "split",
    "scenario",
    "truth_path",
    "width",
    "height",
    "fps",
    "frame_start",
    "frame_end",
    "frame_count",
    "seed",
    "shake_scale",
    "source_name",
    "license",
    "source_url",
)
VALID_SPLITS = {"dev", "held_out"}
USER_AGENT = "CENG471VideoStabilization/1.0 (Academic Coursework)"


def load_manifest(manifest_path):
    """Read manifest rows from a CSV file and require all expected columns."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or any(col not in reader.fieldnames for col in REQUIRED_COLUMNS):
            raise ValueError(f"Manifest {manifest_path} must include columns: {REQUIRED_COLUMNS}.")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def validate_manifest(rows):
    """Validate manifest schema, frame counts, provenance, and dev/held_out separation."""
    if not rows:
        raise ValueError("Manifest cannot be empty.")

    seen_ids, seen_paths = set(), set()
    dev_seeds, held_seeds = set(), set()
    dev_urls, held_urls = set(), set()

    for row in rows:
        clip_id = row["clip_id"]
        if not clip_id or clip_id in seen_ids:
            raise ValueError(f"Duplicate or empty clip_id: {clip_id!r}.")
        seen_ids.add(clip_id)

        path = row["path"]
        if not path or path in seen_paths:
            raise ValueError(f"Duplicate or empty path: {path!r}.")
        seen_paths.add(path)

        split = row["split"]
        if split not in VALID_SPLITS:
            raise ValueError(f"{clip_id}: invalid split {split!r}.")

        width, height = int(row["width"]), int(row["height"])
        fps = float(row["fps"])
        start, end, count = int(row["frame_start"]), int(row["frame_end"]), int(row["frame_count"])
        if width <= 0 or height <= 0 or width % 2 or height % 2 or fps <= 0:
            raise ValueError(f"{clip_id}: invalid dimensions or fps.")
        if start < 0 or end < start or (end - start + 1) != count:
            raise ValueError(f"{clip_id}: frame_start/frame_end must match frame_count.")

        if not row["source_name"] or not row["license"]:
            raise ValueError(f"{clip_id}: missing source_name or license.")

        if row["truth_path"]:
            if row["scenario"] not in SCENARIOS:
                raise ValueError(f"{clip_id}: unknown synthetic scenario {row['scenario']!r}.")
            if not row["seed"] or not row["shake_scale"]:
                raise ValueError(f"{clip_id}: synthetic clip requires seed and shake_scale.")
            (dev_seeds if split == "dev" else held_seeds).add(row["seed"])
        else:
            url = row["source_url"]
            if not url.startswith("https://"):
                raise ValueError(f"{clip_id}: real clip requires an https:// source_url.")
            (dev_urls if split == "dev" else held_urls).add(url)

    if dev_seeds & held_seeds:
        raise ValueError(f"Seeds overlap between dev and held_out: {sorted(dev_seeds & held_seeds)}.")
    if dev_urls & held_urls:
        raise ValueError(f"Real source URLs overlap between dev and held_out: {sorted(dev_urls & held_urls)}.")


def verify_clip(path, width, height, fps, frame_count):
    """Open a rendered clip and confirm exact geometry, fps, and decoded frame count."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open prepared clip {path}.")
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        if abs(actual_fps - fps) > 0.05:
            raise ValueError(f"{path}: expected {fps} fps, got {actual_fps:.3f}.")
        decoded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError(f"{path}: frame {decoded} has shape {frame.shape[:2]}, expected {(height, width)}.")
            decoded += 1
        if decoded != frame_count:
            raise ValueError(f"{path}: expected {frame_count} frames, decoded {decoded}.")
    finally:
        capture.release()


def _looks_like_text_error(path):
    if not path.is_file() or path.stat().st_size < 1024:
        return True
    prefix = path.read_bytes()[:32].lstrip().lower()
    return prefix.startswith((b"{", b"<"))


def _download_source(url, destination, retries=3):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not _looks_like_text_error(destination):
        return destination
    destination.unlink(missing_ok=True)

    last_error = None
    for attempt in range(1, retries + 1):
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.unlink(missing_ok=True)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                if "json" in content_type or "html" in content_type:
                    raise ValueError(f"Unexpected content type {content_type!r} from {url}.")
                expected_length = response.headers.get("Content-Length")
                with temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            actual_size = temporary.stat().st_size
            if expected_length and actual_size != int(expected_length):
                raise ValueError(
                    f"Incomplete download from {url}: got {actual_size} of {expected_length} bytes."
                )
            if _looks_like_text_error(temporary):
                raise ValueError(f"Downloaded payload from {url} is not a valid video file.")
            temporary.replace(destination)
            return destination
        except Exception as error:
            temporary.unlink(missing_ok=True)
            last_error = error
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_error}")


def _raw_extension(url):
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    return suffix if suffix in {".mp4", ".webm", ".mkv", ".mov", ".avi", ".ogv"} else ".mp4"


def prepare_row(row, raw_dir, force=False):
    """Generate or transcode one manifest entry and verify the resulting video."""
    output = Path(row["path"])
    width, height = int(row["width"]), int(row["height"])
    fps = float(row["fps"])
    frame_start = int(row["frame_start"])
    frame_count = int(row["frame_count"])

    if row["truth_path"]:
        truth_path = Path(row["truth_path"])
        if force or not (output.is_file() and truth_path.is_file()):
            write_fixture(
                output,
                seed=int(row["seed"]),
                frame_count=frame_count,
                scenario=row["scenario"],
                shake_scale=float(row["shake_scale"]),
                truth_output=truth_path,
            )
    else:
        raw_path = raw_dir / f"{row['clip_id']}{_raw_extension(row['source_url'])}"
        _download_source(row["source_url"], raw_path)
        if force or not output.is_file():
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".tmp.mp4")
            vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps:g}"
            command = [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{frame_start / fps:.6f}",
                "-i",
                str(raw_path),
                "-map",
                "0:v:0",
                "-vf",
                vf,
                "-frames:v",
                str(frame_count),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                str(temporary),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg failed for {row['clip_id']}: {result.stderr.strip()}")
            temporary.replace(output)

    verify_clip(output, width, height, fps, frame_count)
    return {"clip_id": row["clip_id"], "split": row["split"], "scenario": row["scenario"], "path": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/clips.csv"))
    parser.add_argument("--split", choices=("all", "dev", "held_out"), default="all")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    validate_manifest(rows)
    selected = [
        row
        for row in rows
        if (args.split == "all" or row["split"] == args.split)
        and (not args.synthetic_only or bool(row["truth_path"]))
    ]
    verified = [prepare_row(row, args.raw_dir, force=args.force) for row in selected]
    print(json.dumps({"manifest": str(args.manifest), "verified": verified}, indent=2))


if __name__ == "__main__":
    main()
