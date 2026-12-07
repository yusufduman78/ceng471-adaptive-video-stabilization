"""Prepare a fixed subset of the NUS video stabilization dataset (Liu et al. 2013).

Source: the reorganized NUS copy linked from https://github.com/liuzhen03/NNDVS
(Google Drive file NUS_dataset.zip, 1.7 GB, SHA-256 recorded in data/nus_clips.csv).
No license is stated, so the videos are used for research evaluation with
citation and are not committed. Place the zip at data/raw/nus/NUS_dataset.zip.

Selection, fixed before any result was seen: videos 0-3 of each of the six
categories (Regular, Running, Crowd, Parallax, QuickRotation, Zooming), first
300 frames (about 10 s), scaled to at most 640 px wide (two 1280x720 sources) like the
other real clips, and re-encoded to H.264 without audio.

Usage: python scripts/prepare_nus.py [--manifest data/nus_clips.csv]
"""
import argparse
import csv
import hashlib
import subprocess
import zipfile
from pathlib import Path

import cv2

ZIP = Path("data/raw/nus/NUS_dataset.zip")
ZIP_SHA256 = "4cea1e9cd74514439c038ca245d7a84b9ab1da375e073e3f2b0cf06474e611c7"
CATEGORIES = ("Regular", "Running", "Crowd", "Parallax", "QuickRotation", "Zooming")
PER_CATEGORY = 4
FRAMES = 300
OUTPUT = Path("outputs/nus-clips")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/nus_clips.csv"))
    args = parser.parse_args()
    digest = hashlib.sha256()
    with ZIP.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != ZIP_SHA256:
        raise ValueError(f"{ZIP} does not match the recorded SHA-256.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(ZIP) as archive, __import__("tempfile").TemporaryDirectory() as tmp:
        for category in CATEGORIES:
            for index in range(PER_CATEGORY):
                member = f"NUS_dataset/{category}/original/videos/{index}.mp4"
                data = archive.read(member)
                source = Path(tmp) / f"{category}_{index}.mp4"
                source.write_bytes(data)
                clip_id = f"nus_{category.lower()}_{index}"
                target = OUTPUT / f"{clip_id}.mp4"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-frames:v", str(FRAMES),
                                "-vf", "scale='min(640,iw)':-2", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                                "-an", str(target)], check=True)
                capture = cv2.VideoCapture(str(target))
                frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = capture.get(cv2.CAP_PROP_FPS)
                width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                capture.release()
                rows.append({"clip_id": clip_id, "category": category, "path": target.as_posix(),
                             "source_member": member, "source_sha256": sha256(data), "width": width,
                             "height": height, "fps": round(fps, 3), "frame_count": frames,
                             "source_name": "NUS video stabilization dataset (Liu et al. 2013), reorganized copy",
                             "license": "No license stated; research evaluation with citation",
                             "source_url": "https://github.com/liuzhen03/NNDVS"})
                print(clip_id, width, height, fps, frames, flush=True)
    with args.manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
