"""Stabilization pipeline used by the demo web app.

Stages, each reporting progress:
1. prepare: ffmpeg normalizes any input (phone .mov, HEVC, rotated, variable
   frame rate) to constant-frame-rate H.264, at most MAX_WIDTH wide and
   MAX_SECONDS long, so OpenCV and every browser can read it.
2. track: pyramidal Lucas-Kanade tracks with a robust similarity fit give
   frame-to-frame motion, composed into the camera path (stabilizer.motion).
3. smooth: the chosen smoother from stabilizer.methods gives the desired path.
4. crop: corrections W = S P^-1 are fitted into one shared crop that keeps at
   least the chosen area (stabilizer.render.constrain_corrections).
5. render: every frame is warped, cropped, resized back, and encoded to H.264.

The camera motion from stage 2 is cached per upload, so trying another method
on the same video only repeats stages 3-5.
"""
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from stabilizer.l1_path import center_parameters
from stabilizer.methods import METHODS, smooth_path
from stabilizer.motion import estimate_motion
from stabilizer.render import constrain_corrections, warp_and_crop
from stabilizer.trajectory import compose_path, correction_matrices

MAX_WIDTH = 960
MAX_SECONDS = 30


def _probe_frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def _frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def _encoder(target, width, height, fps):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE,
    )


def prepare(source, upload_dir, report):
    """Normalize the input and estimate the camera path. Writes original.mp4, motion.npz, meta.json."""
    upload_dir = Path(upload_dir)
    started = time.perf_counter()
    report("prepare", 0.0)
    original = upload_dir / "original.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-t", str(MAX_SECONDS),
         "-vf", f"scale='trunc(min({MAX_WIDTH},iw)/2)*2':-2", "-fps_mode", "cfr", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(original)],
        check=True, capture_output=True,
    )
    total, fps = _probe_frames(original)
    if total < 4 or not fps or fps <= 0:
        raise ValueError("The video is too short or has no frame rate.")
    prepared_at = time.perf_counter()

    report("track", 0.0)
    transforms, valid, height, width = [], [], None, None
    previous = None
    for index, frame in enumerate(_frames(original)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous is None:
            height, width = gray.shape
        else:
            transform, ok = estimate_motion(previous, gray)
            transforms.append(transform)
            valid.append(ok)
        previous = gray
        if index % 5 == 0:
            report("track", min(1.0, index / total))
    path = compose_path(transforms)
    np.savez(upload_dir / "motion.npz", path=path, valid=np.asarray(valid, dtype=bool))
    meta = {"width": width, "height": height, "fps": fps, "frames": len(path),
            "duration_s": round(len(path) / fps, 2), "unreliable_steps": int(np.count_nonzero(~np.asarray(valid))),
            "timing_s": {"prepare": round(prepared_at - started, 2),
                         "track": round(time.perf_counter() - prepared_at, 2)}}
    (upload_dir / "meta.json").write_text(json.dumps(meta))
    report("track", 1.0)
    return meta


def _center_series(path, size):
    """Center shift x, y (px) and rotation (degrees) of a camera path, for plotting."""
    parameters = center_parameters(path, size)
    return {"x": np.round(parameters[:, 0], 3).tolist(), "y": np.round(parameters[:, 1], 3).tolist(),
            "rotation": np.round(np.degrees(parameters[:, 2]), 4).tolist()}


def _shake(path, size):
    """RMS frame-to-frame acceleration of the picture center (px/frame^2), from the motion estimate."""
    parameters = center_parameters(path, size)
    return float(np.sqrt(np.mean(np.sum(np.diff(parameters[:, :2], 2, axis=0) ** 2, axis=1))))


def run(upload_dir, run_dir, method, minimum_area, report):
    """Smooth, crop, and render one method. Writes stabilized.mp4, side_by_side.mp4, result.json."""
    upload_dir, run_dir = Path(upload_dir), Path(run_dir)
    meta = json.loads((upload_dir / "meta.json").read_text())
    motion = np.load(upload_dir / "motion.npz")
    path, valid = motion["path"], motion["valid"]
    size = (meta["width"], meta["height"])
    fps = meta["fps"]

    report("smooth", 0.0)
    started = time.perf_counter()
    desired = smooth_path(method, path, valid, fps, size)
    smoothed_at = time.perf_counter()
    report("crop", 0.0)
    applied, crop, strengths = constrain_corrections(correction_matrices(path, desired), *size, minimum_area)
    cropped_at = time.perf_counter()

    report("render", 0.0)
    target = run_dir / "stabilized.mp4"
    encoder = _encoder(target, *size, fps)
    try:
        for index, (frame, correction) in enumerate(zip(_frames(upload_dir / "original.mp4"), applied)):
            encoder.stdin.write(warp_and_crop(frame, correction, crop).tobytes())
            if index % 5 == 0:
                report("render", index / len(applied))
    finally:
        encoder.stdin.close()
        encoder.wait()
    if encoder.returncode:
        raise RuntimeError("Encoding the stabilized video failed.")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(upload_dir / "original.mp4"), "-i", str(target),
         "-filter_complex", "[0:v][1:v]hstack=inputs=2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(run_dir / "side_by_side.mp4")],
        check=True, capture_output=True,
    )
    rendered_at = time.perf_counter()

    left, top, right, bottom = crop
    result_path = applied @ path
    before, after = _shake(path, size), _shake(result_path, size)
    result = {
        "method": method, "label": METHODS[method]["label"], "minimum_area": minimum_area,
        "kept_area": round((right - left) * (bottom - top) / (size[0] * size[1]), 4),
        "shrunk_frames": int(np.count_nonzero(strengths < 1)),
        "shake_before": round(before, 4), "shake_after": round(after, 4),
        "shake_reduction": round(1 - after / before, 4) if before > 0 else 0.0,
        "timing_s": {"smooth": round(smoothed_at - started, 3), "crop": round(cropped_at - smoothed_at, 3),
                     "render": round(rendered_at - cropped_at, 2)},
        "series": {"original": _center_series(path, size), "stabilized": _center_series(result_path, size)},
    }
    (run_dir / "result.json").write_text(json.dumps(result))
    report("render", 1.0)
    return result
