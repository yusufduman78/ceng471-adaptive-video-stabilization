"""Animated GIFs and stills that explain the pipeline, for the slides and the report.

Every animation is computed with the project's own code on the bundled clips:
Lucas-Kanade tracks and RANSAC inliers from stabilizer.motion, camera paths and
smoothers from stabilizer.methods, the crop rule and renderer from
stabilizer.render. Nothing is drawn by hand.

Usage (from the repository root, after the NUS subset and follow-up clips are prepared):

    python presentation/make_media.py [outputs/presentation-media]

Requires ffmpeg on PATH (GIF palettes) and matplotlib (path plot).
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stabilizer.l1_path import center_parameters, smooth_kalman_l1  # noqa: E402
from stabilizer.methods import smooth_path  # noqa: E402
from stabilizer.motion import REPROJECTION_THRESHOLD, estimate_motion, track_correspondences  # noqa: E402
from stabilizer.render import _center_crop, constrain_corrections, warp_and_crop  # noqa: E402
from stabilizer.trajectory import compose_path, correction_matrices, similarity_matrices  # noqa: E402

STREET = ROOT / "outputs/followup-clips/walk_street.mp4"
WALK = ROOT / "outputs/nus-clips/nus_regular_2.mp4"
RUN = ROOT / "outputs/nus-clips/nus_running_3.mp4"
MINIMUM_AREA = 0.90

# Slide palette (BGR for OpenCV, RGB hex for matplotlib).
INK = (25, 20, 15)
AMBER = (65, 165, 242)        # stabilized / our method
TEAL = (181, 198, 60)         # agrees with the camera
CORAL = (75, 83, 229)         # shake / rejected
WHITE = (247, 245, 242)
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def bgr_hex(color):
    return "#%02x%02x%02x" % color[::-1]


def read_frames(path, start=0, count=None):
    capture = cv2.VideoCapture(str(path))
    frames, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok or (count is not None and len(frames) >= count):
            break
        if index >= start:
            frames.append(frame)
        index += 1
    capture.release()
    return frames


def label(frame, text, corner="tl", color=WHITE, size=17):
    """Draw a dark rounded pill with text (PIL, for a clean font)."""
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.truetype(FONT, size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left + 20, bottom - top + 12
    x = 10 if corner in ("tl", "bl") else image.width - width - 10
    y = 10 if corner in ("tl", "tr") else image.height - height - 10
    draw.rounded_rectangle((x, y, x + width, y + height), radius=height // 2, fill=(15, 20, 25, 200))
    draw.text((x + 10 - left, y + 6 - top), text, font=font, fill=color[::-1] + (255,))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def write_gif(frames, target, fps=30, width=None, colors=96, step=2):
    """Encode BGR frames as a looping GIF with a per-file palette.

    `step=2` keeps every second frame and halves the frame rate, so playback
    speed stays real while the file stays small enough for a slide deck.
    """
    frames = frames[::step]
    fps = fps / step
    height, frame_width = frames[0].shape[:2]
    scale = f"scale={width}:-2:flags=lanczos," if width else ""
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{frame_width}x{height}", "-r", str(fps), "-i", "-",
               "-vf", f"{scale}split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
                      "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
               "-loop", "0", str(target)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed for {target}")
    print(f"{target.name}: {len(frames)} frames, {target.stat().st_size / 1e6:.1f} MB", flush=True)


def save_still(frame, target):
    cv2.imwrite(str(target), frame)


def camera_path(frames):
    grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    steps = [estimate_motion(a, b) for a, b in zip(grays, grays[1:])]
    return compose_path([transform for transform, _ in steps]), np.array([ok for _, ok in steps])


def crop_corners(width, height):
    left, top, right, bottom = _center_crop(width, height, np.sqrt(MINIMUM_AREA))
    return np.array([[left, right - 1, right - 1, left], [top, top, bottom - 1, bottom - 1], [1, 1, 1, 1.0]])


def window_polygon(correction, corners):
    """Where the fixed output crop reads from in the input frame."""
    return (np.linalg.inv(correction) @ corners)[:2].T.astype(np.float32)


def draw_window(frame, polygon, color, dim=True, thickness=2):
    out = frame.copy()
    if dim:
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [polygon.round().astype(np.int32)], 255)
        out[mask == 0] = (out[mask == 0] * 0.45).astype(np.uint8)
    cv2.polylines(out, [polygon.round().astype(np.int32)], True, color, thickness, cv2.LINE_AA)
    for point in polygon:
        cv2.circle(out, tuple(int(v) for v in point.round()), 4, color, -1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 1-2. Optical flow arrows and RANSAC inliers on the street walk with a van
# ---------------------------------------------------------------------------
def flow_and_ransac(out):
    frames = read_frames(STREET, start=45, count=80)
    gain = 4.0
    flow, ransac = [], []
    for previous, current in zip(frames, frames[1:]):
        a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        matches = track_correspondences(a, b)
        base = (current * 0.8).astype(np.uint8)
        left, right = base.copy(), base.copy()
        if matches is None:
            continue
        old, new = matches
        affine, mask = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
                                                   ransacReprojThreshold=REPROJECTION_THRESHOLD)
        mask = mask.ravel().astype(bool)
        tails = new - gain * (new - old)
        for (x0, y0), (x1, y1), good in zip(tails, new, mask):
            start, end = (int(x0), int(y0)), (int(x1), int(y1))
            cv2.arrowedLine(left, start, end, AMBER, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(right, start, end, TEAL if good else CORAL, 2, cv2.LINE_AA, tipLength=0.35)
        center = np.array([right.shape[1] / 2, right.shape[0] / 2])
        moved = affine @ np.r_[center, 1.0]
        tip = center + 25 * (moved - center)
        cv2.arrowedLine(right, tuple(center.astype(int)), tuple(tip.astype(int)), INK, 9, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(right, tuple(center.astype(int)), tuple(tip.astype(int)), WHITE, 5, cv2.LINE_AA, tipLength=0.3)
        flow.append(label(left, f"Lucas-Kanade optical flow: {len(old)} tracked corners (arrows x4)"))
        ransac.append(label(label(right, f"RANSAC: {mask.sum()} agree with the camera  |  "
                                         f"{(~mask).sum()} rejected", "tl"),
                            "white arrow = estimated camera motion (x25)", "bl", size=15))
    write_gif(flow, out / "flow_arrows.gif", fps=15, width=560, step=1)
    write_gif(ransac, out / "ransac_inliers.gif", fps=15, width=560, step=1)
    save_still(flow[30], out / "flow_arrows.png")
    save_still(ransac[30], out / "ransac_inliers.png")


# ---------------------------------------------------------------------------
# 3. The virtual camera window and its output
# ---------------------------------------------------------------------------
def stabilize(frames, method, **options):
    height, width = frames[0].shape[:2]
    path, valid = camera_path(frames)
    if options:
        desired = smooth_kalman_l1(path, (width, height), 30.0, **options)
    else:
        desired = smooth_path(method, path, valid, 30.0, (width, height))
    wanted = correction_matrices(path, desired)
    applied, crop, strengths = constrain_corrections(wanted, width, height, MINIMUM_AREA)
    return wanted, applied, crop, strengths


def virtual_camera(out):
    frames = read_frames(WALK, count=120)
    height, width = frames[0].shape[:2]
    corners = crop_corners(width, height)
    _, applied, crop, _ = stabilize(frames, "kalman_l1")
    panels = []
    for frame, correction in zip(frames, applied):
        left = label(draw_window(frame, window_polygon(correction, corners), AMBER), "Input + virtual camera window")
        right = label(warp_and_crop(frame, correction, crop), "Output: what the window sees", color=AMBER)
        panels.append(np.hstack([left, np.full((height, 8, 3), INK, np.uint8), right]))
    write_gif(panels, out / "virtual_camera.gif", fps=30, width=800)
    save_still(panels[60], out / "virtual_camera.png")


# ---------------------------------------------------------------------------
# 4. Crop budget: Kalman's wish leaves the frame, the hybrid plans inside it
# ---------------------------------------------------------------------------
def crop_budget(out):
    frames = read_frames(RUN, count=120)
    height, width = frames[0].shape[:2]
    corners = crop_corners(width, height)
    kalman_wanted, _, _, kalman_strengths = stabilize(frames, "kalman")
    _, hybrid_applied, _, hybrid_strengths = stabilize(frames, "kalman_l1")
    kalman_shrunk, hybrid_shrunk = int(np.sum(kalman_strengths < 1)), int(np.sum(hybrid_strengths < 1))
    panels = []
    for index, frame in enumerate(frames):
        wish = window_polygon(kalman_wanted[index], corners)
        fits = kalman_strengths[index] == 1
        canvas = cv2.copyMakeBorder(frame, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=INK)
        left = draw_window(canvas, wish + 40, TEAL if fits else CORAL, dim=False, thickness=3)
        cv2.rectangle(left, (40, 40), (40 + width - 1, 40 + height - 1), WHITE, 1, cv2.LINE_AA)
        left = label(left, "Kalman: wished window" + ("" if fits else "  -> leaves the frame, shrunk"),
                     color=TEAL if fits else CORAL)
        left = label(left, f"shrunk in this excerpt: {kalman_shrunk} of {len(frames)} frames", "bl", size=15)
        right = draw_window(canvas, window_polygon(hybrid_applied[index], corners) + 40, AMBER, dim=False, thickness=3)
        cv2.rectangle(right, (40, 40), (40 + width - 1, 40 + height - 1), WHITE, 1, cv2.LINE_AA)
        right = label(label(right, "Kalman -> L1: window planned inside the frame", color=AMBER),
                      f"shrunk in this excerpt: {hybrid_shrunk} of {len(frames)} frames", "bl", size=15)
        panels.append(np.hstack([left, np.full((left.shape[0], 8, 3), INK, np.uint8), right]))
    first = int(np.argmin(kalman_strengths))                # open on a shrunk frame (PDF shows frame one)
    write_gif(panels[first:] + panels[:first], out / "crop_budget.gif", fps=30, width=880)
    save_still(panels[70], out / "crop_budget.png")


# ---------------------------------------------------------------------------
# 5. Side-by-side outputs, and a two-panel hero for the cover
# ---------------------------------------------------------------------------
def outputs(out):
    for name, source, methods, count in (
        ("compare_running", RUN, [("Input", None), ("Kalman", "kalman"), ("Kalman -> L1 (ours)", "kalman_l1")], 150),
        ("hero_walk", WALK, [("Input", None), ("Stabilized", "kalman_l1")], 150),
    ):
        frames = read_frames(source, count=count)
        height, width = frames[0].shape[:2]
        columns = []
        for title, method in methods:
            if method is None:
                columns.append([label(frame, title, color=CORAL) for frame in frames])
                continue
            _, applied, crop, _ = stabilize(frames, method)
            colour = AMBER if "L1" in title or title == "Stabilized" else TEAL
            columns.append([label(warp_and_crop(frame, correction, crop), title, color=colour)
                            for frame, correction in zip(frames, applied)])
        gap = np.full((height, 8, 3), INK, np.uint8)
        panels = [np.hstack(sum(([column[i], gap] for column in columns), [])[:-1]) for i in range(len(frames))]
        write_gif(panels, out / f"{name}.gif", fps=30, width=960 if len(methods) == 3 else 720)
        save_still(panels[75], out / f"{name}.png")


# ---------------------------------------------------------------------------
# 6. The zoom loophole before and after the fix
# ---------------------------------------------------------------------------
def zoom_fix(out):
    frames = read_frames(RUN, count=150)
    height, width = frames[0].shape[:2]
    corners = crop_corners(width, height)
    _, before, _, _ = stabilize(frames, None, max_zoom=None)
    _, after, _, _ = stabilize(frames, "kalman_l1")
    panels = []
    for index, frame in enumerate(frames):
        sides = []
        for title, corrections, colour in (("Before the fix", before, CORAL), ("After: zoom within +-2%", after, AMBER)):
            zoom = 100 * (np.exp(center_parameters(corrections[index:index + 1], (width, height))[0, 3]) - 1)
            side = draw_window(frame, window_polygon(corrections[index], corners), colour)
            sides.append(label(label(side, title, color=colour), f"zoom {zoom:+.1f}%", "bl", size=15))
        panels.append(np.hstack([sides[0], np.full((height, 8, 3), INK, np.uint8), sides[1]]))
    zooms = center_parameters(before, (width, height))[:, 3]
    first = int(np.argmax(zooms))                            # open on the largest zoom (PDF shows frame one)
    write_gif(panels[first:] + panels[:first], out / "zoom_fix.gif", fps=30, width=800)
    save_still(panels[100], out / "zoom_fix.png")


# ---------------------------------------------------------------------------
# 7. Shake versus intent on a known 1-D path
# ---------------------------------------------------------------------------
def path_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps, count, size = 30.0, 180, (640, 360)
    frames = np.arange(count)
    intended = 1.5 * np.clip(frames - 50, 0, 60)                   # still, abrupt pan, abrupt stop
    rng = np.random.default_rng(4)
    shake = 3.0 * np.sin(2 * np.pi * frames / 9.5) + 2.0 * np.sin(2 * np.pi * frames / 4.3 + 1) \
        + rng.normal(0, 0.8, count)
    parameters = np.zeros((count, 4))
    parameters[:, 0] = intended + shake
    path = similarity_matrices(parameters)
    valid = np.ones(count - 1, bool)
    series = {name: center_parameters(smooth_path(name, path, valid, fps, size), size)[:, 0] - (size[0] - 1) / 2
              for name in ("kalman", "kalman_l1")}
    raw = center_parameters(path, size)[:, 0] - (size[0] - 1) / 2
    offset = raw[0] - parameters[0, 0]
    raw, truth = raw - offset, intended
    series = {name: values - offset for name, values in series.items()}
    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    images = []
    figure, axis = plt.subplots(figsize=(9.6, 4.2), dpi=100)
    figure.patch.set_facecolor(bgr_hex(INK))
    reveal = [count] * 25 + list(range(4, count + 1, 3)) + [count] * 25   # full plot first, for the PDF
    for shown in reveal:
        axis.clear()
        axis.set_facecolor(bgr_hex(INK))
        for spine in axis.spines.values():
            spine.set_color("#3a4652")
        axis.tick_params(colors="#9fb0c0")
        axis.set_xlim(0, count)
        axis.set_ylim(raw.min() - 8, raw.max() + 8)
        axis.set_xlabel("frame", color="#9fb0c0")
        axis.set_ylabel("horizontal position (px)", color="#9fb0c0")
        axis.plot(frames[:shown], raw[:shown], color=bgr_hex(CORAL), lw=1.4, label="measured (shake + intent)")
        axis.plot(frames[:shown], truth[:shown], color="#f2f5f7", lw=1.4, ls="--", label="intended pan")
        axis.plot(frames[:shown], series["kalman"][:shown], color=bgr_hex(TEAL), lw=2.2, label="Kalman")
        axis.plot(frames[:shown], series["kalman_l1"][:shown], color=bgr_hex(AMBER), lw=2.6, label="Kalman -> L1")
        legend = axis.legend(loc="upper left", frameon=False, labelcolor="#e8edf2", fontsize=12)
        legend.set_zorder(5)
        figure.tight_layout()
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba())
        images.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
    plt.close(figure)
    write_gif(images, out / "path_smoothing.gif", fps=20, colors=96, step=1)
    save_still(images[-1], out / "path_smoothing.png")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/presentation-media"
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    flow_and_ransac(out)
    virtual_camera(out)
    crop_budget(out)
    outputs(out)
    zoom_fix(out)
    path_plot(out)


if __name__ == "__main__":
    main()
