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
TREES = ROOT / "outputs/nus-clips/nus_zooming_0.mp4"        # trees and buildings, clear shake
RUN = ROOT / "outputs/nus-clips/nus_running_3.mp4"          # where the zoom loophole was found
CROWD = ROOT / "outputs/nus-clips/nus_crowd_1.mp4"         # strong shake, straight lines
BUILDING = ROOT / "outputs/nus-clips/nus_regular_0.mp4"    # Kalman shrinks many frames here
STREET_NUS = ROOT / "outputs/nus-clips/nus_regular_1.mp4"  # calm street walk with visible jitter
MINIMUM_AREA = 0.90

# Slide palette (BGR for OpenCV, RGB hex for matplotlib).
INK = (25, 20, 15)
AMBER = (65, 165, 242)        # stabilized / our method
TEAL = (181, 198, 60)         # agrees with the camera
CORAL = (75, 83, 229)         # shake / rejected
WHITE = (247, 245, 242)
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
# Light slide theme for the matplotlib plot (the video GIFs keep dark labels over footage).
PLOT_PAPER, PLOT_CORAL, PLOT_TEAL, PLOT_ORANGE = "#fbfaf7", "#d1453b", "#1a8c7e", "#d9730d"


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


def reference_lines(frame, color=WHITE):
    """Fixed thin lines over a panel: shake shows as the picture moving under them."""
    out = frame.copy()
    height, width = frame.shape[:2]
    overlay = out.copy()
    for y in (height // 4, height // 2, 3 * height // 4):
        cv2.line(overlay, (0, y), (width - 1, y), color, 1, cv2.LINE_AA)
    for x in (width // 4, width // 2, 3 * width // 4):
        cv2.line(overlay, (x, 0), (x, height - 1), color, 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.55, out, 0.45, 0)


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
    frames = read_frames(TREES, start=0, count=120)
    height, width = frames[0].shape[:2]
    corners = crop_corners(width, height)
    _, applied, crop, _ = stabilize(frames, "kalman_l1")
    panels = []
    for frame, correction in zip(frames, applied):
        left = label(draw_window(frame, window_polygon(correction, corners), AMBER), "Input + virtual camera window")
        right = label(reference_lines(warp_and_crop(frame, correction, crop)), "Output: what the window sees",
                      color=AMBER)
        panels.append(np.hstack([left, np.full((height, 8, 3), INK, np.uint8), right]))
    write_gif(panels, out / "virtual_camera.gif", fps=30, width=800)
    save_still(panels[60], out / "virtual_camera.png")


# ---------------------------------------------------------------------------
# 4. Crop budget: Kalman's wish leaves the frame, the hybrid plans inside it
# ---------------------------------------------------------------------------
def frame_behind_window(frame, correction, crop, margin, accent, title, note):
    """The output window stays fixed; the corrected frame moves behind it.

    Wherever the moved frame does not cover the window, the window would show
    empty pixels. Those gaps are painted coral: that is why a correction has to be
    shrunk on that frame.
    """
    height, width = frame.shape[:2]
    shift = np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1.0]])
    size = (width + 2 * margin, height + 2 * margin)
    matrix = (shift @ correction)[:2]
    moved = cv2.warpAffine(frame, matrix, size, flags=cv2.INTER_LINEAR, borderValue=INK)
    covered = cv2.warpAffine(np.full((height, width), 255, np.uint8), matrix, size, flags=cv2.INTER_NEAREST) > 0
    left, top, right, bottom = (int(v) for v in crop)
    window = np.zeros(covered.shape, bool)
    window[top + margin:bottom + margin, left + margin:right + margin] = True
    outside = ~window
    moved[outside] = (moved[outside] * 0.4 + np.array(INK) * 0.6).astype(np.uint8)
    gap = window & ~covered
    moved[gap] = CORAL
    has_gap = bool(gap.any())
    edge = CORAL if has_gap else accent
    cv2.rectangle(moved, (left + margin, top + margin), (right + margin - 1, bottom + margin - 1), edge, 3, cv2.LINE_AA)
    moved = label(moved, title + ("  -  GAP: must be shrunk" if has_gap else ""), color=edge)
    return label(moved, note, "bl", size=15), has_gap


def timeline(shrunk, current, width, margin, accent):
    """One tick per frame: coral where the correction had to be shrunk."""
    strip = np.full((44, width, 3), INK, np.uint8)
    span = width - 2 * margin
    for index, bad in enumerate(shrunk):
        x0 = margin + int(index * span / len(shrunk))
        x1 = margin + int((index + 1) * span / len(shrunk)) - 1
        colour = CORAL if bad else tuple(int(c * 0.55) for c in accent)
        cv2.rectangle(strip, (x0, 14), (max(x0, x1), 36), colour, -1)
    x = margin + int((current + 0.5) * span / len(shrunk))
    cv2.line(strip, (x, 6), (x, 42), WHITE, 3, cv2.LINE_AA)
    return strip


def crop_budget(out):
    frames = read_frames(BUILDING, start=90, count=120)
    height, width = frames[0].shape[:2]
    kalman_wanted, _, _, kalman_strengths = stabilize(frames, "kalman")
    _, hybrid_applied, _, hybrid_strengths = stabilize(frames, "kalman_l1")
    left, top, right, bottom = _center_crop(width, height, np.sqrt(MINIMUM_AREA))
    crop = (left, top, right, bottom)
    kalman_shrunk, hybrid_shrunk = int(np.sum(kalman_strengths < 1)), int(np.sum(hybrid_strengths < 1))
    margin = 46
    panels = []
    for index, frame in enumerate(frames):
        kalman, _ = frame_behind_window(frame, kalman_wanted[index], crop, margin, TEAL, "Kalman's wish",
                                        f"red ticks below = shrunk frames: {kalman_shrunk} of {len(frames)}")
        hybrid, _ = frame_behind_window(frame, hybrid_applied[index], crop, margin, AMBER,
                                        "Kalman -> L1: always covers the window",
                                        f"red ticks below = shrunk frames: {hybrid_shrunk} of {len(frames)}")
        kalman = np.vstack([kalman, timeline(kalman_strengths < 1, index, kalman.shape[1], margin, TEAL)])
        hybrid = np.vstack([hybrid, timeline(hybrid_strengths < 1, index, hybrid.shape[1], margin, AMBER)])
        panels.append(np.hstack([kalman, np.full((kalman.shape[0], 8, 3), INK, np.uint8), hybrid]))
    first = int(np.argmin(kalman_strengths))                # open on a shrunk frame (PDF shows frame one)
    write_gif(panels[first:] + panels[:first], out / "crop_budget.gif", fps=30, width=900)
    save_still(panels[first], out / "crop_budget.png")


# ---------------------------------------------------------------------------
# 5. Side-by-side outputs, and a two-panel hero for the cover
# ---------------------------------------------------------------------------
def outputs(out):
    # Shake left is the recorded whole-frame jitter relative to the input (docs/zoom-bound/nus).
    for name, source, start, methods in (
        ("compare_crowd", CROWD, 140, [("Input", None, ""), ("Kalman", "kalman", "shake left 62%"),
                                       ("Kalman -> L1 (ours)", "kalman_l1", "shake left 30%")]),
        ("hero_walk", STREET_NUS, 20, [("Input", None, ""), ("Stabilized", "kalman_l1", "shake left 19%")]),
    ):
        frames = read_frames(source, start=start, count=150)
        height, width = frames[0].shape[:2]
        columns = []
        for title, method, note in methods:
            if method is None:
                columns.append([label(reference_lines(frame), title, color=CORAL) for frame in frames])
                continue
            _, applied, crop, _ = stabilize(frames, method)
            colour = AMBER if "L1" in title or title == "Stabilized" else TEAL
            columns.append([label(label(reference_lines(warp_and_crop(frame, correction, crop)), title, color=colour),
                                  note, "bl", color=colour, size=15)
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
    figure.patch.set_facecolor(PLOT_PAPER)
    reveal = [count] * 25 + list(range(4, count + 1, 3)) + [count] * 25   # full plot first, for the PDF
    for shown in reveal:
        axis.clear()
        axis.set_facecolor(PLOT_PAPER)
        for spine in axis.spines.values():
            spine.set_color("#c9d0d8")
        axis.tick_params(colors="#5b6672")
        axis.set_xlim(0, count)
        axis.set_ylim(raw.min() - 8, raw.max() + 8)
        axis.set_xlabel("frame", color="#5b6672")
        axis.set_ylabel("horizontal position (px)", color="#5b6672")
        axis.plot(frames[:shown], raw[:shown], color=PLOT_CORAL, lw=1.4, label="measured (shake + intent)")
        axis.plot(frames[:shown], truth[:shown], color="#16212e", lw=1.4, ls="--", label="intended pan")
        axis.plot(frames[:shown], series["kalman"][:shown], color=PLOT_TEAL, lw=2.2, label="Kalman")
        axis.plot(frames[:shown], series["kalman_l1"][:shown], color=PLOT_ORANGE, lw=2.6, label="Kalman -> L1")
        legend = axis.legend(loc="upper left", frameon=False, labelcolor="#16212e", fontsize=12)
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
