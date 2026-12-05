"""Standard stabilization scores: cropping, distortion, and stability.

The three scores follow Liu et al. (2013), Bundled Camera Paths for Video
Stabilization, Section 5.2. Each lies in [0, 1] and higher is better.

They are measured from the videos themselves rather than from the stabilizer's
internal estimates, so every method is scored the same way. SIFT matching is
used here, independent of the Lucas-Kanade tracks the stabilizer relies on.

Implementation choices that differ from the paper's wording:
- Global motion is fit as a full 2D affine transform instead of a homography.
  The affine part is what all three scores read.
- Distortion uses the ratio of singular values (stretch along the strongest and
  weakest directions). Eigenvalues of a matrix that includes rotation can be
  complex, while singular values always describe the stretch.
"""
import cv2
import numpy as np

# rfft index 0 is the constant (DC) part. Indices 1..5 are the 2nd-6th components.
LOW_FREQUENCY_BINS = slice(1, 6)
MIN_MATCHES = 8


# ---------------------------------------------------------------------------
# Pure scores on 3x3 transforms. These need no video and are easy to test.
# ---------------------------------------------------------------------------

def linear_part(matrix):
    """Return the 2x2 rotation/scale/shear part of a 3x3 transform."""
    return np.asarray(matrix, dtype=float)[:2, :2]


def scale_of(matrix):
    """Return the uniform scale of a transform, sqrt(|det|) of its linear part."""
    return float(np.sqrt(abs(np.linalg.det(linear_part(matrix)))))


def stretch_ratio(matrix):
    """Return weakest stretch / strongest stretch. 1.0 means the shape is kept."""
    singular_values = np.linalg.svd(linear_part(matrix), compute_uv=False)
    return float(singular_values.min() / singular_values.max())


def cropping_score(input_to_output):
    """Mean of 1/scale over frames. A 1/0.95 zoom-in gives 0.95."""
    return float(np.mean([1.0 / scale_of(matrix) for matrix in input_to_output]))


def distortion_score(input_to_output):
    """Worst (smallest) stretch ratio over frames."""
    return float(min(stretch_ratio(matrix) for matrix in input_to_output))


def low_frequency_ratio(signal):
    """Share of non-constant energy that lies in the 2nd-6th frequency components.

    Returns NaN when the signal has no variation at all, because the ratio is
    then undefined rather than perfect.
    """
    signal = np.asarray(signal, dtype=float)
    energy = np.abs(np.fft.rfft(signal)) ** 2
    total = energy[1:].sum()
    if total <= 1e-12:
        return float("nan")
    return float(energy[LOW_FREQUENCY_BINS].sum() / total)


def motion_signals(frame_to_frame):
    """Split frame-to-frame transforms into x shift, y shift, and rotation series."""
    transforms = np.asarray(frame_to_frame, dtype=float)
    return {
        "x": transforms[:, 0, 2],
        "y": transforms[:, 1, 2],
        "rotation": np.arctan2(transforms[:, 1, 0], transforms[:, 0, 0]),
    }


def stability_score(frame_to_frame):
    """Lowest low-frequency ratio among x, y, and rotation, plus each component."""
    components = {name: low_frequency_ratio(values) for name, values in motion_signals(frame_to_frame).items()}
    defined = [value for value in components.values() if np.isfinite(value)]
    score = min(defined) if defined else float("nan")
    return score, components


# ---------------------------------------------------------------------------
# Measuring the transforms from video frames with SIFT.
# ---------------------------------------------------------------------------

class AffineMatcher:
    """Fit a robust affine transform between two frames from SIFT matches."""

    def __init__(self, features=1500):
        self.detector = cv2.SIFT_create(nfeatures=features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def describe(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float32).reshape(-1, 2)
        return points, descriptors

    def fit(self, source, target):
        """Return the 3x3 source-to-target affine transform, or None if unreliable."""
        source_points, source_descriptors = source
        target_points, target_descriptors = target
        if source_descriptors is None or target_descriptors is None:
            return None
        if min(len(source_points), len(target_points)) < MIN_MATCHES:
            return None
        pairs = self.matcher.knnMatch(source_descriptors, target_descriptors, k=2)
        # Lowe's ratio test: keep a match only if it is clearly better than the runner-up.
        good = [first for first, second in (pair for pair in pairs if len(pair) == 2)
                if first.distance < 0.75 * second.distance]
        if len(good) < MIN_MATCHES:
            return None
        src = source_points[[match.queryIdx for match in good]]
        dst = target_points[[match.trainIdx for match in good]]
        affine, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if affine is None or inliers is None or np.count_nonzero(inliers) < MIN_MATCHES:
            return None
        return np.vstack([affine, [0.0, 0.0, 1.0]])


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


def _to_input_coordinates(matrix, input_size, output_size):
    """Rescale an output-pixel transform so both frames use input pixel units."""
    (in_w, in_h), (out_w, out_h) = input_size, output_size
    if (in_w, in_h) == (out_w, out_h):
        return matrix
    return np.diag([in_w / out_w, in_h / out_h, 1.0]) @ matrix


def measure_videos(input_path, output_path, matcher=None):
    """Score a stabilized video against its input.

    Cropping and distortion compare input frame i with output frame i.
    Stability uses the motion between consecutive output frames.
    Frames where matching fails are counted and left out rather than guessed.
    """
    matcher = matcher or AffineMatcher()
    input_to_output, frame_to_frame = [], []
    pair_failures = motion_failures = frames = 0
    previous = None
    for source, result in zip(_frames(input_path), _frames(output_path)):
        frames += 1
        input_size = source.shape[1], source.shape[0]
        output_size = result.shape[1], result.shape[0]
        source_features, result_features = matcher.describe(source), matcher.describe(result)

        mapping = matcher.fit(source_features, result_features)
        if mapping is None:
            pair_failures += 1
        else:
            input_to_output.append(_to_input_coordinates(mapping, input_size, output_size))

        if previous is not None:
            motion = matcher.fit(previous, result_features)
            if motion is None:
                motion_failures += 1
            else:
                frame_to_frame.append(motion)
        previous = result_features

    if not input_to_output or len(frame_to_frame) < 2:
        raise ValueError(f"Too few reliable matches to score {output_path}.")
    stability, components = stability_score(frame_to_frame)
    return {
        "frames": frames,
        "cropping": cropping_score(input_to_output),
        "distortion": distortion_score(input_to_output),
        "stability": stability,
        "stability_x": components["x"],
        "stability_y": components["y"],
        "stability_rotation": components["rotation"],
        "unmatched_frame_pairs": pair_failures,
        "unmatched_motion_steps": motion_failures,
    }
