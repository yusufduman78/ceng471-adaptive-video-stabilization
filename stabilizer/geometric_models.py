"""Geometry fits for comparing models on the same point correspondences."""
import cv2
import numpy as np

from stabilizer.motion import MIN_TRACKS, REPROJECTION_THRESHOLD, fit_similarity


def fit_translation(previous, current):
    """Exhaustively score one-match displacement hypotheses, then refine inliers."""
    shifts = current.astype(np.float64) - previous
    if len(shifts) < MIN_TRACKS:
        return np.eye(3), False
    distances = shifts[:, None] - shifts
    squared = np.einsum("ijk,ijk->ij", distances, distances)
    threshold = REPROJECTION_THRESHOLD ** 2
    consensus = squared <= threshold
    counts = consensus.sum(axis=1)
    best = int(counts.argmax())
    inliers = consensus[best]
    translation = shifts[inliers].mean(axis=0)
    residuals = shifts - translation
    count = np.count_nonzero(np.einsum("ij,ij->i", residuals, residuals) <= threshold)
    if count < MIN_TRACKS or count < 0.5 * len(shifts):
        return np.eye(3), False
    transform = np.eye(3)
    transform[:2, 2] = translation
    return transform, True


def fit_affine(previous, current):
    """Fit a full affine and reject flips and poorly conditioned estimates."""
    if len(previous) < MIN_TRACKS:
        return np.eye(3), False
    affine, inliers = cv2.estimateAffine2D(
        previous, current, method=cv2.RANSAC, ransacReprojThreshold=REPROJECTION_THRESHOLD
    )
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return np.eye(3), False
    count = np.count_nonzero(inliers)
    linear = affine[:, :2]
    if count < MIN_TRACKS or count < 0.5 * inliers.size or np.linalg.det(linear) <= 0:
        return np.eye(3), False
    singular = np.linalg.svd(linear, compute_uv=False)
    if singular[-1] < 1e-6 or singular[0] / singular[-1] > 10:
        return np.eye(3), False
    return np.vstack([affine, [0, 0, 1]]), True


FITTERS = {"translation": fit_translation, "similarity": fit_similarity, "affine": fit_affine}
