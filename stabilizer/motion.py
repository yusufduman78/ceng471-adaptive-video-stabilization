import cv2
import numpy as np


MIN_TRACKS = 8
REPROJECTION_THRESHOLD = 2.5


def track_correspondences(previous_gray, current_gray):
    """Return forward/backward-consistent LK correspondences."""
    minimum_tracks = MIN_TRACKS
    corners = cv2.goodFeaturesToTrack(previous_gray, 350, 0.01, 8)
    if corners is None or len(corners) < minimum_tracks:
        return None

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, corners, None)
    if tracked is None or status is None:
        return None
    valid = (status.ravel() == 1) & np.isfinite(tracked[:, 0]).all(axis=1)
    previous, current = corners[valid, 0], tracked[valid, 0]
    if len(previous) < minimum_tracks:
        return None

    returned, status, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, current[:, None], None)
    if returned is None or status is None:
        return None
    consistent = (status.ravel() == 1) & (np.linalg.norm(returned[:, 0] - previous, axis=1) <= 1.5)
    if np.count_nonzero(consistent) < minimum_tracks:
        return None

    return previous[consistent], current[consistent]


def fit_similarity(previous, current):
    """Fit the existing robust similarity transform to a pair of point arrays."""
    affine, inliers = cv2.estimateAffinePartial2D(
        previous, current, method=cv2.RANSAC, ransacReprojThreshold=REPROJECTION_THRESHOLD
    )
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return np.eye(3), False
    count = np.count_nonzero(inliers)
    if count < MIN_TRACKS or count < 0.5 * inliers.size or np.linalg.det(affine[:, :2]) <= 0:
        return np.eye(3), False
    return np.vstack([affine, [0, 0, 1]]), True


def estimate_motion(previous_gray, current_gray):
    """Estimate a similarity transform from the previous frame to the current one."""
    matches = track_correspondences(previous_gray, current_gray)
    return fit_similarity(*matches) if matches is not None else (np.eye(3), False)
