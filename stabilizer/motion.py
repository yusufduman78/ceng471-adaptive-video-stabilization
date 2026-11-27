import cv2
import numpy as np


def estimate_motion(previous_gray, current_gray):
    """Estimate a similarity transform from the previous frame to the current one."""
    minimum_tracks = 8
    identity = np.eye(3)
    corners = cv2.goodFeaturesToTrack(previous_gray, 350, 0.01, 8)
    if corners is None or len(corners) < minimum_tracks:
        return identity, False

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, current_gray, corners, None)
    if tracked is None or status is None:
        return identity, False
    valid = (status.ravel() == 1) & np.isfinite(tracked[:, 0]).all(axis=1)
    previous, current = corners[valid, 0], tracked[valid, 0]
    if len(previous) < minimum_tracks:
        return identity, False

    returned, status, _ = cv2.calcOpticalFlowPyrLK(current_gray, previous_gray, current[:, None], None)
    if returned is None or status is None:
        return identity, False
    consistent = (status.ravel() == 1) & (np.linalg.norm(returned[:, 0] - previous, axis=1) <= 1.5)
    if np.count_nonzero(consistent) < minimum_tracks:
        return identity, False

    affine, inliers = cv2.estimateAffinePartial2D(
        previous[consistent], current[consistent], method=cv2.RANSAC, ransacReprojThreshold=2.5
    )
    if affine is None or inliers is None or not np.isfinite(affine).all():
        return identity, False
    count = np.count_nonzero(inliers)
    if count < minimum_tracks or count < 0.5 * inliers.size or np.linalg.det(affine[:, :2]) <= 0:
        return identity, False
    return np.vstack([affine, [0, 0, 1]]), True
