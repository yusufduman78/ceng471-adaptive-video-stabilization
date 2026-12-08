"""Acquire adjacent-frame ORB correspondences before fitting the shared model."""

import cv2
import numpy as np


ORB_FEATURES = 900
ORB_RATIO = 0.75


def _match_pair(previous, current, matcher):
    previous_points, previous_descriptors = previous
    current_points, current_descriptors = current
    if previous_descriptors is None or current_descriptors is None or len(current_descriptors) < 2:
        return None

    forward = matcher.knnMatch(previous_descriptors, current_descriptors, k=2)
    reverse_best = {
        match.queryIdx: match.trainIdx
        for match in matcher.match(current_descriptors, previous_descriptors)
    }
    accepted = [
        best
        for best, second in forward
        if best.distance < ORB_RATIO * second.distance
        and reverse_best.get(best.trainIdx) == best.queryIdx
    ]
    if not accepted:
        return None

    # Retain sparse matches for diagnostics. The shared fitter applies MIN_TRACKS.
    before = np.asarray([previous_points[match.queryIdx].pt for match in accepted], dtype=np.float32)
    after = np.asarray([current_points[match.trainIdx].pt for match in accepted], dtype=np.float32)
    return before, after


def orb_correspondences(frames):
    """Return one ORB point pair or None per adjacent pair of BGR frames."""
    detector = cv2.ORB_create(nfeatures=ORB_FEATURES, WTA_K=2)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    previous = None
    pairs = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current = detector.detectAndCompute(gray, None)
        if previous is not None:
            pairs.append(_match_pair(previous, current, matcher))
        previous = current
    return pairs
