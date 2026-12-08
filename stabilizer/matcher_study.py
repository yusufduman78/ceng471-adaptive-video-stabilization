"""Measure two correspondence methods with a shared camera-motion fit."""
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from stabilizer.geometric_study import frame_correspondences
from stabilizer.motion import fit_similarity_with_support
from stabilizer.orb_motion import orb_correspondences


MATCHERS = {"lk": frame_correspondences, "orb": orb_correspondences}
TIMING_REPEATS = 3


def measure_matchers(frames):
    """Return fit diagnostics and a median end-to-end motion-estimation time."""
    timings = {mode: [] for mode in MATCHERS}
    results = {}
    modes = tuple(MATCHERS)
    for repeat in range(TIMING_REPEATS):
        order = modes if repeat % 2 == 0 else modes[::-1]
        for mode in order:
            cv2.setRNGSeed(471)
            start = perf_counter()
            pairs = MATCHERS[mode](frames)
            fits = [fit_similarity_with_support(*pair) if pair is not None else (np.eye(3), False, 0)
                    for pair in pairs]
            timings[mode].append((perf_counter() - start) * 1_000 / len(pairs))
            results[mode] = dict(
                steps=np.stack([item[0] for item in fits]),
                accepted=np.array([item[1] for item in fits]),
                inliers=np.array([item[2] for item in fits]),
                candidates=np.array([len(pair[0]) if pair is not None else 0 for pair in pairs]),
            )
    for mode, values in results.items():
        values["motion_ms_per_pair"] = median(timings[mode])
    return results
