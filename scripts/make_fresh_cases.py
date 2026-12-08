"""Write data/fresh_cases.csv: 15 extra development cases and 20 fresh held-out cases.

The original 12 held-out cases in data/smoothing_cases.csv were already used to
evaluate the classic smoothers and the first L1 version. Methods developed after
that look are calibrated on the original 4 plus these 15 development cases and
tested once on the 20 fresh held-out cases. New seeds (2600-2619 and 2700-2719)
make the clips independent of the earlier ones.

A second sealed batch (seeds 2800-2819), data/fresh2_cases.csv, tests methods
designed after the first fresh batch was opened. It repeats the same 15
development cases so the file is self-contained.

Usage: python scripts/make_fresh_cases.py data/fresh_cases.csv
       python scripts/make_fresh_cases.py data/fresh2_cases.csv --second-batch
"""
import csv
import sys

import numpy as np

MOTIONS = ["stationary", "steady_pan", "abrupt_pan", "gradual_pan", "roll_zoom"]
PATTERNS = ["tone", "mixed", "burst", "chirp"]


def make(prefix, split, count, rng_seed, base_seed):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for index in range(count):
        motion = MOTIONS[index % 5]
        rows.append({
            "clip_id": f"{prefix}_{index:02d}_{motion}", "split": split, "motion": motion,
            "texture_seed": base_seed + index, "shake_seed": base_seed + 1000 + index,
            "frequency_hz": round(float(rng.uniform(1.5, 8.0)), 1),
            "amplitude_px": round(float(rng.uniform(2.5, 7.5)), 1),
            "pattern": PATTERNS[(index // 5 + index) % 4],
        })
    return rows


if __name__ == "__main__":
    development = make("dev2", "dev", 15, 4711, 2600)
    if "--second-batch" in sys.argv[2:]:
        rows = development + make("fresh2", "held_out", 20, 4713, 2800)
    else:
        rows = development + make("fresh", "held_out", 20, 4712, 2700)
    with open(sys.argv[1], "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
