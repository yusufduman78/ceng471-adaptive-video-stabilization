"""Known 2-D global paths for the direction-persistence prototype."""
import numpy as np

WIDTH, HEIGHT = 320, 240
FREQUENCIES = {
    "dev": (0.0, 0.8, 1.8, 2.5, 3.5),
    "held_out": (0.0, 1.1, 1.55, 2.15, 3.1),
}
SCENARIOS = ("stationary", "pan", "roundtrip")


def cases(split):
    """Five paired perturbation profiles across each of three intended motions."""
    frequencies = FREQUENCIES[split]
    base = 5800 if split == "dev" else 6800
    angles = (0, 40, 100, -25, -125) if split == "dev" else (20, 65, 155, -55, -100)
    for index, frequency in enumerate(frequencies):
        for scenario in SCENARIOS:
            yield dict(
                clip_id=f"{split}_{scenario}_{index}", scenario=scenario, split=split,
                fps=24 if index % 2 == 0 else 30, frequency_hz=frequency,
                seed=base + index, direction_rad=float(np.deg2rad(angles[index])),
            )


def _translations(xy):
    matrices = np.repeat(np.eye(3)[None], len(xy), axis=0)
    matrices[:, :2, 2] = xy
    return matrices


def paths(case):
    """Return intended, shaken absolute paths and inclusive named frame windows."""
    fps = case["fps"]
    frame = np.arange(4 * fps + 1)
    start, stop, back, end = (round(fps * t) for t in (0.75, 1.75, 2.25, 3.25))
    axis = np.array([np.cos(case["direction_rad"]), np.sin(case["direction_rad"])])
    perpendicular = np.array([-axis[1], axis[0]])
    scenario = case["scenario"]
    distance = np.zeros(len(frame))
    windows = []
    changes = []
    if scenario in ("pan", "roundtrip"):
        distance += 28 * np.clip((frame - start) / (stop - start), 0, 1)
        windows.extend([("pan", start, stop), ("dwell", stop, back)])
        changes.extend([("pan_start", start), ("pan_stop", stop)])
        if scenario == "roundtrip":
            distance -= 28 * np.clip((frame - back) / (end - back), 0, 1)
            windows.append(("return", back, end))
            changes.extend([("return_start", back), ("return_stop", end)])
    elif scenario == "stationary":
        windows.append(("stationary", 0, int(frame[-1])))
    else:
        raise ValueError(f"Unknown motion {scenario}")
    radius = round(0.125 * fps)
    windows.extend((name, center - radius, center + radius) for name, center in changes)

    intended = distance[:, None] * axis
    noisy = intended.copy()
    frequency = case["frequency_hz"]
    if frequency:
        seconds = frame / fps
        phase = np.random.default_rng(case["seed"]).uniform(0, 2 * np.pi, 2)
        taper = np.clip(np.minimum(seconds, seconds[-1] - seconds) / .25, 0, 1)
        along = 4 * np.sin(2 * np.pi * frequency * seconds + phase[0])
        across = 1.5 * np.sin(2 * np.pi * frequency * seconds + phase[1])
        noisy += taper[:, None] * (along[:, None] * axis + across[:, None] * perpendicular)
    return _translations(intended), _translations(noisy), windows
