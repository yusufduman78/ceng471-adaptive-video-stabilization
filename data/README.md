# Development data

The first fixture is a generated 320 × 240 MP4 at 24 fps. It uses a procedural scene with seed 471 and no external media. The intended horizontal image motion starts after the first quarter of the clip and stops at the third quarter. The input adds sinusoidal displacement on both axes. The adjacent JSON stores the intended and noisy first-to-frame transforms in pixel coordinates.

Generate the development fixture with `python generate_fixture.py outputs/synthetic-pan.mp4`. The default clip has 96 frames. Use a separate seed and motion configuration for final synthetic measurements after the settings are frozen. Real clips and the held-out manifest are tracked in issue #3.
