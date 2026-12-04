# End-to-end stabilization study

Issue #6 connects the motion correspondence, path smoothing, and geometric studies in PRs #16–#19. Every stabilizer uses the same pyramidal Lucas–Kanade correspondences. Each geometry is fit once from those points, and smoothers using the same geometry share that estimated path. The constant short-window weight was calibrated on four development cases in #12. It is frozen at 0.30, with the other 0.70 assigned to the long window. The centered radii are 0.125 and 0.25 seconds, rounded to frames exactly as in the original CLI.

| Configuration | Geometry | Path smoother |
| --- | --- | --- |
| Original | Identity correction | Original trajectory |
| Fixed | Similarity | Long radius |
| Adaptive | Similarity | Existing motion-dependent blend |
| Constant | Similarity | 30% short and 70% long |
| Affine fixed | Full affine | Long radius in polar coordinates |
| Affine constant | Full affine | 30% short and 70% long in polar coordinates |

Fixed and adaptive preserve the original project references. Constant tests the development-calibrated weight in the complete pipeline. Affine fixed tests the same long smoother with additional geometric freedom. Comparing affine constant with both constant and affine fixed checks whether the two component choices still help when combined. Affine blends translation, unwrapped rotation, and symmetric log stretch.

## Frozen protocol

- Verify wiring on the four development paths in [the smoothing manifest](../data/smoothing_cases.csv). The evaluation uses its 12 held-out cases, two separately reported shear probes from [the geometry manifest](../data/geometric_cases.csv), and the eight [follow-up real clips](../data/followup_real_clips.csv). These datasets were already used by the component studies. The combined run measures their interaction on the frozen inputs.
- For each synthetic case independently estimate and stabilize a clean and a shaken render. Measure the corrected shaken path versus the intended path on a 25-point grid. Measure clean-run distortion versus intent, and shake response as the paired difference between the corrected shaken and corrected clean paths. Report the predetermined transition windows individually. The metrics are in pixels before crop-resize. The same source texture and intended trajectory are used for each pair.
- Measure real background jitter with common independent SIFT tracks and report coverage and signed horizontal displacement. Real footage has no known camera trajectory. Retain the same SIFT regions used by the previous studies. For four crop-sensitivity cases, vary the minimum retained area from 90% to 85%, 95%, and 98%. The selected cases cover deliberate pan with a shake burst, strong shear, street walking, and a low-jitter courtyard walk.
- Record actual area, number of attenuated frames, rejected pair counts, and the 95th-percentile correction stretch ratio. At 90%, the representative renders use the same valid viewport. For the representative real clips, also measure the same jointly visible SIFT tracks in that common output viewport.
- Time three independent decode-to-encode runs with OpenCV parallel regions disabled, on the two representative real cases. Measurements include LK, fitting, smoothing, crop selection, rendering, and encoding. Feature-track evaluation runs outside this timing.

## Reproduce

```sh
python -m pip install -r requirements.txt
python -m pip install matplotlib==3.9.4
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
python scripts/compare_end_to_end.py --split dev --output-dir outputs/end-to-end-dev
python scripts/compare_end_to_end.py --render
```

Preparation requires FFmpeg and verifies the recorded raw source hashes. The run logs whether the normalized files are byte-identical to the inputs of the correspondence study. Encoders on different systems may produce different file bytes.
