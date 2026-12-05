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

Preparation requires FFmpeg and checks the normalized geometry, frame rate, and decoded frame count. Follow-up inputs also carry the manifest's raw source hashes. The runner accepts prepared bytes from the measured split or preparation metadata that binds a new encoding to its source, trim, and output hash. It records whether the prepared bytes match the correspondence study. Encoders on different systems may produce different file bytes.

## Results

The measured revision is `02e038d`. The [run metadata](end-to-end/run.json) links the generated videos and definitions to their hashes. All eight real input files match PR #19 byte for byte. The development prototype ran four cases before the held-out run. The [measurements](end-to-end/measurements.csv) contain 204 clip/configuration/floor rows. The [transition table](end-to-end/transitions.csv) contains 204 configuration/window rows. At the primary 90% floor the minimum observed area was 90.25%.

### Known motion

The table gives arithmetic means of per-clip RMS error in pixels at the 90% floor. The 12 regular cases and two deliberate shear probes have separate averages.

| Configuration | Regular target | Clean intent distortion | Shake response | Shear target |
| --- | ---: | ---: | ---: | ---: |
| Original | 3.327 | 0.000 | 3.327 | 3.199 |
| Fixed | 0.414 | 0.093 | 0.396 | 3.216 |
| Adaptive | 0.499 | 0.069 | 0.483 | 3.204 |
| Constant | 0.367 | 0.076 | 0.349 | 3.195 |
| Affine fixed | 0.415 | 0.093 | 0.396 | 0.590 |
| Affine constant | 0.367 | 0.076 | 0.349 | 0.492 |

Adaptive had lower target error than fixed on nine of 12 cases. Two slow-shake cases reversed the mean. The stationary slow case rose from 0.478 to 1.354 px and the slow roll/zoom from 0.920 to 1.696 px. Both fixed and adaptive fit the same camera path and applied full corrections on the stationary case, isolating the effect of the smoother there. The constant blend beat each of the two reference smoothers on ten of 12 cases and had the lowest regular mean by a narrow margin over affine constant.

Across the 18 regular transition windows, fixed, adaptive, and constant had mean target errors of 0.467, 0.486, and 0.377 px. Their corresponding clean-run distortion means were 0.204, 0.139, and 0.165 px. At the abrupt-burst pan start and stop, adaptive reduced target error from 0.422 and 0.410 px to 0.353 and 0.353 px. This reflects a useful trade-off. Its short-window weighting can preserve more of an intentional transition while passing more slow shake in other clips. The paired shake response includes any changes in estimation and crop attenuation caused by adding shake. Its RMS and the clean distortion RMS quantify different effects and are reported individually.

Shear moves different parts of the image by different amounts along one axis. Similarity has no shear component, while both affine modes recover much of this motion. Affine constant improved the two-probe mean from 0.590 to 0.492 px relative to affine fixed, with 90.25% mean retained area compared with 90.60%. On the regular cases, the two geometries gave very similar error for a given smoother. [Shear probe at equal display area](end-to-end/shear-frames.png)

### Real video and matched viewport

| Configuration | Mean background jitter (px/frame²) | Mean actual area |
| --- | ---: | ---: |
| Original | 0.2210 | 100.00% |
| Fixed | 0.1746 | 97.06% |
| Adaptive | 0.1808 | 97.21% |
| Constant | 0.1748 | 97.48% |
| Affine fixed | 0.1706 | 96.79% |
| Affine constant | 0.1710 | 97.29% |

Fixed and constant are close in mean measured jitter. Constant gives lower jitter than adaptive on six of eight clips and lower jitter than fixed on three of eight. Affine fixed gives lower jitter than fixed in seven of eight. These differences are small on several scenes. The 95th-percentile stretch ratio of the applied correction reaches 1.0106 on the courtyard clip. Report it alongside the jitter score because affine can change image shape. The signed horizontal displacement in the CSV sums median SIFT-track motion on covered frames and serves as a background motion proxy.

At equal display area on the street walk (95.64%), the reprojected, jointly visible SIFT tracks give post-resize jitter of 0.679 for the original, 0.357 for fixed, and 0.383 for adaptive. On the courtyard walk (96.64% matched display area), the original scores 0.091, and the five stabilized versions range from 0.125 to 0.136. Common track coverage is 100% for these matched-viewport checks and for the pre-resize measures on all eight real clips. The courtyard result shows that a global correction can increase measured background acceleration even when the frames have ample usable tracks and the primary crop floor permits the full correction. The two selected frame sheets show the identical viewport used for all methods. [Street walk](end-to-end/street-frames.png) · [Courtyard walk](end-to-end/courtyard-frames.png)

### Crop sensitivity and timing

![Crop sensitivity from 85% to 98% retained image area](end-to-end/crop-sensitivity.png)

The horizontal axis is the minimum permitted area and the vertical axis is residual error or jitter. Each dotted line is the original clip. The street walk has enough crop headroom for the same corrections at 85%, 90%, and 95%. For the fixed version, raising the floor to 98% attenuates 68 frames and raises its background jitter from 0.349 to 0.491 px/frame². In the synthetic abrupt-burst clip, constant goes from 0.164 px target error at 90% to 1.913 px at 98%. On the strong shear probe, affine constant goes from 0.815 px at 90% to 3.343 px at 98%. These changes follow from the cap on correction strength when the requested viewport grows.

The five pipeline configurations give decode-to-encode medians between 5.43 and 5.52 ms/frame on the two 640 × 360 real videos on an Apple M5. The comparison runner performs one decode pass for fitting and a second for rendering, with MP4V encoding. Its [timing table](end-to-end/timings.csv) records the three individual runs for every clip/configuration. The small timing differences are specific to this workload.

The report and demo can use similarity with the 30/70 constant blend as a balanced candidate. It reduces regular synthetic target error compared with the original fixed reference, and its mean real jitter is almost identical. Keep the fixed and adaptive references visible for the slow-shake and intentional-transition trade-off. Full affine is a useful shear-focused alternative with a measurable crop and shape trade-off.
