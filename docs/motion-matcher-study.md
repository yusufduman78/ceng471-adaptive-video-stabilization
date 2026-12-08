# Motion correspondence comparison

Issue #13 compares two ways to supply point pairs to the same camera-motion model. Shi–Tomasi and pyramidal Lucas–Kanade (LK) find corners in the previous frame, estimate their positions in the next frame, and retain tracks with a backward error of at most 1.5 px. ORB detects keypoints and computes binary descriptors separately in each frame. It caches the features for the next pair, uses Hamming distance, and accepts a pair when the forward best descriptor is within 0.75 of the second-best distance and is also the reverse nearest neighbor. The feature caps are 350 for LK and 900 for ORB. These choices compare two complete correspondence implementations with different candidate filters. [OpenCV Lucas–Kanade](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) · [Rublee et al., ICCV 2011](https://ieeexplore.ieee.org/document/6126544/) · [OpenCV descriptor matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)

Both pipelines use the same RANSAC similarity fit. They require at least eight inliers and half of the candidates at a 2.5 px reprojection tolerance. Rejected pairs contribute an identity step to the estimated trajectory. The fixed moving average has a centered 0.25-second radius. The renderer uses the same attenuation rule to keep at least 90% of the original frame area. The original video has identity corrections.

## Test cases and measures

Five [procedural cases](../stabilizer/matcher_fixtures.py) use the same texture seed, 24 px horizontal pan, and low-amplitude shake at 320 × 240 and 24 fps. Each clip contains 120 frames. The per-pair truth is the transform from the previous frame into the current frame, computed from the known camera poses.

| Case | Change to the ordinary pan |
| --- | --- |
| Ordinary pan | Reference pan with the shared low-amplitude shake. |
| Large jump | Four abrupt, persistent changes in camera position across individual frame pairs, with horizontal increments of 38, −35, −37, and 34 px. |
| Blur | A 17 px horizontal box blur applied to frames 38–80. |
| Low texture | Strong Gaussian blur and contrast reduced to 11% on frames 38–80. |
| Moving foreground | A textured 120 × 144 opaque patch crosses the image. It can occupy 22.5% of the frame and moves independently of the camera. |

- **Pair fit error** is the RMS pixel discrepancy between the estimated and true transforms over a 25-point grid. The full-clip and stress-window errors include identity fallbacks. Common-accepted error uses the same subset for both methods. Stress for the jump case contains the four destination frames. Stress for image-content changes includes transitions into and out of altered frames.
- **Target error** is the pixel discrepancy from the intended camera path after the shared smoother and crop-constrained correction, measured before crop-resize. A correctly estimated jump can still leave target error because the smoother and crop constraints limit the applied correction.
- **Availability** counts pairs offering at least eight candidates. **Inlier ratio** is the median, over available pairs, of inliers divided by that method's own candidates. A high ratio describes agreement under the fitted model. In the foreground case, agreement can come from a moving object.
- **Real background jitter** is the RMS of median SIFT-track acceleration in the recorded regions before crop-resize. All versions of a clip use the same source triples. The [frozen real clips](../data/followup_real_clips.csv) have no known camera trajectory. A lower score means lower measured acceleration in the sampled background regions. It can also reflect altered intentional motion.
- **Motion time** includes grayscale conversion, candidate acquisition, and the common RANSAC fit. We take the median of three serial runs on decoded frames, alternating method order and disabling OpenCV parallel regions. Timing excludes video I/O, smoothing, SIFT evaluation, and warping. The per-method preview uses the same intersection of valid crops for visual comparison. The CSV lists each mode's own retained area. [OpenCV thread control](https://docs.opencv.org/4.x/db/de0/group__core__utils.html)

## Reproduce

```sh
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
python scripts/compare_motion_matchers.py --render walk_street
```

The run records source revision, configuration, and the SHA-256 of each prepared real clip. The measurements include a row for each clip and mode, with additional per-pair evidence for the synthetic stresses.

## Results

The measured implementation is `e7680bd`. The [39 clip/mode rows](matcher-study/measurements.csv), [322 stress-pair rows](matcher-study/stress-pairs.csv), and [run configuration](matcher-study/run.json) provide the full measurements. The eight prepared real clip hashes match the smoothing study. Every clip and mode met the 90% retained-area constraint.

### Known camera motion

| Case | All-pair fit RMS, LK / ORB (px) | Stress fit RMS, LK / ORB (px) | Accepted stress pairs, LK / ORB |
| --- | ---: | ---: | ---: |
| Ordinary pan | 0.040 / 0.178 | — | — |
| Large jump | 0.040 / 0.175 | 0.042 / 0.221 | 4/4 · 4/4 |
| Blur | 0.041 / 0.342 | 0.045 / 0.518 | 44/44 · 42/44 |
| Low texture | 1.244 / 1.251 | 2.045 / 2.045 | 0/44 · 0/44 |
| Moving foreground | 0.090 / 0.521 | 0.114 / 0.671 | 69/69 · 69/69 |

Both implementations estimate all four jumps. LK achieves lower grid error under this textured, translational setup. The jump test uses one procedural texture and four events, so the largest trackable displacement remains unknown. The actual large-jump corrections retain 90.25% of the input area and still have approximately 21.8 px target error. The large frame steps are recovered more accurately than the abrupt camera path can be corrected by the chosen 0.25-second smoother and crop floor.

The two ORB blur rejections occur at blur entry and exit. At entry, ORB offers 67 pairs with 32 RANSAC inliers, which is below the majority threshold. On low texture, neither method obtains enough point pairs for any of the 44 affected transitions. On the moving-foreground case, both fits keep every stress pair. ORB's worst event is frame 51, where a RANSAC fit accepts 328 of 441 candidates but differs from the known camera move by 3.070 px on the grid. Accepted status and consensus alone cannot verify that the transform represents the camera.

### Real footage

| Clip | Original | LK | ORB |
| --- | ---: | ---: | ---: |
| House pan | 0.0855 | 0.0748 | 0.1502 |
| Fence pan | 0.1126 | 0.1054 | 0.1479 |
| Colonnade pan | 0.2515 | 0.2086 | 0.2287 |
| Courtyard walk | 0.0895 | 0.1342 | 0.1105 |
| Street walk | 0.6638 | 0.3493 | 0.4830 |
| Facade parallax | 0.1895 | 0.1827 | 0.2454 |
| Lights parallax | 0.1850 | 0.1496 | 0.2141 |
| Coastal running | 0.1901 | 0.1919 | 0.2086 |

The real score is in px/frame², with 100% SIFT coverage in the selected background regions. Both estimators accepted all real pairs. LK produced lower background jitter than ORB on seven clips. The courtyard walk favors ORB between the two estimators, and the original courtyard clip still scores lowest. The coastal running scene also scores lowest before correction. Intentional motion preservation requires separate evaluation.

On the Apple M5, the median across the eight real clip medians was 3.52 ms/pair for LK and 9.79 ms/pair for ORB. The timings reflect these implementations, including the feature caps and ORB's brute-force matching.

Carry LK into the selective end-to-end comparison in #6. Both methods share a failure under extreme loss of usable texture, and this experiment offers no measured advantage from switching to ORB as a default or as a fallback for that case.
