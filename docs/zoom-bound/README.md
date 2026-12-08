# Render sharpness and the L1 zoom bound

Issue #26. Code at 2f3bf75, results recorded with that revision in the clean
Python 3.9.6 environment (numpy 2.0.2, OpenCV 4.12.0, SciPy 1.13.1).

## Why this study exists

Two problems were found while watching the demo web app output, after the NUS
results in `docs/nus/` had been opened.

1. **Blurry output.** `warp_and_crop` warped each frame and then resized the
   crop, so every pixel was interpolated twice with bilinear filtering. On
   `nus_regular_2` (first 60 frames, a 1 degree rotation, the 90% crop) the
   Laplacian variance of the output was 129 against 386 for the input. The
   crop is now composed into the warp and sampled once with Lanczos, which
   gives 312. The remaining loss is the roughly 5% enlargement that any crop
   needs. Studies recorded before this change call the renderer with
   `two_pass=True` so their numbers still reproduce.
2. **Zoom loophole in the corner L1 program.** The corner rule only asks that
   the crop corners, read back from the source frame, stay inside it. Zooming
   in also satisfies that rule. On `nus_running_3` the hybrid zoomed in by 8-20%
   for most of the clip to afford shifts of up to 60 px, against a 16 px
   margin. So it cut much more than the 90% crop allows, and the zoom changed
   from frame to frame, which was visible as pumping. The correction's log
   scale is now bounded to +-2% (`L1_MAX_CORRECTION_ZOOM`). Kalman's own
   corrections reach about 2% on the same clip. This is a correction of a
   rule violation, not a tuned setting, but it was made after the NUS results
   had been seen. Treat the NUS rerun below as a re-measurement, not a sealed
   test.

No smoother setting changed. The frozen settings are those of
`docs/hybrid/calibration.json` and `docs/adaptive-kalman/calibration.json`.

## Reproduce

```bash
python scripts/compare_fresh_holdout.py docs/zoom-bound
python scripts/compare_fresh2_holdout.py docs/zoom-bound
python scripts/compare_real_standard_metrics.py docs/zoom-bound/real
python scripts/compare_nus.py docs/zoom-bound/nus
```

## Results

### Synthetic batches (already opened)

`fresh_holdout` and `fresh2_holdout` are unchanged. One value moved in the
sixth decimal. The bound never binds on the synthetic shake, which fits the
crop. The earlier conclusions stand:

- In transitions, the hybrid beats Kalman: 0.128 vs 0.189 px, then 0.163 vs 0.252 px.
- On steady pans, the hybrid loses to Kalman.

### NUS subset (24 clips, re-measured)

Means over the 24 clips. The median jitter ratio is per clip, against the
uncorrected input.

| Method | Stability | Whole-frame jitter | Median jitter ratio | Cropping | Shrunk frames per clip |
|---|---|---|---|---|---|
| Original | 0.115 | 5.95 | 1.000 | 1.000 | 0 |
| Kalman | **0.210** | 5.21 | 0.791 | 0.951 | 95.5 |
| Adaptive Kalman | 0.208 | 5.00 | 0.718 | 0.952 | 68.8 |
| Corner L1 (before) | 0.193 | 4.68 | 0.453 | 0.947 | 0.5 |
| Corner L1 (bounded) | 0.187 | 4.68 | 0.482 | 0.951 | 0.8 |
| Hybrid (before) | 0.211 | 4.58 | 0.398 | 0.939 | 1.1 |
| **Hybrid (bounded)** | 0.198 | **4.64** | **0.465** | 0.950 | 1.0 |

- **Cropping is now equal across methods** (0.950-0.952). The earlier hybrid
  advantage partly came from cropping more.
- **The jitter advantage remains.** The bounded hybrid has the lowest jitter
  on 11 of 24 clips (12 before). Its median ratio is 0.465 against 0.791 for
  Kalman.
- **Running** shrinks the most: 7.74 -> 8.88, against 11.38 for Kalman.
  Regular (0.59) and Zooming (0.68 -> 0.71) are practically unchanged.
- **QuickRotation** improves for L1 (12.33 -> 11.42) but is still worse than
  Kalman (10.40).
- **Stability** now favours the Kalman family: Kalman 0.210, adaptive Kalman
  0.208, hybrid 0.198. Adaptive Kalman has the best stability on 11 clips,
  the hybrid on 3.
- **Reading the two measures together.** Stability measures how much of the
  remaining camera motion is low frequency. Jitter measures the residual
  frame-to-frame shake. The bounded hybrid removes more shake. The Kalman
  family leaves a slightly smoother remaining path.

### Real held-out clips (14)

- Background jitter and attenuation counts of the non-L1 methods are
  identical to `docs/real-standard-metrics/`.
- The L1 means rise from 0.572 to 0.633 (hybrid) and 0.625 (corner L1). The
  change comes from `real_blur_eval` (5.00 -> 5.85), whose 33% tracking
  coverage already made its jitter unreliable.
- On `walk_street`, Kalman (0.343) and the hybrid (0.354) are equal and both
  roughly halve the input's 0.664.
- Cropping rises slightly for the L1 methods (0.984 -> 0.987).
- The stability scores move by up to 0.02 for every method, because the
  rendered pixels changed with the new renderer.

## What this means for the claims

- Claim the hybrid's jitter reduction on genuinely shaky footage: NUS median
  -54%, against -21% for Kalman, at equal cropping.
- Claim its transition gain on the synthetic batches.
- Do not claim the best NUS stability score; the Kalman family leads it
  slightly.
- Keep the stated limitations: steady pans, quick rotation, parallax, and the
  2D motion model.
