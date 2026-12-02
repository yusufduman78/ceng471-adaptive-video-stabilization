# Geometric model comparison

Issue #14 compares the geometry allowed in the frame correction. The experiment holds point acquisition, the smoothing duration, and the crop policy fixed. Each frame pair yields one cached set of pyramidal Lucas–Kanade correspondences for all three fits.

| Model | Degrees of freedom | Fitting |
| --- | ---: | --- |
| Translation only | 2 | Score each measured displacement as a one-point hypothesis, then average its inliers. |
| Similarity | 4 | Robust OpenCV partial affine fitting. Translation, rotation, and uniform scale. |
| Full affine | 6 | Robust OpenCV affine fitting. Translation with a general orientation-preserving linear part, including shear and unequal scaling. |

All fits use a 2.5 px reprojection tolerance and require at least eight inliers and half of the matched points. A rejected step contributes identity to the path and is counted. Full affine also rejects reflections, tiny singular values, and fits with singular-value ratio above 10. Its path smoother factors the linear part into a rotation and symmetric positive-definite stretch. It averages translation, unwrapped angle, and the entries of log stretch with the same centered 0.25-second radius used for the other models. Crop attenuation scales these coordinates toward identity, retaining shear while keeping a positive determinant. The same inverse-corner crop check is then applied. [OpenCV fitting documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [Polar decomposition reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.polar.html)

## Evidence

- Eight [synthetic cases](../data/geometric_cases.csv) use a known pan with one isolated perturbation. Each group has two textures and different perturbation signals. The fit error compares the measured frame step with the known consecutive-frame transform on a 25-point grid. Target error compares the actually applied correction with the intended path on that grid. Whole-clip numbers include rejected frames with their fallback. The CSV also reports fit error on the intersection of accepted frame pairs.
- Eight [real scenes](../data/followup_real_clips.csv) use independent SIFT background matches for jitter. This score describes the shared regions and coverage. Depth-dependent motion and changes elsewhere in the image can give different results.
- All modes share a 90% retained-area floor, and the CSV reports actual retained area and attenuated frames. The 95th percentile singular-value ratio measures anisotropy of the applied correction. A value of one preserves equal stretch in all directions. Side-by-side renders use the intersection of the valid centered crops, with the same display crop for all panels.
- Timing is the median of three serial runs. The fit measurement starts after matching. The warp and resize measurement uses decoded frames and excludes video I/O. These timings describe the particular fitting implementations and local environment.

## Reproduce

```sh
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
python scripts/compare_geometric_models.py --render shear_b --render parallax_facade
```

The output includes one row per clip and mode, run metadata, and optional matched-crop MP4s.

## Results

The measured implementation is `bafdd2d`. The tables summarize the [64 clip/model rows](geometric-study/measurements.csv) with the [recorded configuration](geometric-study/run.json).

### Known synthetic motion

These are mean target RMS errors in pixels over the two clips per group, measured before crop-resize.

| Added perturbation | Original | Translation | Similarity | Full affine |
| --- | ---: | ---: | ---: | ---: |
| Shift | 4.791 | 0.305 | 0.306 | 0.306 |
| Roll | 2.387 | 2.479 | 0.312 | 0.311 |
| Zoom | 2.554 | 2.579 | 0.247 | 0.247 |
| Shear | 3.199 | 3.268 | 3.216 | 0.590 |

Translation is sufficient for the modeled shift case. Centered roll and uniform zoom leave the image center effectively in place but move other pixels, which explains why shift-only compensation has little effect on the grid. Full affine estimates the shear cases with mean frame-pair error of 0.027 px compared with 4.053 px for similarity. Its shear outputs retain 90.60% on average compared with 92.79% for similarity. The common display crop in the shear preview makes the visual comparison use the same viewport. The shared floor limits the affine shear correction on 56 frames over the two cases.

### Real footage

These are independently tracked background jitter values in px/frame².

| Clip | Original | Translation | Similarity | Full affine |
| --- | ---: | ---: | ---: | ---: |
| House pan | 0.0855 | 0.0744 | 0.0748 | 0.0739 |
| Fence pan | 0.1126 | 0.1063 | 0.1054 | 0.1049 |
| Colonnade pan | 0.2515 | 0.2175 | 0.2086 | 0.2073 |
| Courtyard walk | 0.0895 | 0.1436 | 0.1342 | 0.1243 |
| Street walk | 0.6638 | 0.4267 | 0.3493 | 0.3351 |
| Facade parallax | 0.1895 | 0.1827 | 0.1827 | 0.1836 |
| Lights parallax | 0.1850 | 0.1543 | 0.1496 | 0.1472 |
| Coastal running | 0.1901 | 0.1765 | 0.1919 | 0.1889 |

Affine gives the lowest measured jitter among the three fits on six clips, often by a small margin. The clipped courtyard scene still favors the uncorrected original. Translation performs strongly on the coastal run and essentially ties similarity on the facade parallax. Since all three models apply one transform to an entire frame, fitting the observed tracks more closely can still leave residual motion at other depths. Full affine also permits shape change, with the 95th percentile stretch ratio reaching 1.0106 on the courtyard scene. Report the score together with area and shape, particularly across different depths.

Fit-only medians across the eight real clip medians on the Apple M5 were 0.872 ms/pair for exhaustive translation consensus, 0.029 ms for OpenCV similarity, and 0.054 ms for OpenCV affine. Warp-resize medians were about 0.85 ms/frame across models. The exhaustive translation search and the OpenCV implementations use different algorithms, so these timings describe the implementations used here. The matched geometry and the runtime results inform the end-to-end selection in #6.
