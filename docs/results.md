# Held-out video stabilization evaluation

The evaluation compares the original input, fixed-window smoothing, and adaptive smoothing on the same frozen ten-clip split. Reproduce it from the repository root with the environment described in the README. The evaluation requires FFmpeg and Matplotlib in addition to the stabilization dependencies.

```sh
python -m pip install matplotlib==3.9.4
python scripts/prepare_dataset.py --manifest data/clips.csv --split held_out
python evaluate.py --manifest data/clips.csv --output-dir outputs/evaluation
```

## Measurements

- **Synthetic trajectory error (px).** Apply the correction actually used after crop-budget attenuation to the known noisy transform. Compare the resulting coordinates of a 5 × 5 grid with the intended transform and take their RMS distance. The grid covers 15–85% of each image dimension. Measure the full clip and a 0.25-second window on each side of detected changes in intended velocity. A zero-shake fixture with an identity correction has zero error.
- **Real-video jitter (px/frame²).** Use independent SIFT keypoints in the prepared input. The [normalized regions](../data/background_regions.json) were selected by inspecting original footage for stationary structures. The train clip uses the right edge and the bottom fence to avoid the passing train as much as possible. Chain consecutive matches with a 0.75 nearest-neighbor ratio test and a mutual match check. For at least eight distinct locations visible in all three consecutive frames, transform the same points using each mode's corrections and measure the median of their acceleration magnitudes. Report the RMS of those per-frame medians. Tracking coverage gives the fraction of eligible center frames with eight or more locations. The cumulative horizontal shift in the plots sums median central-difference displacement over those same frames. [OpenCV SIFT and matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)
- **Crop and timing.** Both modes use a 90% minimum retained image area and the settings documented in [adaptive smoothing](adaptive-smoothing.md). Record actual retained area and how many proposed corrections were attenuated. Run each stabilizer three times per clip sequentially, alternating run order. Report median elapsed milliseconds per frame. The timed interval includes decode, estimation, smoothing, warping, and writing the stabilized MP4. Plotting, independent tracking, diagnostics, and side-by-side encoding run outside those intervals.

The motion metrics use image coordinates before crop and resize. This keeps the measurement scale common even if the two modes retain different areas. SIFT tracks provide a motion proxy on real footage. Differences in parallax, blur, foreground contamination, and which structures remain visible affect the metric. Use the coverage and the output clips to interpret those cases.


## Recorded results

This run used evaluation commit `dda4b84` on an Apple M5 with macOS 27.2.1, Python 3.9.6, NumPy 2.0.2, and OpenCV 4.12.0. The runner requests one OpenCV thread. The macOS GCD build still reports 10 through `getNumThreads()`. Both methods ran under the same configuration. The median of the ten per-clip runtime medians was 4.24 ms/frame for each. Timings apply to this environment.

### Synthetic grid RMS

| Scenario | Original (px) | Fixed (px) | Adaptive (px) | Retained area, both |
| --- | ---: | ---: | ---: | ---: |
| Stationary shake | 4.791 | 0.799 | 0.749 | 90.25% |
| Steady pan | 4.135 | 0.587 | 0.538 | 90.25% |
| Alternating pan speed | 3.565 | 0.579 | 0.536 | 91.24% |
| Pan start/stop | 4.742 | 0.662 | 0.619 | 90.94% |

Adaptive smoothing had lower RMS on all four fixtures at equal actual retained area. In the pan-start window, fixed and adaptive measured 0.515 and 0.438 px. In the pan-stop window they measured 0.527 and 0.454 px. At all three alternating-speed transitions, adaptive RMS was approximately 0.38–0.39 px and fixed RMS was 0.48 px. At the end of the pan-start/stop clip, both methods show a shared error spike from centered filtering with padded endpoint samples. [Synthetic pan figure](evaluation/synthetic-pan.png)

### Real background jitter

| Scenario | Original (px/frame²) | Fixed (px/frame²) | Adaptive (px/frame²) | Tracking coverage | Retained area, fixed / adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary handheld | 0.0205 | 0.0275 | 0.0274 | 100% | 98.98% / 98.98% |
| Deliberate pan | 0.3718 | 0.5679 | 0.5719 | 100% | 90.25% / 90.25% |
| Walking | 0.2246 | 0.2003 | 0.2039 | 100% | 98.08% / 98.08% |
| Parallax | 0.2609 | 0.7900 | 0.7962 | 100% | 94.64% / 95.64% |
| Motion blur | 7.9587 | 7.2207 | 7.1513 | 32.59% | 90.25% / 90.25% |
| Moving foreground | 0.2154 | 0.1241 | 0.1238 | 100% | 97.81% / 98.39% |

Both stabilizers helped on walking footage and on the stationary parts of the train scene tracked outside the passing train. Walking slightly favored the fixed method. The train scene had nearly equal jitter and the adaptive run retained more area. The deliberate pan preserved the broad horizontal sweep in both outputs. Its cumulative background displacement on the measured frames was +318 px in the input and about +298 px after either method. The jitter trace increased near the end of the pan.

Parallax was the clearest failure. Both corrections tripled the measured acceleration proxy on the selected structures even though coverage was high. A single global similarity fits one compromise motion when near and far objects move differently. The blur result covers about a third of the eligible frames, so the lower score only describes the measurable portions. The crop constraint reduced corrections on 184 frames in fixed mode and 187 in adaptive mode on that clip. [Real parallax figure](evaluation/real-parallax.png)

The full [per-clip CSV](evaluation/results.csv), [transition CSV](evaluation/transitions.csv), and [run metadata](evaluation/run.json) contain the individual measurements, settings, and input fingerprints. The evaluation command also writes each clip's separate trajectory or coverage plot, an attributed three-way frame comparison, and both stabilized MP4s.
