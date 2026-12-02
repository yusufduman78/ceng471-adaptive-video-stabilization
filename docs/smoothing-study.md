# Controlled smoothing comparison

This is the synthetic part of issue #12 and the three-stage comparison in #6. It fixes the motion estimator and rendering policy while changing the trajectory smoother. PR #11 preserves the initial ten-clip benchmark. Issue #15 tracks the shared real holdout.

## Protocol

- Freeze the case list in [smoothing_cases.csv](../data/smoothing_cases.csv). Four development clips select the constant blend. Twelve separate test cases vary intentional motion, amplitude, frequency, phase, and tone, multi-tone, chirp, or burst patterns. The set includes one zero-shake sanity case. Texture and shake use separate seeds.
- Render a clean and a perturbed video of each identical trajectory and scene at 320 × 240 and 24 fps. Run the same production tracker once per input. All smoothers replay that estimate. The shared crop constraint is tested at 85%, 90%, and 95% retained-area floors.
- Compare seven-frame and thirteen-frame centered averages, a constant blend, and the existing adaptive blend. The guarded constant uses the same fallback where the adaptive rule has insufficient context. Select the constant weight with a 0.05 grid over [0, 1] by mean full-clip target RMS on the four development clips at the 90% floor. Seal that choice before scoring the twelve test cases.
- Apply the actual corrections to known 25-point trajectories before crop-resize. Measure full-clip target error, distortion of the clean motion, and the difference between corrected noisy and clean trajectories. In signed coordinates the last two components sum to target error. Their RMS summaries use separate scales. Also score fixed, truth-defined windows around pan and roll/zoom transitions.

## Results

Evaluation commit `3fd523c` selected a short-window weight of **0.30**. The table macro-averages the full-clip RMS and retained area over the twelve test cases at the 90% floor.

| Method | Target error (px) | Clean-motion distortion (px) | Shake response (px) | Retained area |
| --- | ---: | ---: | ---: | ---: |
| Original | 3.327 | 0.000 | 3.327 | 100.00% |
| Short fixed | 0.875 | 0.037 | 0.873 | 93.18% |
| Long fixed | 0.414 | 0.093 | 0.396 | 92.05% |
| Constant blend | 0.367 | 0.076 | 0.349 | 92.45% |
| Constant with the adaptive fallback | 0.371 | 0.078 | 0.352 | 92.45% |
| Adaptive blend | 0.499 | 0.069 | 0.483 | 92.83% |

The adaptive rule had slightly lower clean-motion distortion than either constant blend. The constant blend reduced noise response more and had lower overall target error. On the nine cases where adaptive and constant retained exactly the same image area, the mean target errors were 0.242 px and 0.228 px, respectively. The constant blend also had lower mean target error at the 85% and 95% floors. [Summary plot](smoothing/summary.png)

On the stationary 1.8 Hz shake case, the adaptive rule assigned the short window about 60% weight on supported frames, even though the intended trajectory was stationary. It left 1.354 px target error compared with 0.833 px for the constant blend and 0.478 px for the long fixed window. A post hoc one-factor replay can vary the frequency in that row while preserving the texture, noise phase, amplitude, and motion. At 5.0 Hz the same rule assigned about 17% short-window weight. The slower periodic motion can resemble a local velocity transition to the current decision rule. Treat this as a diagnostic example of a known failure mode.

The twelve cases use controlled, repeatable textures and prescribed motion. Generalization to real footage remains a separate evaluation under #15. Report the individual outcomes alongside the means. The original method remains suitable for comparison as a clearly defined heuristic.

## Reproduce

```sh
python scripts/compare_smoothing.py --cases data/smoothing_cases.csv --output-dir outputs/smoothing-study
python -m pip install matplotlib==3.9.4
python scripts/plot_smoothing_study.py outputs/smoothing-study/measurements.csv outputs/smoothing-study/summary.png
```

The run writes both input MP4s per case, all clip and event [measurements](smoothing/measurements.csv), and [settings and calibration scores](smoothing/run.json). Fresh real clips and common background measurements will be handled in the shared follow-up.
