# Comparisons added for the classroom presentation

These are exploratory comparisons of the final, frozen Kalman → L1 stabilizer. The application checkout used to prepare the slides is `626f8dbefc5376e52edc1222089068f97d9bea98`. The comparisons supplement the [24-clip NUS evaluation and sealed synthetic tests](../zoom-bound/README.md). They use separate samples and an additional metric implementation.

## Eight prepared clips: classical methods

On six prepared NUS clips and two Shakiness-QuAD walking clips, the same input was processed by FFmpeg's default `deshake`, Kalman (RTS), and the hybrid. NUS inputs use their first 300 frames or fewer, while each walking excerpt has 180 frames. Inputs are 640 × 360. The unprocessed control was re-encoded as described in the replay script.

| Method | Jitter left, median ↓ | Stability, mean ↑ | Cropping, mean ↑ | Distortion, mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| Input | 100.0% | 0.734 | 1.000 | 0.999 |
| FFmpeg deshake | 99.4% | 0.712 | 1.000 | 0.997 |
| Kalman (RTS) | 59.5% | 0.810 | 0.958 | 0.999 |
| Kalman → L1 | 32.7% | 0.780 | 0.958 | 0.999 |

The hybrid reduced more abrupt frame-to-frame motion. Kalman placed more trajectory energy in the low frequencies. The metrics capture different properties. FFmpeg's default mirror edge handling can preserve output dimensions while reflecting border pixels. Its cropping score measures apparent zoom, so it does not assess border quality. [FFmpeg filter documentation](https://ffmpeg.org/ffmpeg-filters.html#deshake)

[Per-clip CSV](classical-measurements.csv) · [summary JSON](classical-summary.json)

## Four author-published NUS examples: FuSta

The [FuSta project site](https://alex04072000.github.io/FuSta/) publishes an input and an output side by side as one 1290 × 360 MP4. Each panel is 640 × 360 and the middle gutter is 10 px. The replay splits both panels, processes the input through Kalman → L1, and scores the input, FuSta output, and hybrid output with the same code. The prerecorded output requires no FuSta execution, model weights, or GPU for this comparison. Original source URLs, frame counts, sample rates, and hashes are in [inputs.csv](inputs.csv).

| Method | Jitter left, median ↓ | Stability, mean ↑ | Cropping, mean ↑ | Distortion, mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| Input | 100.0% | 0.833 | 1.000 | 1.000 |
| FuSta (author output) | 37.8% | 0.897 | 0.992 | 0.955 |
| Kalman → L1 | 54.9% | 0.862 | 0.948 | 0.998 |

| Clip | FuSta jitter left ↓ | Hybrid jitter left ↓ |
| --- | ---: | ---: |
| Crowd_21 | 50.5% | 66.8% |
| Running_2 | 25.1% | 56.5% |
| Regular_18 | 16.9% | 26.4% |
| Zooming_9 | 73.6% | 53.4% |

FuSta left less jitter on three clips and retained more picture on average. The hybrid scored higher on estimated shape preservation and left less jitter on Zooming_9. Its recorded CPU stabilization took 4.13–6.09 seconds per clip (mean 4.78) while four clips were processed concurrently. FuSta runtime was not measured. The four author-selected demos, web encoding and differing clip frame rates limit generalization. Normalizing jitter to the input of each clip makes the percentages interpretable at each clip's frame rate.

[Per-clip CSV](fusta-measurements.csv) · [summary JSON](fusta-summary.json)

## Which score is which?

- **Jitter left** is the median across clips of output jitter divided by that clip's input control jitter. Each jitter is the RMS of the first difference of consecutive inter-frame translation vectors estimated from output homographies (px/frame²). This proxy can react to tracking failures, moving objects, and perspective changes.
- The table's **paper-style** columns come from the study's SIFT/homography implementation inspired by the [DIFRINT reference](https://github.com/jinsc37/DIFRINT/blob/8c9ff9b3465a89658e6b046c767e776615ec4ab2/metrics.py), with its own matching, missing-fit, and score aggregation choices. The implementation averages capped inverse scale for cropping, takes the worst valid homography eigenvalue ratio for distortion, and averages the first five non-DC bins' energy fractions for accumulated translation magnitude and rotation. A failed temporal fit is substituted with the identity. A failed input-to-output fit contributes no cropping or distortion sample.
- CSV columns prefixed `project_` come from the project's affine evaluator. The 24-clip NUS study also uses a different feature-track jitter measure. The slide's published literature scores (Grundmann 0.82, FuSta 0.86, RStab 0.94, LightStab 0.90) come from [Table 2 of Liu et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_No_Labels_No_Look-Ahead_Unsupervised_Online_Video_Stabilization_with_Classical_CVPR_2026_paper.pdf). That published benchmark table provides context for the local comparisons.

## Replay

From the repository root with the [project Python and FFmpeg setup](../../README.md#quick-start):

1. For the classical comparison, place the archive linked by [NNDVS](https://github.com/liuzhen03/NNDVS) at `data/raw/nus/NUS_dataset.zip` and run `python scripts/prepare_nus.py --manifest outputs/nus-prepared.csv`. The walking inputs come from [Shakiness-QuAD v1](https://doi.org/10.17632/zndt65jb5s.1), via `python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv`.
2. For FuSta, save the four original paired MP4s linked in [inputs.csv](inputs.csv) under `data/raw/fusta/`.
3. Run the comparisons. Use `--clips` for a named subset and `--jobs` to control parallelism. Each replay writes its own videos, CSV, and summary under `outputs/sota/`.

```sh
python scripts/compare_sota.py classical --jobs 4
python scripts/compare_sota.py fusta --jobs 4
python scripts/compare_sota.py fusta --clips Zooming_9
```

The runner checks the input SHA-256 values by default. Prepared files may have different bytes when encoded with a different FFmpeg build. For an approximate replay only, use `--allow-different-inputs` with correctly sourced files. OpenCV matching and FFmpeg encoding can also cause small score differences between environments. The tracked measurements are the records underlying the classroom slides and are kept separately from replay outputs.

This supplement uses public links for NUS and FuSta media. Credit the dataset authors (Liu, Yuan, Tan, and Sun, 2013), the FuSta authors (Liu, Lai, Yang, Chuang, and Huang, 2021), and Shakiness-QuAD authors (Dakkar et al., 2024, CC BY 4.0) where their material is used.
