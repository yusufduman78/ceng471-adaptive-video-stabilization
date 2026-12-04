# Direction persistence in adaptive smoothing

Issue #21 asks whether a longer view of motion direction helps preserve deliberate pans while reducing slow shake. The experimental CLI mode computes the ratio of net displacement to distance traveled in a second, longer symmetric window of estimated velocities. The velocity vector uses the same camera-center displacement, rotation, and log-scale components as the original rule. Each side needs at least half of its temporal samples and two valid steps. The long smoother applies when there is insufficient support. The ratio multiplies the existing short-window weight before weight smoothing. A sustained translation can score near one, while an equal motion and return can score near zero.

## Protocol

- The frozen experiment builds 15 development and 15 held-out clips from five perturbation profiles crossed with three intended paths per split. Each path is four seconds, with stationary, pan-and-hold, and pan-and-return programs. Each leg is 28 px and lasts one second. Motion directions, phases, frequencies, and 24/30 fps assignments are defined in [the fixture](../stabilizer/persistence_fixtures.py). Cases with the same profile share texture and shake. The held-out profiles have separate scene textures and positive frequencies.
- Each video uses a real texture from the first frame of a recorded 640 × 360 clip and a 320 × 240 virtual camera. The translation is applied before tracking. Prepared file hashes and selected texture groups are recorded with the results. This simulation preserves exact camera truth and real scene texture. It models a planar image with virtual shake. The eight separately measured real clips retain naturally captured motion, blur, motion parallax, and moving objects. They have appeared in earlier project studies and have no known intended path.
- Calibrate the direction context per side over 0.35, 0.50, 0.65, and 0.80 seconds by minimum mean full-clip target RMS over development cases. The matched constant control uses the mean of the chosen variant's per-clip mean short weights on development data. The longer-context control gives the original velocity-change rule the selected duration as its velocity context. The other controls are input, long fixed, 30/70 constant, and original adaptive. Every stabilizer uses the same LK estimate, similarity fit, and 90% retained-area floor on each source.
- The Gaussian reference adapts the schedule in Souza and Pedrini. It uses absolute increments, clamped crop ratios, centered truncated normalized kernels, and omits the exponential adjustment with no equation in the paper. The output window length is the nearest odd value to one third of clip length minus one. Log scale uses the project's long fixed radius. The paper works on translation and rotation and runs an independent motion estimation stage. [Souza and Pedrini, sections 3.3 and 3.4](https://doi.org/10.1186/s13640-018-0277-7)
- Measure target error on the normal 25-point grid after the applied correction. Treat a separately stabilized clean sibling as the reference for shake response, and compare the clean output with target for intent distortion. Record transition windows and signed errors over the outbound and return legs independently. Background acceleration from independent SIFT tracks is the real-video proxy. The separate frequency table reports the analytic steady-state gains of the two moving averages and excludes tracking, crop, and endpoint handling.

## Reproduce

```sh
python -m pip install -r requirements.txt
python -m pip install matplotlib==3.9.4
python scripts/prepare_dataset.py --manifest data/followup_real_clips.csv
python scripts/compare_persistence.py
```

The evaluated variant is available through the program's normal entry point. Diagnostics expose the direction ratio, valid support, adaptive blend weight, and applied correction per frame.

```sh
python stabilize.py outputs/followup-clips/pan_hewlett.mp4 \
  --mode adaptive-persistence \
  --output outputs/persistence-pan.mp4 \
  --comparison outputs/persistence-pan-comparison.mp4 \
  --diagnostics outputs/persistence-pan.json
```

## Results

The measured revision is `d40d3d4`. The [calibration and file hashes](direction-persistence/run.json) give the complete run record. The 0.65-second context per side had the lowest development mean at 0.81833 px. The 0.50-second context was close at 0.81857 px. The matched constant uses 0.09370 short-window weight. All eight prepared real-file hashes match the end-to-end study. All resulting retained areas meet their 90% floor.

The table reports arithmetic means across the 15 held-out cases. Stationary shake uses the four cases with added oscillation. Clean transition error uses the 30 windows in the clean pan and return sequences. Leg errors are mean absolute errors in signed displacement along the intended axis, including clips with added shake. The source inputs and all methods use the same truth-defined window boundaries.

| Method | Full-clip target RMS (px) | Stationary shake RMS (px) | Clean transition RMS (px) | Outbound / return displacement error (px) |
| --- | ---: | ---: | ---: | ---: |
| Original | 2.303 | 2.878 | 0.000 | 1.341 / 3.214 |
| Long fixed | 0.773 | 0.749 | 1.179 | 3.829 / 3.602 |
| Constant 30/70 | 0.780 | 0.798 | 0.959 | 3.209 / 3.026 |
| Adaptive | 0.970 | 1.105 | 0.705 | 2.472 / 3.185 |
| Adaptive with longer context | 0.763 | 0.780 | 0.660 | 2.697 / 2.815 |
| Matched constant | 0.762 | 0.748 | 1.110 | 3.635 / 3.422 |
| Direction persistence | 0.781 | 0.773 | 0.765 | 3.146 / 2.980 |
| Gaussian reference adaptation | 1.400 | 0.271 | 3.655 | 8.561 / 9.028 |

Direction persistence reduced mean stationary shake by 30% compared with the original adaptive rule and increased its clean transition error from 0.705 to 0.765 px. The matched constant had lower full-clip error with higher clean transition distortion. Extending the observation span of the original adaptive rule alone achieved lower mean full-clip error and lower clean transition distortion than the persistence variant. The selected variant therefore offers a measured trade-off against its two controls. The mean scores do not support replacing the current baseline or recommending direction persistence as the default.

The stronger Gaussian reference adaptation retained the least stationary shake, and its wider window flattened more of the deliberate transitions. These numbers describe the stated implementation choices and the shared motion fit. The analytic frequency table shows that 1.8 Hz is close to the 13-frame average's first zero at 24 fps. The oscillation gain is 0.026 for the long average and 0.610 for the short average at that setting. The held-out split uses different frequencies so the 1.8 Hz calibration example does not dominate its summary.

In the eight recorded clips, all estimated background samples met the SIFT coverage threshold. Mean background acceleration was 0.2210 px/frame² before stabilization, 0.1746 with long fixed, 0.1808 with original adaptive, 0.1766 with longer-context adaptive, and 0.1758 with direction persistence. The courtyard remained a failure case. The before score was 0.0895 and direction persistence gave 0.1329 px/frame². This experiment tests temporal decisions on a shared global-motion estimate. It gives no evidence about which scene region caused the courtyard estimate to be unreliable.

The detailed data contain [240 clip/method rows](direction-persistence/synthetic.csv), [960 window rows](direction-persistence/windows.csv), [64 real clip/method rows](direction-persistence/real.csv), and an [analytic frequency table](direction-persistence/frequency-response.csv).

The generated `comparison.mp4` uses the first frame of `Rotation_4.mp4` from Shakiness-QuAD v1 by Dakkar et al. (2024), CC BY 4.0. The preview adds a virtual pan and shake and shows four methods at the same display crop. [Source dataset](https://doi.org/10.17632/zndt65jb5s.1)
