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
