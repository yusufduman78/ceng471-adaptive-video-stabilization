# Adaptive trajectory smoothing

Issue #5 adds an offline smoother that can follow changes in camera motion. Both modes estimate the same path and use the same renderer and minimum retained-area setting.

## How the window changes

For each frame, take a window of image motion before the frame and an equally long window after it. Each velocity vector includes image-center displacement and approximate edge motion from rotation and scale. Rotation in radians and change in log scale are multiplied by half the frame diagonal to give all components pixel-equivalent units.

- **Transition** is the distance between the mean velocity before and after the frame. It grows when a pan starts or stops.
- **Fluctuation** is the RMS variation around those two means. If velocity alternates between 1 and 5 px/frame, the mean is 3 px/frame and the fluctuation is 2 px/frame. A steady 3 px/frame has the same mean and zero fluctuation.
- **Trend** is the magnitude of the average of the two local means. The diagnostic plot exposes it alongside the two signals used to compute the blend.

The short-window weight is transition divided by the sum of transition, fluctuation, and a noise floor. The noise floor is 1.2% of the frame diagonal per second converted to pixels per frame. Average this weight over a radius of half the short window. The output path blends the short and long centered moving averages using the weight. The long radius matches the fixed baseline.

Near a clip boundary, use only a symmetric context that fits. Each side needs at least half the configured context and at least two valid velocities. Within an eligible window, at least half the velocities on each side must be valid. Rejected frame pairs contribute no velocity to the decision. Use the long smoother where the context falls short. The renderer limits potentially excessive correction independently of the smoother.

## Development comparison

Use a 0.125-second short radius, a 0.25-second long radius, and a 0.25-second velocity context on each side, with a 90% minimum retained area. These settings are fixed for the first held-out comparison. All three pairs of runs used matching estimated paths.

| Synthetic pan window | Input RMS (px) | Fixed RMS (px) | Adaptive RMS (px) |
| --- | ---: | ---: | ---: |
| Full clip | 4.117 | 0.578 | 0.534 |
| Pan start, frames 17–29 | 4.246 | 0.531 | 0.465 |
| Pan stop, frames 66–78 | 4.013 | 0.507 | 0.428 |

These are image-center errors against the known synthetic target after applying the actual corrections and before crop-resize. Both modes retained 91.64% of the input area.

| Real development clip | Fixed retained area | Adaptive retained area | Frames with attenuated correction, fixed / adaptive |
| --- | ---: | ---: | ---: |
| Walking_1 | 90.25% | 90.81% | 7 / 0 |
| Parallax_2 | 90.25% | 90.25% | 3 / 3 |

The real-clip numbers describe the crop constraint. Evaluating how much shake remains requires the independent background-track measurements in issue #6. See [development data](../data/README.md) for sources and preparation.

## Reproduce the synthetic diagnostic plot

Run the fixed and adaptive commands in the [README](../README.md), then run the comparison script. It checks both runs used the same estimated path and crop budget and prints the numerical summary. The highlighted intervals in the plot cover 0.25 seconds around each pan transition.

```sh
python -m pip install matplotlib==3.9.4
python scripts/compare_development.py outputs/fixed.json outputs/adaptive.json \
  --truth outputs/synthetic-pan.json --output outputs/synthetic-adaptive.svg
```
