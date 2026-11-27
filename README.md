# Adaptive Video Stabilization Using Image Processing Techniques

CENG471 Introduction to Image Processing · Fall 2026–2027

Yusuf Duman · Individual project · ID22

## Objective

Reduce unwanted camera shake in handheld videos while preserving intentional motion such as panning. The planned Python and OpenCV application will take a video file and produce a stabilized video, along with a side-by-side comparison and evaluation metrics.

## Where to start

The first milestone is a command-line tool that takes a short MP4 and produces a stabilized MP4 and a side-by-side comparison. Start with a fixed-window moving average so the adaptive method has a baseline that uses the same motion estimates, warping, and crop policy. Project documentation, command help, report, and slides will be written in English.

| Target | Milestone | Completion evidence |
| --- | --- | --- |
| December 2 | Fixed-window baseline | Stabilized and side-by-side MP4s from a short synthetic clip. |
| December 7 | Adaptive smoothing | Both modes run on identical inputs, with a deterministic check on a synthetic pan with shake. |
| December 11 | Evaluation | Comparison table, trajectory plots, representative frames, and documented failure cases. |
| December 15 | Report and demo rehearsal | Draft PDF, slides, and a live run from the documented setup. |
| December 16 | Final package | Verified runnable submission and a recorded Git revision. |

See the [implementation plan](docs/superpowers/plans/2026-11-27-video-stabilization.md) for commands, checks, and experiment design.

## Proposed method

1. Detect trackable features and use Lucas–Kanade optical flow to match them across consecutive frames.
2. Estimate global motion with a robust partial affine transform and accumulate the frame-to-frame motion to obtain a camera trajectory.
3. Implement a fixed-window smoothing baseline. Compare it with an adaptive variant that adjusts smoothing strength based on sustained motion and short-term jitter.
4. Compute the correction from the original and smoothed trajectories, warp the frames, and record the crop needed to handle invalid borders.

## Evaluation plan

Compare the input, fixed-window baseline, and adaptive variant on the same clips. Include stationary handheld shots, deliberate pans, walking footage, and clips with motion blur or moving foreground objects. Use synthetic clips with known camera motion to evaluate how much intended motion is retained.

Record a residual jitter metric, retained image area, and processing time per frame. Log clip sources and licenses, frame ranges, and settings so the comparisons can be reproduced.

## Course submission

**Deadline:** December 17, 2026.

- [ ] Technical report as a PDF of at least 15 pages. Analyze related work, explain the algorithms and their parameters, document the dataset, and interpret the measured results and limitations.
- [ ] Runnable source code, dependency and execution instructions, and datasets or links needed to reproduce the experiments.
- [ ] Presentation slides, at least 10 minutes of face-to-face presentation, a 5-minute Q&A, and a live application demo that shows the input, intermediate stages, and output.
- [ ] Cite external sources and identify any reused or adapted code. Document individual contributions and learning outcomes. Provide the repository link and an identifiable submission revision.
- [ ] Be prepared to explain the algorithms, code, dependencies, datasets, and results. The course guidelines assign a grade of zero when a student cannot demonstrate sufficient technical understanding.

## Starting references

- [Grundmann, Kwatra, and Essa. Auto-Directed Video Stabilization with Robust L1 Optimal Camera Paths. CVPR 2011.](https://research.google/pubs/auto-directed-video-stabilization-with-robust-l1-optimal-camera-paths/)
- [Matsushita et al. Full-Frame Video Stabilization with Motion Inpainting. IEEE TPAMI, 2006.](https://pubmed.ncbi.nlm.nih.gov/16792103/)
- [OpenCV documentation on optical flow.](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
