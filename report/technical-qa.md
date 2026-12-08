# CENG471 technical defense

Yusuf Duman, ID22 · Adaptive Video Stabilization Using Image Processing Techniques

Use these notes for the English Q&A after the presentation. Rehearse aloud with the code open. Each first sentence is a short answer. The rest gives one formula, code location, or measured number to back it up. Code links point to revision `f1bb1e4`, the application revision described in the report.

## Pipeline

### What does your application do from input to output?

It reads a shaky MP4 and writes a stabilized MP4 of the same size and frame rate. For each frame pair it tracks corners with Lucas–Kanade and fits one similarity transform with RANSAC. It chains these steps into a camera path, smooths the path with the chosen smoother, computes one correction per frame, fits one shared crop that keeps at least 90% of the picture, and warps every frame once. The default smoother is the Kalman → L1 hybrid. Run it with `python stabilize.py input.mp4 --output stable.mp4 --mode kalman-l1`, or open the web demo with `python -m webapp.server`. [Entry point](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilize.py) · [Smoother registry](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/methods.py)

### What is your contribution, and what comes from prior work?

OpenCV supplies corner detection, Lucas–Kanade tracking, the RANSAC fit, SIFT for evaluation, warping, and video I/O. SciPy supplies the linear-programming solver. The L1 camera path and its crop constraint follow Grundmann et al. (2011). The Kalman filter and RTS smoother are textbook methods. The project's own parts are: the whole pipeline and its crop-aware renderer; using a Kalman path as the L1 target (the hybrid); the acceleration-driven adaptive Kalman; the ±2% zoom bound; and the frozen, sealed evaluation on synthetic clips with known paths, real clips, and the NUS benchmark. Be ready to say which decisions, checks, and explanations you made yourself and how the AI assistants were used.

### Why Lucas–Kanade, and how are bad motion fits rejected?

Pyramidal Lucas–Kanade follows distinct corners from coarse to fine image levels, so it handles larger motion than a single level. The code detects up to 350 Shi–Tomasi corners. It tracks each one forward and back, and keeps it only if it returns within 1.5 px. RANSAC fits a similarity transform with a 2.5 px tolerance. The fit needs at least eight inliers, at least half of the candidates, and a positive determinant. A failed pair adds an identity step and is flagged. In the matcher study, LK beat ORB on known motion (0.040 vs 0.178 px on an ordinary pan) and on seven of eight real clips. [Motion code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/motion.py) · [Matcher study](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/docs/motion-matcher-study.md)

### Why does the correction multiply by the inverse path?

Let `P(t)` map first-frame points into input frame `t`, and `S(t)` map them to where the smoothed camera should show them. A landmark appears at `P(t)x` in the input. The correction `C(t) = S(t) P(t)^-1` sends it to `S(t)x`. The order matters because matrix products do not commute. [Trajectory code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/trajectory.py)

### Why a similarity transform? When would affine help?

Similarity has four parameters: x and y shift, rotation, and uniform scale. It cannot shear the picture. Affine adds shear and unequal stretch. In the geometry study, only affine corrected the shear probe (0.590 vs 3.216 px), but it kept less of the picture and could stretch local shape on real clips. Any single global transform still moves near and far objects the same way, so neither model fixes parallax. [Geometry study](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/docs/geometric-model-study.md)

### Why crop, and what is a "shrunk frame"?

Moving a frame to cancel shake exposes empty borders. The output is a fixed window covering 90% of the area, which is about 95% of each side. The renderer maps the window's four corners back into the source with each correction's inverse. If any corner falls outside, a binary search weakens that correction toward the identity until it fits. That frame is "shrunk", and its shake partly returns. [Crop code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/render.py)

## Smoothers

### How does the Kalman smoother work, and what does q mean?

Each path parameter is modelled as a position with a slowly changing velocity. The forward filter predicts the next state and corrects it with the measurement. Measurement noise is fixed at 1, so `q` is the ratio of process noise to measurement noise. A small `q` means the camera is expected to move smoothly, so the filter smooths hard. A large `q` trusts the measurements and follows them. The Rauch–Tung–Striebel backward pass also uses future frames, which removes the lag of a forward-only filter. The calibrated value is `q = 25.1` with time in seconds. [Kalman code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/classic_smoothers.py)

### What does the L1 linear program minimize, and why L1?

It minimizes `10·|velocity| + 1·|acceleration| + 100·|jerk| + λ·|p − target|` summed over frames, with all four parameters expressed in pixels. With absolute values, the best solution makes these derivatives exactly zero over stretches. That gives still segments, constant-speed pans, and smooth eases, the way a camera operator would move. Squared costs (L2) would leave small residual motion everywhere instead. Each absolute value becomes a helper variable with two inequalities, and SciPy's HiGHS solver handles it. [L1 code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/l1_path.py)

### How does the crop rule enter the optimizer?

For each frame, the four corners of the output window, read back into the source through `P(t) S(t)^-1`, must stay inside the frame with a 0.25 px margin. This is non-linear in the path, so it is linearized around the measured path with finite-difference Jacobians. The linear program can then decide how to split the margin between shift, rotation, and zoom. Because the crop is planned, the renderer almost never has to shrink a correction: about one frame per NUS clip for the hybrid, against about 96 for Kalman.

### Why the hybrid instead of plain L1 or plain Kalman?

Plain L1 has to pull toward something. Pulling toward the shaky measurement keeps shake, and a weak pull lets the path drift inside the margin. Plain Kalman gives a good smooth path but does not know the frame boundary. The hybrid uses a light Kalman path (`q = 250`) as the L1 target (`λ = 3`): Kalman says where the camera is going, and L1 turns that into clean segments that fit the crop. On the development clips the hybrid scored 0.134 / 0.142 px (whole clip / transitions), against 0.164 / 0.225 for Kalman and 0.307 / 0.399 for L1 alone.

### What is the adaptive Kalman?

A calm pass with `q = 3` estimates the camera's acceleration. Where it exceeds 0.02 px/frame², spread over about four frames, `q` rises on a log scale toward 100. So the filter smooths hard while the camera is steady and follows quickly at starts, stops, and turns. On sealed batch 2 it had the lowest whole-clip error (0.211 px, beating Kalman on 14 of 20 clips), but on NUS it removed less shake than the hybrid (72% vs 47% left).

## Evaluation

### How do you know you did not tune on the test set?

All settings were chosen on 19 development clips, committed, and pushed before a test set was opened. Sealed batch 1 (20 clips) tested the hybrid once. The adaptive Kalman was designed afterwards, so a second sealed batch of 20 new clips was generated and opened once to test it. The NUS clip list was fixed before any NUS result was seen. The one exception is stated openly: the ±2% zoom bound was added after the NUS results were opened, so the NUS numbers are a re-measurement, not a sealed test. The bound fixes a violated rule rather than tuning a setting, and it did not change the synthetic results.

### What are the cropping, distortion, and stability scores?

They come from Liu et al. (2013). SIFT matches give an affine transform between each input and output frame, and between consecutive output frames. Cropping is the mean of `1/scale` of the input-to-output transform. Distortion is the worst frame's ratio of the two singular values, where 1 means no shear. Stability is the share of the output motion's energy in the lowest frequencies (FFT bins 1–5), taking the worst of x, y, and rotation. All three are between 0 and 1, and higher is better. [Metrics code](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/stabilizer/standard_metrics.py)

### What is residual jitter, and why report it as well?

SIFT points are tracked over three consecutive frames and every correction is applied to them. The second difference `q(t+1) − 2q(t) + q(t−1)` is each point's acceleration. The per-frame median over points is taken, then the RMS over frames, in px/frame². It measures what a viewer sees as shake. The stability score barely separates methods on calm clips and rewards a smooth low-frequency path even when frame-to-frame shake remains. On NUS, Kalman had the better stability score (0.210 vs 0.198) while the hybrid left far less jitter (47% vs 79% of the input).

### What are the main results in one breath?

On two sealed synthetic batches, the hybrid cut Kalman's transition-window error by 32% and 35%, with equal whole-clip error. On 24 NUS clips at the same cropping (0.950 vs 0.951), it left a median of 47% of the input's jitter, against 79% for Kalman. It shrank about one frame per clip instead of about 96.

### What went wrong, and how did you find it?

Watching the demo on a running clip showed a zoom "pumping". The corner rule only requires the window to stay inside the frame, and zooming in also satisfies it. The optimizer zoomed in by 8–20% on `nus_running_3` to buy shifts of up to 60 px against a 16 px margin, which cut more than the 10% budget. The fix bounds the correction's zoom to ±2%, about what Kalman uses on the same clip. After the full re-run, the hybrid's NUS advantage became smaller (40% → 47% shake left) but fair, and its earlier lead on the stability score disappeared. The same review found that frames were interpolated twice. Rendering is now one Lanczos warp, which raised output sharpness from 129 to 312 (input 386, Laplacian variance). [Zoom-bound record](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization/blob/f1bb1e4/docs/zoom-bound/README.md)

### Where does the method fail?

- **Long steady pans:** the hybrid's error was 0.603 px against Kalman's 0.336 px on sealed batch 2, because the L1 step inserts small breakpoints.
- **Quick rotation:** on NUS QuickRotation clips every method left more jitter than the input (input 9.57, hybrid 11.42), because a fast turn needs more room than a 10% crop gives.
- **Parallax:** one global transform cannot move near and far objects differently. NUS Parallax clips did not improve, and on the own courtyard walk all stabilized versions scored worse than the input (0.091 vs 0.125–0.136).
- **Motion blur:** blur inside a frame is not removed.
- **Live use:** the method is offline, because the RTS pass and the linear program need the whole clip.

### Why did the 1.8 Hz example matter?

A centered moving average has frequency nulls. At 24 fps a 13-frame mean removes 1.85 Hz almost completely, while the 7-frame mean keeps about 61% of a 1.8 Hz shake. A short window that reacts quickly to pans therefore also lets slow shake through. This was one reason to move from window rules to model-based smoothers.

### How does this compare with published stabilizers?

The L1 path with crop constraints is Grundmann et al.'s idea, applied here with a Kalman target and a zoom bound. Bundled Camera Paths (Liu et al.) uses a mesh of local paths, which handles parallax that a single global transform cannot. Deep-learning stabilizers can fill borders or warp locally. This project stays within classic image processing and reports where that is not enough.

## Rehearsal checks

- Start the web demo (`python -m webapp.server`, then open http://127.0.0.1:8472), pick the NUS food court sample, press Stabilize, and show the side-by-side view, the motion chart, and the shrunk-frame count. Then run Kalman on the same clip for comparison. If asked about harder footage, the NUS running sample shows a case where much shake remains. Keep `outputs/course-demo/street` from `scripts/run_course_demo.py` as a backup.
- Practice finding `track_correspondences` (motion.py), `smooth_kalman_l1` and `smooth_l1_corners` (l1_path.py), `constrain_corrections` and `warp_and_crop` (render.py), and explain one threshold from each.
- Know which revision produced each number: component studies `e7680bd`, `bafdd2d`, `02e038d`, `d40d3d4`; first sealed openings `498f253` and `abcf5b7`; final re-measurement `2f3bf75`.
- Keep the clip credits with every example. `walk_street` is Shakiness-QuAD v1 `Walking_4.mp4`, Dakkar et al. (2024), CC BY 4.0. The NUS clips come from Liu et al. (2013); no license is stated, so they are used only for this course evaluation.
