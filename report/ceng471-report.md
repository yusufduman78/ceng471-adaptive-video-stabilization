@kicker CENG471   /   INDIVIDUAL TERM PROJECT
@space 66
# Adaptive Video Stabilization Using Image Processing Techniques
@space 12
Sparse optical flow, robust global motion, and a Kalman → L1 camera path that plans its own crop
@space 64
@table
| Submission details | |
| Student | Yusuf Duman |
| Project | ID22 · Individual |
| Course | CENG471 · Introduction to Image Processing |
| Semester | Fall 2026–2027 |
| Application revision | 626f8db · Result revisions in §18 |
@end
@space 28
@ref [Project repository](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization)
---PAGE---
@kicker ABSTRACT
# Removing shake while keeping intent
An offline video stabilizer was built in Python with OpenCV and SciPy. It tracks Shi–Tomasi corners with pyramidal Lucas–Kanade optical flow and fits one similarity transform per frame pair with RANSAC. It chains these transforms into a camera path, smooths the path, and renders every frame through one shared crop that keeps at least 90% of the picture. The project's contribution is in the smoothing step. A Rauch–Tung–Striebel (RTS) pass supplies the target for an L1 linear program that fits smooth motion segments while keeping the crop window inside each frame.
Every setting was chosen on 19 development clips with known paths, frozen, and pushed before each sealed test set was opened. On two sealed batches of 20 synthetic clips, the hybrid's error in motion-transition windows was 32% and 35% lower than Kalman's (0.128 vs 0.189 px and 0.163 vs 0.252 px). Over whole clips the two were equal, because the hybrid was worse on long steady pans. On 24 clips from the NUS stabilization benchmark, the hybrid left a median of 47% of the input's whole-frame jitter, against 79% for Kalman, at the same cropping score (0.950 vs 0.951). Kalman kept a slightly higher stability score (0.210 vs 0.198). Kalman had to shrink its correction on about 96 frames per clip; the hybrid did so on about one.
In a paired comparison on four curated NUS examples, FuSta left 38% of input jitter compared with 55% for the hybrid, while the hybrid scored higher on shape preservation.
The results include a re-measurement after adding a zoom bound and replacing two frame resampling passes with one.
**Keywords** · Video stabilization, optical flow, RANSAC, Kalman smoother, L1 optimal camera path, crop constraint, NUS benchmark
## Report map
@table
| Section | Content |
| 1–2 | Problem and related work |
| 3–9 | Pipeline, motion estimation, geometry, smoothers, crop, and rendering |
| 10–11 | Data, test protocol, and metrics |
| 12–17 | Results, presentation comparisons, and failure cases |
| 18–19 | Reproduction and conclusion |
@end
---PAGE---
@kicker 01   /   PROBLEM DEFINITION
# Recovering deliberate camera motion
A handheld clip combines several kinds of image motion. A person may deliberately pan across a building while their hands and stride add small rotations, shifts, and jolts. A car or a pedestrian may cross the picture with motion of its own. Stabilization should suppress the unwanted camera component and keep the intended one. Success therefore needs two observations: the output should move less abruptly, and a purposeful start, stop, or turn should still happen when it happened in the input.
A third requirement is the crop. Moving each frame to cancel shake exposes empty borders, which are hidden by cropping. The project allows at most 10% of the picture area to be cut away. A smoother that asks for more correction than this budget allows forces the renderer to weaken the correction on those frames, and the shake returns there.
## Research questions and how they are answered
@table
| Question | Evaluation |
| Does the point matcher recover the camera motion? | Compare LK and ORB on known transforms and on independently tracked real backgrounds, with fitting and rendering held fixed. |
| What does a richer transform buy? | Compare translation, similarity, and affine models on shift, roll, zoom, and shear. |
| Which smoother keeps intent and respects the crop? | Calibrate on development clips, then test once on sealed synthetic batches with known paths, scoring whole clips and transition windows separately. |
| Does the result hold on real, shaky footage? | Score 14 own clips and 24 NUS benchmark clips with the standard cropping, distortion, and stability scores and residual jitter. |
@end
The definition of intended motion differs between data sets. In simulated clips the intended path is prescribed, so error is measured in pixels. Natural footage has no ground truth, so residual jitter of background points and the standard scores of Liu et al. [10] are used. A low jitter score on real video cannot prove that a particular camera movement was intended, so both kinds of evidence are kept.
---PAGE---
@kicker 02   /   RELATED WORK
# From optical flow to virtual framing
**Sparse correspondence.** Lucas and Kanade estimate local displacement from image gradients [1]. Shi and Tomasi select corners whose gradients vary in two directions, which makes them trackable [2]. A pyramidal implementation iterates from coarse to fine and extends the trackable range [3]. ORB pairs an oriented corner detector with a binary descriptor [5]. RANSAC fits a model to random minimal samples and keeps the one most other samples agree with, which removes independently moving objects [4].
**Trajectory smoothing.** Matsushita et al. smooth the camera path with Gaussian weights [9]. A Kalman filter models the path as a moving state with noise [6]; the Rauch–Tung–Striebel backward pass makes it an offline smoother without lag [7]. Grundmann, Kwatra, and Essa minimize the L1 norm of the first three path derivatives, which produces exactly still, constant-velocity, and constant-acceleration segments. They also constrain the crop window to stay inside each frame [8]. This project combines the last two ideas. Souza and Pedrini prescribe an adaptive Gaussian schedule [11], which was reproduced as a reference.
**Geometry and evaluation.** Bundled Camera Paths uses a spatially varying mesh and introduced the cropping, distortion, and stability scores used here, together with the NUS data set [10]. Such a mesh handles depth differences that one global transform cannot. Matsushita et al. fill exposed borders from nearby frames instead of cropping [9]. Sim2RealVS separates simulated and real evaluation data [12]. Our test design follows the same idea: synthetic clips with known paths for exact error, real clips for realism. Shakiness-QuAD [13], Wikimedia footage [15, 16], and the NUS clips [10, 14] are documented with their sources and licenses in the repository manifests.
---PAGE---
@kicker 03   /   METHODOLOGY
# From frames to stabilized video
A five-stage pipeline carries one coordinate convention from point correspondences to rendering. Each stage can be inspected on its own, and the studies attribute a measured difference to one stage by holding the others fixed.
@table
| Stage | Operation and inspectable output |
| 1 · Track | Detect up to 350 Shi–Tomasi corners, track them with pyramidal LK, keep forward–backward consistent points. |
| 2 · Fit motion | Fit one similarity transform per frame pair with RANSAC (2.5 px tolerance); reject weak fits. |
| 3 · Camera path | Chain the frame-to-frame transforms into the path relative to frame zero. |
| 4 · Smooth | Compute the desired path with the chosen smoother (default: Kalman → L1 hybrid). |
| 5 · Crop & render | Form the corrections, fit one shared crop, shrink any correction that does not fit, warp once with Lanczos resampling. |
@end
## Transform order
Let T(t) map points of frame t−1 to frame t, in homogeneous column vectors. The path A(t) = T(t) A(t−1) maps first-frame coordinates forward, with A(0) the identity. Let S(t) be the smoothed path in the same convention. The correction that moves frame t to its desired pose is
@code C(t) = S(t) A(t)^(-1), so that C(t) A(t) = S(t).
Multiplication order matters: a landmark at A(t)p in the input must land at S(t)p in the output. Rendering applies C(t). The crop test applies its inverse to the four corners of the output window, which gives the source pixels the window reads. In the slides this is written W = S · P^-1.
@figure docs/figures/virtual_camera.jpg | 150 | Figure 1. The output is a fixed window (90% of the area) that the correction moves against the shake. Left: input frame with the window it reads. Right: what the window shows, with fixed reference lines. NUS zooming clip [10, 14].
---PAGE---
@kicker 04   /   MOTION ESTIMATION
# Which points move with the camera?
The front end detects up to 350 Shi–Tomasi corners in the earlier frame, with quality level 0.01 and a minimum spacing of 8 px [2]. Pyramidal Lucas–Kanade estimates each corner's new position [1, 3]. Each point is then tracked back into the earlier frame and kept only if it returns within 1.5 px of where it started. This removes points that slid along an edge or were occluded.
## Robust fitting
OpenCV fits a similarity transform (x and y shift, rotation, uniform scale) with RANSAC [4, 17]. Two matches determine a similarity, so each trial samples two, counts the matches that agree within 2.5 px, and keeps the best-supported model. An accepted fit needs at least eight inliers, at least half of the candidates as inliers, finite coefficients, and a positive determinant. A rejected pair contributes an identity step and is flagged, so the smoothers can treat it as missing evidence.
@figure docs/figures/ransac_inliers.jpg | 250 | Figure 2. One frame pair of the street walk [13]. Arrows show tracked motion, 4× longer than measured. Teal points agree with the fitted camera motion. Coral points, on the passing van and the pedestrians, are rejected. The white arrow is the fitted camera motion, 25× longer.
Consensus finds the model that most matches support, which is not always the camera. A close foreground object can contribute many mutually consistent points, and a blurred or low-texture frame can fail before a model is fit. The evaluation therefore reports rejected steps and uses independent background tracks to check the visible result.
---PAGE---
@kicker 05   /   FRAME TRANSFORMATION
# Three levels of global geometric freedom
Translation has two parameters and moves every point by the same amount. Similarity has four: two shifts, a rotation, and a uniform scale. It preserves angles, so a stabilized object can move and grow but not shear. Affine has six and can represent unequal scaling and shear, which also makes visible shape distortion possible.
@caption Table 1. Mean target RMS (px) across two known cases per perturbation, same LK tracks, smoother, and crop.
@table
| Perturbation | Original | Translation | Similarity | Affine |
| Shift | 4.791 | 0.305 | 0.306 | 0.306 |
| Roll | 2.387 | 2.479 | 0.312 | 0.311 |
| Zoom | 2.554 | 2.579 | 0.247 | 0.247 |
| Shear | 3.199 | 3.268 | 3.216 | 0.590 |
@end
Translation suffices for pure shifts. Roll and zoom need similarity, which removes most of the error. Only affine corrects shear, at a crop cost: its retained area on the shear clips averaged 90.60% against 92.79% for similarity. On real clips affine sometimes lowered jitter but stretched local shape; the 95th-percentile stretch ratio reached 1.0106 on the courtyard clip. Similarity was kept as the default because it never shears the picture. The path is smoothed in four parameters: x and y shift of the frame center, unwrapped rotation, and log scale. Smoothing log scale keeps the reconstructed scale positive.
Even affine treats the scene as one plane. When near and far objects move differently (parallax), no global transform aligns both. This is the main structural limit of the project (§17).
---PAGE---
@kicker 06   /   SMOOTHING I
# Window rules and what they taught
The first smoothers were centered moving averages. The long reference averages ±0.25 s and the short one ±0.125 s. A fixed 30/70 blend of short and long averages was chosen on four development clips. The first adaptive rule set a per-frame short-window weight from the change in mean velocity before and after the frame:
@code w = transition / (transition + fluctuation + noise floor)
On 12 held-out known-path cases, the 30/70 blend gave 0.367 px mean target error, long fixed smoothing 0.414 px, and the first adaptive rule 0.499 px. The adaptive rule helped at abrupt pan starts and stops (0.422 → 0.353 px) but failed on slow shake. A short excerpt of a slow oscillation looks like the start of a pan. A moving average also has frequency nulls: at 24 fps a 13-sample window removes 1.85 Hz almost completely, while the short window keeps 61% of a 1.8 Hz shake.
A direction-persistence follow-up scaled the weight by net displacement divided by path length over ±0.65 s, so a camera that goes and returns is not treated as panning. On 15 frozen test profiles it reduced stationary shake error against the first rule from 1.105 to 0.773 px. However, simply giving the first rule a longer context did as well or better.
@caption Table 2. Direction-persistence study, 15 frozen test profiles (px, lower is better).
@table
| Method | Mean target | Stationary residual | Clean transition |
| Long fixed | 0.773 | 0.749 | 1.179 |
| Constant 30/70 | 0.780 | 0.798 | 0.959 |
| First adaptive | 0.970 | 1.105 | 0.705 |
| First adaptive, longer context | 0.763 | 0.780 | 0.660 |
| Direction persistence | 0.781 | 0.773 | 0.765 |
@end
Two lessons shaped the final design. First, a smoother has to tell a transition from shake using more context than a short window. Second, none of these rules knows about the crop. On genuinely shaky footage they ask for corrections that do not fit, and the renderer has to weaken them (§9). Both point to model-based smoothers.
---PAGE---
@kicker 07   /   SMOOTHING II
# Gaussian, Kalman, and the L1 optimal path
All smoothers below work on the same four path parameters and return a similarity path, so the correction, crop, and renderer code is shared.
**Gaussian.** Each frame becomes a bell-curve weighted average of its neighbours [9]. The width was calibrated on development clips to σ = 5.5 frames at 24 fps.
**Kalman (RTS).** Each parameter is modelled as a position moving with a slowly changing velocity (constant-velocity model). The forward filter predicts, then corrects with the measurement. Measurement noise is fixed at 1, so the single setting q is the ratio of process to measurement noise. A larger q trusts the measurements more. The Rauch–Tung–Striebel backward pass also uses future frames and removes the forward lag [6, 7]. Calibration chose q = 25.1 (time in seconds).
**L1 optimal path.** Following Grundmann et al. [8], the path p is found by a linear program. The four parameters are expressed in pixels (rotation and log scale are multiplied by half the frame diagonal), and the program minimizes
@code 10·|Δp| + 1·|Δ²p| + 100·|Δ³p| + λ·|p − target|
summed over frames and parameters. Absolute values (L1) rather than squares make the optimum piecewise. Velocity, acceleration, or jerk is exactly zero over stretches, which gives still, constant-speed, and easing segments. Each absolute value becomes a helper variable with two linear inequalities. SciPy's HiGHS solver handles the resulting sparse program in well under a second for a 300-frame clip [18].
## The crop rule inside the optimizer
The first L1 version bounded each parameter separately in a box. The final version constrains what matters: each corner c of the output window, read back from the source frame through P(t) S(t)^-1 c, must stay inside the frame with a 0.25 px margin. This relation is non-linear, so it is linearized per frame around the measured path with finite-difference Jacobians. The program then decides by itself how to share the margin between shift, rotation, and zoom, instead of giving each parameter a fixed share.
On its own, L1 stays too close to the shaky measurements. Its proximity term pulls toward the measured path, and a weaker pull lets the path drift. This is the motivation for the hybrid.
---PAGE---
@kicker 08   /   SMOOTHING III
# The Kalman → L1 hybrid and the adaptive Kalman
**Hybrid.** A light Kalman pass (q = 250) removes most of the shake. The L1 program then uses that Kalman path as its target, with proximity weight λ = 3, while the crop corners are still constrained around the measured path. Kalman supplies a smooth estimate of where the camera is going. L1 turns it into clean segments with sharp starts and stops and guarantees that the window fits. The correction's zoom is bounded to ±2% (§16), so the program cannot zoom in to make the corners fit.
**Adaptive Kalman.** A second idea was tested separately. A calm pass (q = 3) estimates the camera's acceleration in x and y. Where it exceeds 0.02 px/frame², spread over about four frames, q rises on a log scale toward 100. The filter smooths hard while the camera is steady and follows quickly when it starts, stops, or turns.
@caption Table 3. Development calibration (19 synthetic clips, px). Settings were chosen on these clips only.
@table
| Method and chosen setting | Whole clip | Transition windows |
| Kalman, q = 25.1 | 0.164 | 0.225 |
| Corner L1, λ = 5 | 0.307 | 0.399 |
| Adaptive Kalman, q 3 → 100 | 0.130 | 0.176 |
| Hybrid, q = 250, λ = 3 | 0.134 | 0.142 |
@end
The hybrid grid covered q from 25 to 4000 and λ from 1 to 5; small λ let the path drift and large q made the target too shaky. In exploratory, unrecorded development runs, a fixed 30/70 blend of L1 and Kalman (0.188 / 0.261 px) and a still/moving switch between them (0.199 / 0.237 px) were both worse than the hybrid.
@figure docs/figures/path_smoothing.jpg | 118 | Figure 3. A known path with an abrupt pan start and stop (dashed) and measured shake (red). Kalman (teal) and the hybrid (amber) both follow the intent and reject the shake.
---PAGE---
@kicker 09   /   CROP AND RENDERING
# One window for all frames
Each correction maps the output window to a quadrilateral in the source frame. The renderer proposes one centered window with the input's aspect ratio and the minimum area, 90%. The inverse of each correction maps the window's corners into the source; if they are inside, the whole window is, because an affine image of a rectangle is convex. If not, a binary search weakens that correction toward the identity until it fits ("shrunk frame"). A second search picks the largest common window that all applied corrections support.
@figure docs/figures/crop_budget.jpg | 175 | Figure 4. NUS walking clip, 120-frame excerpt. The output window stays fixed and the corrected frame moves behind it. Left: where Kalman's frame leaves a gap in the window, the border turns coral and the correction must be shrunk; the bar marks those frames. Right: the hybrid's frame always covers the window.
This is where the smoothers differ most on real footage. Kalman, Gaussian, and the window rules do not know the frame boundary, so on strong shake their correction is shrunk on many frames. On the full NUS walking clip above, Kalman's correction was shrunk on 109 of 247 frames and the hybrid's on none. Across 24 NUS clips the means were about 96 frames per clip for Kalman and one for the hybrid.
## Rendering in one pass
The renderer first warped each frame and then resized the cropped window back to full size. Both steps used bilinear interpolation, so every pixel was interpolated twice. The crop-and-resize step is now composed into the warp as one affine map, and each frame is sampled once with an 8×8 Lanczos kernel. On a NUS walking clip, the Laplacian variance (a sharpness measure) of the output rose from 129 to 312 against 386 for the input. The remaining loss comes from the roughly 5% enlargement that any 90% crop requires. Earlier studies keep the two-pass renderer so that their recorded numbers still reproduce.
---PAGE---
@kicker 10   /   DATA AND PROTOCOL
# Develop, freeze, then test once
The main risk in tuning a stabilizer is to choose settings on the same clips that are reported. Every smoother setting was chosen on development clips only, committed, and pushed before a test set was opened. Each sealed set was opened once.
@table
| Set | Content and role |
| Development | 19 synthetic clips with known paths (stationary, steady pan, abrupt pan, gradual pan, roll and zoom). All settings chosen here. |
| Sealed batch 1 | 20 new synthetic clips (seeds 2700–2719). Opened once to test the hybrid and the classic smoothers. |
| Sealed batch 2 | 20 more (seeds 2800–2819). Opened once to test the adaptive Kalman, designed after batch 1, and to repeat the hybrid. |
| Own real clips | 14 held-out clips from Shakiness-QuAD and Wikimedia [13, 15, 16], 640 × 360 at 30 fps: walking, running, panning, parallax. |
| NUS benchmark | 24 clips, videos 0–3 of each of six categories (Regular, Running, Crowd, Parallax, QuickRotation, Zooming) [10, 14]. First 300 frames, at most 640 px wide. Fixed before any result was seen. |
@end
Synthetic clips are rendered by moving a virtual camera over real photographs, with prescribed intent and added shake. Within a profile, clips share texture and shake, so the 20 test clips of a batch are paired conditions rather than 20 independent recordings. The NUS archive was verified by SHA-256 against the recorded hash, and source clip hashes are kept in the manifest. The earlier component studies (§12) used separate development and test clips of their own, recorded with their revisions.
## Honest limits of the protocol
The 12 held-out cases of the first study had already been seen when the classic smoothers were introduced, so they were not reused as a test. The zoom bound of §16 was added after the NUS results had been opened. It corrects a violated rule, not a tuned setting, and it did not change the synthetic results. The NUS numbers in §14 are therefore a re-measurement and are labelled as such.
---PAGE---
@kicker 11   /   METRICS
# Measuring shake and intent separately
**Synthetic target error.** For known clips the intended transform is known per frame. A 5 × 5 grid of points is mapped by the output path and by the intended path, and the RMS distance between them is the target error in pixels. It is reported over the whole clip and over annotated transition windows around pan starts and stops, where intent is hardest to keep.
**Standard scores.** Following Liu et al. [10], SIFT features are matched between input and output frames and between consecutive output frames, independently of the LK tracks used by the stabilizer, and an affine transform is fitted. Each score lies in [0, 1], and higher is better:
@table
| Score | Definition |
| Cropping | Mean over frames of 1 / scale of the input-to-output transform. A 5% zoom-in gives about 0.95. |
| Distortion | Worst frame's ratio of weakest to strongest stretch of that transform. 1 means no shear. |
| Stability | Share of the output motion's energy in the lowest non-constant frequencies (2nd–6th), taking the worst of x, y, and rotation. |
@end
**Residual jitter.** Stability rewards a smooth remaining path but can barely separate methods on calm clips. Jitter measures what a viewer sees as shake. SIFT points are tracked over three consecutive frames, every compared correction is applied to them, and the second difference q(t+1) − 2q(t) + q(t−1) gives each point's acceleration. The per-frame median over points is taken, and the RMS over frames gives px/frame². On the own clips only predefined static background regions are used; coverage reports the share of frames with at least eight points. NUS has no region annotations, so its jitter uses the whole frame and therefore also includes moving people and depth effects.
Cropping, the number of shrunk frames, and runtime are reported alongside, because a method can lower jitter by cropping more or by flattening intended motion.
---PAGE---
@kicker 12   /   COMPONENT RESULTS
# Pyramidal LK and ORB
The benchmark changes only the correspondence front end. Both pipelines feed the same similarity fitter, renderer, and long fixed smoother.
@caption Table 4. Target motion-fit RMS (px) on known frame pairs. Stress columns restrict the score to each perturbation interval.
@table
| Scenario | LK all pairs | ORB all pairs | LK / ORB on stress pairs |
| Ordinary pan | 0.040 | 0.178 | — |
| Large jump | 0.040 | 0.175 | 0.042 / 0.221 |
| Blur | 0.041 | 0.342 | 0.045 / 0.518 |
| Low texture | 1.244 | 1.251 | 2.045 / 2.045 |
| Moving foreground | 0.090 | 0.521 | 0.114 / 0.671 |
@end
Both matchers rejected all 44 low-texture stress pairs; the identity fallback then lets the original shake pass but avoids inventing large camera steps. LK recovered across both blur boundaries, where ORB rejected two transitions. Under foreground motion ORB accepted some wrong global transforms with large inlier counts: a high inlier count shows agreement among matches, not that they lie on the background. On eight real clips LK gave lower background jitter in seven. The median estimation time per frame pair was 3.52 ms for LK and 9.79 ms for ORB on an Apple M5. All later studies use LK.
## Crop floor
A sweep of the minimum area shows why the crop must be part of the method. For a strong shear probe, error rose from 0.815 px at a 90% floor to 3.343 px at 98%. On the street walk, a fixed smoother kept the same result up to 95%; at 98% it shrank 68 frames and its jitter rose from 0.349 to 0.491 px/frame².
---PAGE---
@kicker 13   /   SEALED SYNTHETIC RESULTS
# The hybrid handles starts and stops best
@figure docs/figures/synthetic_sealed.png | 195 | Figure 5. Mean target error on the two sealed batches. Dark bars: transition windows. Light bars: whole clips.
@caption Table 5. Mean target RMS (px), whole clip / transition windows. "Beats Kalman" counts clips with a lower whole-clip error.
@table
| Method | Batch 1 | Batch 2 | Beats Kalman (1 · 2) |
| Gaussian, σ = 5.5 frames | 0.212 / 0.332 | 0.297 / 0.402 | 2 · 1 of 20 |
| Kalman (RTS), q = 25.1 | 0.144 / 0.189 | 0.237 / 0.252 | — |
| Adaptive Kalman | not tested | 0.211 / 0.232 | — · 14 of 20 |
| Corner L1, λ = 5 | 0.288 / 0.328 | 0.425 / 0.471 | 2 · 3 of 20 |
| Kalman → L1 hybrid | 0.147 / 0.128 | 0.244 / 0.163 | 11 · 13 of 20 |
@end
In transition windows the hybrid's error was 32% lower than Kalman's on batch 1 and 35% lower on batch 2. The gain held on a batch it had never seen. Over whole clips the two were equal, because the hybrid lost every steady pan: on batch 2, 0.603 against 0.336 px. Over a long constant-speed pan, the L1 program still inserts small breakpoints, which show up as slight kinks. It won on gradual pans (0.209 vs 0.328 px), abrupt pans (0.108 vs 0.213 px), and roll-and-zoom clips (0.082 vs 0.115 px).
The adaptive Kalman, tested once on batch 2, had the lowest whole-clip error (0.211 px) and beat Kalman on 14 of 20 clips. Corner L1 alone was much worse than either: the Kalman target is what makes the L1 step work.
---PAGE---
@kicker 14   /   REAL FOOTAGE AND NUS
# On genuinely shaky footage the hybrid halves the shake
On the 14 own real clips the methods were hard to separate. Most clips are calm, gimbal-like walks with little shake to remove. The median jitter left was about 92% of the input for every smoother. The street walk was the clearest real case: Kalman and the hybrid both nearly halved its jitter (0.664 → 0.343 and 0.354 px/frame²). The L1-based methods kept more picture (cropping 0.987 vs 0.985 for Kalman) and shrank under one frame per clip against about 13 for Kalman.
@figure docs/figures/compare_crowd.jpg | 120 | Figure 6. NUS crowd clip, same frame: input, Kalman (62% of the input jitter left), and the hybrid (30%). Chosen because the difference is easy to see; Table 6 covers all 24 clips.
@caption Table 6. NUS subset, mean over 24 clips. Shake left is the per-clip median of whole-frame jitter relative to the input.
@table
| Method | Stability ↑ | Jitter (px/f²) ↓ | Shake left ↓ | Cropping ↑ | Shrunk frames |
| Input | 0.115 | 5.95 | 100% | 1.000 | 0 |
| Gaussian | 0.199 | 5.27 | 83% | 0.949 | 102 |
| Kalman (RTS) | 0.210 | 5.21 | 79% | 0.951 | 96 |
| Adaptive Kalman | 0.208 | 5.00 | 72% | 0.952 | 69 |
| Corner L1 | 0.187 | 4.68 | 48% | 0.951 | 0.8 |
| Kalman → L1 hybrid | 0.198 | 4.64 | 47% | 0.950 | 1.0 |
@end
---PAGE---
@kicker 14   /   REAL FOOTAGE AND NUS
# Where the gain comes from
@figure docs/figures/nus_results.png | 250 | Figure 7. Left: median shake left per method. Right: mean whole-frame jitter per NUS category.
At equal cropping, the hybrid left about half of the input jitter, against four fifths for Kalman. It had the lowest jitter on 11 of 24 clips. The gains were largest on Regular walking (2.61 → 0.59, Kalman 1.42), Zooming (3.08 → 0.71, Kalman 1.42), and Running (12.9 → 8.9, Kalman 11.4) clips. The mechanism is the crop: the window-unaware smoothers had to shrink their corrections on 60–100 frames per clip, so shake returned exactly where it was strongest. On the stability score Kalman was slightly ahead (0.210 vs 0.198). Kalman leaves a smoother low-frequency path, while the hybrid removes more frame-to-frame shake. No method helped on Parallax and QuickRotation clips (§17).
---PAGE---
@kicker 15   /   COMPARISONS FROM THE CLASSROOM PRESENTATION
# Testing classical alternatives on eight clips
The 24-clip evaluation above remains the main real-video experiment. A smaller demonstration compared three actual outputs on each of eight prepared inputs: FFmpeg deshake with default settings, the Kalman RTS smoother, and the Kalman → L1 hybrid. The set used three Regular, one Crowd, one Running, and one Zooming clip from NUS and two 180-frame walking excerpts from Shakiness-QuAD [10, 13, 14]. Every prepared clip was 640 × 360. The NUS clips contributed up to their first 300 frames. FFmpeg deshake is an external block-matching baseline with mirrored border fill in its default configuration [24]. The input control and FFmpeg output were encoded with H.264 at CRF 18.
**Scoring for the presentation.** SIFT features and RANSAC homographies were estimated from the decoded videos by the same scorer for every method, inspired by the DIFRINT reference [23]. Cropping is the mean capped inverse scale from input-to-output homographies, and distortion is the worst valid ratio of the two absolute eigenvalues of each homography’s linear block. Stability is the mean of two low-frequency energy fractions, evaluated on accumulated translation magnitude and rotation. Each fraction uses the first five non-DC frequency bins. Failed inter-frame fits contribute identity transforms. The scorer also reports the RMS change of consecutive inter-frame translation vectors. The median of each method’s per-clip RMS divided by the input control gives shake left.
@caption Table 7. Same eight clips, measured from the video outputs. Shake left is a median. S, C, and D are clip means.
@table
| Method | Shake left ↓ | Stability S ↑ | Cropping C ↑ | Distortion D ↑ |
| Input | 100.0% | 0.734 | 1.000 | 0.999 |
| FFmpeg deshake | 99.4% | 0.712 | 1.000 | 0.997 |
| Kalman (RTS) | 59.5% | 0.810 | 0.958 | 0.999 |
| Kalman → L1 | 32.7% | 0.780 | 0.958 | 0.999 |
@end
The hybrid suppresses more sudden frame-to-frame displacement at nearly equal cropping to RTS, while RTS concentrates more energy at low frequencies. Low-frequency spectral concentration and short-term jitter can favor different paths. FFmpeg’s near-unity cropping score describes the apparent scale and cannot detect mirrored boundaries. The main NUS study uses tracked-point jitter and the project’s affine stability evaluator, so the percentages and stability scores stay with their own protocols.
---PAGE---
@kicker 15   /   COMPARISONS FROM THE CLASSROOM PRESENTATION
# FuSta with published outputs on the same clips
FuSta estimates dense warps from neighboring frames and learns how to fuse the warped content into a full-frame output [20]. RStab instead combines multiple frames using 3D geometry and learned rendering to preserve field of view and scene structure [21]. LightStab combines classical motion priors with unsupervised learning and causal inference [22]. These methods provide useful context for an offline CPU solution that gives up a small amount of field of view to avoid synthesizing pixels.
The classroom literature table cites NUS stability from Table 2 of Liu et al. [22], which reports 0.82 for the Grundmann L1 method, 0.86 for FuSta, 0.94 for RStab, and 0.90 for LightStab. Those are published benchmark scores. To make a paired comparison, four MP4s were taken from the FuSta authors’ project page. The two 640 × 360 panels were split from each 1290 × 360 video and re-encoded at H.264 CRF 16. The hybrid was then run on the decoded input panel. All three views were evaluated with the same scorer.
@caption Table 8. Four author-selected NUS demonstrations. Shake left is the median. S, C, and D are clip means.
@table
| Method | Shake left ↓ | Stability S ↑ | Cropping C ↑ | Distortion D ↑ |
| Input | 100.0% | 0.833 | 1.000 | 1.000 |
| FuSta published output | 37.8% | 0.897 | 0.992 | 0.955 |
| Kalman → L1 | 54.9% | 0.862 | 0.948 | 0.998 |
@end
@caption Table 9. Clip-level residual jitter as a fraction of each clip’s input.
@table
| NUS clip | FuSta ↓ | Kalman → L1 ↓ |
| Crowd_21 | 50.5% | 66.8% |
| Running_2 | 25.1% | 56.5% |
| Regular_18 | 16.9% | 26.4% |
| Zooming_9 | 73.6% | 53.4% |
@end
FuSta removes more shake and retains a wider picture on this sample. The hybrid scores closer to a shape-preserving warp and leaves less jitter on Zooming_9. The hybrid’s recorded CPU time averaged 4.78 seconds per clip during concurrent processing. The author-supplied FuSta outputs were scored without running the network, so there is no paired timing. The small, curated sample and web encoding limit claims to these examples.
---PAGE---
@kicker 16   /   SELF-CHECK
# A loophole found while watching the output
A zoom "pumping" was visible in the hybrid's demo output on a running clip. Measurement confirmed it: the hybrid's corrections zoomed in by 8–20% for most of nus_running_3 and shifted by up to 60 px against a 16 px margin. The corner rule only requires that the window's corners stay inside the source frame, and zooming in also satisfies that. The program had found a way to buy translation room by cutting more of the picture than the 10% budget allows, and the effective crop changed from frame to frame. The cropping score had shown this (0.86–0.91 on running clips against 0.95 for Kalman), but the summary had attributed the gain to planning alone.
@figure docs/figures/zoom_fix.jpg | 132 | Figure 8. The hybrid's crop window on the running clip before the fix (zoom +19.8%) and after it (bounded to ±2%).
The fix bounds the correction's log scale to ±2% in the linear program, a limit of the same kind as Grundmann et al.'s scale bounds [8]; Kalman's own corrections reach about 2% on the same clip. Because a similarity correction S P^-1 has log scale log s(S) − log s(P), this is a simple bound on one variable per frame. All studies were then re-run.
@table
| Measurement | Before the fix | After the fix |
| NUS shake left, hybrid (median) | 40% | 47% (Kalman 79%) |
| NUS cropping, hybrid | 0.939 | 0.950 (Kalman 0.951) |
| NUS stability, hybrid | 0.211 | 0.198 (Kalman 0.210) |
| NUS Running jitter, hybrid | 7.74 | 8.88 (Kalman 11.38) |
| Output sharpness (Laplacian var.) | 129 | 312 (input 386) |
@end
The advantage became smaller, but it is now obtained at the same crop as the other methods. The earlier claim that the hybrid also had the best stability score did not survive.
---PAGE---
@kicker 17   /   LIMITATIONS
# Where the method fails
**Long steady pans.** The L1 step adds small breakpoints to a constant-speed pan. On sealed batch 2 the hybrid's steady-pan error was 0.603 px against 0.336 px for Kalman. The adaptive Kalman or plain Kalman is the better choice for such footage.
**Quick rotation.** On QuickRotation clips every method left more whole-frame jitter than the input (input 9.57, Kalman 10.40, hybrid 11.42 px/frame²). A fast turn needs more room than a 10% crop gives, so all corrections are limited. The L1 methods then follow the turn in straight segments that the jitter measure penalizes.
**Parallax and depth.** One global transform per frame cannot move near and far objects differently. On NUS Parallax clips no method improved whole-frame jitter (input 3.59, Kalman 3.67, hybrid 3.75). On the own courtyard walk, all stabilized versions scored worse than the input at equal visible area (0.091 against 0.125–0.136 px/frame²), even with full tracking coverage. A mesh or 3D motion model, as in Bundled Camera Paths [10], is the natural next step.
**Blur, calm clips, and whole-frame jitter.** Motion blur inside a frame is not removed, and stabilized blurry frames look softer than shaky ones. Calm, gimbal-like clips leave little to remove, which is why the own real clips separate the methods so weakly. NUS jitter is measured on the whole frame, so walking people and depth effects inflate it for every method alike.
**Offline processing.** All smoothers are centered: the RTS pass and the linear program need the whole clip. A live stabilizer would need the causal Kalman filter alone, with its lag.
---PAGE---
@kicker 18   /   IMPLEMENTATION AND REPRODUCTION
# A demo application and recorded runs
Measured runs used Python 3.9.6, NumPy 2.0.2, OpenCV 4.12.0, and SciPy 1.13.1 on macOS (Apple M5); FFmpeg prepares footage and encodes the demo output. `stabilize.py` offers every smoother through one registry, `stabilizer/methods.py`.
@code python stabilize.py input.mp4 --output stable.mp4 --mode kalman-l1
@code python -m webapp.server        # then open http://127.0.0.1:8472
@figure docs/figures/demo_app.jpg | 135 | Figure 9. The demo web application after stabilizing a NUS crowd clip. It shows side-by-side, wipe, and stabilized-only views, frame stepping, motion charts, shake reduction, kept area, and shrunk frames.
@table
| Evidence | Revision and record |
| Component studies (LK/ORB, geometry, crop, direction persistence) | bafdd2d, e7680bd, 02e038d, d40d3d4 · docs/matcher-study, geometric-study, end-to-end, direction-persistence |
| Smoother calibration (development only) | e250263 · docs/hybrid/calibration.json; 6040dd7 · docs/adaptive-kalman/calibration.json |
| First sealed openings | 498f253 · docs/hybrid/fresh_holdout.json; abcf5b7 · docs/adaptive-kalman/fresh2_holdout.json |
| Re-measurement with zoom bound and new renderer | 2f3bf75 · docs/zoom-bound/ (both batches, real, NUS) |
| Pre-fix NUS and real runs, kept for comparison | c8f72b0 · docs/nus/; c5394de · docs/real-standard-metrics/ |
@end
The presentation comparisons used the application at 626f8db. Their per-clip results, input hashes, and commands are in `docs/sota/`.
---PAGE---
@kicker 19   /   CONTRIBUTIONS AND CONCLUSION
# What this project demonstrates
## Individual project scope
Yusuf Duman is the student for individual project ID22. The project covers framing the problem, building the pipeline, designing a fair evaluation, interpreting the evidence, and demonstrating the program. External algorithms, software, and data are credited in the references and the repository manifests, and every numerical claim is tied to a recorded run.
## Learning outcomes addressed
1. Explain how image gradients support sparse optical flow, why corners are trackable, and how a pyramid extends the trackable range.
2. Explain how RANSAC separates camera motion from moving objects, and when consensus can still pick the wrong motion.
3. Derive the correction C = S A^-1 and the crop test through its inverse, and predict when one global transform will fail (parallax).
4. Explain the trade-offs between moving averages, Gaussian weights, a Kalman smoother, and an L1 linear program, and why constraining the crop inside the optimizer changes results on shaky footage.
5. Design a fair evaluation with frozen settings and sealed tests, and report a failure and a correction alongside the gains.
## Conclusion
Classic image processing is enough for a useful stabilizer when the smoother respects the crop. Lucas–Kanade tracking with RANSAC gives a reliable global camera path. A Kalman target refined by an L1 program under the crop rule keeps intended starts and stops (about a third less transition error on two sealed batches). On the NUS benchmark it removes about half of the shake at the same crop, against a fifth for Kalman. The same-clip FuSta comparison shows the remaining gap in stabilization and field of view for this global CPU pipeline. Its weaknesses are steady pans, quick rotations, and depth. The natural next steps are a mesh or 3D motion model for parallax and a crop that can grow briefly during fast turns.
---PAGE---
@kicker REFERENCES
# Methods, software, and data
@ref [1] B. D. Lucas and T. Kanade. An Iterative Image Registration Technique with an Application to Stereo Vision. IJCAI, 1981. [Paper](https://www.ri.cmu.edu/pub_files/pub3/lucas_bruce_d_1981_1/lucas_bruce_d_1981_1.pdf)
@ref [2] J. Shi and C. Tomasi. Good Features to Track. CVPR, 1994. [DOI](https://doi.org/10.1109/CVPR.1994.323794)
@ref [3] J.-Y. Bouguet. Pyramidal Implementation of the Lucas–Kanade Feature Tracker: Description of the Algorithm. Intel Corporation, Microprocessor Research Labs, 2000.
@ref [4] M. A. Fischler and R. C. Bolles. Random Sample Consensus. Communications of the ACM 24(6), 1981. [DOI](https://doi.org/10.1145/358669.358692)
@ref [5] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski. ORB: An Efficient Alternative to SIFT or SURF. ICCV, 2011. [DOI](https://doi.org/10.1109/ICCV.2011.6126544)
@ref [6] R. E. Kalman. A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering 82(1), 1960. [DOI](https://doi.org/10.1115/1.3662552)
@ref [7] H. E. Rauch, F. Tung, and C. T. Striebel. Maximum Likelihood Estimates of Linear Dynamic Systems. AIAA Journal 3(8), 1965. [DOI](https://doi.org/10.2514/3.3166)
@ref [8] M. Grundmann, V. Kwatra, and I. Essa. Auto-Directed Video Stabilization with Robust L1 Optimal Camera Paths. CVPR, 2011. [Paper and citation](https://research.google/pubs/auto-directed-video-stabilization-with-robust-l1-optimal-camera-paths/)
@ref [9] Y. Matsushita, E. Ofek, W. Ge, X. Tang, and H.-Y. Shum. Full-Frame Video Stabilization with Motion Inpainting. IEEE TPAMI 28(7), 2006. [Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/10/fullframe_pami06.pdf)
@ref [10] S. Liu, L. Yuan, P. Tan, and J. Sun. Bundled Camera Paths for Video Stabilization. ACM Transactions on Graphics 32(4), 2013. [DOI](https://doi.org/10.1145/2461912.2461995)
@ref [11] F. S. de Souza and H. Pedrini. Digital Video Stabilization Based on Adaptive Camera Trajectory Smoothing. EURASIP Journal on Image and Video Processing, 2018. [DOI](https://doi.org/10.1186/s13640-018-0277-7)
@ref [12] X. Rao et al. Sim2RealVS: A New Benchmark for Video Stabilization with a Strong Baseline. WACV, 2023. [Paper](https://openaccess.thecvf.com/content/WACV2023/papers/Rao_Sim2RealVS_A_New_Benchmark_for_Video_Stabilization_With_a_Strong_WACV_2023_paper.pdf)
@ref [13] B.-E. Dakkar, A. Beghdadi, S. Colonnese, N. Iqbal, and A. Zerguine. Shakiness-QuAD, v1. Mendeley Data, 2024. CC BY 4.0. [Dataset](https://doi.org/10.17632/zndt65jb5s.1)
@ref [14] NUS video stabilization data set of [10], reorganized copy linked from the NNDVS project. No license is stated; used here for non-commercial course evaluation only. [Source](https://github.com/liuzhen03/NNDVS)
@ref [15] CrescentBeachProd. Old Bethpage Village Restoration Hewlett House. CC BY 4.0. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Old_Bethpage_Village_Restoration_Hewlett_House.webm)
@ref [16] Al Nash and BLM Montana/Dakotas. Fence line looking NW panning left. Public domain. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fence_line_looking_NW_panning_left_%2849717336301%29.webm)
@ref [17] OpenCV. Version 4.x API documentation. [Sparse optical flow](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) · [Feature matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)
@ref [18] P. Virtanen et al. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods 17, 2020 (linprog with the HiGHS solver). [DOI](https://doi.org/10.1038/s41592-019-0686-2)
@ref [19] CENG471 project repository. Clip credits, source links, revisions, and licenses are recorded in the manifests and study notes. [Repository](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization)
---PAGE---
@kicker REFERENCES
# Published comparisons and implementations
@ref [20] Y.-L. Liu, W.-S. Lai, M.-H. Yang, Y.-Y. Chuang, and J.-B. Huang. Hybrid Neural Fusion for Full-Frame Video Stabilization. ICCV, 2021. [Paper](https://arxiv.org/abs/2102.06205) · [Author demos](https://alex04072000.github.io/FuSta/) · [Reference code](https://github.com/alex04072000/FuSta)
@ref [21] Z. Peng et al. 3D Multi-frame Fusion for Video Stabilization. CVPR, 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Peng_3D_Multi-frame_Fusion_for_Video_Stabilization_CVPR_2024_paper.pdf) · [RStab reference code](https://github.com/pzzz-cv/RStab)
@ref [22] T. Liu et al. No Labels, No Look-Ahead: Unsupervised Online Video Stabilization with Classical Priors. CVPR, 2026. [Paper and Table 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_No_Labels_No_Look-Ahead_Unsupervised_Online_Video_Stabilization_with_Classical_CVPR_2026_paper.pdf) · [LightStab project](https://github.com/liutao23/LightStab)
@ref [23] J. Choi and I. S. Kweon. Deep Iterative Frame Interpolation for Full-Frame Video Stabilization. ACM Transactions on Graphics 39(1), 2020. [Paper](https://doi.org/10.1145/3363550) · [Academic-use metrics reference](https://github.com/jinsc37/DIFRINT/blob/8c9ff9b3465a89658e6b046c767e776615ec4ab2/metrics.py)
@ref [24] FFmpeg project. Deshake video filter, defaults and edge configuration. [Filter documentation](https://ffmpeg.org/ffmpeg-filters.html#deshake)
## How the external material was used
FuSta’s project page provided four already-rendered demo outputs. The comparison reuses the video panels for evaluation and attributes them to the authors. The official repositories were used to identify the methods and trace their outputs. RStab’s repository is MIT-licensed. No repository-level license was identified for FuSta or LightStab. Weights and model code from those three projects are outside the application’s dependencies. DIFRINT’s `metrics.py` was consulted for the measurement approach and the project ran its own SIFT/homography scorer. FFmpeg was called as a command-line dependency and its deshake filter was run with defaults.
