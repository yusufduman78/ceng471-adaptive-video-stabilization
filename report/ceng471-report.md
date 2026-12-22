@kicker CENG471   /   INDIVIDUAL TERM PROJECT
@space 66
# Adaptive Video Stabilization Using Image Processing Techniques
@space 12
Sparse optical flow, robust global motion, and crop-constrained Kalman → L1 smoothing
@space 64
@table
| Submission details | |
| Student | Yusuf Duman |
| Project | ID22 · Individual |
| Course | CENG471 · Introduction to Image Processing |
| Semester | Fall 2026–2027 |
| Application revision | 626f8db · experiment revisions on page 14 |
@end
@space 28
@ref [Project repository](https://github.com/yusufduman78/ceng471-adaptive-video-stabilization)
---PAGE---
@kicker 01   /   ABSTRACT AND INTRODUCTION
# Removing shake while keeping intent
Handheld footage combines purposeful camera movement with shake from footsteps and small rotations. This project implements an offline CPU stabilizer that takes a video and returns a steadier video, the motion estimates, and crop diagnostics. A sparse optical-flow front end estimates the camera motion. A Rauch–Tung–Striebel (RTS) smoother proposes a target trajectory, and an L1 program refines it while accounting for a shared 90% crop window. The project contribution is the combination of the target, crop constraints, and rendering checks within one evaluated pipeline.
On two sealed batches of 20 synthetic clips, the hybrid reduced error around motion starts and stops by 32% and 35% relative to standalone Kalman. On 24 NUS clips it retained a median 46.5% of input jitter, compared with 79.1% for Kalman at nearly the same cropping score. The hybrid was weaker on long steady pans. On four separate NUS examples, published FuSta outputs retained more of the picture and had less jitter overall. The hybrid scored closer to a shape-preserving warp.
**Keywords** · Video stabilization, pyramidal Lucas–Kanade, RANSAC, Kalman smoothing, L1 optimization, NUS
@table
| Research question | Test |
| Which correspondences recover camera motion reliably? | Compare LK and ORB under known motion, blur, low texture, and independently tracked real backgrounds. |
| Which global motion model is sufficient? | Compare translation, similarity, and affine fits on shift, rotation, zoom, and shear. |
| Can a crop-aware smoother preserve transitions? | Calibrate on development clips and measure whole-clip and transition errors on sealed known trajectories. |
| Does the smoother improve recorded video? | Score real footage, compare with classical baselines, and inspect paired FuSta outputs. |
@end
The report follows the pipeline from correspondence and geometry to the crop and renderer, then describes the data, metrics, results, and reproduction steps.
---PAGE---
@kicker 02   /   RELATED WORK
# How prior methods address shake
**Tracking and path smoothing.** Shi–Tomasi corners have strong gradients in two directions [2]. Lucas–Kanade uses local image gradients to estimate displacement [1, 3]. ORB instead uses detected keypoints and binary descriptors [5]. RANSAC identifies a shared geometric model despite outlier matches [4]. Kalman filtering and RTS smoothing offer a state-space estimate of motion [6, 7]. Grundmann et al. penalize the first three path derivatives in an L1 objective and plan a feasible crop [8]. Souza and Pedrini use a locally adaptive smoothing rule [11]. These approaches motivate the project’s combination of a Kalman target with a constrained L1 path.
**Border and depth handling.** Matsushita et al. fill missing borders with temporal motion inpainting [9]. Bundled Camera Paths represents each frame with a spatially varying warp and introduced the NUS evaluation data [10]. A mesh can better address depth-dependent motion, whereas the project’s global similarity preserves angles. Sim2RealVS motivates evaluating controlled synthetic paths alongside recorded footage [12].
**Recent learned methods.** DIFRINT uses temporal interpolation to retain the full frame [23]. FuSta warps neighboring frames using dense fields and learns to fuse the warped content [20]. RStab uses 3D multi-frame fusion and volume rendering [21]. LightStab uses classical priors and unsupervised learning for causal operation [22]. The classroom literature table cites Table 2 of Liu et al. [22].
@caption Table 1. Published NUS stability values from Liu et al. [22], using that paper’s benchmark protocol.
@table
| Grundmann L1 | FuSta | RStab | LightStab |
| 0.82 | 0.86 | 0.94 | 0.90 |
@end
The application uses OpenCV and SciPy [17, 18]. It calls FFmpeg externally [24]. FuSta contributed four published comparison clips. Its model, RStab, and LightStab are cited external work. RStab’s code is MIT-licensed. No repository-level license was identified for FuSta or LightStab. The project’s paper-style scorer follows the metric concept in DIFRINT’s academic-use `metrics.py` [23].
---PAGE---
@kicker 03   /   PROCESSING PIPELINE
# The stabilization pipeline
The smoothers receive the same measured path and use the same renderer.
@caption Table 2. Stages and the corresponding implementation entry points.
@table
| Stage | Operation | Code |
| 1 · Track | Detect corners and track frame-to-frame correspondences. | stabilizer/motion.py |
| 2 · Fit | Estimate a robust similarity in the current frame pair. | stabilizer/motion.py |
| 3 · Compose | Chain the pairwise transforms from the first frame. | stabilizer/trajectory.py |
| 4 · Smooth | Estimate the desired path using the selected method. | stabilizer/methods.py and l1_path.py |
| 5 · Render | Check the shared crop, warp, and encode. | stabilizer/render.py and stabilize.py |
@end
Let T(t) map points from frame t−1 to t. For homogeneous column vectors the measured path is A(t) = T(t) A(t−1), with A(0) = I. The desired path S(t) uses the same convention. The correction must map an input landmark at A(t)p to the intended position S(t)p.
@code C(t) = S(t) A(t)^(-1), so C(t) A(t) = S(t).
The inverse correction maps the output window corners back to the source. The path parameters are x and y shift of the frame center, unwrapped rotation, and log scale.
@figure docs/figures/virtual_camera.jpg | 112 | Figure 1. Left: window location in the source. Right: the corresponding stabilized view, with fixed reference lines. NUS footage [10, 14].
---PAGE---
@kicker 04   /   MOTION ESTIMATION AND GEOMETRY
# Finding the camera motion
The front end detects up to 350 Shi–Tomasi corners (quality 0.01, minimum spacing 8 px). Pyramidal LK estimates displacement from coarse to fine. At each scale the local brightness model relates intensity gradients to displacement. Coarser levels reduce the apparent jump between frames, and finer levels refine the estimate. Tracks are accepted only when the backward pass returns within 1.5 px of the start.
A similarity is determined by two distinct point matches. OpenCV tests hypotheses with RANSAC at a 2.5 px reprojection tolerance. The filter requires eight inliers, at least half of the candidates, finite entries, and positive determinant. A rejected pair contributes an identity step and is marked invalid. Large foreground objects can form a stronger consensus than the background. Sparse texture or blur can also leave too few matches.
@figure docs/figures/ransac_inliers.jpg | 220 | Figure 2. Street walk [13]. Teal tracks support the estimated motion. Coral tracks are rejected. The white arrow shows the fitted motion direction.
A translation has two parameters and cannot account for roll or zoom. Similarity adds rotation and uniform scale, preserving angles. Affine adds anisotropic scale and shear, increasing fit flexibility at the risk of stretching the image. Similarity handles the rotations and zooms of interest without introducing shear. A single global transform still cannot align multiple depth layers.
---PAGE---
@kicker 05   /   SMOOTHING BASELINES
# What the alternatives optimize
**Window methods.** The first fixed average used a ±0.25 s radius. A constant blend put 30% weight on a ±0.125 s average. The adaptive blend increased short-window weight when the before/after velocity difference exceeded local fluctuation. On 12 known-path cases the constant blend averaged 0.367 px, fixed 0.414 px, and adaptive 0.499 px. The adaptive rule improved abrupt transition error (0.353 vs 0.422 px for fixed), but slow oscillations could resemble purposeful pans. Direction persistence reduced stationary residual from 1.105 to 0.773 px in a later test. Giving the first adaptive rule a longer context produced the best mean in that comparison (0.763 px).
**Gaussian and Kalman.** The Gaussian baseline uses σ = 5.5 frames at 24 fps. Kalman uses a position/velocity state and corrects the prediction with the current measurement. The RTS backward pass uses future observations and reduces lag. The baseline process-noise setting was q = 25.1. Adaptive Kalman uses a calm q = 3 pass to estimate acceleration and raises q toward 100 where motion changes, with a 0.02 px/frame² reference threshold and temporal spreading.
**Corner L1.** The standalone linear program penalizes velocity, acceleration, and jerk, with a proximity term to the measured path. A stronger proximity term preserves more measured shake. A weaker one can drift from the intended path. This trade-off motivated using a Kalman-smoothed target.
@caption Table 3. Development calibration on 19 known-path clips, mean target RMS (px).
@table
| Method | Whole clip ↓ | Transitions ↓ |
| Kalman (q = 25.1) | 0.164 | 0.225 |
| Corner L1 (λ = 5) | 0.307 | 0.399 |
| Adaptive Kalman (q = 3 to 100) | 0.130 | 0.176 |
| Hybrid (q = 250, λ = 3) | 0.134 | 0.142 |
@end
---PAGE---
@kicker 06   /   PROPOSED METHOD
# A Kalman target with crop constraints
The hybrid runs a light RTS smoother with q = 250 to form a target K. It then solves a sparse L1 program for path p. The target supplies a trajectory that already attenuates jitter. The second stage selects a path near K that also accounts for the visible window.
@code Minimize 10·|Δp| + |Δ²p| + 100·|Δ³p| + 3·|p − K|.
The terms are summed over frames and the four path parameters. Rotation and log scale are multiplied by half the frame diagonal so their units reflect displacement near the image boundary. Each absolute value introduces a nonnegative variable with two linear inequalities. The penalties prefer intervals of zero velocity, acceleration, or jerk. Those intervals correspond to stationary shots, constant-speed motion, and smooth accelerations. SciPy’s HiGHS solver handles the sparse program [18].
## Spatial constraints
For each frame, the proposed source locations A(t) S(t)^(-1)c of the four crop corners c must remain within the source rectangle with a 0.25 px margin. Finite-difference Jacobians linearize the corner positions near A(t). This allocates room jointly between translation, rotation, and scale. The correction scale is bounded to ±2%. Because the corner constraints are linearized, the renderer then checks the exact transformations and adjusts any remaining infeasible frames.
@figure docs/figures/path_smoothing.jpg | 145 | Figure 3. Pan with a known intended path (dashed) and measured shake (red). Kalman (teal) and the hybrid (amber) smooth the path while following the pan.
---PAGE---
@kicker 07   /   CROP AND RENDERING
# One shared window, one resampling pass
The renderer starts with a centered window at the input aspect ratio and a 90% area floor. Inverse mapping sends its corners to a convex quadrilateral in the source. If a corner falls outside, bisection weakens the correction toward identity until it fits. The renderer then searches for the largest common crop supported by all applied corrections. A shrunk frame records where the requested correction was weakened.
@figure docs/figures/crop_budget.jpg | 155 | Figure 4. NUS walking clip. The coral area marks a frame where the Kalman correction would expose borders. The crop-aware hybrid keeps the illustrated window covered.
## Problems found in self-review
**Zoom pumping.** A running clip showed 8–20% scale changes. The corner rule could satisfy the crop constraints by zooming to create extra room for translation. Bounding the correction scale to ±2% reduced median NUS hybrid jitter improvement from about 60% to 53.5%, while its cropping score improved from 0.939 to 0.950. The report uses the corrected run, which follows the same settings on the previously opened clips.
**Resampling loss.** The first renderer warped and then resized the crop, applying bilinear interpolation twice. The final renderer composes the two mappings and samples once with Lanczos interpolation. In a recorded walking excerpt, Laplacian variance increased from 129 to 312 (input 386). This is a sharpness proxy for that clip. Earlier experiments retain the original two-pass option for reproduction.
---PAGE---
@kicker 08   /   DATASETS AND PROTOCOL
# Developing and evaluating on separate clips
@caption Table 4. Data partitions and input preparation.
@table
| Data | Preparation and role |
| 19 synthetic development clips | Known steady, abrupt and gradual motion profiles with added shake. Used to choose settings. |
| Sealed batch 1 · 20 clips | Seeds 2700–2719. First opening for the hybrid and classic baselines after settings were frozen. |
| Sealed batch 2 · 20 clips | Seeds 2800–2819. Rechecks the hybrid and evaluates adaptive Kalman after its development. |
| 14 recorded clips | Shakiness-QuAD and Wikimedia [13, 15, 16]. Prepared at 640 × 360, 30 fps. Background regions support independent tracking. |
| 24 NUS clips | Four clips from each of Regular, Running, Crowd, Parallax, QuickRotation, and Zooming. Up to 300 frames per clip, at most 640 px wide [10, 14]. |
| Presentation comparisons | Eight prepared clips for FFmpeg and Kalman. Four side-by-side author MP4s for FuSta at mixed frame rates [20]. |
@end
Synthetic clips simulate camera motion over textured images and store the intended transform per frame. Examples with the same profile can share texture and shake. They test paired motion conditions. Recorded clips have no ground-truth intent. Their preparation uses FFmpeg, preserves clip provenance, and removes audio where appropriate. The manifests give frame counts, sizes, source links, and hashes.
Shakiness-QuAD v1 is credited under CC BY 4.0. Wikimedia items retain their listed terms. The NUS archive is linked through NNDVS for course evaluation because no redistribution license is stated. For the extra classical comparison, the eight inputs consist of six selected NUS clips and two 180-frame Shakiness-QuAD walks at 640 × 360. For FuSta, each public 1290 × 360 side-by-side MP4 was split into two 640 × 360 panels, with 10 px discarded between them.
The zoom fix was made after opening NUS, so its results are a re-measurement. The four author-selected FuSta examples are exploratory. Neither sample is used to choose the final smoother settings.
---PAGE---
@kicker 09   /   EVALUATION METRICS
# Measuring residual shake and intent
**Known-path target error.** A 5 × 5 grid is transformed by the intended path and the estimated output path. RMS point distance in pixels measures error. The whole-clip score covers every frame. The transition score focuses on annotated windows where the camera starts or stops.
**Main real-clip jitter.** SIFT matches track points across three frames independently of the stabilizer’s LK correspondences. The correction is applied, and the second difference q(t+1) − 2q(t) + q(t−1) measures point acceleration. The per-frame median is aggregated by RMS (px/frame²). Background regions are defined for the recorded split. The NUS run uses the whole image and can be affected by moving people and depth changes. “Shake left” is the median of stabilized-to-input jitter ratios across clips.
**Main real-clip companion scores.** Input-to-output affine fits estimate inverse scale (cropping) and the weakest-to-strongest stretch ratio (distortion). Consecutive output fits estimate low-frequency motion energy (stability), taking the weakest x, y, or rotation score. Shrunk frames and retained area measure the burden on the renderer.
## Scoring the presentation’s paired outputs
The separate scorer uses SIFT and RANSAC homographies and follows the metric concept of DIFRINT [23]. It averages capped inverse scale for cropping, takes the minimum valid absolute eigenvalue ratio for distortion, and averages low-frequency energy fractions for accumulated translation magnitude and rotation. That fraction uses the first five non-DC frequency bins. Missing temporal fits contribute identity steps. Residual jitter is the RMS change of consecutive inter-frame translation vectors, divided by the input RMS for that clip.
These measures answer different questions. A smooth low-frequency camera path can score well in stability even when its short-term jitter is higher. Cropping measures apparent zoom. It cannot score the quality of a synthesized or mirrored border. The 24-clip NUS study, the presentation subsets, and the published benchmark each retain their own metric definitions and sampling protocol.
---PAGE---
@kicker 10   /   COMPONENT AND SYNTHETIC RESULTS
# Which choices preserved intended motion?
On known-motion stress pairs, LK reduced fit error relative to ORB under blur (0.045 vs 0.518 px) and foreground motion (0.114 vs 0.671 px). Both rejected all 44 low-texture stress pairs. On eight real clips, LK had lower background jitter in seven. Its median fit time was 3.52 ms per frame pair versus 9.79 ms for ORB on Apple M5.
In the geometry test translation left 2.479 px error on roll and 2.579 px on zoom. Similarity reduced them to 0.312 and 0.247 px. Affine was the only model that handled shear (0.590 px vs 3.216 px for similarity) and also retained less area in that test. The similarity model was selected for its coverage of typical camera motion and its shape preservation.
@caption Table 5. Frozen synthetic tests. Each cell is whole-clip / transition-window target RMS (px).
@table
| Smoother | Batch 1 (20 clips) | Batch 2 (20 clips) |
| Gaussian | 0.212 / 0.332 | 0.297 / 0.402 |
| Kalman (RTS) | 0.144 / 0.189 | 0.237 / 0.252 |
| Adaptive Kalman | — | 0.211 / 0.232 |
| Corner L1 | 0.288 / 0.328 | 0.425 / 0.471 |
| Kalman → L1 | 0.147 / 0.128 | 0.244 / 0.163 |
@end
The hybrid reduced transition error by 32% and 35% relative to RTS, while their whole-clip errors were close. On batch 2, a steady-pan subset favored Kalman (0.336 vs 0.603 px). Adaptive Kalman led that batch on mean whole-clip error. The poor standalone L1 result supports the choice of a Kalman target, and the transition result locates the hybrid’s benefit.
---PAGE---
@kicker 11   /   REAL FOOTAGE RESULTS
# The crop constraint matters on NUS
@caption Table 6. Corrected 24-clip NUS run. Shake left is a median. Other columns are clip means.
@table
| Method | Shake left ↓ | Stability ↑ | Cropping ↑ | Shrunk frames ↓ |
| Input | 100% | 0.115 | 1.000 | 0 |
| Gaussian | 83% | 0.199 | 0.949 | 102 |
| Kalman (RTS) | 79% | 0.210 | 0.951 | 96 |
| Adaptive Kalman | 72% | 0.208 | 0.952 | 69 |
| Corner L1 | 48% | 0.187 | 0.951 | 0.8 |
| Kalman → L1 | 47% | 0.198 | 0.950 | 1.0 |
@end
@figure docs/figures/nus_results.png | 165 | Figure 5. Left: median shake left by method. Right: mean jitter by NUS category, exposing the hard rotation and parallax cases.
The hybrid had the lowest jitter on 11 of 24 clips and needed roughly one shrunk frame per clip, compared with 96 for Kalman at a similar crop. The stability score favored Kalman. The methods were harder to separate on the 14 mostly calm real clips, where the median jitter left was around 92% for each smoother. On a shakier street walk, Kalman and the hybrid both nearly halved recorded background jitter (0.664 to 0.343 and 0.354 px/frame²).
Parallax jitter rose from 3.59 to 3.75 px/frame² for the hybrid. QuickRotation rose from 9.57 to 11.42 px/frame². Depth-dependent motion and the small crop budget explain why a single similarity can fail even when the optimizer is behaving as designed.
---PAGE---
@kicker 12   /   COMPARISONS FROM THE PRESENTATION
# FFmpeg and FuSta on shared inputs
The classical study processed each prepared input with FFmpeg’s default `deshake` (mirror edges), Kalman (RTS), and the hybrid. The control and FFmpeg output were encoded at H.264 CRF 18. For the FuSta study, each author-published pair was split and re-encoded at CRF 16, and the project stabilized the same input panel [20]. The models were evaluated from the resulting videos with the paper-style scorer on page 10.
@caption Table 7. Eight classical comparison clips. Shake left is a median. S, C, and D are clip means.
@table
| Method | Shake left ↓ | Stability S ↑ | Crop C ↑ | Shape D ↑ |
| Input | 100.0% | 0.734 | 1.000 | 0.999 |
| FFmpeg deshake | 99.4% | 0.712 | 1.000 | 0.997 |
| Kalman (RTS) | 59.5% | 0.810 | 0.958 | 0.999 |
| Kalman → L1 | 32.7% | 0.780 | 0.958 | 0.999 |
@end
@caption Table 8. Four FuSta author demos, with the same definitions as Table 7.
@table
| Method | Shake left ↓ | Stability S ↑ | Crop C ↑ | Shape D ↑ |
| Input | 100.0% | 0.833 | 1.000 | 1.000 |
| FuSta | 37.8% | 0.897 | 0.992 | 0.955 |
| Kalman → L1 | 54.9% | 0.862 | 0.948 | 0.998 |
@end
FuSta retained a wider field of view and left less jitter on Crowd_21, Running_2, and Regular_18. The hybrid scored closer to a shape-preserving warp overall and left less jitter on Zooming_9 (53.4% vs 73.6%). The hybrid averaged 4.78 seconds per clip while four clips were processed concurrently on the laptop. FuSta runtime was outside the paired measurement because the evaluated outputs were already published. The four curated examples and web encoding limit generalization.
---PAGE---
@kicker 13   /   REPRODUCTION, CONTRIBUTIONS, AND CONCLUSION
# Running the project and interpreting results
The archived core runs used Python 3.9.6, NumPy 2.0.2, OpenCV 4.12.0, and SciPy 1.13.1 on Apple M5 macOS. The application takes an MP4 or other FFmpeg-decodable video. It exports H.264 video and can write a side-by-side MP4 and JSON diagnostics. Install the Python packages in `requirements.txt` and use FFmpeg with libx264 on the path.
@code python -m pip install -r requirements.txt
@code python stabilize.py input.mp4 --output stable.mp4 --mode kalman-l1
@code python -m webapp.server
The web demo at http://127.0.0.1:8472 accepts an uploaded video or provided samples and shows comparison views, motion plots, and crop diagnostics.
@caption Table 9. Recorded revisions and where to reproduce the experiments.
@table
| Evidence | Revision and location |
| Smoother calibration | e250263 and 6040dd7 · docs/hybrid and docs/adaptive-kalman |
| Sealed first openings | 498f253 and abcf5b7 · first and second batch records |
| Corrected synthetic, real, and NUS results | 2f3bf75 · docs/zoom-bound |
| Classroom comparison application | 626f8db · per-clip data, hashes, and commands in docs/sota |
@end
**Individual contribution and learning outcomes.** Yusuf Duman presented and demonstrated individual project ID22. The project integrates the camera-motion, smoothing, crop, and rendering modules and evaluates their trade-offs with separate datasets. The work develops practical understanding of sparse tracking, robust fitting, transform composition, constrained smoothing, and reproducible testing.
**Conclusion and next steps.** The hybrid aids motion transitions and crop feasibility. Kalman remains strong on steady pans. The single global model leaves depth effects, and the offline smoother requires the full clip. A mesh or 3D model could address parallax, and causal smoothing with a variable crop could support low-latency use.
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
@ref [20] Y.-L. Liu, W.-S. Lai, M.-H. Yang, Y.-Y. Chuang, and J.-B. Huang. Hybrid Neural Fusion for Full-Frame Video Stabilization. ICCV, 2021. [Paper](https://arxiv.org/abs/2102.06205) · [Author demos](https://alex04072000.github.io/FuSta/) · [Reference code](https://github.com/alex04072000/FuSta)
@ref [21] Z. Peng et al. 3D Multi-frame Fusion for Video Stabilization. CVPR, 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Peng_3D_Multi-frame_Fusion_for_Video_Stabilization_CVPR_2024_paper.pdf) · [RStab reference code](https://github.com/pzzz-cv/RStab)
@ref [22] T. Liu et al. No Labels, No Look-Ahead: Unsupervised Online Video Stabilization with Classical Priors. CVPR, 2026. [Paper and Table 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_No_Labels_No_Look-Ahead_Unsupervised_Online_Video_Stabilization_with_Classical_CVPR_2026_paper.pdf) · [LightStab project](https://github.com/liutao23/LightStab)
@ref [23] J. Choi and I. S. Kweon. Deep Iterative Frame Interpolation for Full-Frame Video Stabilization. ACM Transactions on Graphics 39(1), 2020. [Paper](https://doi.org/10.1145/3363550) · [Academic-use metrics reference](https://github.com/jinsc37/DIFRINT/blob/8c9ff9b3465a89658e6b046c767e776615ec4ab2/metrics.py)
@ref [24] FFmpeg project. Deshake video filter, defaults and edge configuration. [Filter documentation](https://ffmpeg.org/ffmpeg-filters.html#deshake)
