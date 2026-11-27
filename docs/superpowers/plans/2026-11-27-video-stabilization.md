# Adaptive Video Stabilization Implementation Plan

**Goal.** Build a command-line program that stabilizes handheld video and measure how adaptive smoothing affects camera shake, intentional motion, crop, and run time.

**Architecture.** Estimate motion once per pair of consecutive frames. Compose those estimates into a trajectory, apply either smoother to the same trajectory, then warp and crop frames using a shared output policy. Keep evaluation separate from rendering so it can compare the original and both stabilized variants on the same clips.

**Tech stack.** Python, OpenCV, NumPy, pytest, and Matplotlib for experiment plots.

**Project brief.** [README](../../../README.md)

**Research question.** Compared with fixed-window smoothing, how does adaptive smoothing affect residual shake and preservation of deliberate pans, and what does it cost in retained image area and processing time?

## Scope and completion criteria

- The first release processes short, single-shot, constant-frame-rate MP4s offline. Output is silent video at the input frame rate and frame dimensions. Hard cuts are split into separate clips during dataset preparation.
- The first working milestone produces a baseline result and side-by-side video with one documented command. The research milestone adds an adaptive mode and evaluates it with the same inputs as the baseline.
- The report, slides, user-facing messages, and project documentation are in English. Record sources, reuse, and licenses as they are introduced.
- Final hand-in includes the minimum 15-page PDF, slides, runnable code, setup commands, data or data links, and an identifiable Git revision. Rehearse a face-to-face presentation of at least 10 minutes, a live demo, and a 5-minute Q&A. The deadline in the course announcement is December 17, 2026.

## Task 1 · Produce a fixed-window baseline by December 2

**Files.** `requirements.txt` for dependencies, `stabilize.py` for the command-line entry point and video I/O, `stabilizer/motion.py` for frame-to-frame estimates, `stabilizer/trajectory.py` for trajectory and smoothing, `stabilizer/render.py` for warping and crop, and `tests/test_baseline.py` for regression checks.

- [ ] Start the literature review with the two papers in the README. For each, capture the problem, method, data, findings, limitations, and what informs this implementation. For each external repository examined, record its URL, authors, license, relevant files, and any code reused or adapted. Identify the original project work and cite outside material as it is introduced.
- [ ] Create a deterministic, textured synthetic MP4 with a known alternating horizontal displacement. Use separate in-memory synthetic frames to check motion estimation without codec artifacts. A 6 px right shift should be estimated within 1 px. A flat frame should return an identity transform with the estimate flagged as invalid.
- [ ] Implement `estimate_motion(previous_gray, current_gray)` returning a 3×3 previous-to-current similarity transform and a validity flag. Detect corners, track with pyramidal Lucas–Kanade, and fit with `estimateAffinePartial2D` and RANSAC. Log invalid estimates and use identity for those frame pairs.
- [ ] Implement `compose_path(transforms)` and `smooth_fixed(path, radius)`. Start at identity and left-compose each previous-to-current transform. Smooth x/y translation, unwrapped angle, and log scale with a centered moving average and edge padding. Start with a radius of roughly 0.25 seconds in frames, then keep the chosen baseline radius fixed across the final evaluation.
- [ ] Implement `correction_matrices(original, smoothed)` with `W[i] = S[i] @ inv(P[i])`, where `P` and `S` map the first frame into original and smoothed frame coordinates. `render_video(...)` applies `W[i]` with `warpAffine`. Find a centered crop with the original aspect ratio contained in every valid warped frame and resize it back to the input size. Record the retained area before resizing. Fail clearly if the clip has no usable common crop.
- [ ] Implement `python stabilize.py input.mp4 --mode fixed --output outputs/fixed.mp4 --comparison outputs/fixed-comparison.mp4`. Document setup and the command in English. An unreadable input or an unavailable writer should exit nonzero with a clear message.
- [ ] Verify with `python -m pytest tests/test_baseline.py -q`. Check that a known translation followed by rotation composes in the correct order and that the correction maps the original path to the smoothed path. Check that a two-frame clip retains both frames, an invalid input exits nonzero, known alternating shake decreases, and the crop introduces no border pixels. Reopen both MP4s and verify frame count, input-sized stabilized frames, and double-width comparison frames. Commit the baseline and its run instructions together.

## Task 2 · Add adaptive smoothing by December 7

**Files.** Extend `stabilizer/trajectory.py` and `stabilize.py`. Add focused trajectory checks in `tests/test_adaptive.py`.

- [ ] Define synthetic trajectories for a static camera with alternating shake and for a pan that starts and stops with shake superimposed. Save the intended trajectory independently of the noisy one.
- [ ] Implement `smooth_adaptive(path, short_radius, long_radius)` returning the smoothed path and short-window weights. In a local window, calculate the length of the sum of the x/y displacement vectors divided by the sum of their lengths. Use this ratio as the short-window weight and use zero when the sum of the lengths is zero. Blend the two smoothed paths in the same translation, angle, and log-scale coordinates as the baseline. Log the weights for trajectory plots.
- [ ] Expose `--mode adaptive` through the existing command. Record the radii and the exact blending rule. Tune on development clips and freeze the settings before final evaluation.
- [ ] Verify with `python -m pytest tests/test_adaptive.py -q`. Check that static input stays static, windows longer than the clip return the original frame count with finite values, and the pan fixture receives greater short-window weight during sustained motion than during alternating shake. Run both CLI modes on the same clip and check the output files. Commit the adaptive mode and its checks together.

## Task 3 · Run the comparison by December 11

**Files.** Create `data/README.md` for provenance, `data/clips.csv` for the clip manifest, `evaluate.py` for the repeatable comparison, and `docs/results.md` for findings. Store locally generated media under the ignored `outputs/` directory.

- [ ] Assemble synthetic static and pan-with-start/stop cases plus short real clips of stationary handheld footage, panning, walking, and difficult scenes with blur or a moving foreground. Use CSV columns `clip_id,path,split,scenario,truth_path`. Leave `truth_path` empty for real clips. Record sources, licenses, resolution, fps, and frame ranges by clip ID. Keep final clips out of parameter tuning.
- [ ] Compare original input, fixed smoothing, and adaptive smoothing. For synthetic clips, apply each correction to the known input motion and calculate RMS point displacement from the intended path on a fixed grid, before crop-resize. For real clips, use a common set of valid background tracks to calculate residual high-frequency motion before crop-resize and review pans visually. Mark missing or unreliable tracking rather than interpreting it as low jitter.
- [ ] Report retained image area as crop area divided by original frame area. Time each stabilization run from input opening to writer close on the same machine and divide by frames processed. Use the median of three runs for each configuration and report software versions and hardware.
- [ ] Use `python evaluate.py --manifest data/clips.csv --output-dir outputs/evaluation` as the reproducible entry point. Verify that it produces a table by clip and mode, the settings used, and trajectory plots for representative clips. Check the synthetic metric on a zero-shake clip and confirm it is zero when the correction is identity. Document cases where fixed smoothing equals or outperforms the adaptive mode.

## Task 4 · Prepare the report, slides, and live demo by December 16

- [ ] By December 15, draft the report using the course's required sections. Include the cover page with student and group details, abstract and keywords, introduction, related work, methodology, datasets and preparation, implementation, experiments and results, discussion, individual contributions and learning outcomes, conclusion and future work, and references and supporting material. Connect each main algorithm to the source code and explain its inputs, outputs, parameters, and edge handling. Use numbered figures and tables for original frames, intermediate stages, final outputs, and measured results. Draft slides using the same findings.
- [ ] Rehearse with one deliberate pan and a second clip that shows a limitation. Run from the documented command, show inputs, intermediate tracks or trajectories, and outputs, then navigate to the motion estimation, smoothing, and warping code. Practice explaining why the parameters and metrics were chosen and what a failure case reveals during the Q&A.
- [ ] By December 16, repeat setup and the demo in a fresh environment. Record the OS, Python and dependency versions, and hardware. Check the PDF page count, slide timing, data access, and repository instructions. Verify that the submitted code, the demonstration, and the reported experiments correspond to the same identifiable revision and settings.
