# Literature Review Notes

**Research question.** Under the same minimum retained image area, how does adaptive smoothing compare with fixed-window smoothing on residual shake, preservation of deliberate pans, and processing time?

These notes support the report's Related Work section. The first two papers have full-text notes below. The Liu entry identifies a third paper to examine when designing the parallax tests.

## Reading list

| Source | Starting point | Question to investigate | Project connection |
| --- | --- | --- | --- |
| Grundmann, Kwatra, and Essa (2011), [Auto-Directed Video Stabilization with Robust L1 Optimal Camera Paths](https://research.google/pubs/auto-directed-video-stabilization-with-robust-l1-optimal-camera-paths/) | The method optimizes a camera path using penalties on its first three derivatives and includes framing constraints. | How does the optimized path behave during pans and at transitions between camera motions? | Test isolated shake and a deliberate pan with start and stop transitions. Compare the rationale for a global optimization with the local smoothing used in the project. |
| Matsushita et al. (2006), [Full-Frame Video Stabilization with Motion Inpainting](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/10/fullframe_pami06.pdf) | The method uses motion information from neighboring frames to fill missing image areas after stabilization. | What assumptions and failure cases do the authors report for filling borders? | Explain the border-handling trade-off and report retained image area with the project's shared crop policy. |
| Liu et al. (2013), [Bundled Camera Paths for Video Stabilization](https://www.microsoft.com/en-us/research/publication/bundled-camera-paths-video-stabilization/) | The method models motion with multiple spatially varying camera paths. | When do parallax or other spatially varying movements make a single global transform inadequate? | Use difficult real clips in the evaluation and discuss any visible limitations of the project's global model. |

**Implementation reference.** Use the [OpenCV optical flow documentation](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) for the Lucas–Kanade API and cite it where the report explains feature tracking.

## Notes to capture for each paper

1. Full citation and specific section, page, figure, or table supporting the note.
2. Problem, motion model, smoothing method, and border handling.
3. Datasets or test clips, comparison methods, metrics, and the reported results under those conditions.
4. Assumptions, limitations, and failure cases.
5. The design decision or test this evidence informs, including any difference between the paper's test conditions and ours.

When examining an external repository, record the authors, URL, license, relevant files, and any reuse or modifications. The planned project contribution is the fixed-versus-adaptive comparison on the same motion estimation and rendering pipeline, using controlled synthetic motion and documented real clips.


## Full-text reading notes

### Grundmann, Kwatra, and Essa (2011)

The method uses linear programming with L1 penalties on the first three derivatives of the camera path. A crop-window constraint bounds the feasible path. Section 5 and Figure 11 illustrate jitter and bounce reduction on YouTube Fan-Cam footage. The authors also show retargeting and compare selected examples with earlier methods. Section 6 identifies weak feature coverage, blur, and a lack of rigid structure as sources of unreliable motion estimates. The authors use an identity fallback on unreliable segments and note that cropping removes image content. These observations motivate track rejection, a reported fallback count, and an explicit crop budget in our baseline. Test transitions into and out of a deliberate pan on known trajectories to measure motion preservation in our own setup. [Paper](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/37041.pdf)

### Matsushita et al. (2006)

The authors align neighboring frames, use motion inpainting to reconstruct missing image areas, and use neighboring pixels to improve sharpness. Section 5 describes experiments on 30 clips totaling approximately 80 minutes. Section 5.2.1 uses five cropped clips with known border content and reports lower mean absolute intensity differences in filled areas than simple mosaicing. Section 6.1 discusses failures when a large moving foreground dominates global motion estimation or fast local motion causes incorrect alignment. Our renderer crops valid image content and records the retained fraction. A foreground-dominated clip will test whether the feature-based global model follows the background. [Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/10/fullframe_pami06.pdf)
