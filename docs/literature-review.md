# Literature Review Notes

**Research question.** Compared with fixed-window smoothing, how does adaptive smoothing affect residual shake and preservation of deliberate pans, and what does it cost in retained image area and processing time?

These are starting notes for the report's Related Work section. The source list and reading questions are in place. Detailed notes on the experiments, datasets, and limitations are pending.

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
