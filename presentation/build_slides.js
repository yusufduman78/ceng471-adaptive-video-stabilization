/* CENG471 slide deck: dark, cinematic, with animated GIFs of the real pipeline.
 *
 * Usage (from the repository root, after presentation/make_media.py and capture_demo.mjs):
 *   cd presentation && npm install && cd ..
 *   node presentation/build_slides.js [outputs/presentation-media] [outputs/presentation/CENG471-Slides.pptx]
 *
 * Numbers on the slides come from docs/zoom-bound/ (re-measured at 2f3bf75) and the
 * synthetic sealed batches in docs/zoom-bound/fresh*_holdout.json.
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const media = path.resolve(process.argv[2] || "outputs/presentation-media");
const output = path.resolve(process.argv[3] || "outputs/presentation/CENG471-Slides.pptx");

// Palette: ink background, amber = our method, teal = agrees with the camera, coral = shake.
const INK = "0F1419", PANEL = "1A232D", LINE = "2A3642", PAPER = "F2F5F7", MUTED = "9FB0C0",
  SOFT = "C9D3DC", AMBER = "F2A541", TEAL = "3CC6B5", CORAL = "E5534B", STEEL = "6C8AA6";
const THEME = {
  name: "CENG471 Viewfinder",
  colors: { dk1: INK, lt1: PAPER, dk2: PANEL, lt2: SOFT, accent1: AMBER, accent2: TEAL, accent3: CORAL,
    accent4: STEEL, accent5: MUTED, accent6: LINE, hlink: AMBER, folHlink: TEAL },
};
const FONT = "Calibri";
const W = 13.333, LEFT = 0.75, RIGHT = W - 0.75, CONTENT = RIGHT - LEFT;

const p = new pptxgen();
p.layout = "LAYOUT_WIDE";
p.author = "Yusuf Duman";
p.title = "Adaptive Video Stabilization Using Image Processing Techniques";
p.subject = "CENG471 individual term project ID22";
p.company = "CENG471";
p.lang = "en-US";
p.theme = { headFontFace: FONT, bodyFontFace: FONT, lang: "en-US" };

p.defineSlideMaster({
  title: "Viewfinder",
  background: { color: INK },
  objects: [
    { placeholder: { text: "", options: { name: "headline", type: "title", x: LEFT, y: 0.42, w: CONTENT, h: 0.8,
      fontFace: FONT, fontSize: 32, bold: true, color: PAPER, margin: 0, valign: "middle" } } },
    { text: { text: "CENG471  ·  Adaptive Video Stabilization  ·  Yusuf Duman  ·  ID22", options: {
      x: LEFT, y: 7.02, w: 8, h: 0.22, fontFace: FONT, fontSize: 10, color: STEEL, margin: 0 } } },
  ],
  slideNumber: { x: RIGHT - 0.6, y: 7.02, w: 0.6, h: 0.22, fontFace: FONT, fontSize: 10, color: STEEL, align: "right" },
});
p.defineSlideMaster({ title: "Cover", background: { color: INK }, objects: [] });

// ------------------------------------------------------------------ helpers
function text(s, value, x, y, w, h, options = {}) {
  s.addText(value, { x, y, w, h, isTextBox: true, margin: 0, fontFace: FONT, fontSize: 16, color: PAPER,
    valign: "top", ...options });
}
function imageSize(file) {
  const data = fs.readFileSync(file);
  if (file.endsWith(".gif")) return [data.readUInt16LE(6), data.readUInt16LE(8)];
  return [data.readUInt32BE(16), data.readUInt32BE(20)];
}
function brackets(s, x, y, w, h, color = AMBER) {
  const arm = Math.min(0.32, w / 6, h / 6), gap = 0.09;
  const [l, t, r, b] = [x - gap, y - gap, x + w + gap, y + h + gap];
  const segments = [
    [l, t, arm, 0], [l, t, 0, arm], [r - arm, t, arm, 0], [r, t, 0, arm],
    [l, b, arm, 0], [l, b - arm, 0, arm], [r - arm, b, arm, 0], [r, b - arm, 0, arm],
  ];
  for (const [sx, sy, dw, dh] of segments) {
    s.addShape(p.ShapeType.line, { x: sx, y: sy, w: dw, h: dh, line: { color, width: 2.25 }, objectName: "Viewfinder mark" });
  }
}
/** Fit a picture inside a box, keep its ratio, frame it with viewfinder marks. Returns the placed rectangle. */
function picture(s, name, x, y, w, h, { align = "center", alt, color = AMBER } = {}) {
  const file = path.join(media, name);
  const [pw, ph] = imageSize(file);
  const ratio = pw / ph;
  const iw = Math.min(w, h * ratio), ih = iw / ratio;
  const ix = align === "left" ? x : align === "right" ? x + w - iw : x + (w - iw) / 2;
  const iy = y + (h - ih) / 2;
  s.addImage({ path: file, x: ix, y: iy, w: iw, h: ih, altText: alt || name, objectName: name });
  brackets(s, ix, iy, iw, ih, color);
  return { x: ix, y: iy, w: iw, h: ih };
}
function panel(s, x, y, w, h, fill = PANEL, line = fill) {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: line, width: 1 },
    objectName: "Panel" });
}
function dot(s, x, y, color, size = 0.16) {
  s.addShape(p.ShapeType.ellipse, { x, y, w: size, h: size, fill: { color }, line: { color }, objectName: "Marker" });
}
/** Heading + body pairs stacked in a column, each led by a colored marker. */
function points(s, items, x, y, w, { gap = 0.28, headSize = 18, bodySize = 15, bodyH = 0.78 } = {}) {
  let yy = y;
  for (const [head, body, color = AMBER, h = bodyH] of items) {
    dot(s, x, yy + 0.09, color);
    text(s, head, x + 0.34, yy, w - 0.34, 0.36, { fontSize: headSize, bold: true, color });
    text(s, body, x + 0.34, yy + 0.4, w - 0.34, h, { fontSize: bodySize, color: SOFT });
    yy += 0.4 + h + gap;
  }
  return yy;
}
function stat(s, x, y, w, big, label, color = AMBER, { bigSize = 40, labelH = 0.7 } = {}) {
  text(s, big, x, y, w, 0.7, { fontSize: bigSize, bold: true, color, valign: "bottom" });
  text(s, label, x, y + 0.78, w, labelH, { fontSize: 14, color: SOFT });
}
function caption(s, value, y = 6.62) {
  text(s, value, LEFT, y, CONTENT, 0.28, { fontSize: 11, color: STEEL, italic: true });
}
let section = null;
function begin(title) { section = title; p.addSection({ title }); }
function slide(title) {
  const s = p.addSlide({ masterName: "Viewfinder", sectionTitle: section });
  s.addText(title, { placeholder: "headline" });
  return s;
}
function notes(s, timing, body) { s.addNotes(`${timing}\n\n${body}`); }
const chartText = { catAxisLabelColor: SOFT, valAxisLabelColor: MUTED, catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT,
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, dataLabelColor: PAPER, dataLabelFontFace: FONT, dataLabelFontSize: 13,
  legendColor: SOFT, legendFontFace: FONT, legendFontSize: 13, titleColor: PAPER, titleFontFace: FONT, titleFontSize: 15,
  valGridLine: { color: LINE, size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: false, valAxisLineShow: false,
  plotArea: { fill: { color: INK } } };

// ------------------------------------------------------------------ 1. cover
begin("Opening");
{
  const s = p.addSlide({ masterName: "Cover", sectionTitle: section });
  text(s, "CENG471 IMAGE PROCESSING  ·  INDIVIDUAL PROJECT ID22", LEFT, 0.62, 9, 0.3,
    { fontSize: 13, bold: true, color: AMBER, charSpacing: 2 });
  text(s, "Adaptive Video Stabilization", LEFT, 0.98, CONTENT, 0.85, { fontSize: 46, bold: true, valign: "middle" });
  text(s, "Optical flow, RANSAC, and a Kalman → L1 camera path that plans its own crop", LEFT, 1.86, CONTENT, 0.45,
    { fontSize: 20, color: SOFT });
  picture(s, "hero_walk.gif", LEFT + 0.1, 2.62, CONTENT - 0.2, 3.45, { alt: "Shaky input and stabilized output of a NUS street walking clip, side by side" });
  text(s, "Yusuf Duman", LEFT, 6.38, 5, 0.36, { fontSize: 18, bold: true });
  text(s, "Fall 2026–2027", LEFT, 6.72, 5, 0.3, { fontSize: 14, color: MUTED });
  text(s, "Left: input  ·  Right: stabilized (NUS dataset, Liu et al. 2013)", RIGHT - 6, 6.45, 6, 0.3,
    { fontSize: 12, color: STEEL, align: "right", italic: true });
  notes(s, "0:00–0:30 · 30 seconds",
    "Introduce the project: adaptive video stabilization with classic image processing, no deep learning. The clip behind me is a real handheld walking video from the NUS stabilization dataset; the right side is our output. In the next eleven minutes: how the motion is measured, how the smoother decides what is shake, how we tested it honestly, and a live demo.");
}

// ------------------------------------------------------------------ 2. problem
begin("Problem and pipeline");
{
  const s = slide("Shake must go, the camera's intent must stay");
  points(s, [
    ["Shake", "Fast, unwanted jitter from the hand or the stride.", CORAL],
    ["Intent", "Pans, walking, zooming: motion the viewer should still see, including sudden starts and stops.", PAPER],
    ["Crop budget", "At most 10% of the picture may be cut away to hide the moving borders.", AMBER],
  ], LEFT, 1.62, 4.6, { bodyH: 0.82 });
  const r = picture(s, "path_smoothing.gif", 5.75, 1.55, 6.8, 4.75, { alt: "Animated plot of a shaky measured path, the intended pan, and the Kalman and hybrid paths" });
  text(s, "A known path: follow the pan and its sudden start and stop, ignore the shake.", r.x, r.y + r.h + 0.2, r.w, 0.3,
    { fontSize: 13, color: MUTED, italic: true });
  notes(s, "0:30–1:15 · 45 seconds",
    "The core difficulty: a walking camera moves for two reasons. Shake is fast and unwanted. Intent is the pan or the walk, and it can start and stop suddenly. If we smooth too much we drag the pan; too little and the shake stays. And we may only crop away ten percent of the picture. The animation shows a measured path in red, the intended pan as a dashed line, and two smoothers that follow the intent.");
}

// ------------------------------------------------------------------ 3. pipeline
{
  const s = slide("Five steps from shaky frames to a steady video");
  const steps = [
    ["Track", "Lucas–Kanade optical flow", "Up to 350 corners followed into the next frame and checked backward."],
    ["Fit motion", "RANSAC similarity", "Shift, rotation and zoom of the camera; moving cars and people are rejected."],
    ["Camera path", "Chained transforms", "Frame-to-frame motions add up to the path the camera actually took."],
    ["Smooth", "Kalman → L1 hybrid", "Keeps pans and stops, removes the shake, and plans the crop."],
    ["Crop & render", "One shared 90% crop", "Each frame is warped once (Lanczos) and cropped to a common window."],
  ];
  const cw = 2.2, gap = (CONTENT - 5 * cw) / 4, y = 1.75, h = 3.6;
  steps.forEach(([name, method, body], i) => {
    const x = LEFT + i * (cw + gap);
    const ours = i === 3;
    panel(s, x, y, cw, h, ours ? "2B2618" : PANEL, ours ? AMBER : PANEL);
    s.addShape(p.ShapeType.ellipse, { x: x + 0.22, y: y + 0.25, w: 0.56, h: 0.56, fill: { color: ours ? AMBER : INK },
      line: { color: AMBER, width: 1.5 }, objectName: "Step number" });
    text(s, String(i + 1), x + 0.22, y + 0.25, 0.56, 0.56, { fontSize: 20, bold: true, color: ours ? INK : AMBER, align: "center", valign: "middle" });
    text(s, name, x + 0.22, y + 1.02, cw - 0.4, 0.4, { fontSize: 20, bold: true });
    text(s, method, x + 0.22, y + 1.45, cw - 0.4, 0.5, { fontSize: 14, bold: true, color: ours ? AMBER : TEAL });
    text(s, body, x + 0.22, y + 2.02, cw - 0.4, 1.4, { fontSize: 14, color: SOFT });
    if (i < 4) text(s, "›", x + cw, y + h / 2 - 0.3, gap, 0.6, { fontSize: 30, color: STEEL, align: "center", valign: "middle" });
  });
  text(s, "Steps 1–3 measure how the camera moved. Step 4 is where the project's contribution lies. Step 5 makes it visible.",
    LEFT, 5.75, CONTENT, 0.4, { fontSize: 16, color: SOFT });
  notes(s, "1:15–2:00 · 45 seconds",
    "The whole system in five steps. First we track points with optical flow, then fit one global camera motion per frame with RANSAC, chain those into a camera path, smooth the path, and finally warp and crop every frame. The first three steps are standard measurement. Step four, the smoother, is where I spent most of the project, and step five is where the result becomes visible. The next slides show each step on real footage.");
}

// ------------------------------------------------------------------ 4. LK
{
  const s = slide("Lucas–Kanade follows corners from frame to frame");
  picture(s, "flow_arrows.gif", LEFT + 0.1, 1.55, 7.3, 4.75, { align: "left", alt: "Optical flow arrows on a street walk" });
  points(s, [
    ["Corners", "Up to 350 Shi–Tomasi corners: places where brightness changes in two directions.", AMBER],
    ["Pyramidal LK", "Each corner is searched again in the next frame, coarse to fine, so larger motions are caught.", AMBER],
    ["Forward–backward check", "A point is kept only if tracking it back lands within 1.5 px of its start.", AMBER],
  ], 8.45, 1.62, RIGHT - 8.45, { bodyH: 0.9 });
  caption(s, "Street walk from Shakiness-QuAD v1 (Dakkar et al. 2024, CC BY 4.0). Arrows are drawn 4× longer than the motion.");
  notes(s, "2:00–2:45 · 45 seconds",
    "Every arrow is one tracked corner: where it was in the previous frame and where it is now, drawn four times longer so you can see it. Lucas–Kanade assumes a small patch keeps its brightness while it moves and solves for the shift. The pyramid lets it catch larger motions. The forward–backward check throws away points that do not track back to where they started. Notice the van and the pedestrians: their arrows disagree with the background. That is the next step.");
}

// ------------------------------------------------------------------ 5. RANSAC
{
  const s = slide("RANSAC keeps the points that move with the camera");
  points(s, [
    ["Model", "One similarity transform per frame: x and y shift, rotation, zoom.", PAPER],
    ["Random consensus", "Fit to two random matches, count who agrees within 2.5 px, repeat, keep the best fit.", PAPER],
    ["Agree", "Background points: they describe the camera.", TEAL, 0.42],
    ["Rejected", "The passing van and walking people move on their own.", CORAL, 0.42],
  ], LEFT, 1.62, 4.35, { bodyH: 0.78, gap: 0.2 });
  picture(s, "ransac_inliers.gif", 5.35, 1.55, RIGHT - 5.35 - 0.1, 4.75, { align: "right", alt: "RANSAC inliers in teal and outliers in coral on a street walk" });
  caption(s, "Same clip. The white arrow is the fitted camera motion, drawn 25× longer.");
  notes(s, "2:45–3:30 · 45 seconds",
    "We want the motion of the camera, not of the objects. RANSAC picks two matches at random, fits a similarity, and counts how many other points agree within 2.5 pixels. After many tries it keeps the fit with the most support. Teal points agree with the camera; coral points, mostly on the van and the people, are rejected. Chaining these per-frame motions gives the camera path.");
}

// ------------------------------------------------------------------ 6. smoothers
begin("The smoother");
{
  const s = slide("The smoother separates shake from intent");
  const cards = [
    ["Kalman (RTS)", TEAL, "Assumes nearly constant velocity. A forward and a backward pass give a smooth path.",
      "+ smooth and fast", "− rounds off starts and stops; ignores the crop"],
    ["L1 optimal path", STEEL, "Grundmann et al. 2011: a linear program prefers still, constant-speed and easing pieces.",
      "+ keeps the crop corners inside the frame", "− alone it stays close to the shaky path"],
    ["Kalman → L1 (ours)", AMBER, "Kalman gives a smooth target. L1 fits clean pieces close to it, under the crop rule.",
      "+ sharp transitions, planned crop", "− weaker on long steady pans"],
  ];
  const cw = (CONTENT - 2 * 0.3) / 3, y = 1.6, h = 3.35;
  cards.forEach(([name, color, body, plus, minus], i) => {
    const x = LEFT + i * (cw + 0.3);
    const ours = i === 2;
    panel(s, x, y, cw, h, ours ? "2B2618" : PANEL, ours ? AMBER : PANEL);
    text(s, name, x + 0.3, y + 0.25, cw - 0.6, 0.45, { fontSize: 22, bold: true, color });
    text(s, body, x + 0.3, y + 0.85, cw - 0.6, 1.15, { fontSize: 15, color: PAPER });
    text(s, plus, x + 0.3, y + 2.1, cw - 0.6, 0.5, { fontSize: 14, color: TEAL });
    text(s, minus, x + 0.3, y + 2.6, cw - 0.6, 0.6, { fontSize: 14, color: CORAL });
  });
  panel(s, LEFT, 5.3, CONTENT, 1.05, "141B22", LINE);
  text(s, [
    { text: "minimize  ", options: { color: MUTED } },
    { text: "10·|velocity| + 1·|acceleration| + 100·|jerk| + 3·|path − Kalman target|", options: { color: PAPER, bold: true, breakLine: true } },
    { text: "subject to  ", options: { color: MUTED } },
    { text: "crop corners inside every frame,  correction zoom within ±2%", options: { color: AMBER } },
  ], LEFT + 0.35, 5.42, CONTENT - 0.7, 0.85, { fontSize: 14, fontFace: "Courier New", valign: "middle" });
  notes(s, "3:30–4:30 · 60 seconds",
    "Three smoothers matter for the story. Kalman with a Rauch–Tung–Striebel backward pass is smooth and cheap, but it rounds off sudden starts and it knows nothing about the crop. The L1 optimal path of Grundmann and colleagues is a linear program: absolute values of velocity, acceleration and jerk make it prefer exactly still, constant-speed, or easing segments, and it can constrain the crop corners. Our hybrid uses Kalman to propose a smooth target and lets L1 fit clean pieces close to that target while respecting the crop. The bottom line is the exact objective with its weights; all settings were chosen on development clips only.");
}

// ------------------------------------------------------------------ 7. virtual camera
{
  const s = slide("The crop is a virtual camera inside each frame");
  picture(s, "virtual_camera.gif", LEFT + 0.1, 1.5, CONTENT - 0.2, 3.35, { alt: "NUS zooming clip: input frame with the moving crop window, and the stabilized output with fixed reference lines" });
  const y = 5.2, cw = (CONTENT - 2 * 0.4) / 3;
  stat(s, LEFT, y, cw, "90%", "of the picture is kept, through one window shared by all frames.");
  stat(s, LEFT + cw + 0.4, y, cw, "W = S · P⁻¹", "the correction moves the window against the shake (S smooth, P measured).", AMBER, { bigSize: 32 });
  stat(s, LEFT + 2 * (cw + 0.4), y, cw, "1 warp", "per frame with Lanczos resampling: sharper than warping and then resizing.");
  notes(s, "4:30–5:10 · 40 seconds",
    "Here is what stabilization physically does. The output is a fixed window covering ninety percent of the frame. For every frame the correction, smooth path times the inverse of the measured path, moves that window against the shake, so what the window sees is steady. The catch: the window must stay inside the frame, otherwise black borders appear. That constraint is the subject of the next slide.");
}

// ------------------------------------------------------------------ 8. crop budget
{
  const s = slide("Kalman asks for more room than the crop allows");
  picture(s, "crop_budget.gif", LEFT + 0.1, 1.5, CONTENT - 0.2, 3.5, { alt: "Fixed output window with the corrected frame behind it: Kalman leaves gaps and must shrink, the hybrid always covers the window" });
  const y = 5.25, cw = (CONTENT - 2 * 0.4) / 3;
  stat(s, LEFT, y, cw, "109 / 247", "frames where Kalman's correction had to be shrunk on this walking clip, so shake returns.", CORAL);
  stat(s, LEFT + cw + 0.4, y, cw, "0", "shrunk frames for Kalman → L1 on the same clip: the window is planned inside.", AMBER);
  stat(s, LEFT + 2 * (cw + 0.4), y, cw, "96 vs 1", "shrunk frames per clip, Kalman vs hybrid, over 24 NUS clips.", PAPER);
  notes(s, "5:10–5:55 · 45 seconds",
    "Here the output window stays still and the corrected frame moves behind it. When the frame Kalman asks for does not cover the window, a gap appears, the border turns red, and the renderer has to shrink that correction, so the shake comes back on that frame. The bar underneath marks every shrunk frame in red. On this NUS walking clip that happened on 109 of 247 frames. The hybrid's L1 step knows the frame boundary, so its frame always covers the window and its bar stays clean. Across 24 NUS clips: about 96 shrunk frames per clip for Kalman, about one for the hybrid. This is the main mechanical reason for the results that follow.");
}

// ------------------------------------------------------------------ 9. protocol
begin("Evaluation");
{
  const s = slide("Settings were frozen before any test data was opened");
  const nodes = [
    ["Develop", "19 synthetic clips with a known true path: choose every setting here."],
    ["Freeze", "Commit and push the settings before opening a test set."],
    ["Sealed batch 1", "20 new synthetic clips: test the hybrid once."],
    ["Sealed batch 2", "20 more: test adaptive Kalman, repeat the hybrid."],
    ["Real footage", "14 own clips and 24 NUS benchmark clips, standard metrics."],
  ];
  const y = 2.2, cw = 2.25, gap = (CONTENT - 5 * cw) / 4;
  s.addShape(p.ShapeType.line, { x: LEFT + 0.3, y: y, w: CONTENT - 0.6, h: 0, line: { color: STEEL, width: 2 }, objectName: "Timeline" });
  nodes.forEach(([name, body], i) => {
    const x = LEFT + i * (cw + gap);
    const color = i < 2 ? TEAL : i < 4 ? AMBER : PAPER;
    s.addShape(p.ShapeType.ellipse, { x: x + 0.05, y: y - 0.17, w: 0.34, h: 0.34, fill: { color }, line: { color: INK, width: 3 }, objectName: "Timeline node" });
    text(s, name, x, y + 0.4, cw, 0.4, { fontSize: 19, bold: true, color });
    text(s, body, x, y + 0.85, cw, 1.3, { fontSize: 14, color: SOFT });
  });
  panel(s, LEFT, 4.55, CONTENT, 1.35, PANEL);
  text(s, [
    { text: "Two kinds of evidence\n", options: { bold: true, color: AMBER, fontSize: 17 } },
    { text: "Synthetic clips have a known true path, so the error is measured in pixels. Real clips have no ground truth, so we use the standard scores of Liu et al. (2013) — stability, cropping, distortion — and the leftover jitter of background tracks.", options: { color: PAPER, fontSize: 15 } },
  ], LEFT + 0.35, 4.72, CONTENT - 0.7, 1.05, { valign: "top" });
  notes(s, "5:55–6:35 · 40 seconds",
    "To avoid fooling myself I separated development from testing. Every setting was chosen on 19 development clips, frozen, and pushed to the repository before a sealed test batch was opened, and each sealed batch was used once. Synthetic clips give exact error because we know the true path. Real footage has no truth, so we use the metrics from the NUS paper plus independent background jitter.");
}

// ------------------------------------------------------------------ 10. synthetic results
{
  const s = slide("On known paths, the hybrid handles starts and stops best");
  s.addChart(p.ChartType.bar, [
    { name: "Kalman", labels: ["Sealed batch 1", "Sealed batch 2"], values: [0.189, 0.252] },
    { name: "Kalman → L1 (ours)", labels: ["Sealed batch 1", "Sealed batch 2"], values: [0.128, 0.163] },
  ], { x: LEFT, y: 1.5, w: 6.9, h: 4.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
    chartColors: [TEAL, AMBER], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.3, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Error during motion transitions (px RMS, lower is better)", ...chartText });
  const x = 8.2, w = RIGHT - x;
  stat(s, x, 1.55, w, "−32% · −35%", "error at pan starts and stops, against Kalman, on both sealed batches.", AMBER, { bigSize: 36 });
  stat(s, x, 3.15, w, "≈ equal", "over whole clips: 0.147 vs 0.144 px, then 0.244 vs 0.237 px.", PAPER, { bigSize: 36 });
  stat(s, x, 4.75, w, "worse", "on long steady pans: 0.603 vs 0.336 px. The L1 pieces add small kinks.", CORAL, { bigSize: 36 });
  notes(s, "6:35–7:20 · 45 seconds",
    "Results on the two sealed synthetic batches. In the windows around motion changes, the hybrid's error is about a third lower than Kalman's, and the gain repeated on the second batch. Over whole clips the two are equal, because the hybrid loses on long steady pans, where its piecewise segments add small kinks. I report all three because the transition gain only matters if you also know where the method is weaker.");
}

// ------------------------------------------------------------------ 11. NUS
{
  const s = slide("On the NUS benchmark, the hybrid halves the shake");
  picture(s, "compare_crowd.gif", LEFT + 0.1, 1.45, CONTENT - 0.2, 2.25, { alt: "NUS crowd clip in a food court: input, Kalman, and the hybrid side by side, with fixed reference lines" });
  const methods = ["Gaussian", "Kalman", "Adaptive Kalman", "L1 corners", "Kalman → L1"];
  s.addChart(p.ChartType.bar, [
    { name: "Classic smoothers", labels: methods, values: [82.5, 79.1, 71.8, 48.2, null] },
    { name: "Ours", labels: methods, values: [null, null, null, null, 46.5] },
  ], { x: LEFT, y: 3.95, w: 7.0, h: 2.6, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
    chartColors: [STEEL, AMBER], showLegend: false, showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0\"%\"",
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"", catAxisOrientation: "maxMin",
    showTitle: true, title: "Shake left after stabilization (median share of the input, 24 clips)", ...chartText });
  points(s, [
    ["Same crop for every method", "Cropping score 0.950–0.952, so the gain is not bought with a smaller picture.", TEAL, 0.5],
    ["Stability: Kalman slightly ahead", "0.210 vs 0.198. Kalman's leftover path is smoother; the hybrid leaves less jitter.", CORAL, 0.5],
  ], 8.1, 4.0, RIGHT - 8.1, { headSize: 16, bodySize: 14, gap: 0.18 });
  notes(s, "7:20–8:20 · 60 seconds",
    "Now real, genuinely shaky footage: 24 clips from the NUS benchmark, four per category, chosen before looking at results. On this food-court clip, watch the picture against the thin fixed lines: the input jumps, Kalman still jumps on the many frames where its correction was shrunk, and the hybrid stays put. Here Kalman leaves 62 percent of the shake and the hybrid 30. I chose this clip because the difference is easy to see; it is one of the better cases, and the chart shows all 24. Across all clips the hybrid leaves a median of 47 percent of the input shake, against 79 for Kalman, at the same crop. Honest caveat: on the stability score from the NUS paper, Kalman is slightly ahead, 0.210 versus 0.198, because it leaves a smoother low-frequency path even though more jitter remains. On my own calmer clips, all methods were nearly equal, since there was little shake to remove.");
}

// ------------------------------------------------------------------ 12. honesty
{
  const s = slide("Checking our own result exposed a loophole");
  picture(s, "zoom_fix.gif", LEFT + 0.1, 1.45, CONTENT - 0.2, 3.3, { alt: "The hybrid's crop window before and after the zoom bound" });
  const y = 5.05, cw = (CONTENT - 0.4) / 2;
  panel(s, LEFT, y, cw, 1.4, PANEL);
  text(s, [
    { text: "Found while watching the demo\n", options: { bold: true, color: CORAL, fontSize: 17 } },
    { text: "The corner rule also accepted zooming in. On running clips the hybrid zoomed in up to 20% to buy room: a hidden extra crop.", options: { color: PAPER, fontSize: 14 } },
  ], LEFT + 0.25, y + 0.15, cw - 0.5, 1.15);
  panel(s, LEFT + cw + 0.4, y, cw, 1.4, PANEL);
  text(s, [
    { text: "Fixed and re-measured\n", options: { bold: true, color: AMBER, fontSize: 17 } },
    { text: "Zoom bounded to ±2%. NUS shake left: 40% → 47% (Kalman 79%); cropping 0.939 → 0.950. Rendering in one pass: detail 129 → 312 (input 386).", options: { color: PAPER, fontSize: 14 } },
  ], LEFT + cw + 0.65, y + 0.15, cw - 0.5, 1.15);
  notes(s, "8:20–9:05 · 45 seconds",
    "While preparing the demo I noticed a zoom pumping on running clips. The corner constraint only asks that the crop corners stay inside the frame, and zooming in satisfies that too, so the optimizer quietly cropped more than allowed. I bounded the correction zoom to two percent and re-ran every test. The advantage shrank from sixty to about fifty-four percent less shake but stayed well ahead of Kalman, and now the crop really is equal. I also replaced the two-step warp-and-resize renderer with one Lanczos warp, which roughly doubled the visible detail. I present this because a result is only as good as the checks behind it.");
}

// ------------------------------------------------------------------ 13. limits
{
  const s = slide("Where the method still struggles");
  const items = [
    ["Long steady pans", "The L1 pieces add small kinks: 0.603 vs 0.336 px against Kalman on sealed batch 2.", CORAL],
    ["Quick rotation", "The 10% crop is too small for fast turns; shake left 11.4 vs 10.4 for Kalman on NUS.", CORAL],
    ["Parallax and depth", "One 2D transform per frame cannot move near and far objects differently.", AMBER],
    ["Blur and calm footage", "Motion blur inside a frame stays; gimbal-like clips leave little to remove.", AMBER],
  ];
  const cw = (CONTENT - 0.4) / 2, ch = 2.1;
  items.forEach(([head, body, color], i) => {
    const x = LEFT + (i % 2) * (cw + 0.4), y = 1.6 + Math.floor(i / 2) * (ch + 0.35);
    panel(s, x, y, cw, ch, PANEL);
    s.addShape(p.ShapeType.ellipse, { x: x + 0.3, y: y + 0.32, w: 0.5, h: 0.5, fill: { color: INK }, line: { color, width: 2 }, objectName: "Limit marker" });
    text(s, "!", x + 0.3, y + 0.32, 0.5, 0.5, { fontSize: 20, bold: true, color, align: "center", valign: "middle" });
    text(s, head, x + 1.0, y + 0.32, cw - 1.3, 0.5, { fontSize: 21, bold: true, color, valign: "middle" });
    text(s, body, x + 1.0, y + 0.95, cw - 1.3, 1.0, { fontSize: 16, color: SOFT });
  });
  notes(s, "9:05–9:45 · 40 seconds",
    "Four limits. Long steady pans favour Kalman. Quick rotations need more room than a ten percent crop gives. Our model is one 2D transform per frame, so scenes with strong depth, where near and far objects move differently, cannot be fully stabilized; that needs 3D or mesh-based methods. And motion blur inside a frame is not removed. Calm, gimbal-like clips simply leave little to correct.");
}

// ------------------------------------------------------------------ 14. demo
begin("Demo and conclusion");
{
  const s = slide("Live demo: upload a video and compare");
  picture(s, "demo_app.png", LEFT + 0.1, 1.5, 7.6, 5.0, { align: "left", alt: "The demo web app after stabilizing a NUS crowd clip" });
  points(s, [
    ["Choose a clip", "Drop your own video or pick a NUS sample.", AMBER, 0.42],
    ["Pick the smoother", "Hybrid by default; any baseline for comparison.", AMBER, 0.42],
    ["Compare", "Side by side, wipe, or frame by frame, with motion charts.", AMBER, 0.42],
    ["Read the scores", "Shake reduction, picture kept, shrunk frames.", AMBER, 0.42],
  ], 8.65, 1.6, RIGHT - 8.65, { headSize: 17, bodySize: 14, gap: 0.16 });
  panel(s, 8.65, 5.72, RIGHT - 8.65, 0.72, "141B22", LINE);
  text(s, "python -m webapp.server\n→ http://127.0.0.1:8472", 8.85, 5.8, RIGHT - 9.05, 0.56,
    { fontSize: 12, fontFace: "Courier New", color: SOFT, valign: "middle" });
  notes(s, "9:45–10:45 · 60 seconds",
    "Live demo. Start the server beforehand from the project folder. Pick the NUS food court sample, keep the hybrid, press Stabilize; it takes a few seconds. Play side by side, then switch to wipe and drag across a railing edge. Point at the cards: shake reduction and how many frames had to be shrunk. Then run Kalman on the same clip and switch between the two runs at the top right. If anything fails, the GIFs on the previous slides show the same comparison.");
}

// ------------------------------------------------------------------ 15. conclusion
{
  const s = slide("What the project shows");
  const cw = (CONTENT - 2 * 0.4) / 3, y = 1.75;
  [["−54%", "median shake on 24 NUS clips at the same crop, against −21% for Kalman.", AMBER],
   ["−⅓", "error at motion starts and stops, repeated on two sealed synthetic batches.", TEAL],
   ["~1 vs 96", "shrunk frames per clip: the crop is planned, not patched afterwards.", PAPER]].forEach(([big, label, color], i) => {
    const x = LEFT + i * (cw + 0.4);
    panel(s, x, y, cw, 2.7, PANEL);
    text(s, big, x + 0.3, y + 0.35, cw - 0.6, 1.0, { fontSize: 54, bold: true, color, valign: "middle" });
    text(s, label, x + 0.3, y + 1.5, cw - 0.6, 1.0, { fontSize: 16, color: SOFT });
  });
  text(s, "Classic image processing, an honest test protocol, and a smoother that knows its crop.", LEFT, 4.85, CONTENT, 0.5,
    { fontSize: 22, bold: true, color: PAPER });
  text(s, "Next: a 3D or mesh motion model for parallax, and a crop that adapts to quick rotations.", LEFT, 5.45, CONTENT, 0.4,
    { fontSize: 16, color: MUTED });
  notes(s, "10:45–11:15 · 30 seconds",
    "To conclude: on standard shaky footage the hybrid removes about half of the shake at the same crop, it handles motion transitions better on sealed tests, and it plans the crop instead of patching it. The next steps would be a richer motion model for parallax and a crop that can adapt to quick rotations. Thank you; I am happy to take questions.");
}

// ------------------------------------------------------------------ 16. sources
{
  const s = slide("Sources and reproducibility");
  const refs = [
    "B. D. Lucas and T. Kanade, “An iterative image registration technique with an application to stereo vision,” IJCAI, 1981.",
    "J. Shi and C. Tomasi, “Good features to track,” CVPR, 1994.",
    "J.-Y. Bouguet, “Pyramidal implementation of the Lucas–Kanade feature tracker,” Intel, 2000.",
    "M. A. Fischler and R. C. Bolles, “Random sample consensus,” Communications of the ACM, 1981.",
    "R. E. Kalman, “A new approach to linear filtering and prediction problems,” 1960; H. E. Rauch, F. Tung, C. T. Striebel, AIAA Journal, 1965.",
    "M. Grundmann, V. Kwatra, I. Essa, “Auto-directed video stabilization with robust L1 optimal camera paths,” CVPR, 2011.",
    "S. Liu, L. Yuan, P. Tan, J. Sun, “Bundled camera paths for video stabilization,” ACM TOG (SIGGRAPH), 2013 — NUS dataset and metrics.",
    "M. Dakkar et al., Shakiness-QuAD v1, Mendeley Data, 2024, CC BY 4.0.",
  ];
  text(s, refs.map((r, i) => ({ text: r, options: { bullet: { type: "number" }, breakLine: i < refs.length - 1, paraSpaceAfter: 6 } })),
    LEFT, 1.5, CONTENT, 4.3, { fontSize: 13, color: SOFT });
  panel(s, LEFT, 5.95, CONTENT, 0.62, PANEL);
  text(s, "Code, data manifests, and every result with its revision: github.com/yusufduman78/ceng471-adaptive-video-stabilization (private; source included in the package).",
    LEFT + 0.25, 6.03, CONTENT - 0.5, 0.48, { fontSize: 12, color: PAPER, valign: "middle" });
  notes(s, "Questions", "Keep this slide up during questions. The technical Q&A sheet in the package has evidence for likely questions.");
}

// ------------------------------------------------------------------ write and theme
async function applyTheme(file) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const part = "ppt/theme/theme1.xml";
  let xml = await zip.file(part).async("string");
  for (const [key, value] of Object.entries(THEME.colors)) {
    xml = xml.replace(new RegExp(`<a:${key}>[\\s\\S]*?</a:${key}>`), `<a:${key}><a:srgbClr val="${value}"/></a:${key}>`);
  }
  xml = xml.replace(/<a:clrScheme name="[^"]*"/, `<a:clrScheme name="${THEME.name}"`);
  zip.file(part, xml);
  // Rewrite without folder entries, which some cloud services fail to open.
  const clean = new JSZip();
  for (const entry of Object.values(zip.files)) {
    if (!entry.dir) clean.file(entry.name, await entry.async("nodebuffer"), { createFolders: false });
  }
  fs.writeFileSync(file, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  fs.mkdirSync(path.dirname(output), { recursive: true });
  await p.writeFile({ fileName: output });
  await applyTheme(output);
  console.log(`Wrote ${output} (${(fs.statSync(output).size / 1e6).toFixed(1)} MB)`);
})();
