/* CENG471 slide deck: light "lab notebook" theme, animated GIFs of the real pipeline,
 * related work, design decisions with their evidence. Backup slides for questions go to a
 * separate deck next to the talk deck (<name>-Backup.pptx), so the talk itself holds no extra slides.
 *
 * Usage (from the repository root, after presentation/make_media.py and capture_demo.mjs):
 *   cd presentation && npm install && cd ..
 *   node presentation/build_slides.js [outputs/presentation-media] [outputs/presentation/CENG471-Slides.pptx]
 * writes CENG471-Slides.pptx (the talk) and CENG471-Slides-Backup.pptx (backup slides) side by side.
 *
 * Numbers on the slides come from docs/zoom-bound/ (re-measured at 2f3bf75), the synthetic
 * sealed batches in docs/zoom-bound/fresh*_holdout.json, and the component studies cited in
 * the report (matcher, geometry, direction persistence, calibration).
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const media = path.resolve(process.argv[2] || "outputs/presentation-media");
const output = path.resolve(process.argv[3] || "outputs/presentation/CENG471-Slides.pptx");
const backupOutput = output.replace(/\.pptx$/i, "") + "-Backup.pptx";

// Palette: warm paper, navy ink, orange = our method, teal = Kalman / agrees with the camera, coral = shake.
const PAPER = "FBFAF7", WHITE = "FFFFFF", INK = "16212E", BODY = "3A4654", MUTED = "6B7785",
  LINE = "DCE1E6", PANEL = "F1F3F5", ORANGE = "D9730D", ORANGE_SOFT = "FFF3E4", TEAL = "1A8C7E",
  TEAL_SOFT = "E6F4F1", CORAL = "D1453B", CORAL_SOFT = "FBEAE8", NAVY = "1F3A5F";
const THEME = {
  name: "CENG471 Lab Notebook",
  colors: { dk1: INK, lt1: WHITE, dk2: BODY, lt2: PAPER, accent1: ORANGE, accent2: TEAL, accent3: CORAL,
    accent4: NAVY, accent5: MUTED, accent6: LINE, hlink: NAVY, folHlink: TEAL },
};
const FONT = "Calibri", MATH = "Cambria";
const W = 13.333, LEFT = 0.7, RIGHT = W - 0.7, CONTENT = RIGHT - LEFT;

/** A fresh presentation with the theme and the two slide layouts. Helpers below draw on the current deck `p`. */
function newDeck(title) {
  const deck = new pptxgen();
  deck.layout = "LAYOUT_WIDE";
  deck.author = "Yusuf Duman";
  deck.title = title;
  deck.subject = "CENG471 individual term project ID22";
  deck.company = "CENG471";
  deck.lang = "en-US";
  deck.theme = { headFontFace: FONT, bodyFontFace: FONT, lang: "en-US" };

  deck.defineSlideMaster({
    title: "Notebook",
    background: { color: PAPER },
    objects: [
      { placeholder: { text: "", options: { name: "headline", type: "title", x: LEFT, y: 0.68, w: CONTENT, h: 0.7,
        fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, valign: "middle", align: "left" } } },
      { text: { text: "Adaptive Video Stabilization  ·  Yusuf Duman  ·  CENG471 ID22", options: {
        x: LEFT, y: 7.06, w: 8, h: 0.22, fontFace: FONT, fontSize: 10, color: MUTED, margin: 0 } } },
    ],
    slideNumber: { x: RIGHT - 0.6, y: 7.06, w: 0.6, h: 0.22, fontFace: FONT, fontSize: 10, color: MUTED, align: "right" },
  });
  deck.defineSlideMaster({ title: "Cover", background: { color: PAPER }, objects: [] });
  return deck;
}
let p = newDeck("Adaptive Video Stabilization Using Image Processing Techniques");

// ------------------------------------------------------------------ helpers
function text(s, value, x, y, w, h, options = {}) {
  s.addText(value, { x, y, w, h, isTextBox: true, margin: 0, fontFace: FONT, fontSize: 16, color: INK,
    valign: "top", ...options });
}
function imageSize(file) {
  const data = fs.readFileSync(file);
  if (file.endsWith(".gif")) return [data.readUInt16LE(6), data.readUInt16LE(8)];
  return [data.readUInt32BE(16), data.readUInt32BE(20)];
}
function shadow() { return { type: "outer", color: "000000", opacity: 0.1, blur: 8, offset: 2, angle: 90 }; }
/** Viewfinder corner marks: the deck's motif around every piece of footage. */
function brackets(s, x, y, w, h, color = ORANGE) {
  const arm = Math.min(0.3, w / 6, h / 6), gap = 0.08;
  const [l, t, r, b] = [x - gap, y - gap, x + w + gap, y + h + gap];
  const segments = [
    [l, t, arm, 0], [l, t, 0, arm], [r - arm, t, arm, 0], [r, t, 0, arm],
    [l, b, arm, 0], [l, b - arm, 0, arm], [r - arm, b, arm, 0], [r, b - arm, 0, arm],
  ];
  for (const [sx, sy, dw, dh] of segments) {
    s.addShape(p.ShapeType.line, { x: sx, y: sy, w: dw, h: dh, line: { color, width: 2.5 }, objectName: "Viewfinder mark" });
  }
}
/** Fit a picture inside a box, keep its ratio, frame it with viewfinder marks. Returns the placed rectangle. */
function picture(s, name, x, y, w, h, { align = "center", alt, color = ORANGE, marks = true } = {}) {
  const file = path.join(media, name);
  const [pw, ph] = imageSize(file);
  const ratio = pw / ph;
  const iw = Math.min(w, h * ratio), ih = iw / ratio;
  const ix = align === "left" ? x : align === "right" ? x + w - iw : x + (w - iw) / 2;
  const iy = y + (h - ih) / 2;
  s.addImage({ path: file, x: ix, y: iy, w: iw, h: ih, altText: alt || name, objectName: name });
  if (marks) brackets(s, ix, iy, iw, ih, color);
  return { x: ix, y: iy, w: iw, h: ih };
}
function card(s, x, y, w, h, { fill = WHITE, line = LINE, width = 1 } = {}) {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: line, width },
    shadow: shadow(), objectName: "Card" });
}
function ours(s, x, y, w, h) { card(s, x, y, w, h, { fill: ORANGE_SOFT, line: ORANGE, width: 1.5 }); }
function badge(s, x, y, label, fill = ORANGE, size = 0.5, color = WHITE) {
  s.addShape(p.ShapeType.ellipse, { x, y, w: size, h: size, fill: { color: fill }, line: { color: fill }, objectName: "Badge" });
  text(s, label, x, y, size, size, { fontSize: size > 0.45 ? 17 : 13, bold: true, color, align: "center", valign: "middle" });
}
function tag(s, label, x, y, fill = ORANGE, color = WHITE, w = 1.5) {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h: 0.28, rectRadius: 0.14, fill: { color: fill }, line: { color: fill }, objectName: "Tag" });
  text(s, label, x, y, w, 0.28, { fontSize: 10.5, bold: true, color, align: "center", valign: "middle", charSpacing: 1 });
}
/** Heading + body pairs stacked in a column, each led by a colored badge. */
function points(s, items, x, y, w, { gap = 0.26, headSize = 18, bodySize = 15, bodyH = 0.75 } = {}) {
  let yy = y;
  for (const [head, body, color = ORANGE, h = bodyH] of items) {
    s.addShape(p.ShapeType.ellipse, { x, y: yy + 0.08, w: 0.2, h: 0.2, fill: { color }, line: { color }, objectName: "Marker" });
    text(s, head, x + 0.36, yy, w - 0.36, 0.36, { fontSize: headSize, bold: true, color: INK });
    text(s, body, x + 0.36, yy + 0.4, w - 0.36, h, { fontSize: bodySize, color: BODY });
    yy += 0.4 + h + gap;
  }
  return yy;
}
/** Short findings side by side under a table (backup slides). */
function columns(s, items, y, h = 1.3) {
  const gap = 0.25, cw = (CONTENT - (items.length - 1) * gap) / items.length;
  items.forEach(([head, body, color], i) => {
    const x = LEFT + i * (cw + gap);
    card(s, x, y, cw, h);
    s.addShape(p.ShapeType.ellipse, { x: x + 0.22, y: y + 0.24, w: 0.18, h: 0.18, fill: { color }, line: { color }, objectName: "Marker" });
    text(s, head, x + 0.5, y + 0.15, cw - 0.7, 0.36, { fontSize: 15, bold: true });
    text(s, body, x + 0.22, y + 0.55, cw - 0.44, h - 0.62, { fontSize: 13, color: BODY });
  });
}
function stat(s, x, y, w, big, label, color = ORANGE, { bigSize = 40, labelH = 0.7 } = {}) {
  text(s, big, x, y, w, 0.7, { fontSize: bigSize, bold: true, color, valign: "bottom" });
  text(s, label, x, y + 0.78, w, labelH, { fontSize: 14, color: BODY });
}
function caption(s, value, y = 6.62) {
  text(s, value, LEFT, y, CONTENT, 0.28, { fontSize: 11, color: MUTED, italic: true });
}
/** Styled table: navy header, white body, optional highlighted row (our method). */
function table(s, header, rows, { x = LEFT, y = 1.65, w = CONTENT, colW, fontSize = 13, highlight = -1, rowH = 0.42 } = {}) {
  const cell = (value, options = {}) => ({ text: value, options: { fontFace: FONT, fontSize, color: BODY, valign: "middle",
    margin: [3, 6, 3, 6], ...options } });
  const data = [header.map((h) => cell(h, { bold: true, color: WHITE, fill: { color: NAVY } }))];
  rows.forEach((row, r) => data.push(row.map((value, c) => {
    const mine = r === highlight;
    const options = { fill: { color: mine ? ORANGE_SOFT : r % 2 ? PANEL : WHITE } };
    if (c === 0) Object.assign(options, { bold: true, color: INK });
    if (mine) Object.assign(options, { bold: true, color: c === 0 ? ORANGE : INK });
    return typeof value === "object" && !Array.isArray(value) ? { text: value.text, options: { ...cell("").options, ...options, ...value.options } }
      : cell(value, options);
  })));
  s.addTable(data, { x, y, w, colW, rowH, border: { type: "solid", color: LINE, pt: 0.75 }, autoPage: false });
}
let section = null, kicker = "";
function begin(title, label) { section = title; kicker = label; p.addSection({ title }); }
function slide(title) {
  const s = p.addSlide({ masterName: "Notebook", sectionTitle: section });
  text(s, kicker, LEFT, 0.36, 8, 0.26, { fontSize: 12, bold: true, color: ORANGE, charSpacing: 2 });
  s.addText(title, { placeholder: "headline" });
  return s;
}
function notes(s, timing, body) { s.addNotes(`${timing}\n\n${body}`); }
const chartText = { catAxisLabelColor: BODY, valAxisLabelColor: MUTED, catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT,
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, dataLabelColor: INK, dataLabelFontFace: FONT, dataLabelFontSize: 13,
  legendColor: BODY, legendFontFace: FONT, legendFontSize: 13, titleColor: INK, titleFontFace: FONT, titleFontSize: 15,
  valGridLine: { color: LINE, size: 0.75 }, catGridLine: { style: "none" }, catAxisLineShow: false, valAxisLineShow: false };

// ================================================================== 1. cover
begin("Opening", "");
{
  const s = p.addSlide({ masterName: "Cover", sectionTitle: section });
  text(s, "CENG471 IMAGE PROCESSING  ·  INDIVIDUAL PROJECT ID22", LEFT, 0.55, 9, 0.3,
    { fontSize: 13, bold: true, color: ORANGE, charSpacing: 2 });
  text(s, "Adaptive Video Stabilization", LEFT, 0.9, CONTENT, 0.85, { fontSize: 48, bold: true, valign: "middle" });
  text(s, "Optical flow, RANSAC, and a Kalman → L1 camera path that plans its own crop", LEFT, 1.78, CONTENT, 0.45,
    { fontSize: 20, color: BODY });
  picture(s, "hero_walk.gif", LEFT + 0.1, 2.55, CONTENT - 0.2, 3.4, { alt: "Shaky input and stabilized output of a NUS street walking clip, side by side" });
  text(s, "Yusuf Duman", LEFT, 6.35, 5, 0.36, { fontSize: 20, bold: true });
  text(s, "Fall 2026–2027", LEFT, 6.72, 5, 0.3, { fontSize: 14, color: MUTED });
  text(s, "Left: input  ·  Right: stabilized  ·  NUS dataset (Liu et al. 2013)", RIGHT - 6, 6.45, 6, 0.3,
    { fontSize: 12, color: MUTED, align: "right", italic: true });
  notes(s, "0:00–0:25 · 25 seconds",
    "Introduce the project: adaptive video stabilization with classic image processing, no deep learning. The clip behind me is a real handheld walking video from the NUS stabilization benchmark; the right side is our output. I will cover the problem, how earlier work solves it and why I chose this approach, the method, an honest evaluation, and a live demo.");
}

// ================================================================== 2. agenda
kicker = "OVERVIEW";
{
  const s = slide("What this talk covers");
  const items = [
    ["01", "Problem", "Shake, intent, and a crop budget"],
    ["02", "Related work", "Four families of methods and why we chose a 2D path"],
    ["03", "Method", "Optical flow, RANSAC, camera path, Kalman → L1"],
    ["04", "Evaluation", "Frozen settings, sealed tests, NUS benchmark"],
    ["05", "Demo", "Live run, conclusion, questions"],
  ];
  const cw = (CONTENT - 4 * 0.25) / 5, y = 1.75, h = 2.35;
  items.forEach(([n, head, body], i) => {
    const x = LEFT + i * (cw + 0.25);
    card(s, x, y, cw, h);
    text(s, n, x + 0.25, y + 0.25, 1, 0.5, { fontSize: 26, bold: true, color: ORANGE });
    text(s, head, x + 0.25, y + 0.85, cw - 0.5, 0.4, { fontSize: 19, bold: true });
    text(s, body, x + 0.25, y + 1.3, cw - 0.5, 0.95, { fontSize: 14, color: BODY });
  });
  ours(s, LEFT, 4.5, CONTENT, 1.85);
  text(s, "RESEARCH QUESTION", LEFT + 0.35, 4.72, 5, 0.28, { fontSize: 12, bold: true, color: ORANGE, charSpacing: 2 });
  text(s, "With the same 10% crop for every method, can a smoother remove more shake than a Kalman smoother while still keeping the sudden starts and stops of deliberate camera motion?",
    LEFT + 0.35, 5.08, CONTENT - 0.7, 1.1, { fontSize: 20, color: INK });
  notes(s, "0:25–0:50 · 25 seconds",
    "Five parts. The research question in one sentence: with the same crop budget for every method, can a smoother remove more shake than Kalman while keeping the sudden starts and stops of intended motion? Everything that follows is built to answer that, and the evaluation is built so the answer cannot come from tuning on the test data.");
}

// ================================================================== 3. problem
begin("Problem", "01  ·  PROBLEM");
{
  const s = slide("Shake must go, the camera's intent must stay");
  points(s, [
    ["Shake", "Fast, unwanted jitter from the hand or the stride.", CORAL],
    ["Intent", "Pans, walking, zooming: motion the viewer should still see, including sudden starts and stops.", NAVY],
    ["Crop budget", "At most 10% of the picture may be cut away to hide the moving borders.", ORANGE],
  ], LEFT, 1.7, 4.5, { bodyH: 0.82 });
  const r = picture(s, "path_smoothing.gif", 5.55, 1.65, RIGHT - 5.55 - 0.1, 4.6, { alt: "Animated plot of a shaky measured path, the intended pan, and the Kalman and hybrid paths" });
  text(s, "A known path: follow the pan and its sudden start and stop, ignore the shake.", r.x, r.y + r.h + 0.2, r.w, 0.3,
    { fontSize: 13, color: MUTED, italic: true });
  notes(s, "0:50–1:30 · 40 seconds",
    "A walking camera moves for two reasons. Shake is fast and unwanted. Intent is the pan or the walk, and it can start and stop suddenly. Smooth too much and the pan is dragged; too little and the shake stays. And we may only crop away ten percent of the picture. The plot shows a measured path in red, the intended pan as a dashed line, and two smoothers that follow the intent.");
}

// ================================================================== 4. related work: families
begin("Related work", "02  ·  RELATED WORK");
{
  const s = slide("Four families of stabilization methods");
  const families = [
    ["1", "2D global motion", "One transform per frame, smooth the camera path, crop the borders.",
      "Matsushita et al. 2006 · Grundmann et al. 2011 · Souza & Pedrini 2018", "fast, robust, never bends straight lines", "strong depth (parallax) cannot be fixed", true],
    ["2", "3D reconstruction", "Recover 3D camera poses and scene points, smooth in 3D, re-render.",
      "Liu et al. 2009 (content-preserving warps) · Liu et al. 2011 (subspace)", "true 3D camera paths", "fragile structure-from-motion, needs long tracks, slow", false],
    ["3", "Mesh (2.5D)", "A grid of local transforms with one smoothed path per cell.",
      "Liu et al. 2013 (bundled paths) · Liu et al. 2016 (MeshFlow)", "handles parallax and rolling shutter", "many more unknowns; can bend local shape", false],
    ["4", "Deep learning", "A network learns the warp from pairs of shaky and stable videos.",
      "Wang et al. 2019 (StabNet) · Choi & Kweon 2020 (DIFRINT) · Yu & Ramamoorthi 2020", "can fill the borders (full frame)", "needs training data and a GPU; artifacts; hard to explain", false],
  ];
  const cw = (CONTENT - 3 * 0.25) / 4, y = 1.65, h = 4.35;
  families.forEach(([n, name, idea, refs, plus, minus, mine], i) => {
    const x = LEFT + i * (cw + 0.25);
    if (mine) ours(s, x, y, cw, h); else card(s, x, y, cw, h);
    badge(s, x + 0.25, y + 0.25, n, mine ? ORANGE : NAVY);
    if (mine) tag(s, "THIS PROJECT", x + cw - 1.65, y + 0.36, ORANGE, WHITE, 1.4);
    text(s, name, x + 0.25, y + 0.9, cw - 0.5, 0.4, { fontSize: 19, bold: true, color: mine ? ORANGE : INK });
    text(s, idea, x + 0.25, y + 1.35, cw - 0.5, 0.85, { fontSize: 14, color: INK });
    text(s, refs, x + 0.25, y + 2.2, cw - 0.5, 0.75, { fontSize: 11.5, color: MUTED, italic: true });
    text(s, [{ text: "+ ", options: { bold: true, color: TEAL } }, { text: plus, options: { color: BODY } }],
      x + 0.25, y + 3.0, cw - 0.5, 0.55, { fontSize: 13.5 });
    text(s, [{ text: "− ", options: { bold: true, color: CORAL } }, { text: minus, options: { color: BODY } }],
      x + 0.25, y + 3.55, cw - 0.5, 0.7, { fontSize: 13.5 });
  });
  text(s, [
    { text: "Hardware stabilization ", options: { bold: true, color: INK } },
    { text: "(optical lens shift, gyroscope; Karpenko et al. 2011) needs sensor data recorded with the video, so it cannot fix an arbitrary file.", options: { color: BODY } },
  ], LEFT, 6.2, CONTENT, 0.45, { fontSize: 14 });
  notes(s, "1:30–2:30 · 60 seconds",
    "The literature splits into four families. Two-dimensional methods estimate one transform per frame, smooth the resulting camera path, and crop the borders: Matsushita with Gaussian smoothing, Grundmann with the L1 optimal path, Souza and Pedrini with adaptive smoothing. 3D methods reconstruct the scene with structure from motion; they give true 3D paths but break when tracks are short or the scene is hard. Mesh methods like Bundled Camera Paths and MeshFlow use a grid of local transforms, which handles depth but has many more unknowns. Deep networks such as StabNet and DIFRINT learn the warp from paired videos and can even fill the borders, but need training data and a GPU and can create artifacts. Hardware stabilization needs gyroscope data, which an arbitrary video file does not have. This project sits in the first family, and the contribution is in the smoothing step.");
}

// ================================================================== 6. classic vs learning
{
  const s = slide("Why classic image processing, not a neural network");
  const yes = { options: { color: TEAL, bold: true } }, no = { options: { color: CORAL, bold: true } };
  table(s, ["Criterion", "Learning-based stabilizers", "This project"], [
    ["Training data", "Pairs of shaky and stable videos", { text: "None: settings chosen on 19 synthetic clips", ...yes }],
    ["Hardware", "GPU for training, often for running", { text: "CPU; the linear program solves 300 frames in under a second", ...yes }],
    ["Explainability", "The warp comes out of a network", { text: "Every stage can be shown: tracks, inliers, path, crop", ...yes }],
    ["Guarantees", "Crop and shape are learned tendencies", { text: "Crop ≤ 10%, zoom ±2%, no shear: hard rules", ...yes }],
    ["Full-frame output", "Some fill the borders (e.g. DIFRINT)", { text: "No: 10% of the picture is cropped", ...no }],
    ["Depth and parallax", "Flow or mesh warps handle it better", { text: "Weak: one 2D transform per frame", ...no }],
  ], { colW: [2.6, 4.5, 4.833], fontSize: 15, rowH: 0.56 });
  text(s, "The course is image processing, the data has no stable twin, and every claim has to be measurable. The price is in the last two rows, and it is reported as a limitation.",
    LEFT, 5.75, CONTENT, 0.7, { fontSize: 16, color: INK });
  notes(s, "2:30–3:10 · 40 seconds",
    "A common question is why not deep learning. Learned stabilizers need pairs of shaky and stable videos to train, and a GPU. Their warp is hard to explain or guarantee. In this project every stage can be shown and measured, and the crop, zoom and shape limits are hard constraints rather than tendencies. The honest price is in the last two rows: no full-frame output and weaker on depth. Those are listed as limitations later.");
}

// ================================================================== 7. pipeline
begin("Method", "03  ·  METHOD");
{
  const s = slide("Five steps from shaky frames to a steady video");
  const steps = [
    ["Track", "Lucas–Kanade optical flow", "Up to 350 corners followed into the next frame and checked backward."],
    ["Fit motion", "RANSAC similarity", "Shift, rotation and zoom of the camera; moving cars and people are rejected."],
    ["Camera path", "Chained transforms", "Frame-to-frame motions add up to the path the camera actually took."],
    ["Smooth", "Kalman → L1 hybrid", "Keeps pans and stops, removes the shake, and plans the crop."],
    ["Crop & render", "One shared 90% crop", "Each frame is warped once (Lanczos) and cropped to a common window."],
  ];
  const cw = 2.15, gap = (CONTENT - 5 * cw) / 4, y = 1.75, h = 3.6;
  steps.forEach(([name, method, body], i) => {
    const x = LEFT + i * (cw + gap);
    const mine = i === 3;
    if (mine) ours(s, x, y, cw, h); else card(s, x, y, cw, h);
    badge(s, x + 0.22, y + 0.25, String(i + 1), mine ? ORANGE : NAVY, 0.56);
    text(s, name, x + 0.22, y + 1.02, cw - 0.4, 0.4, { fontSize: 20, bold: true });
    text(s, method, x + 0.22, y + 1.45, cw - 0.4, 0.5, { fontSize: 14, bold: true, color: mine ? ORANGE : TEAL });
    text(s, body, x + 0.22, y + 2.02, cw - 0.4, 1.4, { fontSize: 14, color: BODY });
    if (i < 4) text(s, "›", x + cw, y + h / 2 - 0.3, gap, 0.6, { fontSize: 30, color: MUTED, align: "center", valign: "middle" });
  });
  text(s, "Steps 1–3 measure how the camera moved. Step 4 is the project's contribution. Step 5 makes it visible.",
    LEFT, 5.75, CONTENT, 0.4, { fontSize: 16, color: BODY });
  notes(s, "3:10–3:35 · 25 seconds",
    "The whole system in five steps: track points with optical flow, fit one global camera motion per frame with RANSAC, chain those into a camera path, smooth the path, and warp and crop every frame. Steps one to three are measurement, step four is where the contribution is, step five makes it visible.");
}

// ================================================================== 8. the model
{
  const s = slide("The model: a 2D camera path and a constrained smoother");
  const sup = (t) => ({ text: t, options: { superscript: true } });
  const sub = (t) => ({ text: t, options: { subscript: true } });
  const rows = [
    ["Motion between frames", [{ text: "T(t) = [ s·cos θ   −s·sin θ   t" }, sub("x"), { text: " ;   s·sin θ   s·cos θ   t" }, sub("y"), { text: " ]" }],
      "Similarity: 4 unknowns (shift x, y, rotation θ, zoom s), fitted by RANSAC."],
    ["Camera path", [{ text: "P(t) = T(t) · P(t−1),     P(0) = I" }],
      "Smoothed in four numbers: x, y, θ and log s."],
    ["Kalman state model", [{ text: "[p, v]" }, sub("t+1"), { text: " = [p + v·Δt,  v] + noise(q)" }],
      "Position with a slowly changing velocity; q says how much to trust the measurement."],
    ["L1 path", [{ text: "min Σ 10|Δp| + |Δ" }, sup("2"), { text: "p| + 100|Δ" }, sup("3"), { text: "p| + 3|p − p" }, sub("Kalman"), { text: "|" }],
      "Subject to: crop corners inside every frame, zoom within ±2%."],
    ["Correction", [{ text: "C(t) = S(t) · P(t)" }, sup("−1")],
      "Moves each frame from where it was (P) to where the smooth camera wants it (S)."],
  ];
  const x0 = LEFT, w0 = 8.3, rh = 0.98;
  rows.forEach(([name, formula, body], i) => {
    const y = 1.62 + i * (rh + 0.08);
    card(s, x0, y, w0, rh, { fill: i === 3 ? ORANGE_SOFT : WHITE, line: i === 3 ? ORANGE : LINE });
    badge(s, x0 + 0.2, y + 0.24, String(i + 1), i === 3 ? ORANGE : NAVY, 0.48);
    text(s, name, x0 + 0.88, y + 0.1, 2.3, 0.4, { fontSize: 15, bold: true });
    text(s, formula, x0 + 3.1, y + 0.08, w0 - 3.25, 0.42, { fontSize: 16, fontFace: MATH, italic: true, color: INK });
    text(s, body, x0 + 0.88, y + 0.52, w0 - 1.05, 0.4, { fontSize: 13, color: BODY });
  });
  const px = x0 + w0 + 0.35, pw = RIGHT - px;
  card(s, px, 1.62, pw, 5.22, { fill: TEAL_SOFT, line: TEAL });
  text(s, "NO TRAINED MODEL", px + 0.3, 1.85, pw - 0.6, 0.3, { fontSize: 12, bold: true, color: TEAL, charSpacing: 2 });
  text(s, "Nothing is learned from data. The few settings are fixed numbers:", px + 0.3, 2.2, pw - 0.6, 0.8, { fontSize: 15, color: INK });
  text(s, [
    { text: "q = 250, λ = 3", options: { bold: true, color: INK, breakLine: true } },
    { text: "chosen on 19 development clips only", options: { color: BODY, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "10 / 1 / 100", options: { bold: true, color: INK, breakLine: true } },
    { text: "velocity, acceleration, jerk weights from Grundmann et al.", options: { color: BODY, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "90% crop, ±2% zoom", options: { bold: true, color: INK, breakLine: true } },
    { text: "rules of the task, the same for every method", options: { color: BODY, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "350 corners, 2.5 px RANSAC", options: { bold: true, color: INK, breakLine: true } },
    { text: "tracking settings, fixed in the early studies", options: { color: BODY } },
  ], px + 0.3, 3.2, pw - 0.6, 3.5, { fontSize: 14 });
  notes(s, "3:35–4:25 · 50 seconds",
    "If someone asks what my model is: it is not a trained network. It is a chain of five equations. One similarity transform per frame pair, four unknowns, fitted with RANSAC. The camera path is the product of these transforms. The Kalman filter models each path number as a position with a slowly changing velocity; q is the ratio of process to measurement noise. The L1 program minimizes velocity, acceleration and jerk plus a pull towards the Kalman path, under the crop constraint and the zoom bound. Finally the correction S times P inverse moves each frame to where the smooth camera wants it. The only settings are on the right: q and lambda were chosen on development clips, the weights come from Grundmann, and the crop and zoom limits are rules.");
}

// ================================================================== 10. LK
{
  const s = slide("Lucas–Kanade follows corners from frame to frame");
  picture(s, "flow_arrows.gif", LEFT + 0.1, 1.65, 7.3, 4.65, { align: "left", alt: "Optical flow arrows on a street walk" });
  points(s, [
    ["Corners", "Up to 350 Shi–Tomasi corners: places where brightness changes in two directions.", ORANGE],
    ["Pyramidal LK", "Each corner is searched again in the next frame, coarse to fine, so larger motions are caught.", ORANGE],
    ["Forward–backward check", "A point is kept only if tracking it back lands within 1.5 px of its start.", ORANGE],
  ], 8.35, 1.7, RIGHT - 8.35, { bodyH: 0.9 });
  caption(s, "Street walk from Shakiness-QuAD v1 (Dakkar et al. 2024, CC BY 4.0). Arrows are drawn 4× longer than the motion.");
  notes(s, "4:25–5:00 · 35 seconds",
    "Every arrow is one tracked corner, drawn four times longer. Lucas–Kanade assumes a small patch keeps its brightness while it moves and solves for the shift. The pyramid catches larger motions. The forward–backward check throws away points that do not track back to where they started. Notice the van and the pedestrians: their arrows disagree with the background.");
}

// ================================================================== 11. RANSAC
{
  const s = slide("RANSAC keeps the points that move with the camera");
  points(s, [
    ["Model", "One similarity transform per frame: x and y shift, rotation, zoom.", NAVY],
    ["Random consensus", "Fit to two random matches, count who agrees within 2.5 px, repeat, keep the best fit.", NAVY],
    ["Agree", "Background points: they describe the camera.", TEAL, 0.42],
    ["Rejected", "The passing van and walking people move on their own.", CORAL, 0.42],
  ], LEFT, 1.7, 4.3, { bodyH: 0.78, gap: 0.2 });
  picture(s, "ransac_inliers.gif", 5.3, 1.65, RIGHT - 5.3 - 0.1, 4.65, { align: "right", alt: "RANSAC inliers in teal and outliers in coral on a street walk" });
  caption(s, "Same clip. The white arrow is the fitted camera motion, drawn 25× longer.");
  notes(s, "5:00–5:35 · 35 seconds",
    "We want the motion of the camera, not of the objects. RANSAC picks two matches at random, fits a similarity, and counts how many other points agree within 2.5 pixels. After many tries it keeps the fit with the most support. Teal points agree with the camera; coral points, mostly on the van and the people, are rejected.");
}

// ================================================================== 12. smoothers
{
  const s = slide("The smoother separates shake from intent");
  const cards = [
    ["Kalman (RTS)", TEAL, "Assumes nearly constant velocity. A forward and a backward pass give a smooth path.",
      "smooth and fast", "rounds off starts and stops; ignores the crop"],
    ["L1 optimal path", NAVY, "Grundmann et al. 2011: a linear program prefers still, constant-speed and easing pieces.",
      "keeps the crop corners inside the frame", "alone it stays close to the shaky path"],
    ["Kalman → L1 (ours)", ORANGE, "Kalman gives a smooth target. L1 fits clean pieces close to it, under the crop rule.",
      "sharp transitions, planned crop", "weaker on long steady pans"],
  ];
  const cw = (CONTENT - 2 * 0.3) / 3, y = 1.65, h = 3.3;
  cards.forEach(([name, color, body, plus, minus], i) => {
    const x = LEFT + i * (cw + 0.3);
    if (i === 2) ours(s, x, y, cw, h); else card(s, x, y, cw, h);
    text(s, name, x + 0.3, y + 0.25, cw - 0.6, 0.45, { fontSize: 22, bold: true, color });
    text(s, body, x + 0.3, y + 0.85, cw - 0.6, 1.15, { fontSize: 15, color: INK });
    text(s, [{ text: "+ ", options: { bold: true, color: TEAL } }, { text: plus, options: { color: BODY } }], x + 0.3, y + 2.1, cw - 0.6, 0.5, { fontSize: 14 });
    text(s, [{ text: "− ", options: { bold: true, color: CORAL } }, { text: minus, options: { color: BODY } }], x + 0.3, y + 2.6, cw - 0.6, 0.6, { fontSize: 14 });
  });
  card(s, LEFT, 5.25, CONTENT, 1.1, { fill: NAVY, line: NAVY });
  text(s, [
    { text: "minimize   ", options: { color: "AFC3DA" } },
    { text: "10·|velocity| + 1·|acceleration| + 100·|jerk| + 3·|path − Kalman target|", options: { color: WHITE, bold: true, breakLine: true } },
    { text: "subject to   ", options: { color: "AFC3DA" } },
    { text: "crop corners inside every frame,   correction zoom within ±2%", options: { color: "FFC58A" } },
  ], LEFT + 0.35, 5.37, CONTENT - 0.7, 0.86, { fontSize: 14.5, fontFace: "Courier New", valign: "middle" });
  notes(s, "5:35–6:20 · 45 seconds",
    "Kalman with a Rauch–Tung–Striebel backward pass is smooth and cheap, but it rounds off sudden starts and knows nothing about the crop. The L1 optimal path is a linear program: absolute values of velocity, acceleration and jerk make it prefer exactly still, constant-speed, or easing segments, and it can constrain the crop corners. Why L1 and not squares: with absolute values the optimum is exactly zero over stretches, like a camera operator; squares leave small motion everywhere. Our hybrid uses Kalman to propose a smooth target and lets L1 fit clean pieces close to it while respecting the crop.");
}

// ================================================================== 13. virtual camera
{
  const s = slide("The crop is a virtual camera inside each frame");
  picture(s, "virtual_camera.gif", LEFT + 0.1, 1.6, CONTENT - 0.2, 3.3, { alt: "NUS zooming clip: input frame with the moving crop window, and the stabilized output with fixed reference lines" });
  const y = 5.2, cw = (CONTENT - 2 * 0.4) / 3;
  stat(s, LEFT, y, cw, "90%", "of the picture is kept, through one window shared by all frames.");
  stat(s, LEFT + cw + 0.4, y, cw, [{ text: "C = S · P" }, { text: "−1", options: { superscript: true } }],
    "the correction moves the window against the shake (S smooth, P measured).", ORANGE, { bigSize: 32 });
  stat(s, LEFT + 2 * (cw + 0.4), y, cw, "1 warp", "per frame with Lanczos resampling: sharper than warping and then resizing.");
  notes(s, "6:20–6:50 · 30 seconds",
    "Here is what stabilization physically does. The output is a fixed window covering ninety percent of the frame. For every frame the correction, smooth path times the inverse of the measured path, moves that window against the shake, so what the window sees is steady. The window must stay inside the frame, otherwise black borders appear.");
}

// ================================================================== 14. crop budget
{
  const s = slide("Kalman asks for more room than the crop allows");
  picture(s, "crop_budget.gif", LEFT + 0.1, 1.6, CONTENT - 0.2, 3.4, { alt: "Fixed output window with the corrected frame behind it: Kalman leaves gaps and must shrink, the hybrid always covers the window" });
  const y = 5.25, cw = (CONTENT - 2 * 0.4) / 3;
  stat(s, LEFT, y, cw, "109 / 247", "frames where Kalman's correction had to be shrunk on this walking clip, so shake returns.", CORAL);
  stat(s, LEFT + cw + 0.4, y, cw, "0", "shrunk frames for Kalman → L1 on the same clip: the window is planned inside.", ORANGE);
  stat(s, LEFT + 2 * (cw + 0.4), y, cw, "96 vs 1", "shrunk frames per clip, Kalman vs hybrid, over 24 NUS clips.", NAVY);
  notes(s, "6:50–7:30 · 40 seconds",
    "The output window stays still and the corrected frame moves behind it. When the frame Kalman asks for does not cover the window, a gap appears, the border turns red, and the renderer has to shrink that correction, so the shake comes back on that frame. On this NUS walking clip that happened on 109 of 247 frames. The hybrid's L1 step knows the frame boundary, so its frame always covers the window. Across 24 NUS clips: about 96 shrunk frames per clip for Kalman, about one for the hybrid. This is the main reason for the results that follow.");
}

// ================================================================== 15. protocol
begin("Evaluation", "04  ·  EVALUATION");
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
  s.addShape(p.ShapeType.line, { x: LEFT + 0.3, y, w: CONTENT - 0.6, h: 0, line: { color: LINE, width: 2.5 }, objectName: "Timeline" });
  nodes.forEach(([name, body], i) => {
    const x = LEFT + i * (cw + gap);
    const color = i < 2 ? TEAL : i < 4 ? ORANGE : NAVY;
    s.addShape(p.ShapeType.ellipse, { x: x + 0.05, y: y - 0.18, w: 0.36, h: 0.36, fill: { color }, line: { color: PAPER, width: 3 }, objectName: "Timeline node" });
    text(s, name, x, y + 0.4, cw, 0.4, { fontSize: 19, bold: true, color });
    text(s, body, x, y + 0.85, cw, 1.3, { fontSize: 14, color: BODY });
  });
  card(s, LEFT, 4.55, CONTENT, 1.5);
  text(s, [
    { text: "Two kinds of evidence\n", options: { bold: true, color: ORANGE, fontSize: 17 } },
    { text: "Synthetic clips have a known true path, so the error is measured in pixels. Real clips have no ground truth, so we use the standard scores of Liu et al. (2013) — stability, cropping, distortion — and the leftover jitter of background tracks.", options: { color: INK, fontSize: 15 } },
  ], LEFT + 0.35, 4.72, CONTENT - 0.7, 1.2);
  notes(s, "7:30–8:00 · 30 seconds",
    "To avoid fooling myself I separated development from testing. Every setting was chosen on 19 development clips, frozen, and pushed before a sealed test batch was opened, and each sealed batch was used once. Synthetic clips give exact error because we know the true path. Real footage has no truth, so we use the NUS paper's metrics plus independent background jitter.");
}

// ================================================================== 17. synthetic results
{
  const s = slide("On known paths, the hybrid handles starts and stops best");
  s.addChart(p.ChartType.bar, [
    { name: "Kalman", labels: ["Sealed batch 1", "Sealed batch 2"], values: [0.189, 0.252] },
    { name: "Kalman → L1 (ours)", labels: ["Sealed batch 1", "Sealed batch 2"], values: [0.128, 0.163] },
  ], { x: LEFT, y: 1.6, w: 6.9, h: 4.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
    chartColors: [TEAL, ORANGE], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.3, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Error during motion transitions (px RMS, lower is better)", ...chartText });
  const x = 8.2, w = RIGHT - x;
  stat(s, x, 1.65, w, "−32% · −35%", "error at pan starts and stops, against Kalman, on both sealed batches.", ORANGE, { bigSize: 36 });
  stat(s, x, 3.25, w, "≈ equal", "over whole clips: 0.147 vs 0.144 px, then 0.244 vs 0.237 px.", NAVY, { bigSize: 36 });
  stat(s, x, 4.85, w, "worse", "on long steady pans: 0.603 vs 0.336 px. The L1 pieces add small kinks.", CORAL, { bigSize: 36 });
  notes(s, "8:00–8:35 · 35 seconds",
    "Results on the two sealed synthetic batches. Around motion changes, the hybrid's error is about a third lower than Kalman's, and the gain repeated on the second batch. Over whole clips the two are equal, because the hybrid loses on long steady pans, where its piecewise segments add small kinks. I report all three so the gain comes with its cost.");
}

// ================================================================== 18. NUS
{
  const s = slide("On the NUS benchmark, the hybrid halves the shake");
  picture(s, "compare_crowd.gif", LEFT + 0.1, 1.55, CONTENT - 0.2, 2.2, { alt: "NUS crowd clip in a food court: input, Kalman, and the hybrid side by side, with fixed reference lines" });
  const methods = ["Gaussian", "Kalman", "Adaptive Kalman", "L1 corners", "Kalman → L1"];
  s.addChart(p.ChartType.bar, [
    { name: "Classic smoothers", labels: methods, values: [82.5, 79.1, 71.8, 48.2, null] },
    { name: "Ours", labels: methods, values: [null, null, null, null, 46.5] },
  ], { x: LEFT, y: 3.98, w: 7.0, h: 2.65, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
    chartColors: ["8A97A6", ORANGE], showLegend: false, showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0\"%\"",
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"", catAxisOrientation: "maxMin",
    showTitle: true, title: "Shake left after stabilization (median share of the input, 24 clips)", ...chartText, dataLabelColor: WHITE });
  points(s, [
    ["Same crop for every method", "Cropping score 0.950–0.952, so the gain is not bought with a smaller picture.", TEAL, 0.5],
    ["Stability: Kalman slightly ahead", "0.210 vs 0.198. Kalman's leftover path is smoother; the hybrid leaves less jitter.", CORAL, 0.5],
  ], 8.1, 4.05, RIGHT - 8.1, { headSize: 16, bodySize: 14, gap: 0.18 });
  notes(s, "8:35–9:25 · 50 seconds",
    "Now real, genuinely shaky footage: 24 clips from the NUS benchmark, four per category, chosen before looking at results. On this food-court clip, watch the picture against the thin fixed lines: the input jumps, Kalman still jumps on the frames where its correction was shrunk, and the hybrid stays put. Here Kalman leaves 62 percent of the shake and the hybrid 30. I chose this clip because the difference is easy to see; the chart shows all 24. Across all clips the hybrid leaves a median of 47 percent of the input shake, against 79 for Kalman, at the same crop. Honest caveat: on the stability score Kalman is slightly ahead, 0.210 versus 0.198, because it leaves a smoother low-frequency path even though more jitter remains.");
}

// ================================================================== 19. honesty
{
  const s = slide("Checking our own result exposed a loophole");
  picture(s, "zoom_fix.gif", LEFT + 0.1, 1.55, CONTENT - 0.2, 3.25, { alt: "The hybrid's crop window before and after the zoom bound" });
  const y = 5.1, cw = (CONTENT - 0.4) / 2;
  card(s, LEFT, y, cw, 1.4, { fill: CORAL_SOFT, line: CORAL });
  text(s, [
    { text: "Found while watching the demo\n", options: { bold: true, color: CORAL, fontSize: 17 } },
    { text: "The corner rule also accepted zooming in. On running clips the hybrid zoomed in up to 20% to buy room: a hidden extra crop.", options: { color: INK, fontSize: 14 } },
  ], LEFT + 0.25, y + 0.15, cw - 0.5, 1.15);
  card(s, LEFT + cw + 0.4, y, cw, 1.4, { fill: TEAL_SOFT, line: TEAL });
  text(s, [
    { text: "Fixed and re-measured\n", options: { bold: true, color: TEAL, fontSize: 17 } },
    { text: "Zoom bounded to ±2%. NUS shake left: 40% → 47% (Kalman 79%); cropping 0.939 → 0.950. Rendering in one pass: detail 129 → 312 (input 386).", options: { color: INK, fontSize: 14 } },
  ], LEFT + cw + 0.65, y + 0.15, cw - 0.5, 1.15);
  notes(s, "9:25–10:00 · 35 seconds",
    "While preparing the demo I noticed a zoom pumping on running clips. The corner constraint only asks that the crop corners stay inside the frame, and zooming in satisfies that too, so the optimizer quietly cropped more than allowed. I bounded the correction zoom to two percent and re-ran every test. The advantage shrank but stayed well ahead of Kalman, and now the crop really is equal. I also replaced the two-step renderer with one Lanczos warp, which more than doubled the visible detail.");
}

// ================================================================== 20. limits
{
  const s = slide("Where the method still struggles");
  const items = [
    ["Long steady pans", "The L1 pieces add small kinks: 0.603 vs 0.336 px against Kalman on sealed batch 2.", CORAL],
    ["Quick rotation", "The 10% crop is too small for fast turns; NUS jitter 11.4 vs 10.4 for Kalman (input 9.6).", CORAL],
    ["Parallax and depth", "One 2D transform per frame cannot move near and far objects differently: a mesh or 3D model would.", ORANGE],
    ["Blur, offline only", "Motion blur inside a frame stays. The RTS pass and the linear program need the whole clip.", ORANGE],
  ];
  const cw = (CONTENT - 0.4) / 2, ch = 2.05;
  items.forEach(([head, body, color], i) => {
    const x = LEFT + (i % 2) * (cw + 0.4), y = 1.7 + Math.floor(i / 2) * (ch + 0.35);
    card(s, x, y, cw, ch);
    badge(s, x + 0.3, y + 0.32, "!", color, 0.5);
    text(s, head, x + 1.0, y + 0.32, cw - 1.3, 0.5, { fontSize: 21, bold: true, color: INK, valign: "middle" });
    text(s, body, x + 1.0, y + 0.95, cw - 1.3, 1.0, { fontSize: 16, color: BODY });
  });
  notes(s, "10:00–10:30 · 30 seconds",
    "Four limits. Long steady pans favour Kalman. Quick rotations need more room than a ten percent crop gives. Our model is one 2D transform per frame, so scenes with strong depth cannot be fully stabilized; that needs mesh or 3D methods, the other families from the literature slide. Motion blur inside a frame is not removed, and the method is offline because it needs the whole clip.");
}

// ================================================================== 21. demo
begin("Demo and conclusion", "05  ·  DEMO AND CONCLUSION");
{
  const s = slide("Live demo: upload a video and compare");
  picture(s, "demo_app.png", LEFT + 0.1, 1.6, 7.6, 4.95, { align: "left", alt: "The demo web app after stabilizing a NUS crowd clip" });
  points(s, [
    ["Choose a clip", "Drop your own video or pick a NUS sample.", ORANGE, 0.42],
    ["Pick the smoother", "Hybrid by default; any baseline for comparison.", ORANGE, 0.42],
    ["Compare", "Side by side, wipe, or frame by frame, with motion charts.", ORANGE, 0.42],
    ["Read the scores", "Shake reduction, picture kept, shrunk frames.", ORANGE, 0.42],
  ], 8.65, 1.7, RIGHT - 8.65, { headSize: 17, bodySize: 14, gap: 0.16 });
  card(s, 8.65, 5.78, RIGHT - 8.65, 0.74, { fill: NAVY, line: NAVY });
  text(s, "python -m webapp.server\n→ http://127.0.0.1:8472", 8.85, 5.86, RIGHT - 9.05, 0.58,
    { fontSize: 12, fontFace: "Courier New", color: WHITE, valign: "middle" });
  notes(s, "10:30–11:30 · 60 seconds",
    "Live demo. Start the server beforehand with Demoyu-Baslat. Pick the NUS food court sample, keep the hybrid, press Stabilize; it takes a few seconds. Play side by side, then switch to wipe and drag across a railing edge. Point at the cards: shake reduction and how many frames had to be shrunk. Then run Kalman on the same clip and switch between the two runs at the top right. If anything fails, the GIFs on the previous slides show the same comparison.");
}

// ================================================================== 22. conclusion
{
  const s = slide("What the project shows");
  const cw = (CONTENT - 2 * 0.4) / 3, y = 1.75;
  [["−54%", "median shake on 24 NUS clips at the same crop, against −21% for Kalman.", ORANGE],
   ["−⅓", "error at motion starts and stops, repeated on two sealed synthetic batches.", TEAL],
   ["~1 vs 96", "shrunk frames per clip: the crop is planned, not patched afterwards.", NAVY]].forEach(([big, label, color], i) => {
    const x = LEFT + i * (cw + 0.4);
    card(s, x, y, cw, 2.7);
    text(s, big, x + 0.3, y + 0.35, cw - 0.6, 1.0, { fontSize: 54, bold: true, color, valign: "middle" });
    text(s, label, x + 0.3, y + 1.5, cw - 0.6, 1.0, { fontSize: 16, color: BODY });
  });
  text(s, "Classic image processing, an honest test protocol, and a smoother that knows its crop.", LEFT, 4.85, CONTENT, 0.5,
    { fontSize: 22, bold: true, color: INK });
  text(s, "Next: a mesh or 3D motion model for parallax, and a crop that adapts to quick rotations.", LEFT, 5.45, CONTENT, 0.4,
    { fontSize: 16, color: MUTED });
  notes(s, "11:30–11:50 · 20 seconds",
    "To conclude: on standard shaky footage the hybrid removes about half of the shake at the same crop, it handles motion transitions better on sealed tests, and it plans the crop instead of patching it. The next steps would be a mesh or 3D motion model for parallax and a crop that adapts to quick rotations. Thank you; I am happy to take questions.");
}

// ================================================================== 23. sources
{
  const s = slide("References");
  const refs = [
    "B. D. Lucas, T. Kanade. An iterative image registration technique… IJCAI, 1981.",
    "J. Shi, C. Tomasi. Good features to track. CVPR, 1994.",
    "J.-Y. Bouguet. Pyramidal implementation of the Lucas–Kanade feature tracker. Intel, 2000.",
    "M. A. Fischler, R. C. Bolles. Random sample consensus. Comm. ACM, 1981.",
    "E. Rublee et al. ORB: an efficient alternative to SIFT or SURF. ICCV, 2011.",
    "R. E. Kalman. A new approach to linear filtering and prediction problems. 1960.",
    "H. E. Rauch, F. Tung, C. T. Striebel. Maximum likelihood estimates of linear dynamic systems. AIAA J., 1965.",
    "Y. Matsushita et al. Full-frame video stabilization with motion inpainting. IEEE TPAMI, 2006.",
    "F. Liu, M. Gleicher, H. Jin, A. Agarwala. Content-preserving warps for 3D video stabilization. ACM TOG, 2009.",
    "F. Liu et al. Subspace video stabilization. ACM TOG, 2011.",
    "M. Grundmann, V. Kwatra, I. Essa. Auto-directed video stabilization with robust L1 optimal camera paths. CVPR, 2011.",
    "A. Karpenko, D. Jacobs, J. Baek, M. Levoy. Digital video stabilization and rolling shutter correction using gyroscopes. Stanford tech. report, 2011.",
    "S. Liu, L. Yuan, P. Tan, J. Sun. Bundled camera paths for video stabilization. ACM TOG, 2013 (NUS data, metrics).",
    "S. Liu et al. MeshFlow: minimum latency online video stabilization. ECCV, 2016.",
    "F. S. de Souza, H. Pedrini. Digital video stabilization based on adaptive camera trajectory smoothing. EURASIP JIVP, 2018.",
    "M. Wang et al. Deep online video stabilization with multi-grid warping transformation learning. IEEE TIP, 2019.",
    "J. Choi, I. S. Kweon. Deep iterative frame interpolation for full-frame video stabilization. ACM TOG, 2020.",
    "J. Yu, R. Ramamoorthi. Learning video stabilization using optical flow. CVPR, 2020.",
    "B.-E. Dakkar et al. Shakiness-QuAD v1. Mendeley Data, 2024, CC BY 4.0.",
  ];
  const half = 10, colW = (CONTENT - 0.4) / 2;
  [refs.slice(0, half), refs.slice(half)].forEach((list, c) => {
    text(s, list.map((r, i) => ({ text: `[${c * half + i + 1}]  ${r}`, options: { breakLine: i < list.length - 1, paraSpaceAfter: 5 } })),
      LEFT + c * (colW + 0.4), 1.6, colW, 4.6, { fontSize: 11.5, color: BODY });
  });
  card(s, LEFT, 6.25, CONTENT, 0.55, { fill: PANEL, line: LINE });
  text(s, "Code, data manifests, and every result with its revision: github.com/yusufduman78/ceng471-adaptive-video-stabilization (the same source is included in the package).",
    LEFT + 0.25, 6.3, CONTENT - 0.5, 0.45, { fontSize: 12, color: INK, valign: "middle" });
  notes(s, "Questions", "Keep this slide or the conclusion up during questions. The separate backup deck (CENG471-Slides-Backup) holds the full tables for likely questions.");
}

// ================================================================== backup slides (separate deck)
const talk = p;
p = newDeck("Adaptive Video Stabilization: backup slides for questions");
begin("Backup for questions", "BACKUP  ·  FOR QUESTIONS");
// ================================================================== 5. related work: smoothing
{
  const s = slide("How earlier work smooths the camera path");
  table(s, ["Approach", "Idea", "Good at", "Weak at", "Role in this project"], [
    ["Gaussian / moving average\nMatsushita et al. 2006", "Weighted average of nearby frames", "Simple, fast", "Drags pan starts; ignores the crop", "Baseline (σ = 5.5 frames)"],
    ["Adaptive window\nSouza & Pedrini 2018", "Window size follows the motion", "Reacts to pans", "Slow shake looks like a pan", "Reproduced; own window rules failed on slow shake"],
    ["Kalman + RTS\nKalman 1960 · Rauch et al. 1965", "Constant-velocity model, forward + backward pass", "Smooth, no lag offline", "Rounds off starts and stops; ignores the crop", "Baseline, and stage 1 of the hybrid"],
    ["L1 optimal path\nGrundmann et al. 2011", "Linear program on |velocity|, |acceleration|, |jerk|", "Camera-like segments; crop as a constraint", "Alone, it stays close to the shaky path", "Stage 2 of the hybrid"],
    ["Bundled paths\nLiu et al. 2013", "One smoothed path per mesh cell", "Parallax", "Heavier; can bend shapes", "Not used; its metrics and NUS data are"],
    ["Kalman → L1 (ours)", "Kalman gives the target, L1 fits clean pieces under the crop rule", "Starts and stops, planned crop", "Long steady pans", "Default smoother"],
  ], { colW: [2.75, 2.65, 2.0, 2.3, 2.233], fontSize: 13, rowH: [0.42, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66], highlight: 5 });
  caption(s, "The hybrid combines the two strongest ideas: Kalman's smooth target and L1's camera-like segments with the crop inside the optimizer.", 6.45);
  notes(s, "Backup",
    "Zooming in on path smoothing. A Gaussian or moving average is simple but drags the start of a pan and knows nothing about the crop. Adaptive windows react to pans, but a slow shake looks like the start of a pan; my own window rules failed exactly there. Kalman with a backward RTS pass is smooth and has no lag offline, but rounds off sudden starts and also ignores the crop. Grundmann's L1 path makes camera-like segments and puts the crop in the optimizer, but alone it stays close to the shaky measurement. Bundled paths handle parallax with a mesh; I use their metrics and benchmark data. The hybrid takes Kalman's smooth target and L1's segments and crop rule.");
}

// ================================================================== 9. design decisions
{
  const s = slide("Every design choice was tested against an alternative");
  table(s, ["Stage", "Alternatives tried", "Chosen", "Evidence"], [
    ["Tracking", "ORB descriptor matching", "Pyramidal LK", "Known motion 0.040 vs 0.178 px; lower jitter on 7 of 8 real clips; 3.5 vs 9.8 ms per frame pair"],
    ["Motion model", "Translation, affine (homography, mesh: out of scope)", "Similarity", "Roll error 2.39 → 0.31 px; affine only adds shear, stretches shape, crops more (90.6% vs 92.8% kept)"],
    ["Outliers", "Least squares on all points", "RANSAC", "Rejects the passing van and pedestrians; fit needs ≥ 8 inliers and ≥ 50% agreement"],
    ["Smoother", "Moving average, adaptive windows, Gaussian, Kalman, L1 alone", "Kalman → L1", "Development error 0.134 / 0.142 px vs Kalman 0.164 / 0.225 and L1 0.307 / 0.399 (whole / transitions)"],
    ["Borders", "Motion inpainting (Matsushita et al.)", "Fixed 90% crop", "No invented pixels; the same budget for every method keeps the comparison fair"],
    ["Rendering", "Warp, then resize", "One Lanczos warp", "Sharpness 129 → 312 (input 386, Laplacian variance)"],
  ], { colW: [1.6, 3.2, 1.75, 5.383], fontSize: 13, rowH: [0.42, 0.7, 0.7, 0.62, 0.7, 0.62, 0.55], highlight: 3 });
  caption(s, "Each row comes from a recorded study in the repository: matcher, geometry, calibration, and renderer.", 6.45);
  notes(s, "Backup",
    "Each stage had an alternative, and each choice was measured. Lucas–Kanade beat ORB on known motion and on seven of eight real clips, and was faster. Similarity fixed roll and zoom; affine only adds shear correction, and on real clips it stretched shapes and cropped more. RANSAC removes moving objects that least squares would average in. For smoothing I tried moving averages, adaptive windows, Gaussian, Kalman and L1 alone before the hybrid won on development clips. I crop instead of inventing pixels, and the same crop applies to every method so the comparison is fair. A single Lanczos warp more than doubled the sharpness.");
}

// ================================================================== 16. metrics
{
  const s = slide("How the result is measured");
  const items = [
    ["Target error", "px, lower is better", "Synthetic clips only. RMS distance between where the output puts a 5 × 5 grid of points and where the true path puts them. Also scored in windows around pan starts and stops.", NAVY],
    ["Residual jitter", "px/frame², lower is better", "Acceleration of tracked background points: q(t+1) − 2q(t) + q(t−1). “Shake left” = output jitter ÷ input jitter.", ORANGE],
    ["Stability", "0–1, higher is better", "Liu et al. 2013: share of the remaining motion's energy in the lowest frequencies. Rewards a smooth path.", TEAL],
    ["Crop · distortion", "0–1, higher is better", "How much of the picture is kept, and whether shapes are stretched (1 = no shear).", MUTED],
  ];
  const cw = (CONTENT - 3 * 0.25) / 4, y = 1.65, h = 3.95;
  items.forEach(([name, unit, body, color], i) => {
    const x = LEFT + i * (cw + 0.25);
    card(s, x, y, cw, h);
    s.addShape(p.ShapeType.ellipse, { x: x + 0.25, y: y + 0.3, w: 0.22, h: 0.22, fill: { color }, line: { color }, objectName: "Marker" });
    text(s, name, x + 0.55, y + 0.22, cw - 0.7, 0.4, { fontSize: 17, bold: true });
    text(s, unit, x + 0.25, y + 0.75, cw - 0.5, 0.3, { fontSize: 12.5, color, bold: true });
    text(s, body, x + 0.25, y + 1.2, cw - 0.5, 2.6, { fontSize: 14, color: BODY });
  });
  text(s, [
    { text: "Independent judge: ", options: { bold: true, color: INK } },
    { text: "the stabilizer uses LK corners, the evaluation uses separate SIFT matches, so a method cannot grade its own tracks.", options: { color: BODY } },
  ], LEFT, 5.9, CONTENT, 0.5, { fontSize: 15 });
  notes(s, "Backup",
    "Four measures. Target error in pixels exists only for synthetic clips, where we know the true path. Residual jitter is the acceleration of tracked background points; shake left is output jitter divided by input jitter. Stability, cropping and distortion are the standard scores from the Bundled Camera Paths paper. Evaluation uses SIFT matches, separate from the LK tracks the stabilizer uses, so a method cannot grade its own tracks.");
}

{
  const s = slide("Why similarity: what a richer transform buys");
  table(s, ["Perturbation", "Original", "Translation", "Similarity", "Affine"], [
    ["Shift", "4.791", "0.305", { text: "0.306", options: { bold: true, color: ORANGE } }, "0.306"],
    ["Roll", "2.387", "2.479", { text: "0.312", options: { bold: true, color: ORANGE } }, "0.311"],
    ["Zoom", "2.554", "2.579", { text: "0.247", options: { bold: true, color: ORANGE } }, "0.247"],
    ["Shear", "3.199", "3.268", { text: "3.216", options: { bold: true, color: ORANGE } }, "0.590"],
  ], { colW: [3.0, 2.23, 2.23, 2.24, 2.233], fontSize: 16, rowH: 0.52 });
  columns(s, [
    ["Enough for camera shake", "Shift, roll and zoom are fixed; only an artificial shear needs affine.", TEAL, 0.42],
    ["Affine costs picture and shape", "90.6% vs 92.8% picture kept on shear clips; stretch ratio up to 1.0106 on a real courtyard clip.", CORAL, 0.42],
    ["Homography or mesh", "Still one plane per transform (homography) or many unknowns (mesh); parallax is a limit of every global model.", NAVY, 0.42],
  ], 4.5);
  caption(s, "Mean target RMS (px), two known cases per perturbation, same LK tracks, smoother and crop. Geometry study, revision e7680bd.", 6.62);
  notes(s, "Backup", "Use if asked why not affine or homography. Similarity has four parameters and never shears. Only affine fixed the shear probe, but it kept less picture and stretched local shape on real clips. Grundmann et al. made the same choice for the same reason.");
}
{
  const s = slide("Why Lucas–Kanade: matcher study against ORB");
  table(s, ["Scenario", "LK, all pairs", "ORB, all pairs", "LK / ORB, stress pairs"], [
    ["Ordinary pan", "0.040", "0.178", "—"],
    ["Large jump", "0.040", "0.175", "0.042 / 0.221"],
    ["Blur", "0.041", "0.342", "0.045 / 0.518"],
    ["Low texture", "1.244", "1.251", "2.045 / 2.045"],
    ["Moving foreground", "0.090", "0.521", "0.114 / 0.671"],
  ], { colW: [3.2, 2.6, 2.6, 3.533], fontSize: 16, rowH: 0.5 });
  columns(s, [
    ["Accurate and faster", "Median 3.52 ms per frame pair for LK, 9.79 ms for ORB (Apple M5). Lower background jitter on 7 of 8 real clips.", TEAL, 0.42],
    ["Where ORB failed", "Under foreground motion it accepted wrong transforms with many inliers: agreement is not proof of background.", CORAL, 0.42],
  ], 4.95);
  caption(s, "Target motion-fit RMS (px) on known frame pairs; fitter, renderer and smoother held fixed. Matcher study, revision bafdd2d.", 6.62);
  notes(s, "Backup", "Use if asked why not SIFT/ORB features. Only the front end changes; everything else is held fixed. Both failed on low texture, where the identity fallback lets shake pass rather than inventing camera motion.");
}
{
  const s = slide("Calibration: every setting chosen on development clips");
  table(s, ["Method and chosen setting", "Whole clip (px)", "Transition windows (px)"], [
    ["Kalman, q = 25.1", "0.164", "0.225"],
    ["Corner L1 alone, λ = 5", "0.307", "0.399"],
    ["Adaptive Kalman, q 3 → 100", "0.130", "0.176"],
    ["Kalman → L1 hybrid, q = 250, λ = 3", "0.134", "0.142"],
  ], { colW: [5.5, 3.2, 3.233], fontSize: 16, rowH: 0.52, highlight: 3 });
  columns(s, [
    ["Grid search", "q from 25 to 4000 and λ from 1 to 5. Small λ lets the path drift; large q makes the target too shaky.", NAVY, 0.42],
    ["Simpler mixes lost", "A fixed 30/70 blend of L1 and Kalman (0.188 / 0.261) and a still/moving switch (0.199 / 0.237) were worse.", CORAL, 0.42],
    ["Then frozen", "Committed and pushed before sealed batch 1 (498f253) and batch 2 (abcf5b7) were opened, once each.", TEAL, 0.42],
  ], 4.5);
  notes(s, "Backup", "Use if asked how q and lambda were chosen, or whether the test set was used for tuning. The two simpler mixes were exploratory development runs that were not recorded as studies; say so if asked.");
}
{
  const s = slide("Sealed synthetic batches, all methods");
  table(s, ["Method", "Batch 1: whole / transitions", "Batch 2: whole / transitions", "Beats Kalman (1 · 2)"], [
    ["Gaussian, σ = 5.5 frames", "0.212 / 0.332", "0.297 / 0.402", "2 · 1 of 20"],
    ["Kalman (RTS), q = 25.1", "0.144 / 0.189", "0.237 / 0.252", "—"],
    ["Adaptive Kalman", "not tested", "0.211 / 0.232", "— · 14 of 20"],
    ["Corner L1, λ = 5", "0.288 / 0.328", "0.425 / 0.471", "2 · 3 of 20"],
    ["Kalman → L1 hybrid", "0.147 / 0.128", "0.244 / 0.163", "11 · 13 of 20"],
  ], { colW: [3.3, 3.1, 3.1, 2.433], fontSize: 15, rowH: 0.5, highlight: 4 });
  columns(s, [
    ["Where the hybrid wins", "Gradual pans 0.209 vs 0.328, abrupt pans 0.108 vs 0.213, roll and zoom 0.082 vs 0.115 px.", TEAL, 0.42],
    ["Where it loses", "Every steady pan: 0.603 vs 0.336 px on batch 2. Adaptive Kalman is the better choice there.", CORAL, 0.42],
  ], 4.95);
  caption(s, "Mean target RMS (px). Clips within a profile share texture and shake, so the 20 clips are paired conditions, not 20 independent recordings.", 6.62);
  notes(s, "Backup", "Use if asked for the full synthetic table or about statistical strength. Be honest that clips within a profile are related, so these are paired conditions.");
}
{
  const s = slide("NUS benchmark, all methods (24 clips)");
  table(s, ["Method", "Stability ↑", "Jitter (px/f²) ↓", "Shake left ↓", "Cropping ↑", "Shrunk frames"], [
    ["Input", "0.115", "5.95", "100%", "1.000", "0"],
    ["Gaussian", "0.199", "5.27", "83%", "0.949", "102"],
    ["Kalman (RTS)", "0.210", "5.21", "79%", "0.951", "96"],
    ["Adaptive Kalman", "0.208", "5.00", "72%", "0.952", "69"],
    ["Corner L1", "0.187", "4.68", "48%", "0.951", "0.8"],
    ["Kalman → L1 hybrid", "0.198", "4.64", "47%", "0.950", "1.0"],
  ], { colW: [3.0, 1.75, 2.0, 1.75, 1.7, 1.733], fontSize: 15, rowH: 0.46, highlight: 5 });
  columns(s, [
    ["Largest gains", "Regular walking 2.61 → 0.59 (Kalman 1.42), Zooming 3.08 → 0.71 (Kalman 1.42), Running 12.9 → 8.9 (Kalman 11.4).", TEAL, 0.42],
    ["No method helped", "Parallax (input 3.59, hybrid 3.75) and QuickRotation (9.57, hybrid 11.42): limits of a global 2D model and a 10% crop.", CORAL, 0.42],
  ], 5.12, 1.25);
  notes(s, "Backup", "Use if asked for per-method or per-category NUS numbers. Clips: videos 0–3 of six categories, first 300 frames, fixed before any result. Jitter here is whole-frame, so moving people and depth affect every method alike. The zoom bound came after the first NUS opening, so these are a re-measurement at 2f3bf75.");
}
{
  const s = slide("What failed first: window rules");
  table(s, ["Method (15 frozen test profiles)", "Mean target", "Stationary residual", "Clean transition"], [
    ["Long fixed window", "0.773", "0.749", "1.179"],
    ["Constant 30/70 blend", "0.780", "0.798", "0.959"],
    ["First adaptive rule", "0.970", "1.105", "0.705"],
    ["First adaptive, longer context", "0.763", "0.780", "0.660"],
    ["Direction persistence", "0.781", "0.773", "0.765"],
  ], { colW: [4.4, 2.5, 2.5, 2.533], fontSize: 15, rowH: 0.48 });
  columns(s, [
    ["A short window cannot tell a pan from slow shake", "At 24 fps a 13-frame mean removes 1.85 Hz almost fully; the 7-frame mean keeps 61% of a 1.8 Hz shake.", CORAL, 0.42],
    ["None of these rules knows the crop", "On shaky footage their corrections did not fit and were shrunk. Both lessons led to Kalman and L1.", NAVY, 0.42],
  ], 4.8);
  caption(s, "Target error (px, lower is better). Direction-persistence study, revision d40d3d4.", 6.62);
  notes(s, "Backup", "Use if asked what 'adaptive' meant at the start, or why the project moved to model-based smoothers. The first adaptive rule set a short-window weight from the change in mean velocity; it helped at abrupt pans but failed on slow shake.");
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
  for (const [deck, file] of [[talk, output], [p, backupOutput]]) {
    await deck.writeFile({ fileName: file });
    await applyTheme(file);
    console.log(`Wrote ${file} (${(fs.statSync(file).size / 1e6).toFixed(1)} MB)`);
  }
})();
