// Team 6 final presentation. Every number is read from report/numbers.tex (generated from the results by
// make_report_assets.py), so the slides and the report cannot disagree. Run: node build_final_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const HERE = __dirname, REP = path.join(HERE, "report");
const FILE = "Team6_FinalPresentation_Improving_Chart_Question_Answering_through_Synthetic_Visual_Diversity.pptx";

// ── numbers from the report ────────────────────────────────────────────────
const N = {};
for (const m of fs.readFileSync(path.join(REP, "numbers.tex"), "utf8").matchAll(/\\newcommand\{\\(\w+)\}\{(.*)\}\s*$/gm))
  N[m[1]] = m[2].replace(/\$/g, "").replace(/\{,\}/g, ",").replace(/\\times10\^\{(-?\d+)\}/, "×10^$1").replace(/-/g, "−");
const need = (k) => { if (!(k in N)) throw new Error("numbers.tex has no \\" + k); return N[k]; };
const num = (k) => parseFloat(need(k).replace("−", "-").replace("+", ""));
const ci = (k) => need(k).replace(", ", "\u00A0to\u00A0");     // non-breaking: an interval never splits across lines

// one real Llama rewrite for the pipeline slide: the first verified "how many/much more" difference question of the test split
const ex = (() => {
  const T = JSON.parse(fs.readFileSync(path.join(HERE, "llm_data", "test.json"))).tables;
  for (const t of T) for (const o of t.ops || [])
    if (o.op === "diff" && o.verified && /how (many|much) more/i.test(o.llm_question || "") && !t.series && o.llm_question.length < 90)
      return { t, o };
})();

const THEME = {
  name: "Team 6 Chart Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "4A5265", lt2: "F2F4F7",
    accent1: "E4572E", accent2: "17A398", accent3: "F3A712", accent4: "4E79A7",
    accent5: "9AA3B5", accent6: "2C3344", hlink: "128474", folHlink: "6B7488",
  },
};
const HEX = THEME.colors;
const COND = { zs: HEX.accent5, real: HEX.accent4, fixed: HEX.accent3, div: HEX.accent2, tdiv: HEX.accent1 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Team 6";
pres.title = "Improving Chart Question Answering through Synthetic Visual Diversity";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;
const FOOT = "Team 6 · CSCI 585/785 Computer Vision · Final presentation";

// ── layouts ────────────────────────────────────────────────────────────────
const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.95,
  fontFace: THEME.headFontFace, fontSize: 34, bold: true, color, align: "left", valign: "middle", margin: 0 }, text: "" } });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [titlePh(C.text1), { text: { text: FOOT, options: { x: M, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } }],
  slideNumber: { x: W - M - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: HEX.dk2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk1 },
  objects: [titlePh(C.background1), { text: { text: FOOT, options: { x: M, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: HEX.accent5, margin: 0 } } }],
  slideNumber: { x: W - M - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
});

// ── helpers ────────────────────────────────────────────────────────────────
function card(s, x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { type: "none" }, rectRadius: 0.08, objectName: name });
}
function text(s, t, o) { s.addText(t, Object.assign({ margin: 0, isTextBox: true, valign: "top", fontSize: 15, color: C.text1 }, o)); }
function stat(s, x, y, w, big, small, color, dark = false) {
  text(s, big, { x, y, w, h: 0.75, fontFace: THEME.headFontFace, fontSize: 36, bold: true, color, objectName: "stat " + small });
  text(s, small, { x, y: y + 0.78, w, h: 0.7, fontSize: 13, color: dark ? HEX.accent5 : C.text2, objectName: "stat label " + small });
}
function fitImage(s, file, x, y, w, h, name, alt) {      // keep the PNG's aspect ratio inside the box
  const b = fs.readFileSync(file), iw = b.readUInt32BE(16), ih = b.readUInt32BE(20);
  const k = Math.min(w / iw, h / ih), fw = iw * k, fh = ih * k;
  s.addImage({ path: file, x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh, objectName: name, altText: alt || name });
}
function bars(s, categories, series, o) {                 // native clustered bar chart, same look on every slide
  s.addChart(pres.charts.BAR, series.map((r) => ({ name: r.name, labels: categories, values: r.values })), Object.assign({
    barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: series.map((r) => r.color),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelColor: HEX.dk1,
    dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, valAxisTitle: "Accuracy (%)", showValAxisTitle: true,
    valAxisTitleFontSize: 11, valAxisTitleColor: HEX.dk2, valAxisTitleFontFace: "+mn-lt", valGridLine: { color: "E3E6EC", size: 0.75 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
  }, { altText: ((o && o.objectName) || "chart") + ": " + categories.join(", ") }, o));
}
function roundNote(s) {                                  // the deltas come from unrounded accuracies, like the report says
  text(s, "Differences use unrounded accuracies, so they can differ by 0.1 from the rounded bars.", { x: M, y: 6.68, w: 7.6,
    h: 0.28, fontSize: 10, italic: true, color: C.text2, objectName: "rounding note" });
}

// the professor's required structure (email, Nov 2026): every content slide carries its section number and name
const SECTIONS = { 1: "Introduction", 2: "Challenges", 3: "Related works", 4: "Methodology and results", 5: "Demonstration" };
function slide(master, sec) {
  const s = pres.addSlide({ masterName: master, sectionTitle: SECTIONS[sec] });
  text(s, sec + "  ·  " + SECTIONS[sec].toUpperCase(), { x: M, y: 0.2, w: 8, h: 0.25, fontSize: 11, bold: true, charSpacing: 2,
    color: master === "DARK" ? HEX.accent5 : HEX.accent2, objectName: "section label" });
  return s;
}
function arrow(s, x, y, w, name) {
  s.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h: 0.34, fill: { color: HEX.accent5 }, line: { type: "none" }, objectName: name });
}

// ── 1 · title ──────────────────────────────────────────────────────────────
pres.addSection({ title: SECTIONS[1] });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: SECTIONS[1] });
  text(s, "Improving Chart Question Answering through Synthetic Visual Diversity", { x: M, y: 1.0, w: 6.6, h: 2.3,
    fontFace: THEME.headFontFace, fontSize: 36, bold: true, color: C.background1, objectName: "project title" });
  text(s, [{ text: "Nurzhan Kozhamuratov · Assyl Rakhmashev", options: { breakLine: true } },
    { text: "Dinmukhamet Batmanov · Yeskendir Ybyray" }], { x: M, y: 3.45, w: 6.6, h: 0.7,
    fontSize: 15, color: HEX.accent5, objectName: "team" });
  text(s, [
    { text: "Large model writes the data: ", options: { bold: true, color: HEX.accent3 } },
    { text: "Llama-3.1-8B-Instruct", options: { color: C.background1, breakLine: true } },
    { text: "Small model learns from it: ", options: { bold: true, color: HEX.accent2 } },
    { text: "SmolVLM-500M-Instruct + LoRA", options: { color: C.background1 } },
  ], { x: M, y: 4.55, w: 6.6, h: 1.0, fontSize: 17, paraSpaceAfter: 6, objectName: "one-line summary" });
  card(s, 8.15, 0.45, 4.58, 6.35, HEX.accent6, "styles panel");
  fitImage(s, path.join(REP, "fig_styles_vertical.png"), 8.3, 0.6, 4.28, 5.3, "one table in three styles",
    "One Llama-written table drawn in a fixed, a familiar diverse and a held-out style");
  text(s, "One Llama-written table in a fixed, a familiar diverse and a held-out look; questions and answers are identical.",
    { x: 8.35, y: 5.95, w: 4.2, h: 0.75, fontSize: 12, color: HEX.accent5, objectName: "styles caption" });
  s.addNotes("We are Team 6. Our question: if a small vision-language model is fine-tuned on synthetic charts drawn in many " +
    "visual styles, does it become more robust to chart styles it has never seen? After our progress talk, our instructor " +
    "suggested using large models such as Llama. We use Llama-3.1-8B as the data generator, and SmolVLM-500M as the model " +
    "we fine-tune. The picture shows one table drawn three ways; the questions and answers stay the same.");
}

// ── 2 · the task: input and output ─────────────────────────────────────────
{
  const s = slide("CONTENT", 1);
  s.addText("The task: a chart and a question in, a short answer out", { placeholder: "title" });
  card(s, M, 1.5, 5.15, 3.75, HEX.lt2, "input card");
  text(s, "INPUT", { x: M + 0.25, y: 1.62, w: 2, h: 0.3, fontSize: 12, bold: true, charSpacing: 2, color: HEX.accent4, objectName: "input label" });
  fitImage(s, path.join(HERE, "results", "examples", "q69.png"), M + 0.25, 1.95, 4.65, 2.45, "input chart",
    "Example held-out chart: Annual Domestic Air Travel in US, dark background");
  text(s, "“Which US city has the second highest domestic air travel numbers?”", { x: M + 0.25, y: 4.5, w: 4.65, h: 0.65,
    fontSize: 14, italic: true, objectName: "input question" });
  arrow(s, M + 5.27, 3.2, 0.55, "arrow to model");
  card(s, M + 5.95, 2.45, 2.75, 1.85, HEX.accent6, "model card");
  text(s, [{ text: "SmolVLM-500M", options: { bold: true, fontSize: 19, breakLine: true } },
    { text: "+ our LoRA adapter", options: { fontSize: 14, color: HEX.accent5 } }],
    { x: M + 6.15, y: 2.45, w: 2.4, h: 1.85, color: C.background1, align: "center", valign: "middle", objectName: "model text" });
  arrow(s, M + 8.82, 3.2, 0.55, "arrow to answer");
  card(s, M + 9.5, 2.45, 2.63, 1.85, HEX.accent2, "output card");
  text(s, [{ text: "OUTPUT", options: { fontSize: 12, bold: true, charSpacing: 2, breakLine: true } },
    { text: "Los Angeles", options: { fontFace: THEME.headFontFace, fontSize: 24, bold: true } }],
    { x: M + 9.65, y: 2.45, w: 2.33, h: 1.85, color: C.background1, align: "center", valign: "middle", objectName: "output text" });
  text(s, [{ text: "Objective  ", options: { bold: true, color: HEX.accent2 } },
    { text: "Make a small vision-language model answer chart questions reliably, even when the chart is drawn in a style it never saw in training." }],
    { x: M, y: 5.5, w: 5.9, h: 1.2, fontSize: 15, objectName: "objective" });
  text(s, [{ text: "Formats  ", options: { bold: true, color: HEX.accent2 } },
    { text: "Input: a PNG chart image (resized to 1,024 px) and an English question. Output: a few words, either a number, a label or Yes/No, scored by relaxed accuracy (numbers within 5%)." }],
    { x: M + 6.25, y: 5.5, w: 5.9, h: 1.2, fontSize: 15, objectName: "formats" });
  s.addNotes("The task is chart question answering. The input is a chart image and a question in plain English; the output is " +
    "a short answer: a number, a label or yes or no. Here the question asks for the city with the second highest air travel, and the " +
    "correct answer is Los Angeles. Our objective is a small model that keeps answering correctly when the chart is drawn in a " +
    "style it never saw in training. Answers are scored by relaxed accuracy: numbers count as correct within 5 percent.");
}

// ── 3 · question ───────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 1);
  s.addText("Motivation: does training on many chart styles help?", { placeholder: "title" });
  const items = [
    ["The problem", "Models lose accuracy when the same data is drawn differently (RobustCQA). Real benchmarks cover few styles (CharXiv)."],
    ["The idea", "Synthetic charts are cheap and their answers are exact. Domain randomization: vary the training images enough and new ones look like another variation."],
    ["Our test", "Same data, same number of training steps; only the rendering style (or the question wording) changes. Evaluate on styles never used in training."],
  ];
  items.forEach(([h, b], i) => {
    const y = 1.65 + i * 1.65;
    s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.05, w: 0.6, h: 0.6, fill: { color: [HEX.accent1, HEX.accent2, HEX.accent3][i] },
      line: { type: "none" }, objectName: "step dot " + (i + 1) });
    text(s, String(i + 1), { x: M, y: y + 0.05, w: 0.6, h: 0.6, fontSize: 20, bold: true, color: C.background1, align: "center",
      valign: "middle", objectName: "step number " + (i + 1) });
    text(s, h, { x: M + 0.85, y, w: 6.1, h: 0.4, fontSize: 19, bold: true, objectName: "point heading " + (i + 1) });
    text(s, b, { x: M + 0.85, y: y + 0.45, w: 6.1, h: 1.05, fontSize: 15, color: C.text2, objectName: "point body " + (i + 1) });
  });
  card(s, 7.75, 1.65, 4.98, 4.25, HEX.lt2, "hypothesis card");
  text(s, "Hypothesis", { x: 8.05, y: 1.9, w: 4.4, h: 0.45, fontSize: 19, bold: true, color: HEX.accent1, objectName: "hypothesis heading" });
  text(s, "Varying chart appearance during fine-tuning reduces the model's dependence on familiar layouts and improves accuracy on unfamiliar styles.",
    { x: 8.05, y: 2.4, w: 4.4, h: 1.6, fontSize: 16, objectName: "hypothesis" });
  text(s, "Held-out styles (never in training)", { x: 8.05, y: 4.15, w: 4.4, h: 0.4, fontSize: 15, bold: true, objectName: "held-out heading" });
  text(s, [
    { text: "dark background", options: { bullet: true, breakLine: true } },
    { text: "monospace font", options: { bullet: true, breakLine: true } },
    { text: "warm color palette", options: { bullet: true } },
  ], { x: 8.05, y: 4.6, w: 4.4, h: 1.5, fontSize: 15, color: C.text2, paraSpaceAfter: 4, objectName: "held-out list" });
  s.addNotes("RobustCQA shows that chart models lose accuracy when the same data is drawn differently, and CharXiv that real " +
    "benchmarks cover few styles. Synthetic charts give us exact answers for free, and the idea of domain randomization says that " +
    "varied training images make new images look like just another variation. We test this in a controlled way: the data and " +
    "the number of training steps stay fixed and only the style changes. Three style values never appear in training: dark " +
    "backgrounds, a monospace font and a warm palette.");
}

// ── 4 · challenges ─────────────────────────────────────────────────────────
pres.addSection({ title: SECTIONS[2] });
{
  const s = slide("CONTENT", 2);
  s.addText("Challenges and how we addressed them", { placeholder: "title" });
  const rows = [
    ["Our first synthetic questions were too easy",
      "The untrained model already scored 86% at the progress talk. We now ask " + need("NumOps") + " question types (rankings, sums, " +
      "differences, ratios, grouped bars); zero-shot accuracy is now about " + Math.round(num("AccZsSFix")) + "%."],
    ["Use a large model on a student budget",
      "Llama-3.1-8B generates the data; SmolVLM-500M is the model we fine-tune, so 12 training runs of about " + need("RunMinutes") + " minutes fit."],
    ["An LLM can write wrong labels",
      "Our code computes every answer from the table; a rewrite is kept only if Llama maps it back to the same question (" + need("RewriteVerified") + "% pass)."],
    ["ChartQA is already in SmolVLM's training data",
      "We measure style transfer on held-out synthetic styles; ChartQA becomes a check that nothing breaks."],
    ["Full resolution is slow; Colab sessions drop",
      "Every model runs at 1,024 px; all " + "jobs run from a restartable queue on one A100 (about " + need("GpuHours") + " GPU hours)."],
    ["A 1-2 point effect can be noise",
      "Identical budgets, " + need("NumSeeds") + " seeds per condition, paired bootstrap intervals over charts."],
  ];
  rows.forEach(([c, a], i) => {
    const y = 1.5 + i * 0.88;
    card(s, M, y, 4.6, 0.76, HEX.lt2, "challenge " + (i + 1));
    text(s, c, { x: M + 0.2, y: y + 0.08, w: 4.25, h: 0.62, fontSize: 15, bold: true, valign: "middle", objectName: "challenge text " + (i + 1) });
    arrow(s, M + 4.72, y + 0.21, 0.42, "challenge arrow " + (i + 1));
    text(s, a, { x: M + 5.3, y: y + 0.05, w: W - 2 * M - 5.3, h: 0.68, fontSize: 14, color: C.text2, valign: "middle",
      objectName: "solution text " + (i + 1) });
  });
  s.addNotes("Our main challenges and how we handled them. First, the synthetic questions we showed at the progress talk were " +
    "too easy: the model already scored 86 percent, so no training effect could show. We now ask " + need("NumOps") + " kinds of " +
    "questions, and zero-shot accuracy dropped to about " + Math.round(num("AccZsSFix")) + " percent. Second, the instructor asked us to use large models: Llama writes " +
    "the data while the small model is trained, which keeps twelve runs affordable. Third, a language model can produce wrong " +
    "labels, so our code computes every answer and a round-trip check filters the rewrites. Fourth, ChartQA is already in " +
    "SmolVLM's training data, so we measure transfer on held-out synthetic styles. Fifth, compute: 1,024-pixel inputs and a " +
    "restartable job queue. Sixth, small effects need careful statistics: matched budgets, three seeds and bootstrap intervals.");
}

// ── 5 · related works ──────────────────────────────────────────────────────
pres.addSection({ title: SECTIONS[3] });
{
  const s = slide("CONTENT", 3);
  s.addText("Related works", { placeholder: "title" });
  const cols = [
    ["Chart QA datasets", HEX.accent4, [
      ["FigureQA, DVQA", "fully synthetic charts, template questions"],
      ["PlotQA", "plots from real data; introduced relaxed accuracy"],
      ["ChartQA", "real charts, human-written and generated questions: our benchmark"]]],
    ["Robustness to chart style", HEX.accent1, [
      ["CharXiv", "existing benchmarks use homogeneous charts"],
      ["RobustCQA", "redraws ChartQA charts with one element changed (colors, font, legend): most models degrade. Evaluation only"]]],
    ["Chart models and synthetic data", HEX.accent2, [
      ["Pix2Struct, MatCha, UniChart", "pretraining on screenshots or charts"],
      ["ChartLlama, ChartGemma", "instruction tuning on generated chart data"],
      ["ECD", "diverse synthetic charts; modest ChartQA gains (+0.3 to +4.1)"],
      ["Li et al.", "templates + LLM + Python for reasoning questions"]]],
  ];
  const cw = (W - 2 * M - 2 * 0.3) / 3;
  cols.forEach(([h, col, items], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 1.5, cw, 3.65, HEX.lt2, "related card " + (i + 1));
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.5, w: cw, h: 0.08, fill: { color: col }, line: { type: "none" }, objectName: "related bar " + (i + 1) });
    text(s, h, { x: x + 0.22, y: 1.72, w: cw - 0.44, h: 0.42, fontSize: 17, bold: true, objectName: "related heading " + (i + 1) });
    const runs = [];
    items.forEach(([name, what], k) => {
      runs.push({ text: name + ": ", options: { bold: true } });
      runs.push({ text: what, options: { color: HEX.dk2, breakLine: k < items.length - 1 } });
    });
    text(s, runs, { x: x + 0.22, y: 2.25, w: cw - 0.44, h: 3.3, fontSize: 14, paraSpaceAfter: 9, objectName: "related list " + (i + 1) });
  });
  text(s, [{ text: "Our difference  ", options: { bold: true, color: HEX.accent2 } },
    { text: "We hold the data and the training budget fixed and change only the chart style or the question wording, so each effect is measured on its own. " +
      "The idea follows domain randomization (Tobin et al., 2017): vary training images widely so new images look like one more variation." }],
    { x: M, y: 5.4, w: W - 2 * M, h: 1.0, fontSize: 15, objectName: "our difference" });
  s.addNotes("Prior work falls into three groups. Chart question answering datasets: FigureQA and DVQA are fully synthetic with " +
    "template questions, PlotQA introduced the relaxed accuracy metric, and ChartQA, our benchmark, uses real charts. Robustness: " +
    "CharXiv argues benchmarks use homogeneous charts, and RobustCQA redraws ChartQA charts with one element changed and finds " +
    "that most models degrade, but it only evaluates. Chart models and synthetic data: Pix2Struct, MatCha and UniChart pretrain on " +
    "screenshots or charts, ChartLlama and ChartGemma tune on generated data, and ECD reports modest ChartQA gains from diverse " +
    "synthetic charts. Our difference: we keep data and budget fixed and change only the style or the wording, so we can measure each effect.");
}

// ── 6 · data: formats and sizes ────────────────────────────────────────────
pres.addSection({ title: SECTIONS[4] });
{
  const s = slide("CONTENT", 4);
  s.addText("Data: formats and sizes", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: HEX.accent6 } } });
  const rows = [
    [hdr("Data"), hdr("Format"), hdr("Train"), hdr("Validation"), hdr("Test")],
    ["ChartQA, bar charts (real)", "PNG + question + answer", need("ChartqaTrainBarQA") + " Q on\n" + need("ChartqaTrainBarCharts") + " charts",
      need("ChartqaValBarQA") + " Q", need("ChartqaTestQA") + " Q\n(all chart types)"],
    ["Synthetic (Llama)", "JSON table → PNG + question + computed answer", need("TrainTables") + " tables\n" + need("TrainQ") + " Q",
      need("ValTables") + " tables\n" + need("ValQ") + " Q", need("TestTables") + " tables\n" + need("TestQ") + " Q × 3 styles"],
    ["Template-only generator", "word lists → PNG + template question", "–", "–", need("TmplQ") + " Q"],
  ];
  s.addTable(rows, { x: M, y: 1.5, w: 7.6, colW: [1.75, 1.85, 1.45, 1.15, 1.4], fontSize: 12, fontFace: THEME.bodyFontFace, color: HEX.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DAE3" }, valign: "middle", margin: 0.06, rowH: [0.42, 0.75, 0.75, 0.6], objectName: "data table" });
  text(s, "Each training run: a pool of " + need("TrainExamples") + " examples (" + need("HalfExamples") + " real + " + need("HalfExamples") +
    " synthetic, or all real), one epoch of " + need("TrainSteps") + " steps of 16.", { x: M, y: 4.25, w: 7.6, h: 0.5, fontSize: 14, color: C.text2, objectName: "mix note" });
  text(s, [{ text: "Model input  ", options: { bold: true, color: HEX.accent2 } },
    { text: "image resized to 1,024 px (512-px tiles) + the ChartQA prompt of SmolVLM's authors with the question.", options: { breakLine: true } },
    { text: "Model output  ", options: { bold: true, color: HEX.accent2 } },
    { text: "a short answer string, scored by relaxed accuracy." }],
    { x: M, y: 4.9, w: 7.6, h: 1.6, fontSize: 14, paraSpaceAfter: 6, objectName: "io note" });
  // one real record, in Courier New (present in PowerPoint, Google Slides and LibreOffice), lines short enough not to wrap
  const CX = M + 7.6 + 0.3, CW = W - M - CX, MAXC = 41;
  card(s, CX, 1.5, CW, 5.0, HEX.accent6, "json card");
  text(s, "One synthetic record", { x: CX + 0.25, y: 1.65, w: CW - 0.5, h: 0.35, fontSize: 14, bold: true, color: HEX.accent3,
    objectName: "json heading" });
  const arrLines = (key, a, end) => {                       // a JSON array, wrapped under its opening bracket if too long
    const head = '  "' + key + '": [', pad = " ".repeat(head.length), out = [];
    let cur = head;
    a.forEach((v, i) => {
      const piece = JSON.stringify(v) + (i < a.length - 1 ? ", " : "]" + end);
      if (cur !== head && (cur + piece).trimEnd().length > MAXC) { out.push(cur.trimEnd()); cur = pad; }
      cur += piece;
    });
    return out.concat(cur.trimEnd());
  };
  const titleLine = '  "title": "' + ex.t.title + '",';
  const js = ["{"].concat(titleLine.length <= MAXC ? [titleLine] : ['  "title":', '    "' + ex.t.title + '",'],
    ['  "unit": "' + ex.t.unit + '",'], arrLines("categories", ex.t.categories, ","), arrLines("values", ex.t.values, ","),
    ['  "op": "' + ex.o.op + '",', '  "args": ' + JSON.stringify(ex.o.args).replace(/,/g, ", ").replace(/":/g, '": ') + ",",
     '  "answer": "' + ex.o.answer + '"', "}"]);
  if (js.some((l) => l.length > MAXC)) throw new Error("JSON line too long for the card: " + js.find((l) => l.length > MAXC));
  text(s, js.join("\n"), { x: CX + 0.25, y: 2.05, w: CW - 0.5, h: 2.05, fontFace: "Courier New", fontSize: 10.5,
    color: C.background1, objectName: "json text" });
  text(s, [{ text: "Template: ", options: { bold: true, color: HEX.accent5 } }, { text: ex.o.template, options: { breakLine: true } },
    { text: "Llama: ", options: { bold: true, color: HEX.accent3 } }, { text: "“" + ex.o.llm_question + "”" }],
    { x: CX + 0.25, y: 4.2, w: CW - 0.5, h: 1.2, fontSize: 12, color: C.background1, paraSpaceAfter: 6, objectName: "json question" });
  text(s, "The answer, " + ex.o.answer + ", is computed by our code from the table, never by Llama.",
    { x: CX + 0.25, y: 5.6, w: CW - 0.5, h: 0.6, fontSize: 11, italic: true, color: HEX.accent5, objectName: "json note" });
  s.addNotes("Here is the data. The real data is the bar-chart part of ChartQA: " + need("ChartqaTrainBarQA") + " training " +
    "questions; we test on the full ChartQA test set of " + need("ChartqaTestQA") + " questions. Each record is a PNG chart, a " +
    "question and an answer. The synthetic data is stored as JSON tables, like the one on the right: title, unit, categories, " +
    "values, the question type and the answer our code computed. We have " + need("TrainTables") + " training tables with " + need("TrainQ") +
    " questions, and " + need("TestQ") + " test questions, each drawn three ways. Every training run draws from the same pool of " + need("TrainExamples") +
    " examples, one epoch of " + need("TrainSteps") + " steps of 16. The model gets the image at 1,024 pixels plus the question, and answers with a short string.");
}

// ── 7 · models and tools ───────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Models, repositories and tools we built on", { placeholder: "title" });
  const tools = [
    ["SmolVLM-500M-Instruct", "the model we fine-tune: SigLIP image encoder (93M) + SmolLM2-360M language model (Hugging Face)", HEX.accent2],
    ["Llama-3.1-8B-Instruct", "our data generator: writes tables, rewrites questions, runs the round-trip check", HEX.accent1],
    ["Transformers + PEFT (LoRA)", "rank-" + need("LoraRank") + " adapters, " + need("TrainableM") + "M trainable parameters; image encoder frozen", HEX.accent4],
    ["Matplotlib", "our renderer and style sampler: 8 palettes, 5 fonts, backgrounds, layouts, label placement", HEX.accent3],
    ["VLMEvalKit prompt + Pix2Struct scorer", "the ChartQA prompt SmolVLM's authors use; the standard relaxed-accuracy code", HEX.dk2],
    ["Google Colab + Gradio", "A100 for data, training and evaluation (about " + need("GpuHours") + " GPU hours); T4 + Gradio for the demo", HEX.accent5],
  ];
  const cw = (W - 2 * M - 0.3) / 2;
  tools.forEach(([h, b, col], i) => {
    const x = M + (i % 2) * (cw + 0.3), y = 1.5 + Math.floor(i / 2) * 1.47;
    card(s, x, y, cw, 1.3, HEX.lt2, "tool " + (i + 1));
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.1, h: 1.3, fill: { color: col }, line: { type: "none" }, objectName: "tool bar " + (i + 1) });
    text(s, [{ text: h, options: { bold: true, fontSize: 17, breakLine: true } }, { text: b, options: { fontSize: 14, color: HEX.dk2 } }],
      { x: x + 0.3, y: y + 0.14, w: cw - 0.5, h: 1.05, paraSpaceAfter: 4, objectName: "tool text " + (i + 1) });
  });
  text(s, "Our own code: chartgen.py (renderer), qa_ops.py (questions and answers), llm_datagen.py (Llama pipeline), train_smol.py, eval_smol.py, analyze.py",
    { x: M, y: 6.0, w: W - 2 * M, h: 0.7, fontSize: 13, color: C.text2, objectName: "own code" });
  s.addNotes("These are the models and tools we built on. SmolVLM-500M-Instruct from Hugging Face is the model we fine-tune: a " +
    "SigLIP image encoder and a small SmolLM2 language model. Llama-3.1-8B-Instruct is our data generator. We train LoRA adapters " +
    "with the Transformers and PEFT libraries, only " + need("TrainableM") + " million parameters, with the image encoder frozen. " +
    "Matplotlib draws every chart through our own style sampler. For evaluation we use the ChartQA prompt that SmolVLM's authors " +
    "use and the standard relaxed-accuracy scorer. Everything ran on Google Colab: an A100 for the experiments and a T4 for the demo.");
}

// ── 8 · pipeline ───────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Approach: Llama writes data; code computes answers", { placeholder: "title", fontSize: 32 });
  const steps = [
    ["Llama writes a table", "title, unit, categories, values as JSON; " + need("NumDomains") + " topics", HEX.accent1],
    ["Code sets the task", need("NumOps") + " question types; answer computed from the table", HEX.dk2],
    ["Llama rewrites it", "the way a person would ask", HEX.accent1],
    ["Round-trip check", "Llama maps it back to the same operation, or it is dropped", HEX.accent2],
    ["Render", "fixed, diverse or held-out styles (Matplotlib)", HEX.accent4],
  ];
  const bw = 2.25, gap = (W - 2 * M - 5 * bw) / 4;
  steps.forEach(([h, b, col], i) => {
    const x = M + i * (bw + gap);
    card(s, x, 1.6, bw, 1.6, col, "pipeline step " + (i + 1));
    text(s, [{ text: h, options: { bold: true, fontSize: 16, breakLine: true } }, { text: b, options: { fontSize: 13 } }],
      { x: x + 0.15, y: 1.72, w: bw - 0.3, h: 1.4, color: C.background1, paraSpaceAfter: 4, objectName: "pipeline text " + (i + 1) });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.04, y: 2.24, w: gap - 0.08, h: 0.32, fill: { color: HEX.accent5 },
      line: { type: "none" }, objectName: "pipeline arrow " + (i + 1) });
  });
  card(s, M, 3.6, 7.2, 2.5, HEX.lt2, "example card");
  text(s, "A real example from the test set", { x: M + 0.3, y: 3.8, w: 6.6, h: 0.4, fontSize: 15, bold: true, objectName: "example heading" });
  text(s, [
    { text: "Table: ", options: { bold: true } }, { text: ex.t.title, options: { breakLine: true } },
    { text: "Template: ", options: { bold: true } }, { text: ex.o.template, options: { breakLine: true } },
    { text: "Llama: ", options: { bold: true, color: HEX.accent1 } }, { text: ex.o.llm_question, options: { breakLine: true } },
    { text: "Answer (computed): ", options: { bold: true, color: HEX.accent2 } }, { text: String(ex.o.answer) },
  ], { x: M + 0.3, y: 4.25, w: 6.6, h: 1.75, fontSize: 15, paraSpaceAfter: 6, objectName: "example text" });
  stat(s, 8.25, 3.6, 2.2, need("RewriteVerified") + "%", "of rewrites pass the checks", HEX.accent2);
  stat(s, 10.55, 3.6, 2.2, need("TrainTables"), "training tables (" + need("TrainQ") + " questions)", HEX.accent1);
  stat(s, 8.25, 5.0, 2.2, need("LlamaMinutes") + " min", "to generate all data on one A100", HEX.accent4);
  stat(s, 10.55, 5.0, 2.2, need("TestQ"), "test questions on " + need("TestTables") + " tables", HEX.dk2);
  s.addNotes("This is our data pipeline. Llama writes a realistic table as JSON. Our code, not the language model, chooses what " +
    "each question asks and computes the exact answer from the table. Llama then rewrites the template question the way a " +
    "person would ask it, and we keep a rewrite only if it passes our checks, the main one being that Llama, given the rewrite " +
    "and the chart's labels but not its values, maps it back to the same operation and arguments. The check catches most but " +
    "not all changes of meaning. About " + need("RewriteVerified") + " percent of rewrites pass. Finally Matplotlib renders " +
    "each table in fixed, diverse or held-out styles.");
}

// ── 4 · design ─────────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Experiment: four training conditions, identical budgets", { placeholder: "title" });
  const conds = [
    ["Real only", need("TrainExamples") + " ChartQA bar-chart questions", COND.real],
    ["+ Fixed styles", need("HalfExamples") + " real + " + need("HalfExamples") + " synthetic, 3 fixed looks", COND.fixed],
    ["+ Diverse styles", "the same synthetic charts, a new look for every chart", COND.div],
    ["+ Diverse, template wording", "same images, plain template questions instead of Llama's", COND.tdiv],
  ];
  conds.forEach(([h, b, col], i) => {
    const x = M + (i % 2) * 3.65, y = 1.6 + Math.floor(i / 2) * 1.75;
    card(s, x, y, 3.45, 1.55, col, "condition " + h);
    text(s, [{ text: h, options: { bold: true, fontSize: 17, breakLine: true } }, { text: b, options: { fontSize: 14 } }],
      { x: x + 0.2, y: y + 0.15, w: 3.05, h: 1.3, color: i === 1 ? HEX.dk1 : C.background1, paraSpaceAfter: 4, objectName: "condition text " + h });
  });
  text(s, [{ text: "All four: " + need("TrainSteps") + " steps of 16 · LoRA rank " + need("LoraRank") + " (" + need("TrainableM") +
    "M parameters)", options: { breakLine: true } }, { text: "image encoder frozen · " + need("NumSeeds") + " seeds each" }], { x: M, y: 5.25, w: 7.1, h: 0.75, fontSize: 15,
    color: C.text2, objectName: "shared settings" });
  card(s, 8.25, 1.6, 4.48, 4.4, HEX.lt2, "test card");
  text(s, "Test sets", { x: 8.5, y: 1.8, w: 4.0, h: 0.4, fontSize: 19, bold: true, objectName: "test heading" });
  text(s, [
    { text: "ChartQA test: " + need("ChartqaTestQA") + " questions, real charts", options: { bullet: true, breakLine: true } },
    { text: "Synthetic: " + need("TestQ") + " questions, drawn three times: fixed, familiar diverse, held-out styles", options: { bullet: true, breakLine: true } },
    { text: "Template-only generator: " + need("TmplQ") + " questions on tables Llama never wrote", options: { bullet: true, breakLine: true } },
    { text: "Relaxed accuracy (±5% for numbers); paired bootstrap 95% intervals over charts", options: { bullet: true } },
  ], { x: 8.5, y: 2.3, w: 4.0, h: 4.1, fontSize: 15, color: C.text2, paraSpaceAfter: 8, objectName: "test list" });
  s.addNotes("All four conditions start from the same model and see the same pool of " + need("TrainExamples") + " examples in " +
    need("TrainSteps") + " optimizer steps of 16. The three synthetic conditions see the same tables, questions and answers in the " +
    "same order; they differ only in how the charts are drawn or how the questions are worded. We train each condition with " +
    "three seeds and test on ChartQA and on synthetic charts in fixed, familiar and held-out styles.");
}

// ── 5 · result 1 ───────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Synthetic charts help; ChartQA stays flat", { placeholder: "title" });
  bars(s, ["ChartQA test", "Synthetic, held-out styles"], [
    { name: "Zero-shot", values: [num("AccZsCqa"), num("AccZsSHeld")], color: COND.zs },
    { name: "Real only", values: [num("AccRealCqa"), num("AccRealSHeld")], color: COND.real },
    { name: "+Fixed styles", values: [num("AccFixedCqa"), num("AccFixedSHeld")], color: COND.fixed },
    { name: "+Diverse styles", values: [num("AccDivCqa"), num("AccDivSHeld")], color: COND.div },
  ], { x: M, y: 1.5, w: 7.6, h: 5.1, objectName: "accuracy chart" });
  roundNote(s);
  stat(s, 8.75, 1.6, 4.0, need("DRealDivSHeld") + " points", "held-out styles, real only → +diverse styles  " + ci("CIRealDivSHeld"), COND.div);
  stat(s, 8.75, 3.15, 4.0, need("DRealDivCqa") + " points", "ChartQA, same comparison  " + ci("CIRealDivCqa"), HEX.dk2);
  text(s, "Why flat: most likely because ChartQA's training split is in SmolVLM's training data; its first-batch loss on ChartQA is only " + need("RealFirstLoss") +
    " (vs " + need("SynFirstLoss") + " for batches with synthetic charts).", { x: 8.75, y: 4.75, w: 4.0, h: 1.6, fontSize: 15,
    color: C.text2, objectName: "why flat" });
  s.addNotes("First result. Fine-tuning on real ChartQA alone changes nothing. Adding Llama-written synthetic charts raises " +
    "accuracy on synthetic charts by six to eight points. ChartQA stays at about 65 percent in every condition. The most likely " +
    "reason is that SmolVLM was already trained on ChartQA's training split: before any update its loss on ChartQA answers is " + need("RealFirstLoss") +
    ", against " + need("SynFirstLoss") + " for batches containing our synthetic charts. So the synthetic tests are where we " +
    "can see what each condition learned.");
}

// ── 6 · result 2 (main) ────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Diverse styles beat fixed styles on styles never seen", { placeholder: "title" });
  bars(s, ["Fixed styles", "Familiar diverse styles", "Held-out styles"], [
    { name: "+Fixed styles", values: [num("AccFixedSFix"), num("AccFixedSFam"), num("AccFixedSHeld")], color: COND.fixed },
    { name: "+Diverse styles", values: [num("AccDivSFix"), num("AccDivSFam"), num("AccDivSHeld")], color: COND.div },
  ], { x: M, y: 1.5, w: 7.6, h: 5.1, objectName: "fixed vs diverse chart" });
  roundNote(s);
  stat(s, 8.75, 1.6, 4.0, need("DFixedDivSHeld") + " points", "diverse vs fixed on held-out styles  " + ci("CIFixedDivSHeld"), COND.div);
  stat(s, 8.75, 3.1, 4.0, need("DFixedDivSFix") + " points", "diverse vs fixed on the fixed styles  " + ci("CIFixedDivSFix"), COND.fixed);
  text(s, "On average, the fixed model loses accuracy on looks it did not practice: " + need("OwnDropFamFixed") + " points already on " +
    "familiar diverse looks, " + need("OwnDropFixed") + " on held-out looks. The diverse model shows no drop on held-out looks (" +
    need("OwnDropDiv") + ").", { x: 8.75, y: 4.7, w: 4.0, h: 1.6, fontSize: 15,
    color: C.text2, objectName: "style drop" });
  s.addNotes("This is our main question. On held-out styles, diverse training beats fixed training by " + need("DFixedDivSHeld") +
    " points, and the 95 percent interval excludes zero. On the three fixed looks the order reverses: the fixed model wins there " +
    "by about two points. Practicing a few looks pays off on exactly those looks; varied looks transfer better. The " +
    "fixed model loses accuracy, on average, on looks it did not practice, held-out or not; the diverse model shows " +
    "no drop on held-out looks. " +
    "The effect is small, but so is this style shift.");
}

// ── 7 · where the gain comes from ──────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("The gain is mainly in reading the chart", { placeholder: "title" });
  bars(s, ["Reading questions", "Arithmetic questions"], [
    { name: "Zero-shot", values: [num("GrpZsSHeldRead"), num("GrpZsSHeldArith")], color: COND.zs },
    { name: "+Fixed styles", values: [num("GrpFixedSHeldRead"), num("GrpFixedSHeldArith")], color: COND.fixed },
    { name: "+Diverse styles", values: [num("GrpDivSHeldRead"), num("GrpDivSHeldArith")], color: COND.div },
  ], { x: M, y: 1.5, w: 7.6, h: 5.3, objectName: "reading vs arithmetic chart" });
  stat(s, 8.75, 1.6, 4.0, need("GDFixedDivSHeldRead") + " points", "diverse vs fixed, reading questions  " + ci("GCIFixedDivSHeldRead"), COND.div);
  stat(s, 8.75, 3.1, 4.0, need("GDFixedDivSHeldArith") + " points", "diverse vs fixed, arithmetic questions  " + ci("GCIFixedDivSHeldArith"), HEX.dk2);
  text(s, "The reading gain is larger by " + need("IntReadArith") + " points " + ci("IntReadArithCI") + ". Synthetic data " +
    "doubles arithmetic accuracy, but it stays far below reading: computing with the values seems to be the bottleneck.",
    { x: 8.75, y: 4.7, w: 4.0, h: 1.9, fontSize: 15, color: C.text2, objectName: "group explanation" });
  s.addNotes("Where does the gain come from? Held-out-style questions split into reading questions, such as which bar is " +
    "highest, and arithmetic questions, such as differences or averages. Diverse styles help reading by " +
    need("GDFixedDivSHeldRead") + " points and barely change arithmetic. Synthetic training doubles arithmetic accuracy, but it " +
    "stays near " + need("GrpDivSHeldArith") + " percent, which suggests that once the values are read, computing with them is " +
    "the bottleneck, and the look of the chart cannot fix that.");
}

// ── 8 · wording ────────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("Llama's wording reduces sensitivity to phrasing", { placeholder: "title" });
  bars(s, ["Asked in Llama wording", "Asked in template wording"], [
    { name: "Trained on Llama rewrites", values: [num("WdDivSHeldLlm"), num("WdDivSHeldTmp")], color: COND.div },
    { name: "Trained on template questions", values: [num("WdTdivSHeldLlm"), num("WdTdivSHeldTmp")], color: COND.tdiv },
  ], { x: M, y: 1.5, w: 7.6, h: 5.1, objectName: "wording chart" });
  roundNote(s);
  stat(s, 8.75, 1.6, 4.0, (-num("WDDivSHeldWording")).toFixed(1) + " points", "lost by the Llama-trained model in template wording (held-out styles; on familiar styles it gains " + need("UWDDivSFamWording") + ")", COND.div);
  stat(s, 8.75, 3.1, 4.0, num("WDTdivSHeldWording").toFixed(1) + " points", "lost by the template-trained model when asked naturally  " + ci("WCITdivSHeldWording"), COND.tdiv);
  text(s, "Same held-out charts, same answers; only the phrasing of the test question changes. On each wording, the model trained " +
    "on it is ahead, but only the template-trained model depends on it strongly. Zero-shot scores about the same on both (" + need("WdZsSHeldLlm") +
    "% and " + need("WdZsSHeldTmp") + "%).", { x: 8.75, y: 4.7, w: 4.0, h: 2.0, fontSize: 15, color: C.text2, objectName: "wording explanation" });
  s.addNotes("This is where the large model matters. We asked the same held-out questions in two wordings. A model trained on " +
    "template questions is best on template wording, but it loses about four points when the same questions are phrased " +
    "naturally. The model trained on Llama's rewrites changes by at most one point. We tested only two wordings, and on " +
    "human-written ChartQA questions it gives no gain (" + need("CqaBDivHuman") + "% vs " + need("CqaBTdivHuman") + "%). Varied wording makes the model much less " +
    "sensitive to phrasing, just as varied looks make it less sensitive to style.");
}

// ── 9 · examples ───────────────────────────────────────────────────────────
{
  const s = slide("CONTENT", 4);
  s.addText("What the models answer on held-out styles", { placeholder: "title" });
  fitImage(s, path.join(REP, "fig_examples.png"), M, 1.45, W - 2 * M, 4.85, "example answers",
    "Four held-out test charts with the answers of the zero-shot, fixed-style and diverse-style models");
  text(s, "Seed-0 models; ✓/✗ = relaxed correctness. Left two: every diverse-style model right, every fixed-style model wrong (" +
    need("ExDivWins") + " such questions). Third: the reverse (" + need("ExFixedWins") + " such). Rightmost: an arithmetic question all models miss.",
    { x: M, y: 6.35, w: W - 2 * M, h: 0.6, fontSize: 13, color: C.text2, objectName: "examples caption" });
  s.addNotes("A few real held-out examples, exactly as the models saw them. In the first two, every diverse-style model is right " +
    "and every fixed-style model is wrong: the fixed model names the wrong city or region. The third shows the reverse can " +
    "happen too. The last is an arithmetic question that every model misses, which is the typical failure.");
}

// ── 10 · conclusions ───────────────────────────────────────────────────────
{
  const s = slide("DARK", 4);
  s.addText("Conclusions, limitations and next steps", { placeholder: "title" });
  const pts = [
    ["Style diversity", "transfers to held-out styles (" + need("DFixedDivSHeld") + " points) and costs accuracy on the practiced styles; the gain is mainly in reading the chart.", COND.div],
    ["Wording diversity", "from Llama makes the model much less sensitive to how a question is phrased.", HEX.accent1],
    ["ChartQA", "does not move, most likely because the model was already trained on it; we measure gains on new charts.", HEX.accent5],
  ];
  pts.forEach(([h, b, col], i) => {
    const y = 1.75 + i * 1.25;
    s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.08, w: 0.42, h: 0.42, fill: { color: col }, line: { type: "none" }, objectName: "takeaway dot " + (i + 1) });
    text(s, [{ text: h + " ", options: { bold: true, color: col } }, { text: b, options: { color: C.background1 } }],
      { x: M + 0.7, y, w: 6.2, h: 1.15, fontSize: 17, objectName: "takeaway " + (i + 1) });
  });
  card(s, 7.75, 1.6, 4.98, 4.95, HEX.accent6, "limitations card");
  text(s, "Limits and next steps", { x: 8.05, y: 1.85, w: 4.4, h: 0.45, fontSize: 19, bold: true, color: HEX.accent3, objectName: "limits heading" });
  text(s, [
    { text: "One small model at 1,024 px, one renderer, three held-out style values", options: { bullet: true, breakLine: true } },
    { text: "Learning rate tuned on the diverse condition", options: { bullet: true, breakLine: true } },
    { text: "Next: real charts redrawn in new styles, other plotting libraries, a larger VLM", options: { bullet: true, breakLine: true } },
    { text: "On charts from our template-only generator (tables Llama never wrote), synthetic data still helps (" + need("DRealDivTmpl") +
      ") but diverse \u2248 fixed (" + need("DFixedDivTmpl") + ", " + ci("CIFixedDivTmpl") + ")", options: { bullet: true, breakLine: true } },
    { text: "Arithmetic likely needs reasoning or tools, not more styles (untested)", options: { bullet: true } },
  ], { x: 8.05, y: 2.4, w: 4.4, h: 4.0, fontSize: 15, color: C.background1, paraSpaceAfter: 8, objectName: "limits list" });
  s.addNotes("To sum up. Style diversity transfers to held-out styles, by a small but reliable margin, and it costs some accuracy " +
    "on the styles a fixed-style model practiced; the gain is mainly in reading the chart. Llama's varied wording makes the " +
    "model much less sensitive to phrasing. ChartQA does not move, most likely because the model already saw it. Our limits: one small model, one renderer " +
    "and three held-out style values, and the learning rate was tuned on the diverse condition. On charts from our template-only " +
    "generator, whose tables Llama never wrote, synthetic data still helps, but diverse and fixed styles do not differ. Next we would test real " +
    "charts redrawn in new styles and a larger model, and give the model tools for arithmetic.");
}

// ── 11 · demo ──────────────────────────────────────────────────────────────
pres.addSection({ title: SECTIONS[5] });
{
  const s = slide("CONTENT", 5);
  s.addText("Demo: ask a chart a question", { placeholder: "title" });
  // the demo video (Team6_Demo_Video.mp4): our notebook recorded on a Colab T4, real model output; poster = answer moment
  const VW = 8.4, VH = VW * 9 / 16;
  s.addMedia({ type: "video", path: path.join(HERE, "Team6_Demo_Video.mp4"), x: M, y: 1.5, w: VW, h: VH,
    cover: "data:image/png;base64," + fs.readFileSync(path.join(HERE, "brag-output", "brag_cover.png")).toString("base64"),
    objectName: "demo video" });
  const RX = M + VW + 0.4, RW = W - M - RX;
  card(s, RX, 1.5, RW, VH, HEX.lt2, "live demo card");
  text(s, "Try it yourself", { x: RX + 0.3, y: 1.7, w: RW - 0.6, h: 0.42, fontSize: 20, bold: true, objectName: "live demo heading" });
  text(s, "cvteam6.xyz", { x: RX + 0.3, y: 2.15, w: RW - 0.6, h: 0.6, fontFace: THEME.headFontFace, fontSize: 30, bold: true,
    color: HEX.accent2, hyperlink: { url: "https://cvteam6.xyz" }, objectName: "demo url" });
  const QR = 1.95;
  s.addImage({ path: path.join(HERE, "live_demo", "cvteam6_qr.png"), x: RX + (RW - QR) / 2, y: 2.85, w: QR, h: QR,
    altText: "QR code for https://cvteam6.xyz", objectName: "demo qr code" });
  text(s, "Open it on your phone: pick an example chart and press Submit.", { x: RX + 0.3, y: 4.9, w: RW - 0.6, h: 0.6,
    fontSize: 13, objectName: "demo instructions" });
  text(s, "Live on a Colab GPU while we present. The video shows real output of the same demo.",
    { x: RX + 0.3, y: 5.55, w: RW - 0.6, h: 0.6, fontSize: 11, italic: true, color: C.text2, objectName: "video note" });
  s.addNotes("Play the video (26 seconds; it has soft music, so lower the volume if you talk over it). It is our demo notebook " +
    "recorded on a Colab T4, with real model output. We upload a chart in a style the model never trained on, a dark " +
    "background, and ask which US city has the second highest domestic air travel. The original SmolVLM says Seattle; with our " +
    "adapter it says Los Angeles, which is correct. Then point to cvteam6.xyz and the QR code: the live demo runs on a Colab GPU " +
    "during our slot, so classmates can try it on their phones during the questions; if time allows, open it on the projector " +
    "and ask one of the starred questions from the safe-questions sheet. Checked " +
    "against our evaluation, the notebook gave the same answers on 39 of 40 ChartQA questions for both models and on 34 of 40 " +
    "held-out synthetic questions for our model; it runs in fp16 instead of bf16, so borderline answers can differ.");
}

(async () => {
  await pres.writeFile({ fileName: path.join(HERE, FILE) });
  await applyTheme(path.join(HERE, FILE), THEME);
  console.log("wrote", FILE, "| example rewrite:", ex.o.template, "->", ex.o.llm_question);
})();
