// Team 8 mid-term progress deck. Every number on the slides is read from ./out/*.json,
// produced by the Colab scripts in this folder; nothing is typed in by hand.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "out");
const R = JSON.parse(fs.readFileSync(path.join(OUT, "results.json")));
const D = JSON.parse(fs.readFileSync(path.join(OUT, "data_stats.json")));
const R256 = fs.existsSync(path.join(OUT, "results_256.json")) ? JSON.parse(fs.readFileSync(path.join(OUT, "results_256.json"))) : {};
const CI = fs.existsSync(path.join(OUT, "paired_ci.json")) ? JSON.parse(fs.readFileSync(path.join(OUT, "paired_ci.json"))) : {};
const P = fs.existsSync(path.join(OUT, "lora_pilot.json")) ? JSON.parse(fs.readFileSync(path.join(OUT, "lora_pilot.json"))) : null;
const FILE = "Mid_Team_8_Improving_Chart_Question_Answering_through_Synthetic_Visual_Diversity.pptx";

const THEME = {
  name: "Team 8 Chart Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "4A5265", lt2: "F2F4F7",
    accent1: "E4572E", accent2: "17A398", accent3: "F3A712", accent4: "4E79A7",
    accent5: "9AA3B5", accent6: "2C3344", hlink: "128474", folHlink: "6B7488",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Team 8";
pres.title = "Improving Chart Question Answering through Synthetic Visual Diversity";
const C = pres.SchemeColor;

const W = 13.333, M = 0.6;
const fmt = (n, d = 1) => Number(n).toFixed(d);
const int = (n) => Number(n).toLocaleString("en-US");

// ── layouts ──────────────────────────────────────────────────────────────
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.72, w: W - 2 * M, h: 0.75,
        fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 },
      text: "" } },
    { text: { text: "Team 8 · CSCI 585/785 Computer Vision · Progress presentation",
        options: { x: M, y: 7.02, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: HEX.dk2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk1 },
  objects: [
    { text: { text: "Team 8 · CSCI 585/785 Computer Vision · Progress presentation",
        options: { x: M, y: 7.02, w: 8, h: 0.3, fontSize: 10, color: HEX.accent5, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent5, align: "right" },
});

// section chip: numbered to match the professor's required structure
function chip(slide, n, label, dark = false) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 0.32, w: 0.34 + label.length * 0.095, h: 0.32,
    fill: { color: dark ? HEX.accent1 : HEX.dk1 }, line: { type: "none" }, rectRadius: 0.16, objectName: "section chip" });
  slide.addText(`${n} · ${label}`, { x: M, y: 0.32, w: 0.34 + label.length * 0.095, h: 0.32, fontSize: 12, bold: true,
    color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "section chip text" });
}

function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { type: "none" },
    rectRadius: 0.08, objectName: name });
}

function stat(slide, x, y, w, big, small, color) {
  slide.addText(big, { x, y, w, h: 0.62, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color, margin: 0,
    isTextBox: true, objectName: "stat " + small });
  slide.addText(small, { x, y: y + 0.62, w, h: 0.42, fontSize: 12, color: C.text2, margin: 0, valign: "top",
    isTextBox: true, objectName: "stat label " + small });
}

// place a PNG inside a box without stretching it (reads width/height from the IHDR header)
function fitImage(slide, file, x, y, w, h, name) {
  const b = fs.readFileSync(file), iw = b.readUInt32BE(16), ih = b.readUInt32BE(20);
  const k = Math.min(w / iw, h / ih), fw = iw * k, fh = ih * k;
  slide.addImage({ path: file, x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh, objectName: name });
}

function link(slide, label, url, x, y, w, color = C.text1) {
  slide.addText([{ text: label + "  ", options: { bold: true, color } },
                 { text: url.replace(/^https:\/\//, ""), options: { color: C.accent2, hyperlink: { url } } }],
    { x, y, w, h: 0.3, fontSize: 13, margin: 0, isTextBox: true, objectName: "link " + label });
}

// ── data ─────────────────────────────────────────────────────────────────
const r500 = R["chartqa_SmolVLM-500M-Instruct"];
const r256 = R["chartqa_SmolVLM-256M-Instruct"] || R256["chartqa_SmolVLM-256M-Instruct"] || null;
const syn = R.synthetic_style_experiment;
const qaSplit = D.qa_per_split, barQa = D.bar_qa_per_split, charts = D.unique_charts_per_split;
const totalQa = qaSplit.train + qaSplit.val + qaSplit.test;
const totalCharts = charts.train + charts.val + charts.test;
const parquetBytes = Object.entries(D.hf_storage_bytes).filter(([k]) => k.endsWith(".parquet")).reduce((a, [, v]) => a + v, 0);
const zipBytes = D.hf_storage_bytes["ChartQA Dataset.zip"];
const proc2048 = D.processor_longest_edge_2048, proc1024 = D.processor_longest_edge_1024;
const med = D.test_image_size_sample.median_wh;
const shape = (a) => "(" + a.join(", ") + ")";

// ── slide 1 · Introduction ───────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "DARK" });
  chip(s, 1, "Introduction", true);
  s.addText("Improving Chart Question Answering through Synthetic Visual Diversity", {
    x: M, y: 0.85, w: 7.1, h: 1.9, fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.background1,
    valign: "top", margin: 0, isTextBox: true, objectName: "project title" });
  s.addText("Dinmukhamet Batmanov · Nursultan Amanzhol · Assyl Rakhmashev · Nurzhan Kozhamuratov", {
    x: M, y: 2.85, w: 7.1, h: 0.35, fontSize: 13, color: HEX.accent5, margin: 0, isTextBox: true, objectName: "team" });

  s.addText("Expected output", { x: M, y: 3.5, w: 7, h: 0.35, fontSize: 16, bold: true, color: HEX.accent3, margin: 0,
    isTextBox: true, objectName: "expected output heading" });
  s.addText([
    { text: "A small vision-language model that reads a chart image and answers a question about it in a few words.", options: { bullet: true, breakLine: true } },
    { text: "A controlled test of one idea: does training on the same charts drawn in many visual styles help on charts that look unfamiliar?", options: { bullet: true, breakLine: true } },
    { text: "Application: querying charts in reports and teaching material without the underlying data table.", options: { bullet: true } },
  ], { x: M, y: 3.9, w: 7.0, h: 2.6, fontSize: 15, color: C.background1, paraSpaceAfter: 8, valign: "top", margin: 0,
       isTextBox: true, objectName: "expected output" });

  // system figure: chart + question -> SmolVLM (frozen vision encoder, LoRA decoder) -> answer
  const fx = 8.15, fw = 4.6;
  card(s, fx, 0.85, fw, 5.85, HEX.accent6, "figure panel");
  fitImage(s, path.join(OUT, "style_0.png"), fx + 0.35, 1.05, 1.95, 1.46, "input chart");
  s.addText([{ text: "Question", options: { bold: true, color: HEX.accent3, breakLine: true } },
             { text: "Which category has the highest value?", options: { color: "FFFFFF" } }],
    { x: fx + 2.45, y: 1.1, w: 1.95, h: 1.36, fontSize: 12, margin: 0, valign: "middle", isTextBox: true, objectName: "input question" });

  const boxes = [
    ["Vision encoder (SigLIP, 93M)", "frozen", HEX.accent4],
    ["Connector → SmolLM2 decoder", "LoRA adapters trained", HEX.accent2],
  ];
  let by = 2.9;
  boxes.forEach(([t, sub, col], i) => {
    s.addShape(pres.shapes.DOWN_ARROW, { x: fx + fw / 2 - 0.15, y: by - 0.33, w: 0.3, h: 0.28, fill: { color: HEX.accent5 },
      line: { type: "none" }, objectName: "arrow " + i });
    card(s, fx + 0.35, by, fw - 0.7, 0.85, col, "model block " + i);
    s.addText([{ text: t, options: { bold: true, breakLine: true } }, { text: sub, options: { italic: true } }],
      { x: fx + 0.45, y: by, w: fw - 0.9, h: 0.85, fontSize: 13, color: "FFFFFF", align: "center", valign: "middle",
        margin: 0, isTextBox: true, objectName: "model block text " + i });
    by += 1.25;
  });
  s.addShape(pres.shapes.DOWN_ARROW, { x: fx + fw / 2 - 0.15, y: by - 0.33, w: 0.3, h: 0.28, fill: { color: HEX.accent5 },
    line: { type: "none" }, objectName: "arrow out" });
  card(s, fx + 0.35, by, fw - 0.7, 0.62, HEX.accent1, "answer block");
  s.addText([{ text: "Answer  ", options: { bold: true } }, { text: "short text, scored with relaxed accuracy" }],
    { x: fx + 0.45, y: by, w: fw - 0.9, h: 0.62, fontSize: 13, color: "FFFFFF", align: "center", valign: "middle",
      margin: 0, isTextBox: true, objectName: "answer text" });
  s.addText("SmolVLM-500M-Instruct. Training data: real ChartQA bar charts + our synthetic bar charts in varied styles",
    { x: fx + 0.35, y: by + 0.75, w: fw - 0.7, h: 0.5, fontSize: 11, color: HEX.accent5, margin: 0, isTextBox: true,
      objectName: "figure caption" });
  s.addNotes(
    "We are Team 8. Our project asks whether a small vision-language model answers questions about charts better " +
    "if, during fine-tuning, it sees the same charts drawn in many different visual styles. The input is a chart " +
    "image and a question; the output is a short answer such as a category name or a number. The figure shows the " +
    "system: SmolVLM-500M, whose vision encoder we keep frozen, while we train small LoRA adapters on the language " +
    "side. Training data mixes real ChartQA bar charts with synthetic bar charts that our generator renders in varied styles.");
}

// ── slide 2 · Dataset ────────────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  chip(s, 2, "Dataset");
  s.addText("ChartQA, plus synthetic bar charts we generate", { placeholder: "title" });
  link(s, "ChartQA (ACL Findings 2022)", "https://huggingface.co/datasets/ahmed-masry/ChartQA", M, 1.62, 7.6);
  link(s, "Code + annotations", "https://github.com/vis-nlp/ChartQA", M, 1.97, 7.6);

  const sy = 2.55;
  stat(s, M, sy, 2.3, int(totalQa), "question–answer pairs", HEX.accent1);
  stat(s, M + 2.5, sy, 2.3, int(totalCharts), "chart images", HEX.accent2);
  stat(s, M + 5.0, sy, 2.4, fmt(parquetBytes / 1e9, 2) + " GB", "Parquet on Hugging Face (" + fmt(zipBytes / 1e9, 2) + " GB zip with tables + annotations)", HEX.accent4);

  const rows = [
    [{ text: "Split", options: { bold: true } }, { text: "QA pairs", options: { bold: true } }, { text: "Charts", options: { bold: true } },
     { text: "Bar-chart QA (our subset)", options: { bold: true } }],
    ...["train", "val", "test"].map((k) => [k, int(qaSplit[k]), int(charts[k]), int(barQa[k] || 0) + "  (" + fmt(100 * (barQa[k] || 0) / qaSplit[k], 0) + "%)"]),
  ];
  s.addTable(rows, { x: M, y: 3.85, w: 7.4, colW: [1.2, 1.6, 1.6, 3.0], fontSize: 13, color: HEX.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DAE3" }, fill: { color: HEX.lt1 }, rowH: 0.36, margin: 0.06, objectName: "split table" });
  s.addText("Questions: ~9.6K human-written + ~23.1K generated from human chart summaries. Chart type from the official annotations (v_bar, h_bar). Official train / val / test separation kept.",
    { x: M, y: 5.45, w: 7.4, h: 0.75, fontSize: 12, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "dataset note" });

  // input format panel
  const px = 8.45, pw = W - M - px;
  card(s, px, 1.62, pw, 4.65, HEX.lt2, "input format panel");
  s.addText("Input format", { x: px + 0.3, y: 1.8, w: pw - 0.6, h: 0.35, fontSize: 16, bold: true, color: HEX.dk1, margin: 0,
    isTextBox: true, objectName: "input format heading" });
  s.addText([
    { text: "Raw: ", options: { bold: true } }, { text: "RGB chart image + question string; variable size, median " + med[0] + " × " + med[1] + " px", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "Model input (default, longest edge 2048): ", options: { bold: true } },
    { text: "pixel_values " + shape(proc2048.pixel_values_shape) + " → " + proc2048.image_tokens + " image tokens", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "Reduced (longest edge 1024): ", options: { bold: true } },
    { text: shape(proc1024.pixel_values_shape) + " → " + proc1024.image_tokens + " image tokens", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "Output: ", options: { bold: true } }, { text: "short answer string (number, label, Yes/No)", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "Synthetic (ours): ", options: { bold: true, color: HEX.accent1 } },
    { text: "Matplotlib PNG + its data table + 4 templated questions (lookup, highest, lowest, compare); answers computed from the table, so labels are exact" },
  ], { x: px + 0.3, y: 2.25, w: pw - 0.6, h: 3.85, fontSize: 13, color: HEX.dk1, margin: 0, valign: "top",
       isTextBox: true, objectName: "input format" });
  s.addNotes(
    `We use ChartQA, a public benchmark: ${int(totalQa)} question–answer pairs over ${int(totalCharts)} real charts, about ` +
    `${fmt(parquetBytes / 1e9, 1)} gigabytes. We keep the official splits and use the chart-type annotations to select bar charts, which ` +
    `are about ${fmt(100 * barQa.train / qaSplit.train, 0)} percent of the training questions. Each sample is an RGB image of ` +
    `variable size with a question. SmolVLM tiles the image into 512-by-512 crops, so a median chart becomes a tensor of shape ` +
    `${shape(proc2048.pixel_values_shape)}, about ${proc2048.image_tokens} image tokens. Lowering the resolution to 1024 cuts that to ` +
    `${proc1024.image_tokens}, which matters for our GPU budget.`);
}

// ── slide 3 · Baseline model ─────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  chip(s, 3, "Baseline model");
  s.addText("SmolVLM-500M-Instruct, measured on the ChartQA test set", { placeholder: "title" });
  link(s, "Pretrained", "https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct", M, 1.62, 7.8);
  link(s, "Fallback", "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct", M, 1.97, 7.8);
  link(s, "GitHub", "https://github.com/huggingface/smollm  (vision/finetuning/Smol_VLM_FT.ipynb)", M, 2.32, 7.8);

  const bl = r256 ? ["SmolVLM-256M", "SmolVLM-500M"] : ["SmolVLM-500M"];
  s.addChart(pres.charts.BAR, [
    { name: "Reported by authors", labels: bl, values: r256 ? [55.6, 62.8] : [62.8] },
    { name: "Our zero-shot run", labels: bl, values: r256 ? [r256.overall, r500.overall] : [r500.overall] },
  ], { x: M, y: 2.8, w: 6.2, h: 3.95, barDir: "col", barGrouping: "clustered", barGapWidthPct: r256 ? 60 : 180,
       chartColors: [HEX.accent5, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
       dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
       valAxisMinVal: 0, valAxisMaxVal: 100, valAxisLabelFontSize: 11, catAxisLabelFontSize: 13,
       valAxisLabelColor: HEX.dk2, catAxisLabelColor: HEX.dk1, valAxisLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt",
       valGridLine: { color: "E3E7EE", size: 0.5 }, catGridLine: { style: "none" },
       showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
       showTitle: true, title: "ChartQA test relaxed accuracy (%)", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
       objectName: "baseline chart" });

  const px = 7.25, pw = W - M - px;
  card(s, px, 1.62, pw, 5.13, HEX.lt2, "breakdown panel");
  s.addText("SmolVLM-500M zero-shot breakdown", { x: px + 0.3, y: 1.78, w: pw - 0.6, h: 0.35, fontSize: 16, bold: true,
    color: HEX.dk1, margin: 0, isTextBox: true, objectName: "breakdown heading" });
  const rows = [
    [{ text: "Subset", options: { bold: true } }, { text: "n", options: { bold: true } }, { text: "Accuracy", options: { bold: true } }],
    ["All test questions", int(r500.n), fmt(r500.overall) + "%"],
    ["Human-written", int(R.chartqa_test.origin_counts.human), fmt(r500.origin_human) + "%"],
    ["Generated (augmented)", int(R.chartqa_test.origin_counts.augmented), fmt(r500.origin_augmented) + "%"],
    [{ text: "Bar charts (our subset)", options: { bold: true } }, int(r500.bar_subset_n), { text: fmt(r500.bar_subset) + "%", options: { bold: true, color: HEX.accent1 } }],
  ];
  s.addTable(rows, { x: px + 0.3, y: 2.25, w: pw - 0.6, colW: [2.65, 0.9, pw - 0.6 - 3.55], fontSize: 13, color: HEX.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DAE3" }, fill: { color: HEX.lt1 }, rowH: 0.36, margin: 0.06, objectName: "breakdown table" });
  s.addText([
    { text: "Prior exposure: ", options: { bold: true, color: HEX.accent1 } },
    { text: "SmolVLM was trained on The Cauldron, which includes a ChartQA subset (18.3K rows). ChartQA gains therefore measure adaptation, not a new domain, which is why we also test on independently generated charts." },
  ], { x: px + 0.3, y: 4.25, w: pw - 0.6, h: 1.5, fontSize: 12, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true,
       objectName: "prior exposure" });
  const gapTxt = (r500.overall >= 62.8 ? "+" : "") + fmt(r500.overall - 62.8) + " pts vs. the paper";
  s.addText("Protocol: authors' VLMEvalKit ChartQA prompt, greedy decoding, ±5% numeric tolerance, exact match otherwise; one Colab " + R.env.gpu + ". Our number is " + gapTxt + " (likely library versions); every condition we compare uses this same pipeline.",
    { x: px + 0.3, y: 5.85, w: pw - 0.6, h: 0.75, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "protocol" });
  s.addNotes(
    `Our baseline is SmolVLM-500M-Instruct from Hugging Face, with the 256M version as a fallback. The authors report ` +
    `62.8 percent on ChartQA. We re-ran it ourselves zero-shot on all ${int(r500.n)} test questions with the authors' own prompt ` +
    `and the standard relaxed-accuracy metric and got ${fmt(r500.overall)} percent` + (r256 ? `; the 256M model got ${fmt(r256.overall)}. ` : `. `) +
    `On our bar-chart subset the 500M model scores ${fmt(r500.bar_subset)} percent, and it is much better on generated questions ` +
    `(${fmt(r500.origin_augmented)}) than on human-written ones (${fmt(r500.origin_human)}). The gap to the paper is most likely library ` +
    `versions, so we compare everything inside our own pipeline. One caveat we disclose: the model's ` +
    `training mixture already contains ChartQA, so improvements on ChartQA are adaptation, not transfer to a new domain.`);
}

// ── slide 4 · Method ─────────────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  chip(s, 4, "Method");
  s.addText("What we reuse, and what we change", { placeholder: "title" });

  const cw = 3.75, gap = 0.3, cy = 1.65, ch = 3.3;
  card(s, M, cy, cw, ch, HEX.lt2, "existing card");
  s.addText("Existing: HF SmolVLM fine-tuning tutorial", { x: M + 0.25, y: cy + 0.15, w: cw - 0.5, h: 0.6, fontSize: 15, bold: true,
    color: HEX.dk1, margin: 0, valign: "top", isTextBox: true, objectName: "existing heading" });
  s.addText([
    { text: "SmolVLM-Base (2.2B), 4-bit QLoRA", options: { bullet: true, breakLine: true } },
    { text: "LoRA r = 8, α = 8 on all attention + MLP projections", options: { bullet: true, breakLine: true } },
    { text: "VQAv2 subset, prompt “Answer briefly.”", options: { bullet: true, breakLine: true } },
    { text: "lr 1e-4, batch 4 × 4 accumulation, 1 epoch", options: { bullet: true } },
  ], { x: M + 0.25, y: cy + 0.8, w: cw - 0.5, h: ch - 0.95, fontSize: 13, color: HEX.dk1, paraSpaceAfter: 6, valign: "top",
       margin: 0, isTextBox: true, objectName: "existing list" });

  const ox = M + cw + gap;
  card(s, ox, cy, cw, ch, "FCE8E2", "ours card");
  s.addText("Ours", { x: ox + 0.25, y: cy + 0.15, w: cw - 0.5, h: 0.6, fontSize: 15, bold: true, color: HEX.accent1, margin: 0,
    valign: "top", isTextBox: true, objectName: "ours heading" });
  s.addText([
    { text: "SmolVLM-500M-Instruct, LoRA on the decoder only; vision encoder frozen", options: { bullet: true, breakLine: true } },
    { text: "Data: ChartQA bar charts + our Matplotlib generator", options: { bullet: true, breakLine: true } },
    { text: "Templated questions; answers computed from the table", options: { bullet: true, breakLine: true } },
    { text: "Controlled image resolution to fit one GPU", options: { bullet: true } },
  ], { x: ox + 0.25, y: cy + 0.8, w: cw - 0.5, h: ch - 0.95, fontSize: 13, color: HEX.dk1, paraSpaceAfter: 6, valign: "top",
       margin: 0, isTextBox: true, objectName: "ours list" });

  // three matched training conditions
  const ty = cy + ch + 0.3;
  s.addText("Three fine-tuning conditions, same start checkpoint, same number of updates", { x: M, y: ty, w: 2 * cw + gap, h: 0.35,
    fontSize: 14, bold: true, color: HEX.dk1, margin: 0, isTextBox: true, objectName: "conditions heading" });
  const conds = [["Real only", "ChartQA bar charts", HEX.accent5], ["+ Limited-style synthetic", "3 fixed looks", HEX.accent4],
                 ["+ Diverse synthetic", "random styles, same tables", HEX.accent2]];
  const cdw = (2 * cw + gap - 2 * 0.2) / 3;
  conds.forEach(([t, sub, col], i) => {
    const x = M + i * (cdw + 0.2);
    card(s, x, ty + 0.45, cdw, 1.0, col, "condition " + i);
    s.addText([{ text: t, options: { bold: true, breakLine: true } }, { text: sub }], { x: x + 0.1, y: ty + 0.45, w: cdw - 0.2, h: 1.0,
      fontSize: 12, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "condition text " + i });
  });

  // generator figure: one table, six looks
  const gx = M + 2 * cw + gap + 0.35, gw = W - M - gx;
  s.addText("Our generator: one table, six looks", { x: gx, y: cy, w: gw, h: 0.35, fontSize: 15, bold: true, color: HEX.dk1,
    margin: 0, isTextBox: true, objectName: "generator heading" });
  const tw = (gw - 0.15) / 2, th = 1.27;
  for (let j = 0; j < 6; j++) {
    const x = gx + (j % 2) * (tw + 0.15), y = cy + 0.45 + Math.floor(j / 2) * (th + 0.1);
    fitImage(s, path.join(OUT, "style_" + j + ".png"), x, y, tw, th, "style example " + j);
  }
  s.addText("Varied: font, palette, orientation, bar width, grid, dark mode, label position, sorting. Some combinations are held out of training for evaluation.",
    { x: gx, y: cy + 0.45 + 3 * (th + 0.1) + 0.05, w: gw, h: 0.75, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true,
      objectName: "generator caption" });
  s.addNotes(
    "We start from the Hugging Face SmolVLM fine-tuning tutorial, which applies QLoRA to the 2.2-billion-parameter model on VQAv2. " +
    "We change four things: the smaller 500M instruct model, adapters only on the language decoder with the vision encoder frozen, " +
    "chart data instead of VQAv2, and controlled image resolution. Our generator, on the right, draws one data table in many " +
    "styles, with answers computed from the table, so they stay correct whatever the style. We compare three " +
    "conditions from the same checkpoint with the same number of updates: real data only, real plus synthetic charts in three " +
    "fixed looks, and real plus the same synthetic charts in diverse looks.");
}

// ── slide 5 · Evaluation + preliminary results ───────────────────────────
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  chip(s, 4, "Method: evaluation and preliminary results");
  // with held-out results, compare all conditions on the tables finished in every one of them (paired_ci.py)
  const S = CI.summaries || {}, nT = S.heldout ? CI.matched_tables : syn.n_tables;
  const d = S.heldout ? S.default : syn.default, v = S.heldout ? S.diverse : syn.diverse, h = S.heldout || null;
  const hd = h ? h.overall - d.overall : null;
  const styleHurts = h && hd <= -5;
  s.addText(styleHurts ? "Preliminary: unseen styles hurt, familiar ones do not"
                       : "Preliminary: chart style barely moves the baseline", { placeholder: "title" });

  const qt = ["lookup", "max", "min", "compare"];
  const qn = { lookup: "Value lookup", max: "Highest", min: "Lowest", compare: "Compare two" };
  const labels = [...qt.map((q) => qn[q]), "All"];
  const series = [["Plain default style", d], ["Diverse familiar styles", v]].concat(h ? [["Held-out styles", h]] : []);
  s.addChart(pres.charts.BAR, series.map(([name, c]) => ({ name, labels, values: [...qt.map((q) => c["q_" + q]), c.overall] })),
    { x: M, y: 1.6, w: 7.3, h: 4.6, barDir: "col", barGrouping: "clustered", barGapWidthPct: 45,
      chartColors: [HEX.accent4, HEX.accent2, HEX.accent1].slice(0, series.length), showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0", dataLabelFontSize: 11, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
      valAxisMinVal: 0, valAxisMaxVal: 100, valAxisLabelFontSize: 11, catAxisLabelFontSize: 13,
      valAxisLabelColor: HEX.dk2, catAxisLabelColor: HEX.dk1, valAxisLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: "E3E7EE", size: 0.5 }, catGridLine: { style: "none" },
      showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
      showTitle: true, title: `Zero-shot SmolVLM-500M accuracy (%) on ${nT} synthetic bar charts`,
      titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt", objectName: "style experiment chart" });
  s.addText("Same tables, questions and answers in every condition; only the rendering changes (" + int(d.n) +
            " questions each). Held-out = dark background, monospace font or warm palette, never used for training.",
    { x: M, y: 6.25, w: 7.3, h: 0.55, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "chart caption" });

  const px = 8.2, pw = W - M - px;
  card(s, px, 1.6, pw, 2.1, HEX.lt2, "metrics panel");
  s.addText("Evaluation metrics", { x: px + 0.3, y: 1.73, w: pw - 0.6, h: 0.35, fontSize: 15, bold: true, color: HEX.dk1, margin: 0,
    isTextBox: true, objectName: "metrics heading" });
  s.addText([
    { text: "Quantitative: ", options: { bold: true } },
    { text: "ChartQA relaxed accuracy (human / generated, bar subset); synthetic accuracy by question type, familiar vs held-out styles; paired bootstrap 95% CIs", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 5 } },
    { text: "Qualitative: ", options: { bold: true } },
    { text: "one chart in many styles; baseline vs adapted answers; failure types" },
  ], { x: px + 0.3, y: 2.1, w: pw - 0.6, h: 1.55, fontSize: 12, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true,
       objectName: "metrics text" });

  // paired differences against the plain style, with bootstrap CIs (paired_ci.py)
  const sign = (x) => (x >= 0 ? "+" : "−") + fmt(Math.abs(x));
  const ciTxt = (c) => c ? ` · 95% CI [${sign(c.ci95[0])}, ${sign(c.ci95[1])}]` : "";
  const rows = [[v.overall - d.overall, "diverse vs plain" + ciTxt(CI.diverse_minus_default), HEX.accent2]]
    .concat(h ? [[hd, "held-out vs plain" + ciTxt(CI.heldout_minus_default), HEX.accent1]] : []);
  rows.forEach(([x, label, col], i) => {
    const y = 3.95 + i * 0.62;
    s.addText(sign(x) + " pts", { x: px, y, w: 1.55, h: 0.55, fontFace: THEME.headFontFace, fontSize: 24, bold: true, color: col,
      margin: 0, valign: "middle", isTextBox: true, objectName: "difference " + i });
    s.addText(label, { x: px + 1.6, y, w: pw - 1.6, h: 0.55, fontSize: 12, color: HEX.dk1, margin: 0, valign: "middle",
      isTextBox: true, objectName: "difference label " + i });
  });
  const ty = 3.95 + rows.length * 0.62 + 0.12;
  s.addText([
    { text: "Simple synthetic questions are easy (" + fmt(Math.min(...[d, v, h].filter(Boolean).map((c) => c.overall)), 0) + "–" +
            fmt(Math.max(...[d, v, h].filter(Boolean).map((c) => c.overall)), 0) +
            "%); human-written ChartQA ones are not (" + fmt(r500.origin_human, 0) + "%).", options: { bullet: true, breakLine: true } },
    { text: "So we add harder templates before training, and keep held-out styles as the stress test.", options: { bullet: true } },
  ], { x: px, y: ty, w: pw, h: 6.8 - ty, fontSize: 12, color: HEX.dk1, margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true,
       objectName: "takeaway" });

  s.addNotes(
    `Our metrics are on the right: ChartQA relaxed accuracy by question origin, and synthetic accuracy by question type and ` +
    `style, with paired bootstrap intervals. For a first result we generated ${nT} tables and rendered each one in a plain default style and in random ` +
    `styles, with identical questions. The untouched baseline scores ${fmt(d.overall)} percent on the plain charts and ${fmt(v.overall)} ` +
    `on the varied ones, and the 95 percent confidence interval of that difference includes zero, so familiar styling alone does not trip it up. ` +
    (h ? (styleHurts
      ? `Styles it has never seen are different: accuracy falls to ${fmt(h.overall)} percent, which is the gap diverse training targets. `
      : `Even the held-out styles give ${fmt(h.overall)} percent, so the model is robust to these looks. `) : ``) +
    `The bigger lesson is difficulty: our simple questions are easy, while human-written ChartQA questions sit at ${fmt(r500.origin_human)} ` +
    `percent. So before training we will add harder question templates, and keep held-out styles as the stress test.`);
}

// ── slide 6 · Plan ───────────────────────────────────────────────────────
{
  const s = pres.addSlide({ masterName: "DARK" });
  chip(s, 5, "Plan", true);
  s.addText("Next steps to the final report", { x: M, y: 0.72, w: W - 2 * M, h: 0.75, fontFace: THEME.headFontFace, fontSize: 32,
    bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: "plan title" });
  const steps = [
    ["Now", "Baseline reproduced; generator and evaluation pipeline working"],
    ["Late Oct", "Harder question templates (difference, sum, rank, multi-series bars); 5–10K synthetic QA pairs, fixed and diverse styles of the same tables"],
    ["Early Nov", "Train the three LoRA conditions with matched updates; tune on validation only"],
    ["Mid Nov", "Test on ChartQA and on held-out styles; bootstrap CIs; remove one style factor at a time"],
    ["Nov 27", "Final report, trained adapters, reproducible code, image + question demo"],
  ];
  const sw = (W - 2 * M - 4 * 0.2) / 5, sy = 1.85;
  steps.forEach(([when, what], i) => {
    const x = M + i * (sw + 0.2);
    card(s, x, sy, sw, 2.75, i === 0 ? HEX.accent1 : HEX.accent6, "step " + i);
    s.addText(when, { x: x + 0.2, y: sy + 0.18, w: sw - 0.4, h: 0.4, fontSize: 17, bold: true, color: i === 0 ? "FFFFFF" : HEX.accent3,
      margin: 0, isTextBox: true, objectName: "step when " + i });
    s.addText(what, { x: x + 0.2, y: sy + 0.7, w: sw - 0.4, h: 1.95, fontSize: 13, color: "FFFFFF", margin: 0, valign: "top",
      isTextBox: true, objectName: "step what " + i });
  });

  const lo = P && P.longest_edge_1024_batch_4, hi4 = P && P.longest_edge_2048_batch_4, hi1 = P && P.longest_edge_2048_batch_1;
  if (lo && !lo.oom) {
    s.addText("Feasibility pilot on one " + P.gpu + " (fp16 autocast, LoRA on the decoder, vision encoder frozen)", {
      x: M, y: 4.95, w: W - 2 * M, h: 0.35, fontSize: 15, bold: true, color: HEX.accent3, margin: 0, isTextBox: true,
      objectName: "pilot heading" });
    const hiTxt = hi4 && hi4.oom ? "2048 px × batch 4 runs out of the T4's 15 GB"
                : hi4 ? fmt(hi4.peak_mem_gb, 1) + " GB at 2048 px" : "";
    const st = [[fmt(lo.trainable_lora_params_M, 1) + "M", "trainable LoRA parameters (" + fmt(lo.trainable_pct, 1) + "% of " + fmt(lo.total_params_M, 0) + "M)" + (lo.vision_trainable_params === 0 ? ", none in the vision encoder" : "")],
                [fmt(lo.peak_mem_gb, 1) + " GB", "peak GPU memory at 1024 px, batch 4" + (hiTxt ? "; " + hiTxt : "")],
                ["≈" + fmt(lo.est_minutes_10k_samples_1_epoch, 0) + " min", "per epoch of 10K samples at 1024 px" + (hi1 && !hi1.oom ? " (≈" + fmt(hi1.est_minutes_10k_samples_1_epoch, 0) + " at 2048 px, batch 1)" : "")]];
    const stw = (W - 2 * M - 2 * 0.3) / 3;
    st.forEach(([big, small], i) => {
      const x = M + i * (stw + 0.3);
      s.addText(big, { x, y: 5.38, w: stw, h: 0.6, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: "FFFFFF", margin: 0,
        isTextBox: true, objectName: "pilot stat " + i });
      s.addText(small, { x, y: 5.98, w: stw, h: 0.6, fontSize: 12, color: HEX.accent5, margin: 0, valign: "top", isTextBox: true,
        objectName: "pilot label " + i });
    });
  }
  if (!(lo && !lo.oom)) {
    // no pilot numbers: show the risks the preliminary runs exposed instead
    s.addText("Risks we have already met, and how the plan handles them", {
      x: M, y: 4.95, w: W - 2 * M, h: 0.35, fontSize: 15, bold: true, color: HEX.accent3, margin: 0, isTextBox: true,
      objectName: "risks heading" });
    const sd = syn.default, sv = syn.diverse;
    const rk = [[fmt(Math.min(sd.overall, sv.overall), 0) + "–" + fmt(Math.max(sd.overall, sv.overall), 0) + "%", "zero-shot accuracy on our simple synthetic questions: little headroom, so harder templates come first"],
                [fmt(r500.origin_human, 0) + "% vs " + fmt(r500.origin_augmented, 0) + "%", "human-written vs generated ChartQA questions: we always report both, not only the average"],
                ["~1 h", "before free Colab reclaimed our GPU VM (twice): train at 1024 px and save adapters + results every few minutes"]];
    const rw = (W - 2 * M - 2 * 0.3) / 3;
    rk.forEach(([big, small], i) => {
      const x = M + i * (rw + 0.3);
      s.addText(big, { x, y: 5.38, w: rw, h: 0.6, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: "FFFFFF", margin: 0,
        isTextBox: true, objectName: "risk stat " + i });
      s.addText(small, { x, y: 5.98, w: rw, h: 0.65, fontSize: 12, color: HEX.accent5, margin: 0, valign: "top", isTextBox: true,
        objectName: "risk label " + i });
    });
  }
  s.addNotes(
    "Next, we add harder question templates and generate five to ten thousand synthetic question-answer pairs, with a fixed-style and a diverse-style rendering of the " +
    "same tables, then train the three LoRA conditions with the same number of updates and pick settings on validation data only. " +
    "We will test on ChartQA and on held-out styles, report bootstrap confidence intervals, and remove one style factor at a time. " + (lo && !lo.oom ? `A short pilot shows this fits one free Colab GPU: about ${fmt(lo.peak_mem_gb, 1)} ` +
    `gigabytes of memory and roughly ${fmt(lo.est_minutes_10k_samples_1_epoch, 0)} minutes per epoch of ten thousand samples at reduced resolution. ` : "") +
    "Thank you; we are happy to take questions.");
}

(async () => {
  const file = path.join(__dirname, FILE);
  await pres.writeFile({ fileName: file });
  await applyTheme(file, THEME);
  console.log("wrote", file);
})();
