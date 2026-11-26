# -*- coding: utf-8 -*-
"""Team 8 baseline + preliminary experiment, run on a Colab GPU.

1. Zero-shot SmolVLM-500M-Instruct (and the 256M fallback) on the ChartQA test set,
   using the authors' VLMEvalKit prompt and the standard relaxed-accuracy metric.
   Reported overall, by question origin (human / augmented) and on the bar-chart subset.
2. Preliminary style experiment with chartgen.py: the same tables and questions rendered
   in one plain style vs. randomly sampled diverse styles.

Outputs go to /content/out (results.json, predictions, figures).
"""
import io, json, os, re, subprocess, sys, time, zipfile
os.chdir("/content")
sys.path.insert(0, "/content")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "num2words"], check=False)

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLM

import chartgen

OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda"
BATCH = int(os.environ.get("BATCH", "8"))
print("torch %s | transformers %s | GPU %s" % (torch.__version__, transformers.__version__, torch.cuda.get_device_name(0)))

# ── the prompt the SmolVLM authors used for ChartQA (VLMEvalKit, vlmeval/vlm/smolvlm.py) ──
CHARTQA_PROMPT = (
    "<|im_start|>User:<image>For the question below, follow the following instructions:\n"
    "-The answer should contain as few words as possible.\n"
    "-Don’t paraphrase or reformat the text you see in the image.\n"
    "-Answer a binary question with Yes or No.\n"
    "-When asked to give a numerical value, provide a number like 2 instead of Two.\n"
    "-If the final answer has two or more items, provide it in the list format like [1, 2].\n"
    "-When asked to give a ratio, give out the decimal value like 0.25 instead of 1:4.\n"
    "-When asked to give a percentage, give out the whole value like 17 instead of decimal like 0.17%.\n"
    "-Don’t include any units in the answer.\n"
    "-Do not include any full stops at the end of the answer.\n"
    "-Try to include the full label from the graph when asked about an entity.\n"
    "Question: {q}<end_of_utterance>\nAssistant:"
)


# ── relaxed accuracy (Pix2Struct / VLMEvalKit implementation of the ChartQA metric) ──
def _to_float(text):
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def relaxed_correctness(target, prediction, max_relative_change=0.05):
    prediction = prediction.strip().rstrip(".").strip()
    target = target.strip()
    p, t = _to_float(prediction), _to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


def relaxed_synthetic(target, prediction):
    """Same rule, but '%' and thousands separators are ignored on both sides (our own labels)."""
    clean = lambda s: s.strip().rstrip(".").replace("%", "").replace(",", "").strip()
    return relaxed_correctness(clean(target), clean(prediction))


def load_model(model_id):
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = AutoVLM.from_pretrained(model_id, torch_dtype=torch.float16).to(DEV).eval()
    return proc, model


@torch.inference_mode()
def predict(proc, model, images, questions, desc):
    preds, t0 = [], time.time()
    for s in range(0, len(questions), BATCH):
        imgs = [[im if isinstance(im, Image.Image) else to_image(im)] for im in images[s:s + BATCH]]
        texts = [CHARTQA_PROMPT.format(q=q.strip()) for q in questions[s:s + BATCH]]
        batch = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(DEV)
        batch["pixel_values"] = batch["pixel_values"].to(torch.float16)
        out = model.generate(**batch, max_new_tokens=32, do_sample=False)
        dec = proc.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        preds += [d.strip() for d in dec]
        if (s // BATCH) % 5 == 0:
            print("  %s %d/%d  %.0fs" % (desc, len(preds), len(questions), time.time() - t0), flush=True)
    return preds, time.time() - t0


def to_image(cell):
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    return Image.open(io.BytesIO(raw)).convert("RGB")


RESULTS = os.path.join(OUT, os.environ.get("RESULTS", "results.json"))
results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
results["env"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                   "gpu": torch.cuda.get_device_name(0), "batch": BATCH}

SKIP_CHARTQA = bool(os.environ.get("SKIP_CHARTQA"))   # style experiment only (keeps RAM low)
if not SKIP_CHARTQA:
    # ── ChartQA test + chart-type annotations ──────────────────────────────────
    pq = hf_hub_download("ahmed-masry/ChartQA", "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(pq)
    LIMIT = int(os.environ.get("LIMIT", "0"))          # smoke-test on a random subset
    if LIMIT:
        df = df.sample(LIMIT, random_state=0).reset_index(drop=True)
    print("ChartQA test:", len(df), "| origin:", df["type"].value_counts().to_dict())

    zp = hf_hub_download("ahmed-masry/ChartQA", "ChartQA Dataset.zip", repo_type="dataset")
    chart_type = {}
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            if "/test/annotations/" in name.replace("\\", "/") and name.endswith(".json"):
                key = os.path.splitext(os.path.basename(name))[0]
                try:
                    chart_type[key] = json.loads(z.read(name)).get("type", "unknown")
                except Exception:
                    chart_type[key] = "unknown"
    df["chart_type"] = [chart_type.get(os.path.splitext(n)[0], "missing") for n in df["imgname"]]
    print("chart types:", df["chart_type"].value_counts().to_dict())
    images = list(df["image"])          # decoded per batch; all 2,500 decoded at once exhausts Colab RAM
    labels = df["label"].astype(str).tolist()
    questions = df["query"].astype(str).tolist()
    results["chartqa_test"] = {"n": len(df), "origin_counts": df["type"].value_counts().to_dict(),
                               "chart_type_counts": df["chart_type"].value_counts().to_dict()}


    def summarise(frame):
        bar = frame["chart_type"].isin(["v_bar", "h_bar"])
        s = {"overall": frame["correct"].mean(), "n": len(frame)}
        for origin, g in frame.groupby("type"):
            s["origin_" + origin] = g["correct"].mean()
        s["bar_subset"] = frame.loc[bar, "correct"].mean()
        s["bar_subset_n"] = int(bar.sum())
        for origin, g in frame[bar].groupby("type"):
            s["bar_" + origin] = g["correct"].mean()
        for ct, g in frame.groupby("chart_type"):
            s["type_" + ct] = g["correct"].mean()
        return {k: (round(float(v) * 100, 2) if isinstance(v, float) else v) for k, v in s.items()}


    for model_id in ["HuggingFaceTB/SmolVLM-%s-Instruct" % m for m in os.environ.get("MODELS", "500M,256M").split(",")]:
        proc, model = load_model(model_id)
        torch.cuda.reset_peak_memory_stats()
        preds, secs = predict(proc, model, images, questions, model_id.split("/")[-1])
        frame = df[["imgname", "query", "label", "type", "chart_type"]].copy()
        frame["pred"] = preds
        frame["correct"] = [relaxed_correctness(t, p) for t, p in zip(labels, preds)]
        tag = model_id.split("/")[-1]
        frame.to_csv(os.path.join(OUT, "chartqa_test_preds_%s.csv" % tag), index=False)
        results["chartqa_" + tag] = dict(summarise(frame), seconds=round(secs, 1),
                                         peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        print(tag, json.dumps(results["chartqa_" + tag]), flush=True)
        json.dump(results, open(RESULTS, "w"), indent=1)
        if "500M" in model_id:
            keep = (proc, model)
        else:
            del model
            torch.cuda.empty_cache()

else:
    keep = load_model("HuggingFaceTB/SmolVLM-500M-Instruct")

# ── preliminary style experiment on synthetic charts (500M) ────────────────
if os.environ.get("SKIP_SYN"):
    sys.exit(0)
proc, model = keep
N_TABLES = int(os.environ.get("N_TABLES", "150"))
syn = {}
for cond in os.environ.get("SYN_CONDS", "default,diverse").split(","):
    # same seed => same tables and questions in every condition; "heldout" = styles never used for training
    recs = chartgen.build_split(N_TABLES, seed=2026, out_dir="/content/syn_%s" % cond,
                                styles="default" if cond == "default" else "diverse", held_out=cond == "heldout")
    imgs = [Image.open(r["image"]).convert("RGB") for r in recs]
    done = os.path.join(OUT, "synthetic_%s_preds.csv" % cond)
    if os.path.exists(done):
        preds = pd.read_csv(done, keep_default_na=False, dtype=str)["pred"].tolist()
        assert len(preds) == len(recs)
    else:
        preds = []
        for c0 in range(0, len(recs), 80):   # checkpoint every 80 questions: free Colab VMs get reclaimed
            p, _ = predict(proc, model, imgs[c0:c0 + 80], [r["question"] for r in recs[c0:c0 + 80]], "synthetic-%s@%d" % (cond, c0))
            preds += p
            pd.DataFrame([dict(table_id=r["table_id"], qtype=r["qtype"], question=r["question"], answer=r["answer"], pred=q)
                          for r, q in zip(recs, preds)]).to_csv(os.path.join(OUT, "partial_%s_preds.csv" % cond), index=False)
    for r, p in zip(recs, preds):
        r["pred"] = p
        r["correct"] = relaxed_synthetic(r["answer"], p)
    syn[cond] = recs
    sf = pd.DataFrame([{k: r[k] for k in ("table_id", "qtype", "question", "answer", "pred", "correct")} for r in recs])
    sf.to_csv(os.path.join(OUT, "synthetic_%s_preds.csv" % cond), index=False)

summary = {}
for cond, recs in syn.items():
    f = pd.DataFrame([{"qtype": r["qtype"], "correct": r["correct"], **{"s_" + k: str(v) for k, v in r["style"].items()}}
                      for r in recs])
    s = {"overall": round(f["correct"].mean() * 100, 2), "n": len(f)}
    for qt, g in f.groupby("qtype"):
        s["q_" + qt] = round(g["correct"].mean() * 100, 2)
    if cond != "default":
        for attr in ["s_orientation", "s_dark", "s_font", "s_palette", "s_label_pos", "s_multicolor", "s_grid"]:
            s[attr[2:]] = {k: [round(g["correct"].mean() * 100, 1), len(g)] for k, g in f.groupby(attr)}
    summary[cond] = s
results["synthetic_style_experiment"] = dict(results.get("synthetic_style_experiment", {}), **summary,
                                             n_tables=N_TABLES, model="SmolVLM-500M-Instruct")
print(json.dumps(results["synthetic_style_experiment"], indent=1))
json.dump(results, open(RESULTS, "w"), indent=1)

# ── figure: one table rendered in several styles ───────────────────────────
rng = np.random.default_rng(7)
table = chartgen.sample_table(rng)
looks = [chartgen.DEFAULT_STYLE] + [chartgen.sample_style(np.random.default_rng(s), allow_held_out=True)
                                    for s in (11, 23, 37, 41, 58)]
for j, st in enumerate(looks):
    chartgen.render(table, st, os.path.join(OUT, "style_%d.png" % j), dpi=110)
json.dump({"table": table, "styles": looks}, open(os.path.join(OUT, "style_examples.json"), "w"), default=str, indent=1)

# a few diverse-style failures and successes for the qualitative slide
pairs = []
last = list(syn)[-1]
for r in syn[last]:
    if len(pairs) < 40:
        pairs.append({k: r[k] for k in ("image", "qtype", "question", "answer", "pred", "correct")})
json.dump(pairs, open(os.path.join(OUT, "qual_examples_%s.json" % last), "w"), indent=1)
for r in pairs:
    Image.open(r["image"]).save(os.path.join(OUT, "qual_" + os.path.basename(r["image"])))

with zipfile.ZipFile("/content/out.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(OUT):
        z.write(os.path.join(OUT, f), f)
print("DONE; out.zip", os.path.getsize("/content/out.zip") // 1024, "KB")
