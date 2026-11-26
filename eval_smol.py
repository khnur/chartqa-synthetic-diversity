# -*- coding: utf-8 -*-
"""Evaluate SmolVLM (zero-shot or with a LoRA adapter) on ChartQA and the synthetic test sets.

SETS (comma list): chartqa_test, chartqa_val, syn_test_fixed, syn_test_diverse, syn_test_heldout,
syn_val_diverse, tmpl_test_diverse. Synthetic sets are asked with QFIELD (q_llm by default;
q_template for the wording ablation). Predictions are appended to /content/eval/<TAG>/<set>.jsonl
as they are produced, so a rerun resumes; a summary JSON is written per set.
Env: TAG, ADAPTER, SETS, QFIELD, RES, BATCH, LIMIT, COT (score the text after 'Answer:', allow
MAXTOK new tokens for the worked calculation; the raw output is kept in 'raw').
"""
import json
import os
import sys
import time

sys.path.insert(0, "/content")
os.chdir("/content")
import torch

import smol_common as sc

TAG = os.environ.get("TAG", "zeroshot")
ADAPTER = os.environ.get("ADAPTER") or None
SETS = os.environ.get("SETS", "chartqa_test,syn_test_fixed,syn_test_diverse,syn_test_heldout").split(",")
QFIELD = os.environ.get("QFIELD", "q_llm")
RES = int(os.environ.get("RES", 2048))
BATCH = int(os.environ.get("BATCH", 32))
LIMIT = int(os.environ.get("LIMIT", 0))
COT = os.environ.get("COT") == "1"
MAXTOK = int(os.environ.get("MAXTOK", 320 if COT else 24))
OUT = os.path.join("/content/eval", TAG)
os.makedirs(OUT, exist_ok=True)

proc = sc.load_processor(RES, padding_side="left")
model = sc.load_model(adapter=ADAPTER, dtype="bfloat16")
images = sc.ChartQAImages()


def items(name):
    if name.startswith("chartqa_"):
        rows = sc.chartqa_rows(name.split("_", 1)[1])
        return [dict(id="%s:%d" % (r["file"], r["row"]), q=r["query"], a=r["label"], file=r["file"], row=r["row"],
                     imgname=r["imgname"], origin=r["origin"], chart_type=r["chart_type"], kind="real") for r in rows]
    rows = sc.syn_rows(name[4:] if name.startswith("syn_") else name)     # syn_test_diverse -> test_diverse; tmpl_* as is
    out = []
    for i, r in enumerate(rows):
        q = r.get(QFIELD) or r.get("q_template")
        out.append(dict(id="%d" % i, q=q, a=r["answer"], image=r["image"], op=r["op"], table_id=r["table_id"],
                        multi=r["multi"], style=r["style"], kind="syn"))
    return out


@torch.inference_mode()
def run(name):
    path = os.path.join(OUT, name + ".jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done[d["id"]] = d
    todo = [x for x in items(name) if x["id"] not in done]
    if LIMIT:
        todo = todo[:max(0, LIMIT - len(done))]
    t0 = time.time()
    with open(path, "a") as f:
        for s in range(0, len(todo), BATCH):
            chunk = todo[s:s + BATCH]
            imgs = [[images.get(x["file"], x["row"]) if x["kind"] == "real" else sc.syn_image(x)] for x in chunk]
            texts = [sc.PROMPT.format(q=x["q"].strip()) for x in chunk]
            b = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
            b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
            gen = model.generate(**b, max_new_tokens=MAXTOK, do_sample=False)
            preds = proc.batch_decode(gen[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
            for x, raw in zip(chunk, preds):
                p = sc.final_answer(raw) if COT else raw.strip()
                ok = sc.relaxed_correctness(x["a"], p) if x["kind"] == "real" else sc.relaxed_synthetic(x["a"], p)
                rec = {k: v for k, v in x.items() if k not in ("file", "row", "image", "style")}
                rec.update(pred=p, correct=bool(ok))
                if COT:
                    rec["raw"] = raw.strip()
                if x["kind"] == "syn":
                    rec["style"] = x["style"]
                f.write(json.dumps(rec) + "\n")
                done[x["id"]] = rec
            f.flush()
            if (s // BATCH) % 10 == 0:
                print("  %s %s %d/%d %.0fs" % (TAG, name, len(done), len(done) + len(todo) - s - len(chunk), time.time() - t0), flush=True)
    recs = list(done.values())
    acc = lambda rs: round(100 * sum(r["correct"] for r in rs) / max(1, len(rs)), 2)
    summ = dict(tag=TAG, set=name, n=len(recs), acc=acc(recs), adapter=ADAPTER, qfield=QFIELD, res=RES, cot=COT)
    if name.startswith("chartqa_"):
        for o in ("human", "augmented"):
            summ["acc_" + o] = acc([r for r in recs if r["origin"] == o])
        bar = [r for r in recs if r["chart_type"] in ("v_bar", "h_bar")]
        summ["acc_bar"], summ["n_bar"] = acc(bar), len(bar)
        for o in ("human", "augmented"):
            summ["acc_bar_" + o] = acc([r for r in bar if r["origin"] == o])
    else:
        for op in sorted({r["op"] for r in recs}):
            summ["op_" + op] = acc([r for r in recs if r["op"] == op])
        summ["acc_multi"], summ["acc_single"] = acc([r for r in recs if r["multi"]]), acc([r for r in recs if not r["multi"]])
    json.dump(summ, open(os.path.join(OUT, name + ".summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


for name in SETS:
    run(name)
print("EVAL DONE", TAG, flush=True)
