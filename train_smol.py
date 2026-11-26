# -*- coding: utf-8 -*-
"""LoRA fine-tuning of SmolVLM-500M-Instruct for one training condition.

COND  real      ChartQA bar charts only (N_REAL + N_SYN real examples)
      fixed     N_REAL real + N_SYN synthetic, 3 fixed looks,   Llama-written questions
      diverse   N_REAL real + N_SYN synthetic, diverse looks,   Llama-written questions
      tdiverse  N_REAL real + N_SYN synthetic, diverse looks,   template questions (ablation)
Every condition sees the same number of examples and optimizer steps. The real subset is fixed
(data seed 0), and the sample order depends only on SEED, so fixed / diverse / tdiverse see the
same tables and questions in the same order and differ only in the image style or wording.
Loss is on the answer tokens only; the prompt is the evaluation prompt. The vision encoder and
connector stay frozen unless VIS=1 (LoRA on them too). COT=1 replaces the target of synthetic
arithmetic questions with a worked calculation ending in 'Answer: X' (qa_ops.worked); real
ChartQA answers and reading questions keep their short answers. Checkpoints (adapter + optimizer
+ step) are written every CKPT steps and a rerun resumes from the last one.
Env: COND, SEED, N_REAL, N_SYN, BATCH, ACCUM, LR, EPOCHS, RES, VIS, COT.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "/content")
os.chdir("/content")
import numpy as np
import torch

import smol_common as sc
sc.fix_torchao()
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict

COND = os.environ.get("COND", "diverse")
SEED = int(os.environ.get("SEED", 0))
N_REAL = int(os.environ.get("N_REAL", 8000))
N_SYN = int(os.environ.get("N_SYN", 8000))
BATCH = int(os.environ.get("BATCH", 8))
ACCUM = int(os.environ.get("ACCUM", 2))
LR = os.environ.get("LR", "1e-4")
LR = float(open("/content/chosen_lr.txt").read().strip() if LR == "auto" else LR)   # auto: chosen on validation
EPOCHS = float(os.environ.get("EPOCHS", 1))
RES = int(os.environ.get("RES", 2048))
CKPT = int(os.environ.get("CKPT", 200))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 0))          # >0: stop early (pilots)
RANK = int(os.environ.get("RANK", 16))
VIS = os.environ.get("VIS") == "1"
COT = os.environ.get("COT") == "1"
RUN = os.environ.get("RUN", "%s_s%d" % (COND, SEED))
OUT = os.path.join("/content/ckpt", RUN)
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED)


def build_samples():
    real = sc.chartqa_rows("train")
    perm = np.random.default_rng(0).permutation(len(real))          # data seed fixed across conditions
    core = [dict(kind="real", file=real[i]["file"], row=real[i]["row"], q=real[i]["query"], a=real[i]["label"]) for i in perm[:N_REAL]]
    if COND == "real":
        extra = [dict(kind="real", file=real[i]["file"], row=real[i]["row"], q=real[i]["query"], a=real[i]["label"])
                 for i in perm[N_REAL:N_REAL + N_SYN]]
        return core + extra
    split = "train_fixed" if COND == "fixed" else "train_diverse"
    field = "q_template" if COND == "tdiverse" else "q_llm"
    syn = sc.syn_rows(split)[:N_SYN]
    target = lambda r: r["answer"]
    if COT:
        import chartgen as cg
        import data_build as db
        import qa_ops
        tables = {cg.table_key(t): t for t, _ in db.llm_split("train")}       # the tables the charts were drawn from
        target = lambda r: qa_ops.worked(tables[r["table_key"]], r["op"], r["args"]) or r["answer"]
    return core + [dict(kind="syn", image=r["image"], q=r[field], a=target(r)) for r in syn]


samples = build_samples()
n_epochs = max(1, math.ceil(EPOCHS))
order = np.concatenate([np.random.default_rng(SEED * 1000 + e).permutation(len(samples)) for e in range(n_epochs)])
order = order[:int(len(samples) * EPOCHS)]
steps = len(order) // (BATCH * ACCUM)
if MAX_STEPS:
    steps = min(steps, MAX_STEPS)
print("run %s: %d samples (%s), %d optimizer steps of %d" % (RUN, len(samples),
      {k: sum(s["kind"] == k for s in samples) for k in ("real", "syn")}, steps, BATCH * ACCUM), flush=True)
n_worked = sum("Answer: " in s["a"] for s in samples)
if COT:
    assert n_worked > 0, "COT=1 but no worked targets"
    print("worked-calculation targets: %d, e.g. %r" % (n_worked, next(s["a"] for s in samples if "Answer: " in s["a"])), flush=True)

proc = sc.load_processor(RES, padding_side="right")
tok = proc.tokenizer
img_tok = tok.convert_tokens_to_ids("<image>")
model = sc.load_model(dtype="bfloat16")
model.train()
cfg = LoraConfig(r=RANK, lora_alpha=RANK, lora_dropout=0.05, target_modules=sc.LORA_TARGETS_VIS if VIS else sc.LORA_TARGETS)
model = get_peft_model(model, cfg)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
vis = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ("vision" in n or "connector" in n))
if VIS:
    assert vis > 0 and any(p.requires_grad for n, p in model.named_parameters() if "connector" in n), "VIS=1 but no vision LoRA"
else:
    assert vis == 0, "vision encoder / connector must stay frozen"
print("trainable LoRA params: %.2fM (vision/connector: %d)" % (trainable / 1e6, vis), flush=True)

images = sc.ChartQAImages()


def collate(batch):
    texts, imgs, n_ans = [], [], []
    for s in batch:
        texts.append(sc.PROMPT.format(q=s["q"].strip()) + " " + s["a"].strip() + "<end_of_utterance>")
        imgs.append([images.get(s["file"], s["row"]) if s["kind"] == "real" else sc.syn_image(s)])
        n_ans.append(len(tok(" " + s["a"].strip() + "<end_of_utterance>", add_special_tokens=False)["input_ids"]))
    b = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
    labels = torch.full_like(b["input_ids"], -100)
    lens = b["attention_mask"].sum(1)
    for i, (L, n) in enumerate(zip(lens.tolist(), n_ans)):
        labels[i, L - n:L] = b["input_ids"][i, L - n:L]         # loss on the answer only (right padding)
    b["labels"] = labels
    return b, n_ans


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
warm = max(1, int(0.03 * steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

start = 0
last = os.path.join(OUT, "last.pt")
if os.path.exists(last):
    st = torch.load(last, map_location="cuda", weights_only=False)
    set_peft_model_state_dict(model, st["adapter"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    start = st["step"]
    print("resumed at step %d" % start, flush=True)

log = json.load(open(os.path.join(OUT, "log.json"))) if os.path.exists(os.path.join(OUT, "log.json")) else []
t0, seen_check = time.time(), False
for step in range(start, steps):
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for a in range(ACCUM):
        ix = order[(step * ACCUM + a) * BATCH:(step * ACCUM + a + 1) * BATCH]
        b, n_ans = collate([samples[i] for i in ix])
        if not seen_check:                                      # the masked span must be exactly the answer
            i0 = int(b["attention_mask"][0].sum())
            span = tok.decode(b["input_ids"][0, i0 - n_ans[0]:i0])
            assert span.strip().startswith(samples[ix[0]]["a"].strip()[:3]), (span, samples[ix[0]]["a"])
            print("label check ok:", repr(span), "| image tokens:", int((b["input_ids"][0] == img_tok).sum()), flush=True)
            seen_check = True
        b = {k: v.to("cuda") for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**b).loss / ACCUM
        loss.backward()
        tot += float(loss)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if step % 20 == 0 or step == steps - 1:
        el = time.time() - t0
        log.append(dict(step=step, loss=round(tot, 4), lr=sched.get_last_lr()[0], sec=round(el, 1)))
        print("step %d/%d loss %.4f lr %.2e %.1f samples/s mem %.1fGB" % (step, steps, tot, sched.get_last_lr()[0],
              (step - start + 1) * BATCH * ACCUM / el, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if (step + 1) % CKPT == 0 or step == steps - 1:
        torch.save(dict(adapter=get_peft_model_state_dict(model), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1),
                   last + ".tmp")
        os.replace(last + ".tmp", last)
        json.dump(log, open(os.path.join(OUT, "log.json"), "w"))

model.save_pretrained(os.path.join(OUT, "final"))
json.dump(dict(run=RUN, cond=COND, seed=SEED, n_real=N_REAL, n_syn=N_SYN, steps=steps, batch=BATCH * ACCUM, lr=LR,
               res=RES, rank=RANK, trainable_M=round(trainable / 1e6, 2), vision_M=round(vis / 1e6, 2), vis=VIS, cot=COT,
               n_worked=n_worked, minutes=round((time.time() - t0) / 60, 1)),
          open(os.path.join(OUT, "final", "train_info.json"), "w"), indent=1)
json.dump(log, open(os.path.join(OUT, "log.json"), "w"))
print("TRAIN DONE", RUN, flush=True)
