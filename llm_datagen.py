# -*- coding: utf-8 -*-
"""Synthetic chart data written by a large LLM (Llama-3.1-8B-Instruct), with exact answers.

Stage 1  tables:   Llama proposes a realistic table (topic, title, unit, categories, values);
                   our checks reject malformed or ambiguous tables.
Stage 2  rewrite:  our code picks the question operations and computes the answers (qa_ops);
                   Llama rewrites each template question the way a person would ask it.
Stage 3  verify:   Llama maps each rewritten question back to an operation (greedy decoding);
                   a rewrite is kept only if the round trip gives the same operation and it
                   still contains every entity name and number.
Outputs /content/llm/{split}.json (tables + questions); progress is saved after every batch,
and a rerun resumes from the saved files. Env: N_TRAIN, N_VAL, N_TEST, SMOKE=1 for a tiny run.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, "/content")
os.chdir("/content")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import chartgen
import qa_ops

MODEL = os.environ.get("LLM", "unsloth/Llama-3.1-8B-Instruct")
OUT = "/content/llm"
SMOKE = os.environ.get("SMOKE") == "1"
TARGET = dict(train=int(os.environ.get("N_TRAIN", 2000)), val=int(os.environ.get("N_VAL", 100)),
              test=int(os.environ.get("N_TEST", 300)))
if SMOKE:
    TARGET = dict(train=10, val=2, test=4)
Q_KEEP = dict(train=4, val=None, test=None)       # questions kept per table
SEED = dict(train=1001, val=2002, test=3003)
BATCH = int(os.environ.get("GEN_BATCH", 64))
os.makedirs(OUT, exist_ok=True)

DOMAINS = [
    "national economies", "household spending", "public health", "hospital services", "school education",
    "universities", "online shopping", "smartphone apps", "social media", "video streaming", "music industry",
    "film box office", "professional sports", "olympic medals", "tourism", "air travel", "public transport",
    "car sales", "electric vehicles", "renewable energy", "oil and gas", "electricity prices", "agriculture",
    "fisheries", "food prices", "restaurants", "coffee consumption", "water use", "air pollution", "recycling",
    "wildlife populations", "housing market", "rental prices", "employment", "wages", "startups",
    "venture capital", "stock markets", "banking", "cryptocurrency", "cybersecurity", "cloud computing",
    "video games", "book publishing", "museums", "public opinion surveys", "elections", "population",
    "migration", "crime statistics", "military spending", "space exploration", "scientific research funding",
    "mobile networks", "internet usage", "retail stores", "fashion brands", "fitness and sport participation",
    "sleep and wellbeing", "pets", "charity donations", "weather and climate", "shipping and logistics",
]
SERIES_HINTS = ["2 or 3 consecutive recent years (for example 2021, 2022, 2023)",
                "2 groups of people (for example Men and Women, or Urban and Rural)",
                "2 or 3 time periods such as quarters (Q1, Q2, Q3) or years",
                "2 or 3 groups that fit the topic (for example Domestic and International, or Online and In-store)"]


# ── batched generation ──────────────────────────────────────────────────────
print("loading", MODEL, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval()
print("loaded on", torch.cuda.get_device_name(0), "%.1f GB" % (torch.cuda.memory_allocated() / 1e9), flush=True)


@torch.inference_mode()
def generate(chats, max_new_tokens, temperature):
    texts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in chats]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, d in zip(idx, dec):
            out[i] = d
    return out


def parse_json(text, kind):
    m = re.search(r"\{.*\}" if kind == "obj" else r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ── stage 1: tables ────────────────────────────────────────────────────────
def table_prompt(rng):
    domain = str(rng.choice(DOMAINS))
    multi = rng.random() < 0.35
    n = int(rng.integers(3, 6)) if multi else int(rng.integers(4, 9))
    ser = ""
    vals = "values: a list of %d numbers in the same order as the categories" % n
    if multi:
        ser = "\n- series: %s; series names at most 15 characters" % str(rng.choice(SERIES_HINTS))
        vals = "values: one list per series, each with %d numbers in the same order as the categories" % n
    msg = ("Create a realistic data table for a bar chart about %s.\n"
           "Requirements:\n"
           "- exactly %d categories with short, specific names (at most 20 characters each, all different)%s\n"
           "- %s; all values positive and realistic for the topic, with at most one decimal place\n"
           "- within each series, no two values may be closer than 8%% of the largest value, so every bar is clearly different\n"
           "- a specific title (at most 60 characters) and the unit of the values (such as \"%%\", \"million USD\", "
           "\"tonnes\", \"hours\"; use \"%%\" only for percentages)\n"
           "Reply with JSON only: {\"title\": ..., \"unit\": ..., \"categories\": [...],%s \"values\": ...}"
           % (domain, n, ser, vals, " \"series\": [...]," if multi else ""))
    return dict(domain=domain, multi=bool(multi), n=n), [
        {"role": "system", "content": "You create realistic data tables for charts. Reply with valid JSON only."},
        {"role": "user", "content": msg}]


def clean_table(j, spec):
    """Validate an LLM table; return a chartgen-style table or None."""
    try:
        cats = [str(c).strip() for c in j["categories"]]
        title, unit = str(j["title"]).strip(), str(j.get("unit", "")).strip()
        vals = j["values"]
        if len(cats) != spec["n"] or len(set(c.lower() for c in cats)) != len(cats):
            return None
        if any(not c or len(c) > 22 for c in cats) or not title or len(title) > 70 or len(unit) > 24:
            return None
        if spec["multi"]:
            series = [str(s.get("name", "") if isinstance(s, dict) else s).strip() for s in j["series"]]
            if not 2 <= len(series) <= 3 or len(set(series)) != len(series) or any(not s or len(s) > 16 for s in series):
                return None
            if set(s.lower() for s in series) & set(c.lower() for c in cats):
                return None
            V = np.array([[float(v) for v in row] for row in vals], dtype=float)
            if V.shape != (len(series), len(cats)):
                return None
        else:
            V = np.array([float(v) for v in vals], dtype=float)[None, :]
            if V.shape[1] != len(cats):
                return None
        V = np.round(V, 1)
        if np.any(V <= 0) or V.min() < 0.03 * V.max() or not all(chartgen._distinct(r) for r in V):
            return None
        if unit == "%" and V.max() > 100:
            return None
        kind = "pct" if unit == "%" else ("int" if np.all(V == np.round(V)) else "dec")
        t = dict(pool="llm", title=title, unit=unit, categories=cats, kind=kind,
                 values=[[float(x) for x in r] for r in V] if spec["multi"] else [float(x) for x in V[0]])
        if spec["multi"]:
            t["series"] = series
        return t
    except (KeyError, TypeError, ValueError):
        return None


def load(split):
    p = os.path.join(OUT, split + ".json")
    return json.load(open(p)) if os.path.exists(p) else dict(tables=[], attempts=0)


def save(split, d):
    json.dump(d, open(os.path.join(OUT, split + ".json.tmp"), "w"))
    os.replace(os.path.join(OUT, split + ".json.tmp"), os.path.join(OUT, split + ".json"))


def stage_tables(split, seen):
    d = load(split)
    rng = np.random.default_rng(SEED[split] + d["attempts"])
    while len(d["tables"]) < TARGET[split]:
        need = TARGET[split] - len(d["tables"])
        specs, chats = zip(*[table_prompt(rng) for _ in range(min(512, int(need * 1.4) + 8))])
        outs = generate(list(chats), 420, 0.9)
        d["attempts"] += len(chats)
        for spec, o in zip(specs, outs):
            j = parse_json(o, "obj")
            t = clean_table(j, spec) if j else None
            if t is None or len(d["tables"]) >= TARGET[split]:
                continue
            key = chartgen.table_key(t)
            if key in seen:
                continue
            seen.add(key)
            t.update(domain=spec["domain"], key=key, id=len(d["tables"]))
            d["tables"].append(t)
        save(split, d)
        print("  %s tables: %d/%d (attempts %d, acceptance %.0f%%)" % (split, len(d["tables"]), TARGET[split],
              d["attempts"], 100 * len(d["tables"]) / max(1, d["attempts"])), flush=True)
    return d


# ── stage 2: questions and LLM rewrites ────────────────────────────────────
def describe(t):
    s = "Chart title: %s\nUnit: %s\nCategories: %s" % (t["title"], t["unit"] or "none", ", ".join(t["categories"]))
    if "series" in t:
        s += "\nSeries (legend): %s" % ", ".join(t["series"])
    return s


def rewrite_prompt(t, ops):
    qs = "\n".join("%d. %s" % (i + 1, o["template"]) for i, o in enumerate(ops))
    msg = ("%s\n\nQuestions about this bar chart:\n%s\n\n"
           "Rewrite each question so it sounds like something a real person would ask while looking at this chart. "
           "Vary the wording and sentence structure; you may refer to the bars, the chart, the topic or the unit.\n"
           "Rules: keep the meaning exactly the same; copy every category name, series name and number exactly as written; "
           "do not answer the question; do not mention colors; write one question ending with \"?\".\n"
           "Reply with JSON only: [{\"id\": 1, \"question\": \"...\"}, ...]" % (describe(t), qs))
    return [{"role": "system", "content": "You rewrite chart questions in natural language. Reply with valid JSON only."},
            {"role": "user", "content": msg}]


AUX = ("is ", "are ", "does ", "do ", "did ", "was ", "were ", "has ", "have ", "can ", "could ", "will ", "would ", "should ")
WH = ("which", "what", "who", "how", "where", "when")


NAME_AS_NUMBER = re.compile(r"\bwhat('s| is| was| were| are)?\s+(the\s+)?(lowest|highest|smallest|largest|biggest|least|"
                            r"most|top|minimum|maximum)\b|\bhow (many|much)\b")


def keeps_entities(q, op, cats=()):
    ql = q.lower().strip()
    if qa_ops.answer_type(op["op"]) == "name" and NAME_AS_NUMBER.search(ql):
        return False                       # asks for a number while the answer is a name
    named = [c for c in cats if c.lower() in ql and c not in op["args"].values()]
    if named and len(named) < len([c for c in cats if c not in op["args"].values()]):
        return False                       # lists only some of the categories: changes the question
    # the question form must fit the answer: yes/no questions only for yes/no operations
    yesno_form = ql.startswith(AUX) and not any(w in ql for w in WH)
    if (qa_ops.answer_type(op["op"]) == "yes/no") != yesno_form and not (
            qa_ops.answer_type(op["op"]) == "number" and ql.startswith(("can ", "could "))):
        return False
    for k, v in op["args"].items():
        if k == "k":
            continue
        v = str(v)
        if v.lower() not in ql:
            return False
    return q.strip().endswith("?") and 8 <= len(q) <= 220


def verify_prompt(t, q):
    multi = "series" in t
    msg = ("%s\n\nOperations:\n%s\n\nQuestion: %s\n\n"
           "Which single operation answers this question, with which arguments? Use names exactly as listed above; "
           "a, b are categories%s; k is 2 or 3; t is a number.\n"
           "Also say what the question asks for: answer_type is \"name\" (a category or series name), \"number\" or \"yes/no\".\n"
           "Reply with JSON only: {\"op\": \"...\", \"args\": {...}, \"answer_type\": \"...\"}"
           % (describe(t), qa_ops.op_catalogue(multi), q, ", s and r are series" if multi else ""))
    return [{"role": "system", "content": "You map chart questions to operations. Reply with valid JSON only."},
            {"role": "user", "content": msg}]


def stage_questions(split, d):
    todo = [t for t in d["tables"] if "ops" not in t]
    for s in range(0, len(todo), 256):
        chunk = todo[s:s + 256]
        for t in chunk:
            rng = np.random.default_rng(SEED[split] * 7919 + t["id"])
            t["ops"] = qa_ops.sample_ops(t, rng, n=None)
        outs = generate([rewrite_prompt(t, t["ops"]) for t in chunk], 120 + 70 * max(len(t["ops"]) for t in chunk), 0.8)
        for t, o in zip(chunk, outs):
            j = parse_json(o, "arr") or []
            by_id = {}
            for x in j:
                try:
                    by_id[int(x["id"])] = str(x["question"]).strip()
                except (KeyError, TypeError, ValueError):
                    pass
            for i, op in enumerate(t["ops"]):
                q = by_id.get(i + 1)
                op["llm_question"] = q if q and keeps_entities(q, op, t["categories"]) else None
        # stage 3: round-trip verification of every rewrite
        pend = [(t, op) for t in chunk for op in t["ops"] if op["llm_question"]]
        outs = generate([verify_prompt(t, op["llm_question"]) for t, op in pend], 80, 0.0)
        for (t, op), o in zip(pend, outs):
            j = parse_json(o, "obj")
            op["verified"] = bool(j and isinstance(j, dict) and qa_ops.same_op(op, j)
                                  and str(j.get("answer_type", "")).lower() == qa_ops.answer_type(op["op"]))
            op["parsed"] = j
        for t in chunk:
            for op in t["ops"]:
                op.setdefault("verified", False)
            if Q_KEEP[split]:                     # keep a fixed number of verified questions per table
                ok = [op for op in t["ops"] if op["verified"]]
                rng = np.random.default_rng(SEED[split] * 104729 + t["id"])
                if len(ok) > Q_KEEP[split]:
                    ok = [ok[i] for i in sorted(int(x) for x in rng.choice(len(ok), size=Q_KEEP[split], replace=False))]
                t["kept"] = [t["ops"].index(op) for op in ok]
            else:
                t["kept"] = [i for i, op in enumerate(t["ops"]) if op["verified"]]
        save(split, d)
        n_ops = sum(len(t["ops"]) for t in d["tables"] if "ops" in t)
        n_ver = sum(op.get("verified", False) for t in d["tables"] if "ops" in t for op in t["ops"])
        print("  %s questions: tables %d/%d, rewrites verified %d/%d (%.0f%%)" % (
            split, sum("ops" in t for t in d["tables"]), len(d["tables"]), n_ver, n_ops, 100 * n_ver / max(1, n_ops)), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    seen = set()
    for split in ("test", "val", "train"):              # small splits first: quality is visible early
        for t in load(split)["tables"]:
            seen.add(t["key"])
    for split in ("test", "val", "train"):
        d = stage_tables(split, seen)
        stage_questions(split, d)
    for split in ("test", "val", "train"):
        d = load(split)
        ex = [(t, t["ops"][i]) for t in d["tables"][:3] for i in t["kept"][:3]]
        for t, op in ex:
            print("  [%s] %s | %s -> %s | template: %s" % (split, t["title"], op["llm_question"], op["answer"], op["template"]))
    print("LLM DATAGEN DONE in %.0fs" % (time.time() - t0), flush=True)
