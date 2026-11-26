# -*- coding: utf-8 -*-
"""Build every dataset the final experiments use, deterministically, on a Colab VM.

Synthetic charts from the Llama-written tables (llm_datagen.py -> /content/llm/{split}.json):
    train_fixed / train_diverse   same tables and questions, 3 fixed looks vs diverse looks
    val_diverse                   small monitoring split
    test_fixed / test_diverse / test_heldout
                                  the same test tables in the fixed looks, in new familiar
                                  diverse looks, and in held-out looks
Every question keeps both wordings: q_llm (Llama rewrite, verified by round trip) and
q_template (plain template), with one exact answer computed from the table.
Optionally (TEMPLATE_TEST=1) a test split from the template-only generator (chartgen v2).
ChartQA (ahmed-masry/ChartQA): bar-chart train/val subsets and the full test set, with chart
types from the official annotations, as a small index file.
Rendering runs in a process pool; synthetic train/val/test tables are checked to be disjoint.
"""
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chartgen as cg

OUT = os.environ.get("OUT", "/content/data")
LLM = os.environ.get("LLM_DIR", "/content/llm")
SEEDS = dict(train=101, val=202, test=303, tmpl=404)


def styles_for(n, mode, seed):
    rng = np.random.default_rng(seed + 10_000)
    if mode == "fixed":
        return [cg.FIXED_STYLES[i % len(cg.FIXED_STYLES)] for i in range(n)]
    return [cg.sample_style(rng, held_out_only=(mode == "heldout"), v2=True) for _ in range(n)]


def _render(job):
    t, style, path = job
    return cg.render(t, style, path)


def build(name, tables, mode, seed, pool):
    """tables: list of (table, [question dicts]); renders one chart per table."""
    d = os.path.join(OUT, "syn", name)
    os.makedirs(d, exist_ok=True)
    styles = styles_for(len(tables), mode, seed)
    paths = [os.path.join(d, "%05d.png" % i) for i in range(len(tables))]
    used = pool.map(_render, [(t, s, p) for (t, _), s, p in zip(tables, styles, paths)], chunksize=8)
    recs = []
    for i, ((t, qs), st, p) in enumerate(zip(tables, used, paths)):
        for q in qs:
            recs.append(dict(q, image=os.path.relpath(p, OUT), table_id=i, table_key=cg.table_key(t), multi="series" in t,
                             style={k: str(v) for k, v in st.items()}))
    json.dump(recs, open(os.path.join(d, "qa.json"), "w"))
    print("  %-14s %4d charts %5d questions" % (name, len(tables), len(recs)), flush=True)
    return recs


def llm_split(split):
    """(table, questions) pairs from the LLM data, keeping only verified rewrites."""
    d = json.load(open(os.path.join(LLM, split + ".json")))
    out = []
    for t in d["tables"]:
        qs = [dict(op=t["ops"][i]["op"], args=t["ops"][i]["args"], answer=t["ops"][i]["answer"],
                   q_llm=t["ops"][i]["llm_question"], q_template=t["ops"][i]["template"], domain=t["domain"])
              for i in t.get("kept", [])]
        if qs:
            table = {k: t[k] for k in ("pool", "title", "unit", "categories", "kind", "values") if k in t}
            if "series" in t:
                table["series"] = t["series"]
            out.append((table, qs))
    return out


def template_split(n_tables, seed):
    """Test tables from the template-only generator (chartgen v2), for comparison."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_tables):
        t = cg.sample_table(rng, p_multi=0.35)
        qs = [dict(op=q["qtype"], args={}, answer=q["answer"], q_llm=None, q_template=q["question"], domain="template")
              for q in cg.make_questions(t, rng, level="all")]
        out.append((t, qs))
    return out


def chartqa_index():
    """Bar-chart subsets of ChartQA train/val and the full test set, by official chart type."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "ahmed-masry/ChartQA"
    zp = hf_hub_download(repo, "ChartQA Dataset.zip", repo_type="dataset")
    ctype = {}
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            n2 = n.replace("\\", "/")
            if "/annotations/" in n2 and n2.endswith(".json"):
                split = n2.split("/")[-3]
                try:
                    ctype[(split, os.path.splitext(os.path.basename(n2))[0])] = json.loads(z.read(n)).get("type", "unknown")
                except Exception:
                    pass
    idx = {}
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
    for split in ("train", "val", "test"):
        rows = []
        for f in sorted(x for x in files if os.path.basename(x).startswith(split)):
            df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset"), columns=["imgname", "query", "label", "type"])
            for r, (img, q, lab, typ) in enumerate(zip(df.imgname, df["query"], df.label, df["type"])):
                ct = ctype.get((split, os.path.splitext(img)[0]), "missing")
                if split == "test" or ct in ("v_bar", "h_bar"):
                    rows.append(dict(file=f, row=r, imgname=img, query=str(q), label=str(lab), origin=typ, chart_type=ct))
        idx[split] = rows
        print("  chartqa %-5s %5d rows%s" % (split, len(rows), "" if split == "test" else " (bar charts)"), flush=True)
    json.dump(idx, open(os.path.join(OUT, "chartqa_index.json"), "w"))
    return idx


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    train, val, test = llm_split("train"), llm_split("val"), llm_split("test")
    keys = {s: {cg.table_key(t) for t, _ in d} for s, d in (("train", train), ("val", val), ("test", test))}
    assert not (keys["train"] & keys["test"]) and not (keys["train"] & keys["val"]) and not (keys["val"] & keys["test"])
    print("synthetic tables disjoint across splits:", {k: len(v) for k, v in keys.items()}, flush=True)
    with Pool(os.cpu_count()) as pool:
        build("train_fixed", train, "fixed", SEEDS["train"], pool)
        build("train_diverse", train, "diverse", SEEDS["train"], pool)
        build("val_diverse", val, "diverse", SEEDS["val"], pool)
        build("test_fixed", test, "fixed", SEEDS["test"], pool)
        build("test_diverse", test, "diverse", SEEDS["test"], pool)
        build("test_heldout", test, "heldout", SEEDS["test"], pool)
        if os.environ.get("TEMPLATE_TEST") == "1":
            build("tmpl_test_diverse", template_split(200, SEEDS["tmpl"]), "diverse", SEEDS["tmpl"], pool)
    if os.environ.get("SKIP_CHARTQA") != "1":
        chartqa_index()
    print("DATA BUILD DONE in %.0fs" % (time.time() - t0), flush=True)
