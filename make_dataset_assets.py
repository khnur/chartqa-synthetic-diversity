# -*- coding: utf-8 -*-
"""Dataset numbers and table for the report's "Dataset" section (size, question types, preprocessing, source).

Our "classes" are question types: 21 operations in three groups, reading / rank-count / arithmetic, exactly as
analyze_push.GROUPS defines them (arithmetic = analyze.ARITH). Everything is computed from data files:

  llm_data/{train,test}.json      Llama-written tables and verified questions, through data_build.llm_split, i.e. in
                                  the order data_build writes qa.json. "Train (used)" is the first N_SYN questions,
                                  the slice train_smol.py takes (N_SYN, N_REAL and the resolution: results/train_info)
  results/eval/zeroshot_r1024/    the evaluated test records: style of every test chart, template-only test set
  report/numbers.tex              ChartQA subset sizes (re-read, not recomputed), cross-checked with out/data_stats.json
  out/data_stats.json             ChartQA by origin and chart type; what SmolVLM's processor makes of a median chart

Orientation of the training charts is not stored locally, so their styles are re-drawn with data_build.styles_for;
the re-drawn test styles are first checked against the styles recorded with every evaluated test chart.
Writes report/dataset_numbers.tex (\\newcommand macros prefixed D) and report/dataset_table.tex (one booktabs table
for a 3.25in column). Touches nothing else. Run: python make_dataset_assets.py
"""
import collections
import glob
import inspect
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as an
import analyze_push as ap
import chartgen as cg
import data_build as db
import qa_ops
from make_report_assets import fmt_int

REP = os.path.join(HERE, "report")
camel = lambda op: "".join(w.capitalize() for w in op.split("_"))          # s_lookup -> SLookup
pct = lambda a, b: "%.0f" % (100 * a / b)


def tex_macros(path):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(path, encoding="utf-8").read()))


def as_int(tex):
    return int(tex.replace("{,}", ""))


def run_config():
    """N_SYN, N_REAL and the image resolution, identical in every main training run."""
    infos = [json.load(open(p)) for p in glob.glob(os.path.join(HERE, "results", "train_info", "*.json"))]
    keys = {(i["n_syn"], i["n_real"], i["res"]) for i in infos}
    assert len(infos) == 12 and len(keys) == 1, keys
    return keys.pop()


def split_stats(rows, styles):
    """rows: (table_id, table, question) in qa.json order; styles: table_id -> diverse style used."""
    T = {i: t for i, t, _ in rows}
    ops = collections.Counter(q["op"] for _, _, q in rows)
    multi = [t for t in T.values() if "series" in t]
    cats = [len(t["categories"]) for t in T.values()]
    return dict(q=len(rows), charts=len(T), ops=ops,
                groups={g: sum(f(q) for _, _, q in rows) for g, f in ap.GROUPS},
                grouped=len(multi), series=sorted({len(t["series"]) for t in multi}),
                cats_mean=float(np.mean(cats)), cats_min=min(cats), cats_max=max(cats),
                domains=len({q["domain"] for _, _, q in rows}),
                horiz=sum(styles[i]["orientation"] == "h" for i in T))


def main():
    n_syn, n_real, res = run_config()
    db.LLM = os.path.join(HERE, "llm_data")
    train, test = db.llm_split("train"), db.llm_split("test")
    flat = lambda tabs: [(i, t, q) for i, (t, qs) in enumerate(tabs) for q in qs]
    used, test_rows = flat(train)[:n_syn], flat(test)                  # train_smol: syn_rows(split)[:N_SYN]

    # longest side of a figsize in inches; also parses the recorded "(np.float64(6.4), np.float64(4.8))"
    inch = lambda fs: max(float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", str(fs)))
    # chart styles: the test charts' are recorded in the evaluation; the training charts' are re-drawn, after
    # checking that re-drawing reproduces every recorded test style (the Colab VM had all five fonts)
    cg.available_fonts = lambda: list(cg.FONTS)
    ev = {s: an.load(an.ZS_TAG, s) for s in ("syn_test_fixed", "syn_test_diverse", "syn_test_heldout", "tmpl_test_diverse")}
    rec = {s: {r["table_id"]: r["style"] for r in ev[s].values()} for s in ev}
    for s, mode in (("syn_test_fixed", "fixed"), ("syn_test_diverse", "diverse"), ("syn_test_heldout", "heldout")):
        redrawn = db.styles_for(len(test), mode, db.SEEDS["test"])
        assert len(rec[s]) == len(test) and all(str(redrawn[i][k]) == rec[s][i][k] for i in rec[s]
                                                for k in ("orientation", "font", "palette", "dark")), s
        assert all(inch(redrawn[i]["figsize"]) == inch(rec[s][i]["figsize"]) for i in rec[s]), s
    tr_div = db.styles_for(len(train), "diverse", db.SEEDS["train"])
    tr_fix = db.styles_for(len(train), "fixed", db.SEEDS["train"])
    TR, TE = split_stats(used, tr_div), split_stats(test_rows, rec["syn_test_diverse"])
    assert TE["q"] == len(ev["syn_test_heldout"]) and sum(TR["groups"].values()) == n_syn and sum(TE["groups"].values()) == TE["q"]
    tr_ids = sorted({i for i, _, _ in used})
    held_h = sum(s["orientation"] == "h" for s in rec["syn_test_heldout"].values())
    fix_h = sum(tr_fix[i]["orientation"] == "h" for i in tr_ids)

    # synthetic image sizes: figsize (inches) x the dpi data_build renders at (chartgen.render's default)
    dpi = inspect.signature(cg.render).parameters["dpi"].default
    edges = [inch(tr_div[i]["figsize"]) * dpi for i in tr_ids] + [inch(tr_fix[i]["figsize"]) * dpi for i in tr_ids] + \
            [inch(st["figsize"]) * dpi for s in ("syn_test_fixed", "syn_test_diverse", "syn_test_heldout") for st in rec[s].values()]

    # template-only test set (chartgen v2 tables and template questions)
    tm = ev["tmpl_test_diverse"].values()
    tm_charts = {r["table_id"]: r["multi"] for r in tm}

    # ChartQA: sizes from numbers.tex, checked against the processor statistics and the evaluated test records
    N = tex_macros(os.path.join(REP, "numbers.tex"))
    ds = json.load(open(os.path.join(HERE, "out", "data_stats.json")))
    cq = an.load(an.ZS_TAG, "chartqa_test").values()
    assert as_int(N["ChartqaTrainBarQA"]) == ds["bar_qa_per_split"]["train"] and as_int(N["ChartqaTrainQA"]) == ds["qa_per_split"]["train"]
    assert as_int(N["ChartqaValBarQA"]) == ds["bar_qa_per_split"]["val"] == len(an.load(an.ZS_TAG, "chartqa_val"))
    assert as_int(N["ChartqaTestQA"]) == ds["qa_per_split"]["test"] == len(cq)
    assert as_int(N["ChartqaTestBarQA"]) == ds["bar_qa_per_split"]["test"] == sum(r["chart_type"] in ("v_bar", "h_bar") for r in cq)
    assert as_int(N["TmplQ"]) == len(tm) and as_int(N["TestQ"]) == TE["q"] and as_int(N["SynUsedTables"]) == TR["charts"]
    tr_org, te_org = ds["bar_qa_by_split_and_origin"]["train"], ds["qa_by_split_and_origin"]["test"]
    te_type = ds["qa_by_split_and_charttype"]["test"]
    proc = ds["processor_longest_edge_%d" % res]                        # median ChartQA test chart at our resolution

    all_ops = list(qa_ops.SINGLE_OPS) + list(qa_ops.SERIES_OPS)
    n_ops = {g: sum(bool(f({"op": o})) for o in all_ops) for g, f in ap.GROUPS}
    assert sum(n_ops.values()) == len(all_ops)
    GN = {"reading": "Reading", "rank_count": "RankCount", "arithmetic": "Arith"}

    m = {"DNumOps": str(len(all_ops)), "DNSyn": fmt_int(n_syn), "DNReal": fmt_int(n_real),
         "DTrainAllQ": fmt_int(len(flat(train))), "DTrainAllCharts": fmt_int(len(train))}
    m.update({"DNumOps" + GN[g]: str(n) for g, n in n_ops.items()})
    for tag, S in (("Train", TR), ("Test", TE)):
        m.update({"D%sQ" % tag: fmt_int(S["q"]), "D%sCharts" % tag: fmt_int(S["charts"]),
                  "D%sQPerChart" % tag: "%.1f" % (S["q"] / S["charts"]),
                  "D%sGrouped" % tag: fmt_int(S["grouped"]), "D%sGroupedPct" % tag: pct(S["grouped"], S["charts"]),
                  "D%sCatsMean" % tag: "%.1f" % S["cats_mean"], "D%sCatsMin" % tag: str(S["cats_min"]),
                  "D%sCatsMax" % tag: str(S["cats_max"]), "D%sDomains" % tag: str(S["domains"]),
                  "D%sHorizPct" % tag: pct(S["horiz"], S["charts"])})
        for g, n in S["groups"].items():
            m["D%s%s" % (tag, GN[g])] = fmt_int(n)
            m["D%s%sPct" % (tag, GN[g])] = pct(n, S["q"])
        m.update({"D%sOps%s" % (tag, camel(o)): fmt_int(S["ops"][o]) for o in all_ops})
    m.update({"DSeriesMin": str(min(TR["series"] + TE["series"])), "DSeriesMax": str(max(TR["series"] + TE["series"])),
              "DTrainFixedHorizPct": pct(fix_h, len(tr_ids)), "DHeldHorizPct": pct(held_h, len(rec["syn_test_heldout"])),
              "DTmplQ": fmt_int(len(tm)), "DTmplCharts": fmt_int(len(tm_charts)),
              "DTmplGroupedPct": pct(sum(tm_charts.values()), len(tm_charts)),
              "DCqaTrainQA": N["ChartqaTrainQA"], "DCqaTrainBarQA": N["ChartqaTrainBarQA"], "DCqaValBarQA": N["ChartqaValBarQA"],
              "DCqaRealOnlyUsed": fmt_int(n_real + n_syn),
              "DCqaTestQA": N["ChartqaTestQA"], "DCqaTestBarQA": N["ChartqaTestBarQA"],
              "DCqaTestBarPct": pct(as_int(N["ChartqaTestBarQA"]), as_int(N["ChartqaTestQA"])),
              "DCqaTrainBarHumanPct": pct(tr_org["human"], sum(tr_org.values())),
              "DCqaTestHuman": fmt_int(te_org["human"]), "DCqaTestAug": fmt_int(te_org["augmented"]),
              "DCqaTestVBar": fmt_int(te_type["v_bar"]), "DCqaTestHBar": fmt_int(te_type["h_bar"]),
              "DCqaTestLine": fmt_int(te_type["line"]), "DCqaTestPie": fmt_int(te_type["pie"]),
              "DCqaMedianW": str(proc["input_image_wh"][0]), "DCqaMedianH": str(proc["input_image_wh"][1]),
              "DLongestEdge": fmt_int(res), "DTileSize": str(proc["pixel_values_shape"][-1]),
              "DTilesMedian": str(proc["pixel_values_shape"][1]), "DImageTokens": str(proc["image_tokens"]),
              "DRenderDpi": str(dpi), "DSynEdgeMin": "%.0f" % min(edges), "DSynEdgeMax": "%.0f" % max(edges)})
    clash = set(m) & set(N)
    assert not clash, clash
    with open(os.path.join(REP, "dataset_numbers.tex"), "w", encoding="utf-8") as f:
        f.writelines("\\newcommand{\\%s}{%s}\n" % kv for kv in m.items())

    row = lambda label, g: "%s (%s) & %s & %s & %s & %s \\\\" % (label, n_ops[g], m["DTrain" + GN[g]], m["DTrain%sPct" % GN[g]],
                                                                m["DTest" + GN[g]], m["DTest%sPct" % GN[g]])
    two = lambda label, a, b: "%s & \\multicolumn{2}{c}{%s} & \\multicolumn{2}{c}{%s} \\\\" % (label, a, b)
    lines = [
        r"% generated by make_dataset_assets.py -- do not edit",
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Train (used)} & \multicolumn{2}{c}{Test} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Question group (ops) & $n$ & \% & $n$ & \% \\", r"\midrule",
        row("Reading", "reading"), row("Rank / count", "rank_count"), row("Arithmetic", "arithmetic"),
        r"\midrule",
        "Questions & %s & 100 & %s & 100 \\\\" % (m["DTrainQ"], m["DTestQ"]),
        two("Charts", m["DTrainCharts"], m["DTestCharts"]),
        two("Questions / chart", m["DTrainQPerChart"], m["DTestQPerChart"]),
        "Grouped-bar charts & %s & %s & %s & %s \\\\" % (m["DTrainGrouped"], m["DTrainGroupedPct"], m["DTestGrouped"], m["DTestGroupedPct"]),
        two("Horizontal, diverse (\\%)", m["DTrainHorizPct"], m["DTestHorizPct"]),
        two("Categories / chart", "%s (%s--%s)" % (m["DTrainCatsMean"], m["DTrainCatsMin"], m["DTrainCatsMax"]),
            "%s (%s--%s)" % (m["DTestCatsMean"], m["DTestCatsMin"], m["DTestCatsMax"])),
        two("Domains", m["DTrainDomains"], m["DTestDomains"]),
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{ChartQA (real charts), QA pairs}} \\",
        two("Bar charts", m["DCqaTrainBarQA"], m["DCqaTestBarQA"]),
        two("All chart types", m["DCqaTrainQA"], m["DCqaTestQA"]),
        two("Used", m["DNReal"], m["DCqaTestQA"]),
        r"\bottomrule", r"\end{tabular}",
        (r"\caption{Dataset. Synthetic bar charts: tables written by Llama-3.1-8B-Instruct, answers computed by our "
         r"code. \emph{Train (used)}: the first %s of the %s training questions, the ones the synthetic-data models train on; each test "
         r"question is asked on the same chart in fixed, familiar diverse and held-out looks. Reading: value, "
         r"largest/smallest, compare and yes/no questions and their grouped-bar versions; rank/count: $k$-th largest, "
         r"number above a threshold; arithmetic: difference, sum, ratio, average, total, range and grouped versions. "
         r"Grouped charts have %s--%s series; fixed looks are one-third horizontal. The template-only test set has %s "
         r"questions on %s charts. ChartQA~\cite{masry2022chartqa}: "
         r"training uses bar charts only (%s pairs for Real only), validation %s bar pairs, testing all types; "
         r"%s\%% of the bar training pairs and half of the test pairs are human-written.}"
         % (m["DNSyn"], m["DTrainAllQ"], m["DSeriesMin"], m["DSeriesMax"], m["DTmplQ"], m["DTmplCharts"], m["DCqaRealOnlyUsed"], m["DCqaValBarQA"],
            m["DCqaTrainBarHumanPct"])),
        r"\label{tab:dataset}", r"\end{table}"]
    assert te_org["human"] == te_org["augmented"] and m["DTrainFixedHorizPct"] == "33"     # the caption's "half", "one-third"
    open(os.path.join(REP, "dataset_table.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for k, v in m.items():
        print("\\%s = %s" % (k, v))
    print("dataset_numbers.tex: %d macros; dataset_table.tex written" % len(m))


if __name__ == "__main__":
    main()
