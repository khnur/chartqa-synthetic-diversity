# -*- coding: utf-8 -*-
"""Build the report's generated inputs from data and results, so no number is typed by hand.

report/numbers.tex     LaTeX macros for every number quoted in the text
report/results_table.tex, report/contrasts_table.tex   tables from results/analysis.json
report/fig_styles.png  one test table in a fixed, a familiar diverse and a held-out style
report/fig_*.png       copies of the analysis figures
"""
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REP = os.path.join(HERE, "report")
RES = os.path.join(HERE, "results")


def fmt_int(n):
    return "{:,}".format(int(n)).replace(",", "{,}")


def tex_lr(x):
    """4e-4 or '4e-4' -> $4\\times10^{-4}$"""
    mant, exp = ("%.0e" % float(x)).split("e")
    return r"$%s\times10^{%d}$" % (mant, int(exp))


def llm_stats():
    S = {}
    tot_att = tot_acc = tot_ver = tot_ops = 0
    S["compare"] = [0, 0]                                  # [verified, tried] for "which of two is larger"
    for split in ("train", "val", "test"):
        d = json.load(open(os.path.join(HERE, "llm_data", split + ".json")))
        T = d["tables"]
        ops = [o for t in T for o in t.get("ops", [])]
        cmp_ops = [o for o in ops if o["op"] == "compare"]
        S["compare"][0] += sum(o.get("verified", False) for o in cmp_ops)
        S["compare"][1] += len(cmp_ops)
        S[split] = dict(tables=sum(1 for t in T if t.get("kept")), q=sum(len(t.get("kept", [])) for t in T),
                        multi=100 * np.mean(["series" in t for t in T]), domains=len({t["domain"] for t in T}))
        tot_att += d["attempts"]
        tot_acc += len(T)
        tot_ver += sum(o.get("verified", False) for o in ops)
        tot_ops += len(ops)
    S["acceptance"] = 100 * tot_acc / tot_att
    S["verified"] = 100 * tot_ver / tot_ops
    return S


def numbers():
    ds = json.load(open(os.path.join(HERE, "out", "data_stats.json")))
    L = llm_stats()
    info = {}
    for p in sorted(os.listdir(os.path.join(RES, "train_info"))) if os.path.isdir(os.path.join(RES, "train_info")) else []:
        info[p] = json.load(open(os.path.join(RES, "train_info", p)))
    one = next(iter(info.values()), {})
    import qa_ops
    m = {
        "ChartqaTrainQA": fmt_int(ds["qa_per_split"]["train"]), "ChartqaTrainBarQA": fmt_int(ds["bar_qa_per_split"]["train"]),
        "ChartqaTrainBarCharts": fmt_int(ds["bar_charts_per_split"]["train"]), "ChartqaValBarQA": fmt_int(ds["bar_qa_per_split"]["val"]),
        "ChartqaTestQA": fmt_int(ds["qa_per_split"]["test"]), "ChartqaTestBarQA": fmt_int(ds["bar_qa_per_split"]["test"]),
        "NumDomains": str(L["train"]["domains"]), "MultiPct": "%.0f" % L["train"]["multi"],
        "TableAcceptance": "%.0f" % L["acceptance"], "RewriteVerified": "%.0f" % L["verified"],
        "NumOps": str(len(qa_ops.SINGLE_OPS) + len(qa_ops.SERIES_OPS)),
        "TrainTables": fmt_int(L["train"]["tables"]), "ValTables": fmt_int(L["val"]["tables"]), "TestTables": fmt_int(L["test"]["tables"]),
        "TrainQ": fmt_int(L["train"]["q"]), "ValQ": fmt_int(L["val"]["q"]), "TestQ": fmt_int(L["test"]["q"]),
        "CompareKept": fmt_int(L["compare"][0]), "CompareTried": fmt_int(L["compare"][1]),
        "TmplQ": fmt_int(1580), "LlamaMinutes": "75",
        "LoraRank": str(one.get("rank", 16)), "TrainableM": "%.1f" % one.get("trainable_M", 0),
        "LR": tex_lr(one["lr"]) if one else "TBD",
        "TrainExamples": fmt_int(one.get("n_real", 0) + one.get("n_syn", 0)) if one else "TBD",
        "HalfExamples": fmt_int(one.get("n_real", 0)) if one else "TBD",
        "TrainSteps": fmt_int(one.get("steps", 0)) if one else "TBD",
        "NumSeeds": str(len({v["seed"] for v in info.values()})) if info else "TBD",
        "RunMinutes": "%.0f" % np.median([v["minutes"] for v in info.values()]) if info else "TBD",
    }
    an = os.path.join(RES, "analysis.json")
    if os.path.exists(an):
        A = json.load(open(an))
        m.update(results_numbers(A))
        tex_tables(A)
    m.update(data_checks())
    if os.path.exists(os.path.join(HERE, "results_push", "push_analysis.json")):
        m.update(push_numbers())
    for k, v in list(m.items()):                         # unsigned twin of every signed number, for "costs 2.1 points"
        if v.startswith("$+") or v.startswith("$-"):
            m["U" + k] = v.strip("$")[1:]
    with open(os.path.join(REP, "numbers.tex"), "w", encoding="utf-8") as f:
        for k, v in m.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    return m


# ── result macros and tables (from results/analysis.json) ─────────────────────
CN = {"zeroshot": "Zs", "real": "Real", "fixed": "Fixed", "diverse": "Div", "tdiverse": "Tdiv"}
SN = {"chartqa_test": "Cqa", "syn_test_fixed": "SFix", "syn_test_diverse": "SFam", "syn_test_heldout": "SHeld",
      "tmpl_test_diverse": "Tmpl"}
ROW = {"zeroshot": "Zero-shot", "real": "Real only", "fixed": "+Fixed styles", "diverse": "+Diverse styles",
       "tdiverse": "+Template wording"}          # condition names used in every table (defined in the Method section)


def sg(v):
    """Signed number in math mode, no '-0.0'."""
    r = round(v, 1)
    return "$%s$" % ("0.0" if r == 0 else "%+.1f" % r)


def ci(c):
    # a bound that rounds to 0.0 but is not zero keeps two decimals, so "[-3.0, -0.04]" does not read as touching zero
    f = lambda v: ("%+.2f" % v if abs(v) >= 0.005 else "0.0") if round(v, 1) == 0 else "%+.1f" % v
    return "$[%s, %s]$" % (f(c[0]), f(c[1]))


def results_numbers(A):
    m = {}
    for c, d in A["accuracy"].items():
        for s, v in d.items():
            if s in SN:
                m["Acc%s%s" % (CN[c], SN[s])] = "%.1f" % v
    for c, d in A.get("seed_sd", {}).items():
        for s, v in d.items():
            m["Sd%s%s" % (CN[c], SN[s])] = "%.1f" % v
    for k, v in A["contrasts"].items():
        ab, s = k.split("|")
        a, b = ab.split("->")
        m["D%s%s%s" % (CN[a], CN[b], SN[s])], m["CI%s%s%s" % (CN[a], CN[b], SN[s])] = sg(v["diff"]), ci(v["ci95"])
    for c, v in A["style_drop"].items():
        m["Drop" + CN[c]], m["DropCI" + CN[c]] = sg(v["diff"]), ci(v["ci95"])
    for c, v in A["by_heldout_attr"].items():
        for k, n in (("dark", "Dark"), ("mono_font", "Mono"), ("warm_palette", "Warm")):
            m["Attr%s%s" % (CN[c], n)] = "%.1f" % v[k]
            m["AttrN" + n] = fmt_int(v["n"][k])
    for c, d in A["by_group"].items():
        for s, v in d.items():
            m["Grp%s%sRead" % (CN[c], SN[s])], m["Grp%s%sArith" % (CN[c], SN[s])] = "%.1f" % v["reading"], "%.1f" % v["arithmetic"]
    for k, v in A["group_contrasts"].items():
        ab, s, g = k.split("|")
        a, b = ab.split("->")
        key = "%s%s%s%s" % (CN[a], CN[b], SN[s], "Read" if g == "reading" else "Arith")
        m["GD" + key], m["GCI" + key] = sg(v["diff"]), ci(v["ci95"])
    for c, d in A.get("wording", {}).items():
        for s, v in d.items():
            m["Wd%s%sLlm" % (CN[c], SN[s])], m["Wd%s%sTmp" % (CN[c], SN[s])] = "%.1f" % v["llm"], "%.1f" % v["template"]
    for k, v in A.get("wording_contrasts", {}).items():
        a, s, w = k.split("|")
        key = ("%s%s" % tuple(CN[x] for x in a.split("->")) if "->" in a else CN[a]) + SN[s] + ("Tmp" if w == "template" else "Wording")
        m["WD" + key], m["WCI" + key] = sg(v["diff"]), ci(v["ci95"])
    cost = [-A["contrasts"]["diverse->tdiverse|%s" % s]["diff"] for s in ("syn_test_fixed", "syn_test_diverse", "syn_test_heldout")]
    m["WordCostMin"], m["WordCostMax"] = "%.1f" % min(cost), "%.1f" % max(cost)   # Llama -> template wording, Llama-worded tests
    for c, b in A["chartqa_breakdown"].items():
        for k, n in (("all", "All"), ("human", "Human"), ("augmented", "Aug"), ("bar", "Bar")):
            m["CqaB%s%s" % (CN[c], n)] = "%.1f" % b[k]
    lr = json.load(open(os.path.join(RES, "eval", "lr_choice.json")))
    order = sorted(lr["scores"], key=float)
    tex = tex_lr
    m["LRGrid"] = ", ".join(tex(x) for x in order[:-1]) + " and " + tex(order[-1])
    m["LRScores"] = ", ".join("%.1f" % lr["scores"][x] for x in order[:-1]) + " and %.1f" % lr["scores"][order[-1]]
    m["LRChosen"] = tex(lr["chosen"])
    import analyze as an                                 # question-level counts on the held-out test
    P = {c: an.per_question(c, "syn_test_heldout")[0] for c in ("zeroshot", "fixed", "diverse")}
    ids = set.intersection(*(set(p) for p in P.values()))
    wins = [i for i in ids if P["diverse"][i]["score"] == 1 and P["fixed"][i]["score"] == 0]
    allw = [i for i in ids if all(P[c][i]["score"] == 0 for c in P)]
    m["ExDivWins"] = str(len(wins))
    m["ExRankWins"] = str(sum(P["diverse"][i]["op"] == "rank" for i in wins))
    m["ExFixedWins"] = str(sum(P["diverse"][i]["score"] == 0 and P["fixed"][i]["score"] == 1 for i in ids))
    m["ExAllWrong"] = fmt_int(len(allw))
    m["ExAllWrongArithPct"] = "%.0f" % (100 * np.mean([P["diverse"][i]["op"] in an.ARITH for i in allw]))
    first = {}                                           # loss on the first batch, before any update
    for p in glob.glob(os.path.join(RES, "logs", "*_s[0-9].log")):
        for line in open(p, errors="ignore"):
            if line.startswith("step 0/"):
                first[os.path.basename(p)[:-4]] = float(line.split()[3])
                break
    m["RealFirstLoss"] = "%.2f" % np.mean([v for k, v in first.items() if k.startswith("real_")])
    m["SynFirstLoss"] = "%.2f" % np.mean([v for k, v in first.items() if not k.startswith("real_")])
    m["FirstLossRuns"] = str(len(first))
    done = [open(p).read().split() for p in glob.glob(os.path.join(RES, "logs", "*.done"))]
    m["GpuHours"] = "%.0f" % (sum(float(d[1]) for d in done if len(d) == 2) / 3600)
    # robustness analyses added after the review
    for k, n in (("fixed", "Fixed"), ("diverse", "Div"), ("diverse_minus_fixed", "Diff"), ("fixed_to_familiar", "FamFixed")):
        v = A["own_drop"][k]
        m["OwnDrop" + n], m["OwnDropCI" + n] = sg(v["diff"]), ci(v["ci95"])
    for k, n in (("real->diverse", "RealDiv"), ("fixed->diverse", "FixedDiv")):
        v = A["drop_diff"][k]
        m["DropDiff" + n], m["DropDiffCI" + n] = sg(v["diff"]), ci(v["ci95"])
    v = A["interaction_read_minus_arith"]
    m["IntReadArith"], m["IntReadArithCI"] = sg(v["diff"]), ci(v["ci95"])
    for k, n in (("dark", "Dark"), ("mono_font", "Mono"), ("warm_palette", "Warm")):
        v = A["attr_contrasts"][k]
        m["AC" + n], m["ACCI" + n] = sg(v["diff"]), ci(v["ci95"])
    m["MainSeedsCI"] = ci(A["main_contrast_seeds_and_charts"]["ci95"])
    m["MainBonfCI"] = ci(A["contrasts"]["fixed->diverse|syn_test_heldout"]["ci_bonf"])
    for k, n in (("human", "Human"), ("augmented", "Aug"), ("bar", "Bar")):     # ChartQA subsets: range over all conditions
        vals = [b[k] for b in A["chartqa_breakdown"].values()]
        m["Cqa%sMin" % n], m["Cqa%sMax" % n] = "%.1f" % min(vals), "%.1f" % max(vals)
    zs2048 = json.load(open(os.path.join(RES, "eval", "zeroshot", "chartqa_test.summary.json")))
    m["ZsCqaFullRes"], m["FullRes"] = "%.1f" % zs2048["acc"], fmt_int(zs2048["res"])
    return m


def data_checks():
    """Counts about the synthetic data that the discussion quotes (computed, not typed)."""
    import re
    import data_build as db
    db.LLM = os.path.join(HERE, "llm_data")
    test, train = db.llm_split("test"), db.llm_split("train")
    kept = [q for _, qs in test for q in qs]
    tt, tr = [t for t, qs in test if qs], [t for t, qs in train if qs]
    titles = {t["title"].lower() for t in tr}
    cats = {tuple(sorted(c.lower() for c in t["categories"])) for t in tr}
    m = {"RatioTimesMore": str(sum(q["op"] == "ratio" and float(q["answer"]) < 1 and
                                   bool(re.search(r"times (more|larger|bigger|greater|higher)", q["q_llm"], re.I)) for q in kept)),
         "TitleOverlapPct": "%.0f" % (100 * np.mean([t["title"].lower() in titles for t in tt])),
         "CatOverlapPct": "%.0f" % (100 * np.mean([tuple(sorted(c.lower() for c in t["categories"])) in cats for t in tt]))}
    n, used = 0, 0                                       # tables reached by the first N_SYN synthetic training questions
    for t, qs in train:
        if n >= 7500:
            break
        used += bool(qs)
        n += len(qs)
    m["SynUsedTables"] = fmt_int(used)
    trq = [q for _, qs in train for q in qs]
    m["RangePct"] = "%.0f" % (100 * np.mean([q["op"] == "range" for q in trq]))
    src = open(os.path.join(HERE, "llm_datagen.py"), encoding="utf-8").read()
    m["MultiPromptPct"] = "%.0f" % (100 * float(re.search(r"multi = rng\.random\(\) < ([0-9.]+)", src).group(1)))
    return m


# ── accuracy-push runs (results_push/, analyze_push.py): seed 0, all evaluated on the push VM ──────────
PN = {"zeroshot": "Zs", "diverse": "Div", "vis": "Vis", "cot": "Cot", "viscot": "VisCot", "cot_calc": "CotCalc",
      "viscot_calc": "VisCotCalc", "cot44": "CotQ"}
PG = {"reading": "Read", "rank_count": "Rank", "arithmetic": "Arith"}


def push_numbers():
    P = json.load(open(os.path.join(HERE, "results_push", "push_analysis.json")))
    m = {}
    for t, d in P["accuracy"].items():
        m["PSeeds%s" % PN[t]] = str(P["seeds"][t])
        for s, v in d.items():
            if v is not None:
                m["PAcc%s%s" % (PN[t], SN[s])] = "%.1f" % v
    for t, d in P["groups"].items():
        for g, v in d.get("syn_test_heldout", {}).items():
            m["PGrp%s%s" % (PN[t], PG[g])] = "%.1f" % v
    for k, v in P["contrasts"].items():
        p = k.split("|")                                 # condition|baseline|set[|group]
        key = PN[p[0]] + PN[p[1]] + SN[p[2]] + (PG[p[3]] if len(p) == 4 else "")
        m["PD" + key], m["PCI" + key] = sg(v["diff"]), ci(v["ci95"])
        if "ci95_seeds" in v:
            m["PCIS" + key] = ci(v["ci95_seeds"])
    for t, v in P["calculator"].items():
        m["PCalcGain%s" % PN[t]], m["PCalcCI%s" % PN[t]] = sg(v["diff"]), ci(v["ci95"])
        m["PCalcFixed%s" % PN[t]], m["PCalcBroken%s" % PN[t]] = "%.0f" % v["fixed_per_seed"], "%.0f" % v["broken_per_seed"]
    for k, v in P["rebuild_check"].items():
        tag, s = k.split("|")
        n = "Div" if tag.startswith("ctrl") else "Zs"
        m["PReb%s%sOrig" % (n, SN[s])], m["PReb%s%sNew" % (n, SN[s])] = "%.1f" % v["original"], "%.1f" % v["push_vm"]
        m["PReb%s%sSame" % (n, SN[s])] = "%.0f" % v["same_prediction"]
    m["PRebMaxDiff"] = "%.1f" % max(abs(v["original"] - v["push_vm"]) for v in P["rebuild_check"].values())
    for t, v in P["worked"].items():
        m["PWorked%s" % PN[t]], m["PWorkedOther%s" % PN[t]] = "%.1f" % v["worked_ops"], "%.1f" % v["other_ops"]
        e = v["errors"]
        wrong = e["n"] - e["correct"]
        for k in ("misread", "wrong_values", "arith_slip", "other", "no_worked"):
            m["PErr%s%s" % (PN[t], k.replace("_", "").capitalize())] = "%.0f" % (100 * e[k] / wrong)
            m["PErrC%s%s" % (PN[t], k.replace("_", "").capitalize())] = "%.0f" % e[k]   # per training seed
        m["PErrN%s" % PN[t]] = fmt_int(round(wrong))     # per training seed
    # train_info of the follow-up runs, extracted from adapters_push.zip (not in git: >100 MB)
    info = {os.path.basename(p)[:-5]: json.load(open(p))
            for p in glob.glob(os.path.join(HERE, "results_push", "train_info", "*.json"))}
    if info:
        if "vis_s0" in info:
            m["PVisM"], m["PVisTotalM"] = "%.1f" % info["vis_s0"]["vision_M"], "%.1f" % info["vis_s0"]["trainable_M"]
        if "cot_s0" in info:
            m["PWorkedTargets"] = fmt_int(info["cot_s0"]["n_worked"])
            m["PWorkedTargetsPct"] = "%.0f" % (100 * info["cot_s0"]["n_worked"] / info["cot_s0"]["n_syn"])
        m["PRunMinutes"] = "%.0f--%.0f" % (min(v["minutes"] for v in info.values()), max(v["minutes"] for v in info.values())) if info else "TBD"
    done = [open(p).read().split() for p in glob.glob(os.path.join(HERE, "results_push", "logs", "*.done"))]
    m["PGpuHours"] = "%.0f" % (sum(float(d[1]) for d in done if len(d) == 2) / 3600)
    push_table(P)
    return m


def caption_below(L):
    """CVPR template style: a table's caption and label go below the tabular."""
    cap = [x for x in L if x.startswith((r"\caption{", r"\label{"))]
    rest = [x for x in L if x not in cap]
    i = rest.index(r"\end{tabular}") + 1
    return rest[:i] + cap + rest[i:]


def push_table(P):
    rows = [("zeroshot", "Zero-shot"), ("diverse", "+Diverse styles"), ("vis", r"\;+image-enc.\ LoRA"),
            ("cot", r"\;+worked calc."), ("cot44", r"\;+worked calc., control"), ("viscot", r"\;+both"),
            ("cot_calc", r"\;+worked calc., calculator"), ("viscot_calc", r"\;+both, calculator")]
    rows = [(t, name + (r"\,{\scriptsize(%d)}" % P["seeds"][t] if P["seeds"].get(t, 0) > 1 else "")) for t, name in rows
            if P["seeds"].get(t, 0) > 0]
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{1.8pt}",
         r"\caption{Raising accuracy further (\%; all models evaluated on the same machine; mean over training seeds, "
         r"their number in parentheses when more than one, otherwise seed 0). Held-out styles: all questions and by type "
         r"(as in Table~\ref{tab:breakdown}, with second/third highest and count-above-threshold questions moved from "
         r"reading to rank/count). Templ.: template-only generator. "
         r"Calculator: the arithmetic the model writes is evaluated in Python, keeping the sign of its answer (no retraining).}",
         r"\label{tab:push}", r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{Synthetic, held-out styles} & \\", r"\cmidrule(lr){3-6}",
         r"Model & ChartQA & all & read. & rank/cnt. & arith. & Templ. \\", r"\midrule"]
    for t, name in rows:
        a, g = P["accuracy"].get(t, {}), P["groups"].get(t, {}).get("syn_test_heldout", {})
        vals = [a.get("chartqa_test"), a.get("syn_test_heldout"), g.get("reading"), g.get("rank_count"), g.get("arithmetic"),
                a.get("tmpl_test_diverse")]
        L.append("%s & %s \\\\" % (name, " & ".join("--" if v is None else "%.1f" % v for v in vals)))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(REP, "push_table.tex"), "w", encoding="utf-8").write("\n".join(caption_below(L)) + "\n")


def tex_tables(A):
    sets = ["chartqa_test", "syn_test_fixed", "syn_test_diverse", "syn_test_heldout", "tmpl_test_diverse"]
    best = {s: max(A["accuracy"][c][s] for c in A["accuracy"] if c != "zeroshot") for s in sets}
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Accuracy (\%) on each test set: mean $\pm$ standard deviation over three training seeds "
         r"(zero-shot: one deterministic run). Bold: best fine-tuned estimate per column; significance in Table~\ref{tab:contrasts}. "
         r"Differences in the text use unrounded accuracies and can differ by 0.1 from differences of these entries.}",
         r"\label{tab:main}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r" & ChartQA & \multicolumn{3}{c}{Synthetic test charts (Llama tables and questions)} & Template-only \\",
         r"\cmidrule(lr){3-5}",
         r"Condition & test & fixed styles & familiar diverse & held-out styles & generator \\", r"\midrule"]
    for c in ("zeroshot", "real", "fixed", "diverse", "tdiverse"):
        cells = []
        for s in sets:
            v = A["accuracy"][c][s]
            t = "%.1f" % v
            if c != "zeroshot" and abs(v - best[s]) < 1e-9:
                t = r"\textbf{%s}" % t
            sd = A.get("seed_sd", {}).get(c, {}).get(s)
            cells.append(t + (r"\,{\scriptsize$\pm$%.1f}" % sd if sd is not None else ""))
        L.append("%s & %s \\\\" % (ROW[c], " & ".join(cells)))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(REP, "results_table.tex"), "w", encoding="utf-8").write("\n".join(caption_below(L)) + "\n")

    rows = [("real", "fixed", "Real only $\\rightarrow$ +Fixed styles"), ("real", "diverse", "Real only $\\rightarrow$ +Diverse styles"),
            ("fixed", "diverse", "+Fixed styles $\\rightarrow$ +Diverse styles"),
            ("diverse", "tdiverse", "+Diverse styles $\\rightarrow$ +Template wording")]
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Planned contrasts: difference in accuracy (points) between two conditions, with paired bootstrap 95\% "
         r"confidence intervals over charts (5,000 resamples). Intervals that exclude zero are in bold.}", r"\label{tab:contrasts}",
         r"\setlength{\tabcolsep}{2.8pt}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r"Contrast & ChartQA test & Syn.\ fixed styles & Syn.\ familiar diverse & Syn.\ held-out styles & Template-only gen. \\",
         r"\midrule"]
    for a, b, name in rows:
        cells = []
        for s in sets:
            v = A["contrasts"]["%s->%s|%s" % (a, b, s)]
            t = "%s %s" % (sg(v["diff"]), ci(v["ci95"]).replace("$[", r"{\scriptsize$[").replace("]$", "]$}"))
            cells.append(r"{\bfseries\boldmath %s}" % t if v["ci95"][0] > 0 or v["ci95"][1] < 0 else t)
        L.append("%s & %s \\\\" % (name, " & ".join(cells)))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(REP, "contrasts_table.tex"), "w", encoding="utf-8").write("\n".join(caption_below(L)) + "\n")

    s = "syn_test_heldout"
    n = A["by_heldout_attr"]["fixed"]["n"]
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
         r"\caption{Held-out-style test broken down (accuracy, \%%, mean over seeds). Reading: value lookup, highest, "
         r"lowest, second/third highest, comparison, yes/no and count-above-threshold questions; arithmetic: "
         r"differences, sums, averages, totals, ranges and ratios. "
         r"A chart can carry several held-out attributes (dark: %s questions, monospace: %s, warm: %s). "
         r"Last column: the same questions in plain template wording (--: not evaluated).}" % (fmt_int(n["dark"]), fmt_int(n["mono_font"]), fmt_int(n["warm_palette"])),
         r"\label{tab:breakdown}", r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Question type} & \multicolumn{3}{c}{Held-out attribute} & Template- \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
         r"Condition & Read. & Arith. & Dark & Mono & Warm & worded Q. \\", r"\midrule"]
    short = {"zeroshot": "Zero-shot", "real": "Real only", "fixed": "+Fixed styles", "diverse": "+Diverse styles", "tdiverse": "+Template wording"}
    for c in ("zeroshot", "real", "fixed", "diverse", "tdiverse"):
        g, at = A["by_group"][c][s], A["by_heldout_attr"][c]
        w = A.get("wording", {}).get(c, {}).get(s)
        L.append("%s & %.1f & %.1f & %.1f & %.1f & %.1f & %s \\\\" % (short[c], g["reading"], g["arithmetic"], at["dark"],
                 at["mono_font"], at["warm_palette"], "%.1f" % w["template"] if w else "--"))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(REP, "breakdown_table.tex"), "w", encoding="utf-8").write("\n".join(caption_below(L)) + "\n")


def fig_styles():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import chartgen as cg
    import data_build as db
    db.LLM = os.path.join(HERE, "llm_data")
    test = db.llm_split("test")
    i = next(k for k, (t, _) in enumerate(test) if "series" not in t and len(t["categories"]) >= 5)
    tmp = os.path.join(REP, "_tmp_style")
    os.makedirs(tmp, exist_ok=True)
    paths = []
    for mode in ("fixed", "diverse", "heldout"):
        st = db.styles_for(len(test), mode, db.SEEDS["test"])[i]
        p = os.path.join(tmp, mode + ".png")
        cg.render(test[i][0], st, p)
        paths.append(p)
    ims = [Image.open(p).convert("RGB") for p in paths]
    plt.rcdefaults()                                   # chartgen leaves the last chart's font in rcParams
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.15))
    for ax, im, lab in zip(axs, ims, ("Fixed style", "Familiar diverse style", "Held-out style")):
        ax.imshow(im)
        ax.set_title(lab, fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(REP, "fig_styles.png"), dpi=250, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(3.2, 6.6))     # stacked version for the title slide (white titles on dark)
    for ax, im, lab in zip(axs, ims, ("Fixed style", "Familiar diverse style", "Held-out style")):
        ax.imshow(im)
        ax.set_title(lab, fontsize=9, color="white")
        ax.axis("off")
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(os.path.join(REP, "fig_styles_vertical.png"), dpi=250, transparent=True)
    plt.close(fig)
    shutil.rmtree(tmp)
    q = test[i][1][0]
    print("fig_styles: table %d, e.g. Q: %s -> %s" % (i, q["q_llm"], q["answer"]))


EXAMPLES = [69, 1274, 592, 4]   # held-out-style questions: two diverse wins, one fixed win, one all-wrong (see report)


def fig_examples():
    """Exact held-out test images (downloaded from the VM) with seed-0 predictions of three models."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import smol_common as sc
    d = os.path.join(RES, "examples")
    if not all(os.path.exists(os.path.join(d, "q%d.png" % i)) for i in EXAMPLES):
        print("fig_examples: images missing, skipped")
        return
    ev = {t: {r["id"]: r for r in map(json.loads, open(os.path.join(RES, "eval", t, "syn_test_heldout.jsonl")))}
          for t in ("zeroshot_r1024", "fixed_s0", "diverse_s0")}
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    k = len(EXAMPLES)
    fig = plt.figure(figsize=(7.2, 2.6))
    w = 1.0 / k
    for j, i in enumerate(EXAMPLES):
        r = ev["diverse_s0"][str(i)]
        ai = fig.add_axes([j * w + 0.006, 0.39, w - 0.012, 0.605])     # image: as large as the column allows
        ai.imshow(Image.open(os.path.join(d, "q%d.png" % i)).convert("RGB"))
        ai.set_anchor("S")
        ai.axis("off")
        a = fig.add_axes([j * w + 0.01, 0.0, w - 0.02, 0.37])
        a.axis("off")
        lines = [(textwrap.fill(r["q"], 33), "black", "normal"), ("Answer: %s" % r["a"], "black", "bold")]
        for name, t in (("Zero-shot", "zeroshot_r1024"), ("+Fixed styles", "fixed_s0"), ("+Diverse styles", "diverse_s0")):
            p = ev[t][str(i)]
            ok = sc.relaxed_synthetic(p["a"], p["pred"])
            assert ok == p["correct"]
            lines.append(("%s: %s %s" % (name, p["pred"], "✓" if ok else "✗"), "#1a7f37" if ok else "#c62828", "normal"))
        y = 1.0
        for text, col, wt in lines:
            a.text(0.0, y, text, fontsize=6.3, color=col, weight=wt, va="top", ha="left", transform=a.transAxes)
            y -= 0.105 * (text.count("\n") + 1) + 0.025
    fig.savefig(os.path.join(REP, "fig_examples.png"), dpi=250)
    plt.close(fig)
    print("fig_examples:", EXAMPLES)


if __name__ == "__main__":
    os.makedirs(REP, exist_ok=True)
    m = numbers()
    print("numbers.tex:", len(m), "macros")
    fig_styles()
    fig_examples()
    for f in ("fig_accuracy.png", "fig_style_drop.png"):
        if os.path.exists(os.path.join(RES, f)):
            shutil.copy(os.path.join(RES, f), os.path.join(REP, f))
