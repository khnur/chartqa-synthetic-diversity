# -*- coding: utf-8 -*-
"""Analysis of all evaluation results: tables and figures for the final report.

Reads results/eval/<tag>/<set>.jsonl (tags: zeroshot, <cond>_s<seed>). For each condition,
per-question correctness is averaged over seeds; differences between conditions use a paired
bootstrap that resamples whole charts (synthetic: table_id; ChartQA: image), 5,000 draws.
Writes results/analysis.json, results/tables.md and results/fig_*.png.
"""
import collections
import glob
import json
import os
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONDS = ["zeroshot", "real", "fixed", "diverse", "tdiverse"]
NAMES = {"zeroshot": "Zero-shot", "real": "Real only", "fixed": "+Synthetic, fixed styles",
         "diverse": "+Synthetic, diverse styles", "tdiverse": "+Synthetic, diverse, template wording"}
SETS = ["chartqa_test", "syn_test_fixed", "syn_test_diverse", "syn_test_heldout", "tmpl_test_diverse"]
SET_NAMES = {"chartqa_test": "ChartQA test", "syn_test_fixed": "Synthetic, fixed styles",
             "syn_test_diverse": "Synthetic, familiar diverse styles", "syn_test_heldout": "Synthetic, held-out styles",
             "tmpl_test_diverse": "Template-generator charts", "chartqa_val": "ChartQA val (bar)", "syn_val_diverse": "Synthetic val"}


def unzip():
    z = os.path.join(RES, "results_eval.zip")
    if os.path.exists(z):
        zipfile.ZipFile(z).extractall(RES)


def load(tag, name):
    p = os.path.join(RES, "eval", tag, name + ".jsonl")
    if not os.path.exists(p) or not os.path.exists(p.replace(".jsonl", ".summary.json")):
        return None                                   # the summary is written last: no summary = still running
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["id"]] = r
    return out


ZS_TAG = "zeroshot_r1024"          # zero-shot at the same 1024-px resolution as every fine-tuned model
ARITH = {"diff", "sum", "average", "total", "range", "ratio", "s_diff", "s_total", "s_average"}   # needs computation


def tags_for(cond, tq=False):
    """Eval tags of a condition; tq=True: the same models asked the template wording of the synthetic questions."""
    if cond == "zeroshot":
        t = ZS_TAG + ("_tq" if tq else "")
        return [t] if os.path.isdir(os.path.join(RES, "eval", t)) else []
    pat = ("tq_" if tq else "") + cond + "_s*"
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(RES, "eval", pat)))


def per_question(cond, name, tq=False):
    """id -> mean correctness over the condition's seeds (only ids present in every seed)."""
    runs = [load(t, name) for t in tags_for(cond, tq)]
    runs = [r for r in runs if r]
    if not runs:
        return None, 0
    ids = set.intersection(*(set(r) for r in runs))
    first = runs[0]
    return {i: dict(first[i], score=float(np.mean([r[i]["correct"] for r in runs]))) for i in ids}, len(runs)


def cluster_key(rec):
    return ("t%s" % rec["table_id"]) if "table_id" in rec else rec.get("imgname", rec["id"])


def boot_diff(a, b, reps=5000, seed=0):
    """Paired bootstrap of mean(b) - mean(a) over shared questions, resampling charts."""
    ids = sorted(set(a) & set(b))
    keys = [cluster_key(a[i]) for i in ids]
    uk = sorted(set(keys))
    idx = {k: n for n, k in enumerate(uk)}
    d = np.array([b[i]["score"] - a[i]["score"] for i in ids])
    k = np.array([idx[x] for x in keys])
    sums, cnts = np.bincount(k, weights=d, minlength=len(uk)), np.bincount(k, minlength=len(uk))
    draw = np.random.default_rng(seed).integers(len(uk), size=(reps, len(uk)))
    boot = sums[draw].sum(1) / cnts[draw].sum(1) * 100
    # unrounded: the report rounds once, when it prints
    return dict(diff=float(d.mean() * 100), ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                ci_bonf=[float(x) for x in np.percentile(boot, [0.125, 99.875])],   # 99.75%: Bonferroni over 20 contrasts
                n_q=len(ids), n_charts=len(uk))


def boot_interaction(a, b, in_g, reps=5000, seed=0):
    """Paired cluster bootstrap of [mean(b-a) on questions with in_g] - [mean(b-a) on the others]."""
    ids = sorted(set(a) & set(b))
    uk = sorted({cluster_key(a[i]) for i in ids})
    idx = {k: n for n, k in enumerate(uk)}
    k = np.array([idx[cluster_key(a[i])] for i in ids])
    d = np.array([b[i]["score"] - a[i]["score"] for i in ids])
    g = np.array([bool(in_g(a[i])) for i in ids])
    s1, n1 = np.bincount(k[g], d[g], len(uk)), np.bincount(k[g], minlength=len(uk))
    s0, n0 = np.bincount(k[~g], d[~g], len(uk)), np.bincount(k[~g], minlength=len(uk))
    draw = np.random.default_rng(seed).integers(len(uk), size=(reps, len(uk)))
    boot = (s1[draw].sum(1) / n1[draw].sum(1) - s0[draw].sum(1) / n0[draw].sum(1)) * 100
    return dict(diff=float((d[g].mean() - d[~g].mean()) * 100), ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])])


def boot_seeds_and_charts(ca, cb, name, reps=5000, seed=0):
    """Two-level bootstrap of mean(cb) - mean(ca): resample each condition's training seeds, then charts."""
    runs = {c: [load(t, name) for t in tags_for(c)] for c in (ca, cb)}
    ids = sorted(set.intersection(*(set(r) for c in runs for r in runs[c])), key=str)
    M = {c: np.array([[float(r[i]["correct"]) for i in ids] for r in runs[c]]) for c in runs}
    first = runs[ca][0]
    uk = sorted({cluster_key(first[i]) for i in ids})
    idx = {k: n for n, k in enumerate(uk)}
    k = np.array([idx[cluster_key(first[i])] for i in ids])
    cnt = np.bincount(k, minlength=len(uk))
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        d = (M[cb][rng.integers(len(M[cb]), size=len(M[cb]))].mean(0) - M[ca][rng.integers(len(M[ca]), size=len(M[ca]))].mean(0))
        ch = rng.integers(len(uk), size=len(uk))
        out[r] = np.bincount(k, d, len(uk))[ch].sum() / cnt[ch].sum() * 100
    return dict(ci95=[float(x) for x in np.percentile(out, [2.5, 97.5])])


def acc(pq, filt=None):
    v = [r["score"] for r in pq.values() if filt is None or filt(r)]
    return 100 * float(np.mean(v)) if v else None


def main():
    unzip()
    A = dict(accuracy={}, seeds={}, contrasts={}, style_drop={}, by_op={}, by_heldout_attr={}, chartqa_breakdown={},
             by_group={}, group_contrasts={}, wording={}, wording_contrasts={})
    data = {}
    for c in CONDS:
        for s in SETS + ["chartqa_val", "syn_val_diverse"]:
            pq, n = per_question(c, s)
            if pq:
                data[(c, s)] = pq
                A["accuracy"].setdefault(c, {})[s] = acc(pq)
                A["seeds"].setdefault(c, {})[s] = n
    # per-seed spread (for mean +- sd reporting)
    A["seed_sd"] = {}
    for c in CONDS[1:]:
        for s in SETS:
            accs = [100 * np.mean([r["correct"] for r in load(t, s).values()]) for t in tags_for(c) if load(t, s)]
            if len(accs) > 1:
                A["seed_sd"].setdefault(c, {})[s] = round(float(np.std(accs, ddof=1)), 2)
    # ChartQA breakdown
    for c in CONDS:
        pq = data.get((c, "chartqa_test"))
        if pq:
            bar = lambda r: r["chart_type"] in ("v_bar", "h_bar")
            A["chartqa_breakdown"][c] = dict(
                all=acc(pq), human=acc(pq, lambda r: r["origin"] == "human"), augmented=acc(pq, lambda r: r["origin"] == "augmented"),
                bar=acc(pq, bar), bar_human=acc(pq, lambda r: bar(r) and r["origin"] == "human"),
                bar_augmented=acc(pq, lambda r: bar(r) and r["origin"] == "augmented"))
    # contrasts (planned comparisons)
    plan = [("fixed", "diverse"), ("real", "diverse"), ("real", "fixed"), ("diverse", "tdiverse"), ("zeroshot", "real"),
            ("zeroshot", "diverse")]
    for a, b in plan:
        for s in SETS:
            if (a, s) in data and (b, s) in data:
                A["contrasts"]["%s->%s|%s" % (a, b, s)] = boot_diff(data[(a, s)], data[(b, s)])
    # familiar -> held-out style drop for each condition (same tables and questions, paired)
    for c in CONDS:
        if (c, "syn_test_diverse") in data and (c, "syn_test_heldout") in data:
            A["style_drop"][c] = boot_diff(data[(c, "syn_test_diverse")], data[(c, "syn_test_heldout")])
    # by operation and by held-out attribute
    for c in CONDS:
        for s in ("syn_test_diverse", "syn_test_heldout"):
            pq = data.get((c, s))
            if pq:
                ops = sorted({r["op"] for r in pq.values()})
                A["by_op"].setdefault(c, {})[s] = {o: acc(pq, lambda r, o=o: r["op"] == o) for o in ops}
        pq = data.get((c, "syn_test_heldout"))
        if pq:
            A["by_heldout_attr"][c] = dict(
                dark=acc(pq, lambda r: r["style"].get("dark") == "True"),
                mono_font=acc(pq, lambda r: r["style"].get("font") == "DejaVu Sans Mono"),
                warm_palette=acc(pq, lambda r: r["style"].get("palette") == "warm"),
                n=dict(dark=sum(r["style"].get("dark") == "True" for r in pq.values()),
                       mono_font=sum(r["style"].get("font") == "DejaVu Sans Mono" for r in pq.values()),
                       warm_palette=sum(r["style"].get("palette") == "warm" for r in pq.values())))
    # reading vs arithmetic questions on the synthetic tests, and the planned contrasts within each group
    for c in CONDS:
        for s in ("syn_test_fixed", "syn_test_diverse", "syn_test_heldout"):
            pq = data.get((c, s))
            if pq:
                A["by_group"].setdefault(c, {})[s] = dict(reading=acc(pq, lambda r: r["op"] not in ARITH),
                                                          arithmetic=acc(pq, lambda r: r["op"] in ARITH),
                                                          grouped_bars=acc(pq, lambda r: r["multi"]))
    for a, b in plan:
        for s in ("syn_test_heldout", "syn_test_diverse"):
            if (a, s) in data and (b, s) in data:
                for g, f in (("reading", lambda r: r["op"] not in ARITH), ("arithmetic", lambda r: r["op"] in ARITH)):
                    da = {k: v for k, v in data[(a, s)].items() if f(v)}
                    db = {k: v for k, v in data[(b, s)].items() if f(v)}
                    A["group_contrasts"]["%s->%s|%s|%s" % (a, b, s, g)] = boot_diff(da, db)
    # wording 2x2: models trained on Llama vs template wording, tested on both wordings of the same questions
    for s in ("syn_test_diverse", "syn_test_heldout"):
        for c in ("zeroshot", "diverse", "tdiverse"):
            pq, n = per_question(c, s, tq=True)
            if pq and (c, s) in data:
                data[(c, s, "tq")] = pq
                A["wording"].setdefault(c, {})[s] = dict(llm=A["accuracy"][c][s], template=acc(pq), n_seeds=n)
                A["wording_contrasts"]["%s|%s|llm->template" % (c, s)] = boot_diff(data[(c, s)], pq)
        if ("diverse", s, "tq") in data and ("tdiverse", s, "tq") in data:
            A["wording_contrasts"]["diverse->tdiverse|%s|template" % s] = boot_diff(data[("diverse", s, "tq")],
                                                                                   data[("tdiverse", s, "tq")])
    # drop to held-out styles measured from each model's OWN training looks (fixed: its 3 looks; diverse: familiar diverse)
    own = {"fixed": "syn_test_fixed", "diverse": "syn_test_diverse"}
    if all((c, s) in data and (c, "syn_test_heldout") in data for c, s in own.items()):
        A["own_drop"] = {c: boot_diff(data[(c, s)], data[(c, "syn_test_heldout")]) for c, s in own.items()}
        drop = lambda c, s: {i: dict(r, score=data[(c, "syn_test_heldout")][i]["score"] - r["score"]) for i, r in data[(c, s)].items()}
        A["own_drop"]["diverse_minus_fixed"] = boot_diff(drop("fixed", own["fixed"]), drop("diverse", own["diverse"]))
        # how much of the fixed model's loss already happens on familiar diverse looks (no held-out value in them)
        A["own_drop"]["fixed_to_familiar"] = boot_diff(data[("fixed", "syn_test_fixed")], data[("fixed", "syn_test_diverse")])
        A["drop_diff"] = {"%s->diverse" % c: boot_diff(drop(c, "syn_test_diverse"), drop("diverse", "syn_test_diverse"))
                          for c in ("real", "fixed") if (c, "syn_test_diverse") in data}
    # is the fixed->diverse gain on held-out styles larger for reading than for arithmetic questions?
    s = "syn_test_heldout"
    if ("fixed", s) in data and ("diverse", s) in data:
        A["interaction_read_minus_arith"] = boot_interaction(data[("fixed", s)], data[("diverse", s)], lambda r: r["op"] not in ARITH)
        attrs = {"dark": lambda r: r["style"].get("dark") == "True", "mono_font": lambda r: r["style"].get("font") == "DejaVu Sans Mono",
                 "warm_palette": lambda r: r["style"].get("palette") == "warm"}
        A["attr_contrasts"] = {k: boot_diff({i: v for i, v in data[("fixed", s)].items() if f(v)},
                                            {i: v for i, v in data[("diverse", s)].items() if f(v)}) for k, f in attrs.items()}
        A["main_contrast_seeds_and_charts"] = boot_seeds_and_charts("fixed", "diverse", s)
    json.dump(A, open(os.path.join(RES, "analysis.json"), "w"), indent=1)
    tables_md(A)
    figures(A)
    return A


def tables_md(A):
    L = ["# Results tables", "", "## Accuracy (%) by condition and test set (mean over seeds; n seeds in brackets)", "",
         "| Condition | " + " | ".join(SET_NAMES[s] for s in SETS) + " |", "|---|" + "---|" * len(SETS)]
    for c in CONDS:
        if c in A["accuracy"]:
            row = []
            for s in SETS:
                v = A["accuracy"][c].get(s)
                sd = A.get("seed_sd", {}).get(c, {}).get(s)
                row.append("—" if v is None else ("%.1f" % v) + (" ± %.1f" % sd if sd else "") + " [%d]" % A["seeds"][c][s])
            L.append("| %s | %s |" % (NAMES[c], " | ".join(row)))
    L += ["", "## ChartQA test breakdown (%)", "", "| Condition | All | Human | Augmented | Bar | Bar human | Bar augmented |",
          "|---|---|---|---|---|---|---|"]
    for c, b in A["chartqa_breakdown"].items():
        L.append("| %s | %s |" % (NAMES[c], " | ".join("%.1f" % b[k] for k in ("all", "human", "augmented", "bar", "bar_human", "bar_augmented"))))
    L += ["", "## Planned contrasts (difference in points, paired bootstrap 95% CI over charts)", "",
          "| Contrast | Test set | Diff | 95% CI | Questions | Charts |", "|---|---|---|---|---|---|"]
    for k, v in A["contrasts"].items():
        ab, s = k.split("|")
        a, b = ab.split("->")
        L.append("| %s → %s | %s | %+.1f | [%+.1f, %+.1f] | %d | %d |" % (NAMES[a], NAMES[b], SET_NAMES[s], v["diff"], v["ci95"][0], v["ci95"][1], v["n_q"], v["n_charts"]))
    L += ["", "## Familiar → held-out style drop (points, paired 95% CI)", "", "| Condition | Drop | 95% CI |", "|---|---|---|"]
    for c, v in A["style_drop"].items():
        L.append("| %s | %+.1f | [%+.1f, %+.1f] |" % (NAMES[c], v["diff"], v["ci95"][0], v["ci95"][1]))
    if A["wording"]:
        L += ["", "## Question wording: Llama vs template wording of the same test questions (%)", "",
              "| Condition | Test set | Llama wording | Template wording | Seeds |", "|---|---|---|---|---|"]
        for c, d in A["wording"].items():
            for s, v in d.items():
                L.append("| %s | %s | %.1f | %.1f | %d |" % (NAMES[c], SET_NAMES[s], v["llm"], v["template"], v["n_seeds"]))
        L += ["", "| Wording contrast | Diff | 95% CI |", "|---|---|---|"]
        for k, v in A["wording_contrasts"].items():
            L.append("| %s | %+.1f | [%+.1f, %+.1f] |" % (k, v["diff"], v["ci95"][0], v["ci95"][1]))
    open(os.path.join(RES, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def figures(A):
    conds = [c for c in CONDS if c in A["accuracy"]]
    if not conds:
        return
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    cols = {"zeroshot": "#9aa3b5", "real": "#4e79a7", "fixed": "#f3a712", "diverse": "#17a398", "tdiverse": "#e4572e"}
    sets = [s for s in SETS if any(s in A["accuracy"][c] for c in conds)]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    w = 0.8 / len(conds)
    for j, c in enumerate(conds):
        ys = [A["accuracy"][c].get(s, np.nan) for s in sets]
        ax.bar(np.arange(len(sets)) + (j - (len(conds) - 1) / 2) * w, ys, width=w, color=cols[c], label=NAMES[c])
    ax.set_xticks(np.arange(len(sets)))
    ax.set_xticklabels([SET_NAMES[s].replace(", ", ",\n") for s in sets])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_accuracy.png"), dpi=200)
    plt.close(fig)
    if A["style_drop"]:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        cs = [c for c in conds if c in A["style_drop"]]
        for k, c in enumerate(cs):
            fa, ho = A["accuracy"][c].get("syn_test_diverse"), A["accuracy"][c].get("syn_test_heldout")
            ax.plot([fa, ho], [k, k], color="#bbbbbb", zorder=1)
            ax.scatter([fa], [k], color=cols[c], marker="o", zorder=2)
            ax.scatter([ho], [k], color=cols[c], marker="s", facecolor="white", zorder=2)
        ax.set_yticks(range(len(cs)))
        ax.set_yticklabels([NAMES[c] for c in cs], fontsize=7)
        ax.set_xlabel("Accuracy (%): ● familiar  □ held-out styles")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "fig_style_drop.png"), dpi=200)
        plt.close(fig)


def _check():
    """Self-check of the paired bootstrap: identical runs give exactly 0, a known shift is recovered."""
    a = {str(i): dict(id=str(i), table_id=i // 4, score=float(i % 2)) for i in range(400)}
    assert boot_diff(a, a) == dict(diff=0.0, ci95=[0.0, 0.0], ci_bonf=[0.0, 0.0], n_q=400, n_charts=100)
    b = {k: dict(v, score=1.0) for k, v in a.items()}
    r = boot_diff(a, b)
    assert r["diff"] == 50.0 and r["ci95"][0] <= 50.0 <= r["ci95"][1]
    # interaction: a +100-point shift on the in-group questions only (odd ids, already 1 -> stays 1: use even ids)
    g = lambda rec: int(rec["id"]) % 2 == 0
    c = {k: dict(v, score=1.0 if g(v) else v["score"]) for k, v in a.items()}
    r = boot_interaction(a, c, g)
    assert abs(r["diff"] - 100.0) < 1e-9 and r["ci95"] == [100.0, 100.0], r


if __name__ == "__main__":
    _check()
    A = main()
    import sys; sys.stdout.reconfigure(encoding="utf-8")   # Windows console is cp1251
    print(open(os.path.join(RES, "tables.md"), encoding="utf-8").read())
