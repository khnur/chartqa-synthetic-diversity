# -*- coding: utf-8 -*-
"""Extra assets for the CVPR-format report (writes only new files; existing results and figures are read, not changed):

report/fig_loss.png        training loss: the 12 main runs (left) and the follow-up runs (right; longer worked-calculation
                           targets, so their loss is not comparable with the left panel)
report/fig_by_op.png       held-out-style accuracy per question operation (zero-shot, +Fixed, +Diverse, combined model,
                           combined model + calculator), operations grouped as in analyze_push.GROUPS
report/lr_table.tex        the learning-rate sweep (validation accuracy and its two components)
report/extra_numbers.tex   \\X... macros for the numbers the captions and text cite

Run: python -X utf8 make_extra_figs.py
"""
import ast
import glob
import json
import os
import re
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import analyze as an
import analyze_push as ap
from make_report_assets import ROW, caption_below, fmt_int, tex_lr

HERE = os.path.dirname(os.path.abspath(__file__))
RES, PUSH, REP = (os.path.join(HERE, d) for d in ("results", "results_push", "report"))
COLS = {"zeroshot": "#9aa3b5", "real": "#4e79a7", "fixed": "#f3a712", "diverse": "#17a398", "tdiverse": "#e4572e"}  # analyze.figures
COMB, CALC = "#3f3d99", "#c9c7ee"            # combined follow-up model; its calculator gain (outlined segment)
K = 5                                        # moving-average window, in logged points
DPI = 300
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titlesize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
M = {}                                       # macro name -> LaTeX text


def smooth(y, k=K):
    """Trailing moving average over the last k logged points (fewer at the start)."""
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


def curves(logs):
    """[log, ...] -> (steps, smoothed losses as a seeds x points array)."""
    steps = [d["step"] for d in logs[0]]
    assert all([d["step"] for d in L] == steps for L in logs), "seeds logged different steps"
    return np.array(steps), np.array([smooth([d["loss"] for d in L]) for L in logs])


def fig_loss():
    main = {c: [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "train_logs", c + "_s*.json")))]
            for c in ("real", "fixed", "diverse", "tdiverse")}
    push = {}   # follow-up loss logs, extracted from adapters_push.zip (not in git: >100 MB)
    for p in sorted(glob.glob(os.path.join(PUSH, "train_logs", "*.json"))):
        push.setdefault(os.path.basename(p)[:-5].rsplit("_s", 1)[0], []).append(json.load(open(p)))
    assert sorted(push) == ["cot", "cot44", "vis", "viscot"] and len(push["viscot"]) == 3, sorted(push)
    push = {c: push[c] for c in ("vis", "cot", "cot44", "viscot")}          # legend order
    info = json.load(open(os.path.join(RES, "train_info", "diverse_s0.json")))
    labels = {"vis": "Image-encoder LoRA", "cot": "Worked calculations", "cot44": "Worked calc., 4×4 (control)",
              "viscot": "Combined (3 seeds)"}
    style = {"vis": ("#59a14f", "-"), "cot": ("#b07aa1", "-"), "cot44": ("#b07aa1", (0, (3, 1.5))), "viscot": (COMB, "-")}
    fig, axs = plt.subplots(1, 2, figsize=(3.25, 2.35), layout="constrained")
    fin = {}
    for ax, runs, title in ((axs[0], main, "Main runs (short answers)"), (axs[1], push, "Follow-up runs")):
        for c, logs in runs.items():
            x, Y = curves(logs)
            col, ls = (COLS[c], "-") if c in COLS else style[c]
            if len(Y) > 1:
                for y in Y:
                    ax.plot(x, y, color=col, lw=0.5, alpha=0.3)
            ax.plot(x, Y.mean(0), color=col, lw=1.1, ls=ls, label=ROW.get(c) or labels[c])
            fin[c] = Y[:, -1]                    # each seed's final smoothed loss
        ax.set_title(title, pad=3)
        ax.set_xlabel("Optimizer step")
        ax.set_xlim(0, info["steps"])
        ax.set_xticks(range(0, info["steps"], 300))
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, frameon=False, handlelength=1.6,
                  borderaxespad=0, labelspacing=0.3)
    axs[0].set_ylabel("Training loss (smoothed)")
    fig.savefig(os.path.join(REP, "fig_loss.png"), dpi=DPI)
    plt.close(fig)
    every = int(np.diff(x[:-1]).min())
    assert np.all(np.diff(x[:-1]) == every)
    M.update(XLossLogEvery=str(every), XLossWindow=str(K), XLossWindowSteps=str(K * every), XLossSteps=str(info["steps"]),
             XLossSeedsVisCot=str(len(push["viscot"])))
    name = {"real": "Real", "fixed": "Fixed", "diverse": "Diverse", "tdiverse": "Tdiverse", "vis": "Vis", "cot": "Cot",
            "cot44": "CotQ", "viscot": "VisCot"}           # CotQ = cot44, as in numbers.tex
    for c, v in fin.items():
        M["XLossFinal" + name[c]] = "%.2f" % v.mean()
    M["XLossSeedRangeMax"] = "%.2f" % max(np.ptp(fin[c]) for c in main)
    M["XLossCondRangeSyn"] = "%.2f" % np.ptp([fin[c].mean() for c in ("fixed", "diverse", "tdiverse")])


# operation order within each group (single-series first, then grouped bars, marked with an asterisk)
OPS = [("lookup", "lookup"), ("argmax", "highest"), ("argmin", "lowest"), ("compare", "larger of two"), ("yesno", "yes/no"),
       ("s_lookup", "lookup*"), ("s_argmax", "highest*"), ("s_argmin", "lowest*"),
       ("s_which", "which series*"), ("s_yesno", "yes/no*"), ("rank", "2nd/3rd highest"),
       ("count_above", "count above"), ("diff", "difference"), ("sum", "sum"), ("average", "average"), ("total", "total"),
       ("range", "range"), ("ratio", "ratio"), ("s_diff", "difference*"), ("s_total", "total*"),
       ("s_average", "average*")]
GROUP_NAMES = {"reading": "Reading", "rank_count": "Rank/count", "arithmetic": "Arithmetic"}


def fig_by_op():
    s = "syn_test_heldout"
    A = json.load(open(os.path.join(RES, "analysis.json")))
    P = json.load(open(os.path.join(PUSH, "push_analysis.json")))
    R = {c: ap.mean_over_seeds(ap.runs(c, "viscot_s*", s)) for c in ("viscot", "viscot_calc")}
    acc = {c: A["by_op"][c][s] for c in ("zeroshot", "fixed", "diverse")}
    for c, d in R.items():
        acc[c] = {op: ap.acc(d, lambda r, op=op: r["op"] == op) for op in sorted({r["op"] for r in d.values()})}
        assert all(abs(acc[c][op] - P["by_op"][c][s][op]) < 1e-9 for op in acc[c]), c      # = analyze_push's own result
    n = {op: sum(r["op"] == op for r in R["viscot"].values()) for op, _ in OPS}
    n_main = an.load(an.ZS_TAG, s)
    assert n == {op: sum(r["op"] == op for r in n_main.values()) for op, _ in OPS}           # same questions on both VMs
    group = {op: next(g for g, f in ap.GROUPS if f({"op": op})) for op, _ in OPS}
    gi = [g for g, _ in ap.GROUPS]
    ops = sorted(OPS, key=lambda o: gi.index(group[o[0]]))                                   # stable: keeps OPS order
    assert {o for o, _ in ops} == set(acc["zeroshot"]) == set(acc["viscot"]), "operations differ from OPS"
    gain = {op: acc["viscot_calc"][op] - acc["viscot"][op] for op, _ in ops}
    assert min(gain.values()) > -1e-9, "calculator lowers an operation: draw it as its own bar"

    fig, ax = plt.subplots(figsize=(6.875, 2.2), layout="constrained")
    x = np.arange(len(ops))
    bars = [("zeroshot", ROW["zeroshot"]), ("fixed", ROW["fixed"]), ("diverse", ROW["diverse"]), ("viscot", None)]
    w = 0.8 / len(bars)
    for j, (c, lab) in enumerate(bars):
        xs = x + (j - (len(bars) - 1) / 2) * w
        ys = [acc[c][op] for op, _ in ops]
        ax.bar(xs, ys, width=w, color=COLS.get(c, COMB), linewidth=0)
        if c == "viscot":
            g = [gain[op] for op, _ in ops]
            ax.bar(xs, g, bottom=ys, width=w, color=CALC, edgecolor=COMB, linewidth=[0.5 if v > 1e-9 else 0 for v in g])
    ax.set_xticks(x)
    ax.set_xticklabels(["%s (%d)" % (lab, n[op]) for op, lab in ops], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(ops) - 0.4)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    for g in gi:                                         # group separators and names
        idx = [k for k, (op, _) in enumerate(ops) if group[op] == g]
        if idx[0]:
            ax.axvline(idx[0] - 0.5, color="#bbbbbb", lw=0.6, ls=(0, (3, 2)))
        ax.text((idx[0] + idx[-1]) / 2, 106, GROUP_NAMES[g], ha="center", va="center", fontsize=7.5, weight="bold")
    handles = [Patch(color=COLS[c], label=lab) for c, lab in bars[:3]] + [
        Patch(color=COMB, label="Combined follow-up model (%d seeds)" % len(ap.runs("viscot", "viscot_s*", s))),
        Patch(facecolor=CALC, edgecolor=COMB, linewidth=0.5, label="+ calculator")]
    ax.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, borderaxespad=0.2,
              handlelength=1.2, columnspacing=1.4)
    fig.savefig(os.path.join(REP, "fig_by_op.png"), dpi=DPI)
    plt.close(fig)
    top = max(gain, key=gain.get)
    M.update(XOpNCompare=str(n["compare"]), XOpNSWhich=str(n["s_which"]), XOpN=fmt_int(sum(n.values())),
             XOpCalcChanged=str(sum(v > 1e-9 for v in gain.values())),
             XOpCalcChangedArith=str(sum(v > 1e-9 and group[op] == "arithmetic" for op, v in gain.items())),
             XOpCalcMaxGain="%.1f" % gain[top], XOpCalcMaxGainOp=dict(OPS)[top].rstrip("*"),
             XOpCalcMaxGainFrom="%.1f" % acc["viscot"][top], XOpCalcMaxGainTo="%.1f" % acc["viscot_calc"][top])


def lr_table():
    log = open(os.path.join(RES, "logs", "choose_lr.log")).read()
    m = re.search(r"validation scores: (\{.*?\}) -> chosen (\S+)", log)
    logged, chosen = ast.literal_eval(m.group(1)), m.group(2)
    jobs = {j["name"]: j["env"] for j in json.load(open(os.path.join(HERE, "jobs.json")))}
    rows, ns = [], {}
    for lr in sorted(logged, key=float):
        S = {k: json.load(open(os.path.join(RES, "eval", "lr1024_" + lr, k + ".summary.json")))
             for k in ("chartqa_val", "syn_val_diverse")}
        cqa, syn = S["chartqa_val"]["acc"], S["syn_val_diverse"]["acc"]
        assert S["chartqa_val"]["acc_bar"] == cqa and S["chartqa_val"]["n_bar"] == S["chartqa_val"]["n"]   # all bar charts
        assert abs((cqa + syn) / 2 - logged[lr]) < 1e-9, lr              # choose_lr.py's rule reproduced
        ns.setdefault("cqa", set()).add(S["chartqa_val"]["n"])
        ns.setdefault("syn", set()).add(S["syn_val_diverse"]["n"])
        rows.append((lr, cqa, syn, logged[lr]))
    assert chosen == max(logged, key=logged.get) and all(len(v) == 1 for v in ns.values())
    env = {k: {jobs["lr1024_" + lr][k] for lr in logged} for k in ("MAX_STEPS", "COND", "SEED")}
    assert all(len(v) == 1 for v in env.values()), env
    steps, cond, seed = (env[k].pop() for k in ("MAX_STEPS", "COND", "SEED"))
    word = "Zero One Two Three Four Five Six Seven Eight Nine".split()
    for lr, cqa, syn, mean in rows:
        mant, exp = ("%.0e" % float(lr)).split("e")
        tag = word[int(mant)] + "E" + word[-int(exp)]                   # 4e-4 -> FourEFour
        M.update({"XLRCqa" + tag: "%.1f" % cqa, "XLRSyn" + tag: "%.1f" % syn, "XLRMean" + tag: "%.1f" % mean})
    M.update(XLRChosen=tex_lr(chosen), XLRSteps=steps, XLRSeed=seed, XLRCqaN=fmt_int(ns["cqa"].pop()),
             XLRSynN=fmt_int(ns["syn"].pop()), XLRCqaSpread="%.1f" % np.ptp([r[1] for r in rows]),
             XLRSynSpread="%.1f" % np.ptp([r[2] for r in rows]))
    b = lambda lr, t: r"\textbf{\boldmath%s}" % t if lr == chosen else t       # \boldmath: the rate is math
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Learning-rate sweep: validation accuracy (\%%) after %s-step runs of the %s condition (seed %s) "
         r"on ChartQA validation bar charts (%s questions) and synthetic validation charts (%s questions). The rule fixed "
         r"before the main runs picks the best mean (bold).}" % (steps, ROW[cond], seed, M["XLRCqaN"], M["XLRSynN"]),
         r"\label{tab:lr}", r"\begin{tabular}{lccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Validation accuracy} & \\", r"\cmidrule(lr){2-3}",
         r"Learning rate & ChartQA (bar) & Synthetic & Mean \\", r"\midrule"]
    L += [" & ".join(b(lr, t) for t in (tex_lr(lr), "%.1f" % cqa, "%.1f" % syn, "%.1f" % mean)) + r" \\"
          for lr, cqa, syn, mean in rows]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(REP, "lr_table.tex"), "w", encoding="utf-8").write("\n".join(caption_below(L)) + "\n")


def _check():
    assert np.allclose(smooth([1, 2, 3, 4, 5, 6], 3), [1, 1.5, 2, 3, 4, 5])
    assert np.allclose(smooth([2.0] * 7), 2.0)


if __name__ == "__main__":
    _check()
    fig_loss()
    fig_by_op()
    lr_table()
    open(os.path.join(REP, "extra_numbers.tex"), "w", encoding="utf-8").write(
        "% generated by make_extra_figs.py from results/ and results_push/: do not edit by hand\n"
        + "".join("\\newcommand{\\%s}{%s}\n" % kv for kv in M.items()))
    for k, v in M.items():
        print(k, "=", v)
