# -*- coding: utf-8 -*-
"""Analysis of the accuracy-push runs (jobs_push.json), all evaluated on one new VM (new software stack, synthetic
test charts re-rendered there):

  zeroshot   the base model                                   (zeroshot_r1024_push)
  diverse    the original +Diverse styles adapters             (ctrl_diverse_s*: re-evaluated on the push VM)
  vis        + LoRA also on the vision encoder and connector  (vis_s*)
  cot        + worked calculations for arithmetic questions   (cot_s*)
  viscot     both                                             (viscot_s*)
  cot_calc / viscot_calc   the cot / viscot outputs with a calculator: the arithmetic expression the model wrote
             is evaluated exactly instead of trusting the model's own result (no retraining)

A question's score is its correctness averaged over the condition's available seeds. Contrasts use analyze.py's
paired bootstrap over charts; the main contrasts also resample training seeds. rebuild_check compares the
re-evaluated baselines with the original evaluations. Question groups: 'arithmetic' is analyze.ARITH (as in the
paper); rank and count_above, which the worked-calculation runs also learned to work out, are their own group.
Writes results_push/push_analysis.json and push_tables.md.
"""
import glob
import json
import os
import re
import zipfile

import numpy as np

import analyze as an
import qa_ops
import smol_common as sc

HERE = os.path.dirname(os.path.abspath(__file__))
PUSH = os.path.join(HERE, "results_push")
OLD = os.path.join(HERE, "results")
CONDS = [("zeroshot", "Zero-shot", "zeroshot_r1024_push"), ("diverse", "+Diverse styles", "ctrl_diverse_s*"),
         ("vis", "+ vision-encoder LoRA", "vis_s*"), ("cot", "+ worked calculations", "cot_s*"),
         ("viscot", "+ both", "viscot_s*"), ("cot_calc", "+ worked calculations + calculator", "cot_s*"),
         ("viscot_calc", "+ both + calculator", "viscot_s*"),
         ("cot44", "+ worked calculations, 4x4 micro-batches (control)", "cot44_s*")]
# cot44 = cot with the image-encoder runs' micro-batching (4 x 4 instead of 8 x 2), so viscot vs cot44 isolates the
# image-encoder LoRA (the loss is a per-micro-batch token mean, so the split re-weights short vs long answers)
BASES = {"viscot": ("diverse", "zeroshot", "cot", "vis", "cot44"), "viscot_calc": ("diverse", "zeroshot", "cot_calc"),
         "cot44": ("diverse", "zeroshot", "cot")}
RANKCOUNT = {"rank", "count_above"}
GROUPS = (("reading", lambda r: r["op"] not in an.ARITH and r["op"] not in RANKCOUNT),
          ("rank_count", lambda r: r["op"] in RANKCOUNT), ("arithmetic", lambda r: r["op"] in an.ARITH))


def load(root, tag, name):
    p = os.path.join(root, "eval", tag, name + ".jsonl")
    if not os.path.exists(p.replace(".jsonl", ".summary.json")):
        return None                                   # the summary is written last: no summary = still running
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["id"]] = dict(r, score=float(r["correct"]))
    return out


def with_calculator(d):
    """Tool use at inference, without retraining: when a worked calculation ends in 'expression = result. Answer:',
    replace the model's own result with the exact value of its expression (only digits, + - * / ( ) are evaluated);
    every other answer is kept as it is."""
    out = {}
    for i, r in d.items():
        pred, raw = r["pred"], r.get("raw", "")
        if "Answer:" in raw:
            parts = raw.rsplit("Answer:", 1)[0].strip().rstrip(".").rpartition(". ")[2].split(" = ")
            expr = parts[-2] if len(parts) >= 2 else ""
            if re.fullmatch(r"[\d.\s+\-*/()]+", expr) and "**" not in expr:
                try:
                    v = abs(eval(expr, {"__builtins__": {}}))
                    # keep the sign of the model's own answer: it often writes "smaller - larger = -x. Answer: x"
                    pred = qa_ops.num(-v if pred.strip().startswith("-") else v)
                except (SyntaxError, ZeroDivisionError, ValueError, TypeError, OverflowError):
                    pass
        ok = sc.relaxed_synthetic(r["a"], pred) if "table_id" in r else sc.relaxed_correctness(r["a"], pred)
        out[i] = dict(r, pred=pred, correct=bool(ok), score=float(ok))
    return out


def runs(cond, pattern, name):
    """Per-seed evaluations of a condition on one test set (calculator applied for *_calc)."""
    tags = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PUSH, "eval", pattern)))
    R = [load(PUSH, t, name) for t in tags]
    R = [r for r in R if r]
    return [with_calculator(r) for r in R] if cond.endswith("_calc") else R


def mean_over_seeds(R):
    if not R:
        return None
    ids = set.intersection(*(set(r) for r in R))
    return {i: dict(R[0][i], score=float(np.mean([r[i]["score"] for r in R]))) for i in ids}


def acc(d, filt=None):
    v = [r["score"] for r in d.values() if filt is None or filt(r)]
    return 100 * float(np.mean(v)) if v else None                # rounded once, when printed


def boot_seeds(Ra, Rb, reps=5000, seed=0):
    """Two-level bootstrap of mean(b) - mean(a): resample each side's training seeds, then charts."""
    ids = sorted(set.intersection(*(set(r) for r in Ra + Rb)), key=str)
    M = [np.array([[r[i]["score"] for i in ids] for r in R]) for R in (Ra, Rb)]
    uk = sorted({an.cluster_key(Ra[0][i]) for i in ids})
    idx = {k: n for n, k in enumerate(uk)}
    k = np.array([idx[an.cluster_key(Ra[0][i])] for i in ids])
    cnt = np.bincount(k, minlength=len(uk))
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        d = M[1][rng.integers(len(M[1]), size=len(M[1]))].mean(0) - M[0][rng.integers(len(M[0]), size=len(M[0]))].mean(0)
        ch = rng.integers(len(uk), size=len(uk))
        out[r] = np.bincount(k, d, len(uk))[ch].sum() / cnt[ch].sum() * 100
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def _listed(text):
    """Values a worked calculation lists ("A = 40, B = 10. 40 - 10 = 30") and its last 'expression = result'."""
    listing, _, calc = text.strip().rstrip(".").rpartition(". ")
    return [float(x) for x in re.findall(r"= (-?\d+(?:\.\d+)?)", listing or calc)], calc


def worked_errors(recs):
    """Where worked-calculation answers to arithmetic questions go wrong (values matched within 1%):
    no_worked     no 'Answer:' in the output
    misread       a listed value occurs nowhere in the table
    wrong_values  all listed values are in the table, but they are not the values the question needs
                  (another bar or series, a bar left out of a total); compared with our own worked target
    arith_slip    exactly the needed values, but the written arithmetic is wrong
    other         needed values and correct arithmetic, yet a wrong answer (wrong operation, order or sign),
                  or a last clause that cannot be evaluated"""
    import data_build as db
    db.LLM = os.path.join(HERE, "llm_data")
    split = db.llm_split("test")                             # table_id indexes this list (data_build.build)
    flat = lambda v: [x for row in v for x in row] if isinstance(v[0], list) else list(v)
    close = lambda a, b: abs(a - b) <= 0.01 * max(abs(b), 1e-9)
    out = dict(n=0, correct=0, no_worked=0, misread=0, wrong_values=0, arith_slip=0, other=0)
    for r in recs:
        if r["op"] not in an.ARITH:
            continue
        out["n"] += 1
        if r["correct"]:
            out["correct"] += 1
            continue
        raw = r.get("raw", "")
        if "Answer:" not in raw:
            out["no_worked"] += 1
            continue
        table, qs = split[r["table_id"]]
        vals, calc = _listed(raw.rsplit("Answer:", 1)[0])
        if any(not any(close(v, t) for t in flat(table["values"])) for v in vals):
            out["misread"] += 1
            continue
        q = next(q for q in qs if q["op"] == r["op"] and r["q"] in (q["q_llm"], q["q_template"]))
        need = _listed(qa_ops.worked(table, q["op"], q["args"]).rsplit("Answer:", 1)[0])[0]
        if len(vals) != len(need) or not all(close(a, b) for a, b in zip(sorted(vals), sorted(need))):
            out["wrong_values"] += 1
            continue
        try:
            lhs, rhs = calc.split(" = ")[-2:]
            ok = close(eval(lhs, {"__builtins__": {}}), float(rhs))
        except Exception:
            out["other"] += 1
            continue
        out["other" if ok else "arith_slip"] += 1
    return out


def main():
    z = os.path.join(PUSH, "results_eval.zip")
    if os.path.exists(z):
        zipfile.ZipFile(z).extractall(PUSH)
    A = dict(accuracy={}, seeds={}, groups={}, by_op={}, contrasts={}, rebuild_check={}, worked={}, calculator={})
    R = {(c, n): runs(c, pat, n) for c, _, pat in CONDS for n in an.SETS}
    data = {k: mean_over_seeds(v) for k, v in R.items()}
    for c, _, _ in CONDS:
        A["seeds"][c] = len(R[(c, "syn_test_heldout")])      # the table's main column
        A["accuracy"][c] = {n: acc(data[(c, n)]) if data[(c, n)] else None for n in an.SETS}
        for n in ("syn_test_diverse", "syn_test_heldout"):
            d = data[(c, n)]
            if d:
                A["groups"].setdefault(c, {})[n] = {g: acc(d, f) for g, f in GROUPS}
                A["by_op"].setdefault(c, {})[n] = {op: acc(d, lambda r, op=op: r["op"] == op) for op in sorted({r["op"] for r in d.values()})}
    for c, _, _ in CONDS[2:]:
        for base in BASES.get(c, ("diverse", "zeroshot")):
            for n in an.SETS:
                a, b = data[(base, n)], data[(c, n)]
                if a and b:
                    v = an.boot_diff(a, b)
                    # seed resampling only when every trained side has several seeds (zero-shot is deterministic)
                    if n == "syn_test_heldout" and len(R[(c, n)]) > 1 and (base == "zeroshot" or len(R[(base, n)]) > 1):
                        v["ci95_seeds"] = boot_seeds(R[(base, n)], R[(c, n)])
                    A["contrasts"]["%s|%s|%s" % (c, base, n)] = v
        for base in ("diverse",) + (("cot", "cot44") if c == "viscot" else ()):
            a, b = data[(base, "syn_test_heldout")], data[(c, "syn_test_heldout")]
            if a and b:
                for g, f in GROUPS:
                    A["contrasts"]["%s|%s|syn_test_heldout|%s" % (c, base, g)] = an.boot_diff(
                        {i: r for i, r in a.items() if f(r)}, {i: r for i, r in b.items() if f(r)})
    for c in ("cot_calc", "viscot_calc"):                  # calculator vs the same model without it
        a, b = data[(c[:-5], "syn_test_heldout")], data[(c, "syn_test_heldout")]
        if a and b:
            v = an.boot_diff(a, b)
            pa, pb = R[(c[:-5], "syn_test_heldout")], R[(c, "syn_test_heldout")]
            fixed = sum(sum(not x[i]["correct"] and y[i]["correct"] for i in x) for x, y in zip(pa, pb)) / len(pa)
            broken = sum(sum(x[i]["correct"] and not y[i]["correct"] for i in x) for x, y in zip(pa, pb)) / len(pa)
            A["calculator"][c] = dict(diff=v["diff"], ci95=v["ci95"], fixed_per_seed=fixed, broken_per_seed=broken)
    # new VM vs original evaluation, same model (seed 0): software stack (ChartQA, identical images) + re-rendering
    for new_tag, old_tag in [("ctrl_diverse_s%d" % s, "diverse_s%d" % s) for s in range(3)] + [("zeroshot_r1024_push", an.ZS_TAG)]:
        for n in an.SETS:
            new, old = load(PUSH, new_tag, n), load(OLD, old_tag, n)
            if new and old:
                ids = [i for i in new if i in old]
                A["rebuild_check"]["%s|%s" % (new_tag, n)] = dict(
                    original=acc(old), push_vm=acc(new), n=len(ids),
                    same_questions=all(new[i]["a"] == old[i]["a"] and new[i].get("op") == old[i].get("op") for i in ids),
                    same_prediction=round(100 * float(np.mean([new[i]["pred"] == old[i]["pred"] for i in ids])), 1))
    # worked calculations (pooled over seeds; counts per seed): how often written, where arithmetic answers go wrong
    for c in ("cot", "viscot", "cot44"):
        Rs = R[(c, "syn_test_heldout")]
        if Rs:
            d = [r for s in Rs for r in s.values()]
            w = lambda rs: round(100 * float(np.mean(["Answer:" in r.get("raw", "") for r in rs])), 1) if rs else None
            A["worked"][c] = dict(worked_ops=w([r for r in d if r["op"] in qa_ops.WORKED_OPS]),
                                  other_ops=w([r for r in d if r["op"] not in qa_ops.WORKED_OPS]),
                                  errors={k: v / len(Rs) for k, v in worked_errors(d).items()}, seeds=len(Rs))
    os.makedirs(PUSH, exist_ok=True)
    json.dump(A, open(os.path.join(PUSH, "push_analysis.json"), "w"), indent=1)
    md = ["# Accuracy-push runs (all on the push VM; mean over seeds, n in brackets)", "",
          "| Model | " + " | ".join(an.SET_NAMES[n] for n in an.SETS) + " |", "|---|" + "---|" * len(an.SETS)]
    for c, lab, _ in CONDS:
        md.append("| %s [%d] | " % (lab, A["seeds"][c]) + " | ".join("-" if v is None else "%.1f" % v for v in A["accuracy"][c].values()) + " |")
    md += ["", "| Model | Held-out reading | Held-out rank/count | Held-out arithmetic |", "|---|---|---|---|"]
    for c, lab, _ in CONDS:
        g = A["groups"].get(c, {}).get("syn_test_heldout")
        if g:
            md.append("| %s | %.1f | %.1f | %.1f |" % (lab, g["reading"], g["rank_count"], g["arithmetic"]))
    md += ["", "| Contrast | Diff | 95% CI (charts) | 95% CI (seeds + charts) |", "|---|---|---|---|"]
    for k, v in A["contrasts"].items():
        s = v.get("ci95_seeds")
        md.append("| %s | %+.1f | [%+.1f, %+.1f] | %s |" % (k, v["diff"], *v["ci95"], "[%+.1f, %+.1f]" % tuple(s) if s else ""))
    md += ["", "Calculator: " + json.dumps(A["calculator"]), "", "Rebuild check: " + json.dumps(A["rebuild_check"]),
           "", "Worked outputs: " + json.dumps(A["worked"])]
    open(os.path.join(PUSH, "push_tables.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
