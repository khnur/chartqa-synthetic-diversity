"""Paired comparison of the synthetic style conditions, with bootstrap CIs.

Every condition renders the same tables with the same questions, so accuracy differences are
paired; we resample whole tables (4 questions each) to respect that clustering. A condition
may be partial (partial_<cond>_preds.csv, from a run that was cut off): then every condition
is compared on the tables finished in all of them.
Reads out/synthetic_<cond>_preds.csv or out/partial_<cond>_preds.csv, writes out/paired_ci.json.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CONDS = ("default", "diverse", "heldout")


# same rule as colab_baseline_eval.py (relaxed_synthetic): 5% numeric tolerance, else exact
def _to_float(text):
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def relaxed_synthetic(target, prediction):
    clean = lambda s: s.strip().rstrip(".").replace("%", "").replace(",", "").strip()
    t, p = clean(target), clean(prediction).strip().rstrip(".").strip()
    pf, tf = _to_float(p), _to_float(t)
    if pf is not None and tf:
        return abs(pf - tf) / abs(tf) <= 0.05
    return p.lower() == t.lower()


def load(cond):
    for name in ("synthetic_%s_preds.csv", "partial_%s_preds.csv"):
        p = os.path.join(OUT, name % cond)
        if os.path.exists(p):
            f = pd.read_csv(p, keep_default_na=False, dtype=str)
            f["table_id"] = f["table_id"].astype(int)
            score = np.array([relaxed_synthetic(a, b) for a, b in zip(f["answer"], f["pred"])], dtype=float)
            if "correct" in f:   # self-check: local scoring reproduces the VM's labels
                assert (score == (f["correct"] == "True")).all(), cond + ": local scoring disagrees with the VM"
            f["correct"] = score
            # keep only tables with all their questions answered
            n = f.groupby("table_id")["question"].transform("size")
            return f[n == 4].sort_values(["table_id"], kind="stable").reset_index(drop=True)
    return None


def paired_ci(base, other, reps=5000, seed=0):
    assert (base["question"].values == other["question"].values).all(), "conditions are not paired"
    d = other["correct"].values - base["correct"].values
    tables = base["table_id"].values
    ids = np.unique(tables)
    per_table = np.array([d[tables == t].sum() for t in ids])
    n_q = np.array([(tables == t).sum() for t in ids])
    idx = np.random.default_rng(seed).integers(len(ids), size=(reps, len(ids)))
    boot = per_table[idx].sum(1) / n_q[idx].sum(1) * 100
    return {"diff": round(d.mean() * 100, 2), "ci95": [round(float(x), 2) for x in np.percentile(boot, [2.5, 97.5])],
            "n_questions": int(len(d)), "n_tables": int(len(ids))}


def summary(f):
    s = {"overall": round(f["correct"].mean() * 100, 2), "n": int(len(f))}
    s.update({"q_" + q: round(g["correct"].mean() * 100, 2) for q, g in f.groupby("qtype")})
    return s


if __name__ == "__main__":
    frames = {c: f for c in CONDS if (f := load(c)) is not None}
    common = set.intersection(*(set(f["table_id"]) for f in frames.values()))
    frames = {c: f[f["table_id"].isin(common)].reset_index(drop=True) for c, f in frames.items()}
    base = frames["default"]
    assert paired_ci(base, base)["diff"] == 0.0 and paired_ci(base, base)["ci95"] == [0.0, 0.0]
    res = {"matched_tables": len(common), "summaries": {c: summary(f) for c, f in frames.items()}}
    for c in frames:
        if c != "default":
            res[c + "_minus_default"] = paired_ci(base, frames[c])
    json.dump(res, open(os.path.join(OUT, "paired_ci.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
