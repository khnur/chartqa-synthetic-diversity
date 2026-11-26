# -*- coding: utf-8 -*-
"""Question operations for chart tables: what a question asks, its exact answer, and a plain
template wording. The LLM only rewrites the wording; answers always come from compute().

A table is {"title", "categories", "values", "kind", optional "series", "unit"}. Single-series
values are a list; grouped values are a series x category list of lists.
"""
import numpy as np

SINGLE_OPS = {
    "lookup":     ("a",),            # value of category a
    "argmax":     (),                # category with the highest value
    "argmin":     (),
    "compare":    ("a", "b"),        # which of a, b is greater
    "yesno":      ("a", "b"),        # is a greater than b? Yes/No
    "diff":       ("a", "b"),        # |a - b|
    "sum":        ("a", "b"),        # a + b
    "average":    (),                # mean of all values
    "total":      (),                # sum of all values
    "rank":       ("k",),            # k-th highest category (k = 2 or 3)
    "count_above": ("t",),           # number of categories with value > t
    "range":      (),                # max - min
    "ratio":      ("a", "b"),        # a / b
}
SERIES_OPS = {
    "s_lookup":   ("a", "s"),        # value of category a in series s
    "s_argmax":   ("s",),            # category with the highest value in series s
    "s_argmin":   ("s",),
    "s_diff":     ("a", "s", "r"),   # |value(a, s) - value(a, r)|
    "s_total":    ("a",),            # sum over series for category a
    "s_which":    ("a",),            # series with the highest value for category a
    "s_yesno":    ("a", "s", "r"),   # is value(a, s) greater than value(a, r)? Yes/No
    "s_average":  ("s",),            # mean over categories in series s
}
SYMMETRIC = {"compare", "diff", "sum", "s_diff"}       # argument order does not change the answer
SYMMETRIC_KEYS = {"compare": ("a", "b"), "diff": ("a", "b"), "sum": ("a", "b"), "s_diff": ("s", "r")}


def num(x):
    """Answer string for a computed number: integer if whole, else at most 2 decimals."""
    x = round(float(x), 2)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else ("%.2f" % x).rstrip("0").rstrip(".")


def fmt_value(v, kind):
    return str(int(round(v))) if kind == "int" else "%.1f" % v


def _gap(vals):
    vals = np.asarray(vals, dtype=float)
    return 0.06 * (vals.max() - vals.min() + 1e-9)


def compute(table, op, args):
    """Exact answer of an operation, or None if the question would be ambiguous."""
    C = table["categories"]
    k = table["kind"]
    if op in SINGLE_OPS:
        V = np.asarray(table["values"], dtype=float)
        ix = lambda name: C.index(name)
        if op == "lookup":
            return fmt_value(V[ix(args["a"])], k)
        if op == "argmax":
            return C[int(np.argmax(V))]
        if op == "argmin":
            return C[int(np.argmin(V))]
        a, b = (V[ix(args["a"])], V[ix(args["b"])]) if "b" in args else (None, None)
        if op in ("compare", "yesno") and abs(a - b) < _gap(V):
            return None                                   # bars too close to tell apart
        if op == "compare":
            return args["a"] if a > b else args["b"]
        if op == "yesno":
            return "Yes" if a > b else "No"
        if op == "diff":
            return num(abs(a - b))
        if op == "sum":
            return num(a + b)
        if op == "ratio":
            return num(a / b) if b > 0 else None
        if op == "average":
            return num(V.mean())
        if op == "total":
            return num(V.sum())
        if op == "range":
            return num(V.max() - V.min())
        if op == "rank":
            return C[int(np.argsort(V)[::-1][int(args["k"]) - 1])]
        if op == "count_above":
            t = float(args["t"])
            if np.min(np.abs(V - t)) < _gap(V):
                return None                               # threshold too close to a bar
            return str(int(np.sum(V > t)))
    else:
        S = table["series"]
        V = np.asarray(table["values"], dtype=float)      # series x categories
        ca = C.index(args["a"]) if "a" in args else None
        if op == "s_lookup":
            return fmt_value(V[S.index(args["s"]), ca], k)
        if op in ("s_argmax", "s_argmin", "s_average"):
            row = V[S.index(args["s"])]
            return (C[int(np.argmax(row))] if op == "s_argmax" else
                    C[int(np.argmin(row))] if op == "s_argmin" else num(row.mean()))
        col = V[:, ca]
        if op == "s_total":
            return num(col.sum())
        if op == "s_which":
            if np.min(np.diff(np.sort(col))) < _gap(V):
                return None
            return S[int(np.argmax(col))]
        x, y = V[S.index(args["s"]), ca], V[S.index(args["r"]), ca]
        if op == "s_diff":
            return num(abs(x - y))
        if op == "s_yesno":
            return None if abs(x - y) < _gap(V) else ("Yes" if x > y else "No")
    raise ValueError(op)


WORKED_OPS = {"diff", "sum", "ratio", "average", "total", "range", "rank", "count_above", "s_diff", "s_total", "s_average"}


def worked(table, op, args):
    """Training target with a worked calculation for arithmetic operations (None for reading ones):
    the chart values the question needs, the arithmetic on them, then 'Answer: <exact answer>'."""
    ans = compute(table, op, args)
    if ans is None or op not in WORKED_OPS:
        return None
    C, f = table["categories"], (lambda v: fmt_value(v, table["kind"]))
    listing = lambda names, vals: ", ".join("%s = %s" % (n, f(v)) for n, v in zip(names, vals))
    plus = lambda vals: " + ".join(f(v) for v in vals)
    if op in SINGLE_OPS:
        V = [float(x) for x in table["values"]]
        if op in ("diff", "sum", "ratio"):
            pair = [(args["a"], V[C.index(args["a"])]), (args["b"], V[C.index(args["b"])])]
            if op == "diff":
                pair.sort(key=lambda p: -p[1])                  # larger minus smaller
            (n1, x), (n2, y) = pair
            sign = {"diff": "-", "sum": "+", "ratio": "/"}[op]
            body = "%s. %s %s %s = %s" % (listing([n1, n2], [x, y]), f(x), sign, f(y), ans)
        elif op == "total":
            body = "%s. %s = %s" % (listing(C, V), plus(V), ans)
        elif op == "average":
            body = "%s. (%s) / %d = %s" % (listing(C, V), plus(V), len(V), ans)
        elif op == "range":
            hi, lo = int(np.argmax(V)), int(np.argmin(V))
            body = "Highest: %s = %s. Lowest: %s = %s. %s - %s = %s" % (C[hi], f(V[hi]), C[lo], f(V[lo]), f(V[hi]), f(V[lo]), ans)
        elif op == "rank":
            body = "%s. From highest: %s" % (listing(C, V), ", ".join(C[i] for i in np.argsort(V)[::-1]))
        else:                                                   # count_above
            above = [c for c, v in zip(C, V) if v > float(args["t"])]
            body = "%s. Above %s: %s" % (listing(C, V), args["t"], ", ".join(above) or "none")
    else:
        S, Vm = table["series"], [[float(x) for x in row] for row in table["values"]]
        a = C.index(args["a"]) if "a" in args else None
        if op == "s_diff":
            pair = sorted([(args["s"], Vm[S.index(args["s"])][a]), (args["r"], Vm[S.index(args["r"])][a])], key=lambda p: -p[1])
            (s, x), (r, y) = pair
            body = "%s in %s = %s, in %s = %s. %s - %s = %s" % (args["a"], s, f(x), r, f(y), f(x), f(y), ans)
        elif op == "s_total":
            col = [row[a] for row in Vm]
            body = "%s: %s. %s = %s" % (args["a"], listing(S, col), plus(col), ans)
        else:                                                   # s_average
            row = Vm[S.index(args["s"])]
            body = "%s: %s. (%s) / %d = %s" % (args["s"], listing(C, row), plus(row), len(row), ans)
    return body + ". Answer: " + ans


def _period(s):
    return s[:2].isdigit() or s.startswith("Q")


def template(table, op, args):
    """Plain, unambiguous wording of an operation (also the input the LLM rewrites)."""
    u = "%" if table.get("unit") == "%" else ""
    a, b, s, r = args.get("a"), args.get("b"), args.get("s"), args.get("r")
    sp = lambda x: ("in %s" % x) if _period(x) else ("for %s" % x)
    return {
        "lookup": "What is the value for %s?" % a,
        "argmax": "Which category has the highest value?",
        "argmin": "Which category has the lowest value?",
        "compare": "Which is greater, %s or %s?" % (a, b),
        "yesno": "Is the value for %s greater than the value for %s?" % (a, b),
        "diff": "What is the difference between %s and %s?" % (a, b),
        "sum": "What is the sum of %s and %s?" % (a, b),
        "average": "What is the average value across all categories?",
        "total": "What is the total of all the values?",
        "range": "What is the difference between the highest and the lowest value?",
        "ratio": "What is the ratio of %s to %s?" % (a, b),
        "rank": "Which category has the %s highest value?" % {2: "second", 3: "third"}.get(int(args.get("k", 2)), "second"),
        "count_above": "How many categories have a value above %s%s?" % (args.get("t"), u),
        "s_lookup": ("What is the value for %s %s?" % (a, sp(s))) if s and _period(s) else "What is the %s value for %s?" % (s, a),
        "s_argmax": "Which category has the highest value %s?" % sp(s or ""),
        "s_argmin": "Which category has the lowest value %s?" % sp(s or ""),
        "s_diff": "What is the difference between %s and %s for %s?" % (s, r, a),
        "s_total": "What is the total across all series for %s?" % a,
        "s_which": "Which series has the highest value for %s?" % a,
        "s_yesno": "For %s, is the %s value higher than the %s value?" % (a, s, r),
        "s_average": "What is the average value %s across all categories?" % sp(s or ""),
    }[op]


def sample_ops(table, rng, n=None):
    """Random, answerable operations for a table, each with its answer and template wording."""
    C = table["categories"]
    multi = "series" in table
    pick2 = lambda pool: [str(x) for x in rng.choice(pool, size=2, replace=False)]
    cands = []
    if not multi:
        V = np.asarray(table["values"], dtype=float)
        a, b = pick2(C)
        c, d = pick2(C)
        e, f = sorted(pick2(C), key=lambda x: -V[C.index(x)])     # larger first
        g, h = pick2(C)
        srt = np.sort(V)
        j = int(rng.integers(1, len(C)))
        t = int(np.floor((srt[j - 1] + srt[j]) / 2))
        cands = [("lookup", {"a": str(rng.choice(C))}), ("argmax", {}), ("argmin", {}), ("compare", {"a": a, "b": b}),
                 ("yesno", {"a": c, "b": d}), ("diff", {"a": e, "b": f}), ("sum", {"a": g, "b": h}),
                 ("average", {}), ("total", {}), ("range", {}), ("rank", {"k": int(rng.choice([2, 3])) if len(C) > 3 else 2}),
                 ("count_above", {"t": t}), ("ratio", {"a": a, "b": b})]
    else:
        S = table["series"]
        Vm = np.asarray(table["values"], dtype=float)
        da = str(rng.choice(C))
        s, r = sorted(pick2(S), key=lambda x: -Vm[S.index(x), C.index(da)])   # larger first
        s2, r2 = pick2(S)
        cands = [("s_lookup", {"a": str(rng.choice(C)), "s": str(rng.choice(S))}), ("s_argmax", {"s": str(rng.choice(S))}),
                 ("s_argmin", {"s": str(rng.choice(S))}), ("s_diff", {"a": da, "s": s, "r": r}),
                 ("s_total", {"a": str(rng.choice(C))}), ("s_which", {"a": str(rng.choice(C))}),
                 ("s_yesno", {"a": str(rng.choice(C)), "s": s2, "r": r2}), ("s_average", {"s": str(rng.choice(S))})]
    out = []
    for op, args in cands:
        ans = compute(table, op, args)
        if ans is not None:
            out.append(dict(op=op, args=args, answer=ans, template=template(table, op, args)))
    if n and len(out) > n:
        out = [out[i] for i in sorted(int(x) for x in rng.choice(len(out), size=n, replace=False))]
    return out


def same_op(x, y):
    """Do two operation specs ask the same thing? (used to verify LLM rewrites by round trip)"""
    if x.get("op") == "range" and y.get("op") in ("range", "diff"):
        return True                               # "highest minus lowest" read as a difference
    if x.get("op") != y.get("op"):
        return False
    sig = (SINGLE_OPS.get(x["op"]) or SERIES_OPS.get(x["op"]) or ())
    ax = {k: v for k, v in dict(x.get("args") or {}).items() if k in sig}
    ay = {k: v for k, v in dict(y.get("args") or {}).items() if k in sig} if isinstance(y.get("args"), dict) else {}
    norm = lambda v: str(v).strip().lower().rstrip("%")
    if x["op"] in SYMMETRIC:
        p, q = SYMMETRIC_KEYS[x["op"]]
        if {norm(ax.get(p)), norm(ax.get(q))} != {norm(ay.get(p)), norm(ay.get(q))}:
            return False
        ax.pop(p, None), ax.pop(q, None), ay.pop(p, None), ay.pop(q, None)
    keys = set(ax) | set(ay)
    def eq(k):
        try:
            return abs(float(ax.get(k)) - float(ay.get(k))) < 1e-6
        except (TypeError, ValueError):
            return norm(ax.get(k)) == norm(ay.get(k))
    return all(eq(k) for k in keys)


ANSWER_TYPE = {"argmax": "name", "argmin": "name", "compare": "name", "rank": "name", "s_argmax": "name",
               "s_argmin": "name", "s_which": "name", "yesno": "yes/no", "s_yesno": "yes/no"}   # others: number


def answer_type(op):
    return ANSWER_TYPE.get(op, "number")


def op_catalogue(multi):
    """Operation list shown to the LLM when it maps a question back to an operation."""
    desc = {
        "lookup": "the number shown for category a", "argmax": "NAME of the category with the highest value",
        "argmin": "NAME of the category with the lowest value",
        "compare": "NAME of whichever of a, b is greater", "yesno": "yes/no: is a greater than b",
        "diff": "difference between a and b", "sum": "sum of a and b", "average": "mean of all values",
        "total": "sum of all values", "range": "highest value minus lowest value", "ratio": "a divided by b",
        "rank": "NAME of the k-th highest category (k is 2 or 3)", "count_above": "how many categories are above threshold t",
        "s_lookup": "the number shown for category a in series s",
        "s_argmax": "NAME of the category with the highest value within one series s",
        "s_argmin": "NAME of the category with the lowest value within one series s",
        "s_diff": "difference between series s and r for category a",
        "s_total": "sum across all series for category a",
        "s_which": "NAME of the series (year, quarter or group) in which category a has its highest value",
        "s_yesno": "yes/no: for category a, is series s higher than series r", "s_average": "mean over categories in series s",
    }
    ops = SERIES_OPS if multi else SINGLE_OPS
    return "\n".join('- %s(%s): %s' % (o, ", ".join(a), desc[o]) for o, a in ops.items())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t1 = dict(title="t", categories=["A", "B", "C", "D"], values=[10.0, 40.0, 25.0, 5.0], kind="int")
    assert compute(t1, "diff", {"a": "A", "b": "B"}) == "30" and compute(t1, "rank", {"k": 2}) == "C"
    assert compute(t1, "count_above", {"t": 20}) == "2" and compute(t1, "count_above", {"t": 24}) is None
    assert compute(t1, "ratio", {"a": "B", "b": "A"}) == "4" and compute(t1, "range", {}) == "35"
    t2 = dict(title="t", categories=["X", "Y"], series=["2020", "2021"], values=[[10.0, 50.0], [30.0, 20.0]], kind="int")
    assert compute(t2, "s_which", {"a": "X"}) == "2021" and compute(t2, "s_total", {"a": "Y"}) == "70"
    assert compute(t2, "s_yesno", {"a": "Y", "s": "2020", "r": "2021"}) == "Yes"
    assert same_op({"op": "diff", "args": {"a": "A", "b": "B"}}, {"op": "diff", "args": {"a": "b", "b": "a"}})
    assert not same_op({"op": "yesno", "args": {"a": "A", "b": "B"}}, {"op": "yesno", "args": {"a": "B", "b": "A"}})
    assert same_op({"op": "count_above", "args": {"t": 20}}, {"op": "count_above", "args": {"t": "20%"}})
    assert same_op({"op": "argmin", "args": {}}, {"op": "argmin", "args": {"a": "D"}})
    assert worked(t1, "diff", {"a": "A", "b": "B"}) == "B = 40, A = 10. 40 - 10 = 30. Answer: 30"
    assert worked(t1, "average", {}) == "A = 10, B = 40, C = 25, D = 5. (10 + 40 + 25 + 5) / 4 = 20. Answer: 20"
    assert worked(t1, "rank", {"k": 2}).endswith("From highest: B, C, A, D. Answer: C")
    assert worked(t1, "count_above", {"t": 20}).endswith("Above 20: B, C. Answer: 2")
    assert worked(t2, "s_diff", {"a": "X", "s": "2020", "r": "2021"}) == "X in 2021 = 30, in 2020 = 10. 30 - 10 = 20. Answer: 20"
    assert worked(t1, "lookup", {"a": "A"}) is None and worked(t2, "s_which", {"a": "X"}) is None
    ops = sample_ops(t1, np.random.default_rng(3))
    d = [o for o in ops if o["op"] == "diff"][0]
    assert t1["values"][t1["categories"].index(d["args"]["a"])] > t1["values"][t1["categories"].index(d["args"]["b"])]
    for _ in range(200):
        for op in sample_ops(t1, rng) + sample_ops(t2, rng):
            assert compute(t1 if op["op"] in SINGLE_OPS else t2, op["op"], op["args"]) == op["answer"]
    print("qa_ops self-check passed;", len(sample_ops(t1, rng)), "single ops,", len(sample_ops(t2, rng)), "series ops")
