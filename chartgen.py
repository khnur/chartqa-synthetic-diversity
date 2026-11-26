# -*- coding: utf-8 -*-
"""Synthetic bar-chart generator for the Team 6 project.

Each sample is a small data table rendered as a bar chart, plus templated questions
whose answers are computed from the table (never read back from the image).

Visual style is sampled independently of the data, so the same table and questions
can be rendered in many styles. That is the variable the experiment manipulates:
    FIXED_STYLES   - a small, fixed set of looks   (condition 2: limited-style)
    sample_style() - a broad random look          (condition 3: diverse)
HELD_OUT keeps some style combinations out of training for evaluation.

v2 (2026-11) adds, behind options that default to the v1 behaviour:
    - grouped bar charts with 2-3 series and a legend   (sample_table(p_multi=...))
    - harder questions: difference, sum, average, second highest, count above a
      threshold, and series/legend questions             (make_questions(level="all"))
    - varied legend placement (sample_style(v2=True))
    - an automatic check that tick labels and value labels do not overlap (render)
With p_multi=0 and level="basic", tables, questions and draws are identical to v1.
"""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

CATEGORY_POOLS = {
    "countries": ["Austria", "Brazil", "Canada", "Chile", "Denmark", "Egypt", "Finland", "Greece",
                  "India", "Japan", "Kenya", "Mexico", "Norway", "Peru", "Poland", "Spain",
                  "Sweden", "Turkey", "Vietnam", "Zambia"],
    "fruits": ["Apples", "Bananas", "Cherries", "Grapes", "Lemons", "Mangoes", "Oranges",
               "Peaches", "Pears", "Plums", "Melons", "Kiwis"],
    "sectors": ["Energy", "Finance", "Health", "Retail", "Tourism", "Mining", "Farming",
                "Transport", "Education", "Media", "Housing", "Telecom"],
    "platforms": ["Email", "Radio", "Podcasts", "Television", "Newspapers", "Video",
                  "Forums", "Blogs", "Magazines", "Billboards"],
}
TITLES = {
    "countries": ["Average daily screen time by country", "Share of renewable energy by country",
                  "Tourist arrivals by country"],
    "fruits": ["Fruit sales by type", "Fruit exports by type", "Fruit prices by type"],
    "sectors": ["Employment by sector", "Revenue growth by sector", "Investment by sector"],
    "platforms": ["Ad spending by channel", "Audience reach by channel", "Weekly usage by channel"],
}
# series names for grouped bars; years read "in 2020", groups read "for Men"
SERIES_POOLS = [["2019", "2020", "2021"], ["2021", "2022", "2023"], ["2018", "2022"],
                ["Men", "Women"], ["Urban", "Rural"], ["Online", "In-store"], ["Q1", "Q2", "Q3"]]

PALETTES = {
    "tab_blue": ["#1f77b4"],
    "tableau": ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7"],
    "viridis": [matplotlib.colors.to_hex(c) for c in plt.cm.viridis(np.linspace(0.1, 0.9, 8))],
    "warm": ["#9c2a00", "#c8441d", "#e36414", "#f08c3a", "#f6a65a", "#fbc08a", "#d9822b", "#b5541a"],
    "pastel": ["#a1c9f4", "#ffb482", "#8de5a1", "#ff9f9b", "#d0bbff", "#debb9b", "#fab0e4", "#cfcfcf"],
    "grey_accent": ["#7f7f7f"],
    "teal": ["#00796b"],
    "navy": ["#1b2a4a"],
}
FONTS = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "Liberation Sans", "Liberation Serif"]
LEGENDS = ["upper right", "upper left", "outside right", "below"]

# A deliberately plain look: matplotlib defaults, single colour, labels on top.
DEFAULT_STYLE = dict(orientation="v", palette="tab_blue", multicolor=False, font="DejaVu Sans",
                     font_size=11, bar_width=0.8, grid=False, background="white", dark=False,
                     label_pos="outside", sort=None, spines="all", figsize=(6.4, 4.8), title=True,
                     legend="upper right")

# Condition 2: a small, fixed set of looks.
FIXED_STYLES = [
    DEFAULT_STYLE,
    dict(DEFAULT_STYLE, orientation="h"),
    dict(DEFAULT_STYLE, palette="tableau", multicolor=True, grid=True),
]

# Style combinations never used in training, reserved for evaluating generalisation.
HELD_OUT = [("dark", True), ("font", "DejaVu Sans Mono"), ("palette", "warm")]


def available_fonts():
    names = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in FONTS if f in names] or ["DejaVu Sans"]


def is_held_out(style):
    return any(style.get(k) == v for k, v in HELD_OUT)


def sample_style(rng, allow_held_out=False, held_out_only=False, v2=False):
    """Draw a random look. By default rejects held-out combinations (training use).
    v2=True adds random legend placement for grouped bars."""
    fonts = available_fonts()
    while True:
        dark = bool(rng.random() < 0.2)
        s = dict(
            orientation=str(rng.choice(["v", "h"])),
            palette=str(rng.choice(list(PALETTES))),
            multicolor=bool(rng.random() < 0.5),
            font=str(rng.choice(fonts)),
            font_size=int(rng.choice([9, 10, 11, 12, 13])),
            bar_width=float(rng.choice([0.35, 0.5, 0.65, 0.8, 0.9])),
            grid=bool(rng.random() < 0.5),
            background="#1e1e1e" if dark else str(rng.choice(["white", "#f4f4f4", "#fbf7ef", "#eef3f8"])),
            dark=dark,
            label_pos=str(rng.choice(["outside", "inside"])),
            sort=rng.choice([None, "asc", "desc"]),
            spines=str(rng.choice(["all", "left_bottom", "none"])),
            figsize=tuple(rng.choice([(6.4, 4.8), (8.0, 4.5), (5.0, 5.0), (7.0, 5.5)])),
            title=bool(rng.random() < 0.8),
        )
        if v2:
            s["legend"] = str(rng.choice(LEGENDS))
        h = is_held_out(s)
        if held_out_only and not h:
            continue
        if h and not (allow_held_out or held_out_only):
            continue
        return s


def _distinct(vals):
    s = np.sort(np.asarray(vals, dtype=float))
    return bool(np.all(np.diff(s) >= 0.06 * (s.max() - s.min() + 1e-9)))   # visibly distinct bars


def _values(rng, kind, size):
    if kind == "int":
        return rng.integers(5, 100, size=size).astype(float)
    if kind == "dec":
        return np.round(rng.uniform(1, 30, size=size), 1)
    return np.round(rng.uniform(2, 95, size=size), 1)


def sample_table(rng, p_multi=0.0):
    """A small table with distinct values, so max/min/comparison answers are unambiguous.
    With probability p_multi it has 2-3 series (grouped bars); values then form a
    series x category matrix and every series is distinct across categories."""
    multi = p_multi > 0 and rng.random() < p_multi
    pool_name = str(rng.choice(list(CATEGORY_POOLS)))
    n = int(rng.integers(3, 6)) if multi else int(rng.integers(4, 9))
    cats = [str(c) for c in rng.choice(CATEGORY_POOLS[pool_name], size=n, replace=False)]
    kind = str(rng.choice(["int", "dec", "pct"]))
    series = [str(x) for x in SERIES_POOLS[int(rng.integers(len(SERIES_POOLS)))]] if multi else None
    while True:
        if multi:
            vals = np.stack([_values(rng, kind, n) for _ in series])
            if all(_distinct(row) for row in vals):
                break
        else:
            vals = _values(rng, kind, n)
            if _distinct(vals):
                break
    t = dict(pool=pool_name, title=str(rng.choice(TITLES[pool_name])), categories=cats, kind=kind,
             values=[[float(v) for v in row] for row in vals] if multi else [float(v) for v in vals])
    if multi:
        t["series"] = series
    return t


def table_key(table):
    """Stable id of a table's content, used to prove train/test tables are disjoint."""
    return hashlib.sha1(json.dumps([table["categories"], table["values"]]).encode()).hexdigest()[:16]


def fmt(v, kind):
    if kind == "int":
        return str(int(round(v)))
    if kind == "pct":
        return "%.1f%%" % v
    return "%.1f" % v


def num(x):
    """Answer string for a computed number: integer if whole, else at most 2 decimals."""
    x = round(float(x), 2)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else ("%.2f" % x).rstrip("0").rstrip(".")


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _is_period(s):
    return s[:2].isdigit() or s.startswith("Q")


def _series_phrase(s):
    return "in %s" % s if _is_period(s) else "for %s" % s


def make_questions(table, rng, level="basic"):
    """Templated questions; answers computed from the table.
    level="basic": the four v1 types (identical draws to v1). level="all": also the harder types.
    Grouped-bar tables always use the series questions."""
    if "series" in table:
        return _series_questions(table, rng)
    c, v, k = table["categories"], table["values"], table["kind"]
    i_max, i_min = int(np.argmax(v)), int(np.argmin(v))
    i = int(rng.integers(len(c)))
    a, b = (int(x) for x in rng.choice(len(c), size=2, replace=False))
    bigger = c[a] if v[a] > v[b] else c[b]
    qs = [
        dict(qtype="lookup", question="What is the value for %s?" % c[i], answer=fmt(v[i], k).rstrip("%")),
        dict(qtype="max", question="Which category has the highest value?", answer=c[i_max]),
        dict(qtype="min", question="Which category has the lowest value?", answer=c[i_min]),
        dict(qtype="compare", question="Which is greater, %s or %s?" % (c[a], c[b]), answer=bigger),
    ]
    if level == "basic":
        return qs
    unit = "%" if k == "pct" else ""
    order = np.argsort(v)[::-1]
    p, q = (int(x) for x in rng.choice(len(c), size=2, replace=False))
    r, s = (int(x) for x in rng.choice(len(c), size=2, replace=False))
    # threshold strictly between two neighbouring sorted values, rounded to a whole number
    srt = np.sort(v)
    j = int(rng.integers(1, len(c)))
    thr = int(np.floor((srt[j - 1] + srt[j]) / 2))
    thr = thr if srt[j - 1] < thr < srt[j] else None
    qs += [
        dict(qtype="diff", question=_pick(rng, [
            "What is the difference between %s and %s?",
            "By how much does %s differ from %s?",
            "What is the gap between the values of %s and %s?"]) % (c[p], c[q]), answer=num(abs(v[p] - v[q]))),
        dict(qtype="sum", question=_pick(rng, [
            "What is the sum of %s and %s?",
            "What is the total of %s and %s combined?",
            "If you add %s and %s, what do you get?"]) % (c[r], c[s]), answer=num(v[r] + v[s])),
        dict(qtype="second_max", question=_pick(rng, [
            "Which category has the second highest value?",
            "Which category ranks second?",
            "Which category has the second largest value?"]), answer=c[int(order[1])]),
        dict(qtype="average", question=_pick(rng, [
            "What is the average value across all categories?",
            "What is the mean of all the values?",
            "What is the average of all the bars?"]), answer=num(np.mean(v))),
    ]
    if thr is not None:
        qs.append(dict(qtype="count_above", question=_pick(rng, [
            "How many categories have a value above %s%s?",
            "How many bars are greater than %s%s?",
            "How many categories exceed %s%s?"]) % (thr, unit), answer=str(int(np.sum(np.asarray(v) > thr)))))
    return qs


def _series_questions(table, rng):
    c, V, k, S = table["categories"], np.asarray(table["values"]), table["kind"], table["series"]
    i = int(rng.integers(len(c)))
    si = int(rng.integers(len(S)))
    sj = int(rng.integers(len(S)))
    a, b = (int(x) for x in rng.choice(len(S), size=2, replace=False))
    m = int(rng.integers(len(c)))
    qs = [
        dict(qtype="s_lookup", question=("What is the value for %s %s?" % (c[i], _series_phrase(S[si]))
                                          if _is_period(S[si]) else "What is the %s value for %s?" % (S[si], c[i])),
             answer=fmt(V[si, i], k).rstrip("%")),
        dict(qtype="s_max", question="Which category has the highest value %s?" % _series_phrase(S[sj]),
             answer=c[int(np.argmax(V[sj]))]),
        dict(qtype="s_diff", question="What is the difference between %s and %s for %s?" % (S[a], S[b], c[m]),
             answer=num(abs(V[a, m] - V[b, m]))),
        dict(qtype="s_total", question="What is the total across all series for %s?" % c[m],
             answer=num(V[:, m].sum())),
    ]
    # series comparisons only where the two bars are visibly different
    gaps = [(n_, x, y) for n_ in range(len(c)) for x in range(len(S)) for y in range(len(S))
            if x != y and abs(V[x, n_] - V[y, n_]) >= 0.06 * (V.max() - V.min())]
    if gaps:
        n_, x, y = gaps[int(rng.integers(len(gaps)))]
        qs.append(dict(qtype="s_yesno", question="For %s, is the %s value higher than the %s value?" % (c[n_], S[x], S[y]),
                       answer="Yes" if V[x, n_] > V[y, n_] else "No"))
    col = V[:, m]
    if np.all(np.diff(np.sort(col)) >= 0.06 * (V.max() - V.min())):
        qs.append(dict(qtype="s_which", question="Which series has the highest value for %s?" % c[m],
                       answer=S[int(np.argmax(col))]))
    return qs


def _shades(color, n):
    base = np.array(matplotlib.colors.to_rgb(color))
    return [matplotlib.colors.to_hex(base + (1 - base) * t) for t in np.linspace(0, 0.6, n)]


def _overlaps(texts, renderer):
    boxes = [t.get_window_extent(renderer) for t in texts if t.get_visible() and t.get_text()]
    return any(boxes[x].overlaps(boxes[y]) for x in range(len(boxes)) for y in range(x + 1, len(boxes)))


def render(table, style, path, dpi=100):
    """Draw the table in the given style. Returns the style actually used (label_pos can be
    switched to "none" when grouped-bar value labels would overlap even at a smaller font)."""
    s = dict(DEFAULT_STYLE, **style)
    multi = "series" in table
    cats = list(table["categories"])
    vals = np.atleast_2d(np.asarray(table["values"], dtype=float))   # series x categories
    if s["sort"] in ("asc", "desc"):
        order = np.argsort(vals.sum(0))
        if s["sort"] == "desc":
            order = order[::-1]
        cats, vals = [cats[j] for j in order], vals[:, order]

    fg = "#e8e8e8" if s["dark"] else "#222222"
    pal = PALETTES[s["palette"]]
    nser = vals.shape[0]
    if multi:
        # evenly spread palette entries so neighbouring series are easy to tell apart in the legend
        series_colors = ([pal[int(round(j * (len(pal) - 1) / (nser - 1)))] for j in range(nser)]
                         if len(pal) >= nser else _shades(pal[0], nser))
    plt.rcParams.update({"font.family": s["font"], "font.size": s["font_size"]})
    fig, ax = plt.subplots(figsize=s["figsize"], dpi=dpi)
    fig.patch.set_facecolor(s["background"])
    ax.set_facecolor(s["background"])

    pos = np.arange(len(cats))
    width = s["bar_width"] / nser
    containers = []
    for r in range(nser):
        off = (r - (nser - 1) / 2) * width
        if multi:
            colors = [series_colors[r]] * len(cats)
        else:
            colors = [pal[j % len(pal)] for j in range(len(cats))] if s["multicolor"] else [pal[0]] * len(cats)
        kw = dict(color=colors, zorder=3, label=table["series"][r] if multi else None)
        if s["orientation"] == "v":
            containers.append(ax.bar(pos + off, vals[r], width=width, **kw))
        else:
            containers.append(ax.barh(pos + off, vals[r], height=width, **kw))
    if s["orientation"] == "v":
        ax.set_xticks(pos)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, vals.max() * 1.15)
        ticks = ax.get_xticklabels()
    else:
        ax.set_yticks(pos)
        ax.set_yticklabels(cats)
        ax.invert_yaxis()
        ax.set_xlim(0, vals.max() * 1.18)
        ticks = ax.get_yticklabels()

    inside = s["label_pos"] == "inside"
    label_texts = []
    if s["label_pos"] != "none":
        size = s["font_size"] - (2 if multi else 1)
        rot = 90 if multi and s["orientation"] == "v" else 0      # narrow grouped bars: vertical labels
        for r, bars in enumerate(containers):
            labels = [fmt(v, table["kind"]) for v in vals[r]]
            short = [v < 0.18 * vals.max() for v in vals[r]]      # too short to hold its label
            if inside:
                texts = ax.bar_label(bars, labels=["" if sh else lab for lab, sh in zip(labels, short)],
                                     label_type="center", fontsize=size, rotation=rot, zorder=4)
                for t, bar in zip(texts, bars):                    # dark text on light bars
                    rgb = np.array(matplotlib.colors.to_rgb(bar.get_facecolor()))
                    t.set_color("#111111" if rgb @ [0.299, 0.587, 0.114] > 0.6 else "white")
                label_texts += texts
            label_texts += ax.bar_label(bars, labels=[lab if (sh or not inside) else "" for lab, sh in zip(labels, short)],
                                        label_type="edge", padding=3, color=fg, fontsize=size, rotation=rot,
                                        zorder=4)

    ax.tick_params(colors=fg)
    for name, sp in ax.spines.items():
        sp.set_color(fg)
        if s["spines"] == "none" or (s["spines"] == "left_bottom" and name in ("top", "right")):
            sp.set_visible(False)
    if s["grid"]:
        ax.grid(axis="y" if s["orientation"] == "v" else "x", color=fg, alpha=0.2, zorder=0)
    if s["title"]:
        ax.set_title(table["title"], color=fg, fontsize=s["font_size"] + 2)
    unit = table.get("unit", "")
    if unit and unit != "%":                     # LLM tables carry a unit: label the value axis
        (ax.set_ylabel if s["orientation"] == "v" else ax.set_xlabel)(unit[0].upper() + unit[1:], color=fg)
    leg = None
    if multi:
        where = s.get("legend", "upper right")
        kw = dict(facecolor=s["background"], edgecolor=fg, labelcolor=fg, fontsize=s["font_size"] - 1)
        if where == "outside right":
            leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), **kw)
        elif where == "below":
            leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 if s["orientation"] == "h" else -0.22),
                            ncol=nser, **kw)
        else:
            leg = ax.legend(loc=where, **kw)

    # automatic check: category labels and value labels must not overlap
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    if s["orientation"] == "v":
        for rot, size in ((0, s["font_size"]), (30, s["font_size"]), (45, s["font_size"] - 1), (45, 8)):
            plt.setp(ticks, rotation=rot, ha="right" if rot else "center", fontsize=size)
            fig.canvas.draw()
            if not _overlaps(ticks, rend):
                break
    if leg is not None and s["legend"] in ("upper right", "upper left"):
        # an in-plot legend must not hide bars or value labels; otherwise move it outside
        box = leg.get_window_extent(rend)
        hidden = [p for bars in containers for p in bars] + [t for t in label_texts if t.get_text()]
        if any(box.overlaps(a.get_window_extent(rend)) for a in hidden):
            leg.remove()
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), **kw)
            s["legend"] = "outside right"
            fig.canvas.draw()
    if label_texts and _overlaps(label_texts, rend):
        plt.setp(label_texts, fontsize=7)
        fig.canvas.draw()
        if _overlaps(label_texts, rend):
            for t in label_texts:
                t.set_visible(False)
            s["label_pos"] = "none"
    fig.tight_layout()
    fig.savefig(path, facecolor=s["background"])
    plt.close(fig)
    return s


def build_split(n_tables, seed, out_dir, styles="diverse", held_out=False, p_multi=0.0, level="basic",
                q_per_table=None, v2_styles=False):
    """Render n_tables charts and write questions to out_dir/qa.json.

    styles: "default" (DEFAULT_STYLE), "fixed" (FIXED_STYLES) or "diverse" (sample_style).
    The table and questions for index i depend only on (seed, i); the style is drawn from a
    separate stream, so the same seed gives identical data across style settings.
    q_per_table: keep only that many questions per table (chosen with the data stream, so the
    same questions are kept in every style condition).
    """
    os.makedirs(out_dir, exist_ok=True)
    data_rng = np.random.default_rng(seed)
    style_rng = np.random.default_rng(seed + 10_000)
    records = []
    for i in range(n_tables):
        table = sample_table(data_rng, p_multi=p_multi)
        qs = make_questions(table, data_rng, level=level)
        if q_per_table and len(qs) > q_per_table:
            keep = sorted(int(x) for x in data_rng.choice(len(qs), size=q_per_table, replace=False))
            qs = [qs[j] for j in keep]
        if styles == "default":
            style = DEFAULT_STYLE
        elif styles == "fixed":
            style = FIXED_STYLES[i % len(FIXED_STYLES)]
        else:
            style = sample_style(style_rng, held_out_only=held_out, v2=v2_styles)
        img = os.path.join(out_dir, "%05d.png" % i)
        used = render(table, style, img)
        for q in qs:
            records.append(dict(q, image=img, table_id=i, table_key=table_key(table), style=used, table=table))
    with open(os.path.join(out_dir, "qa.json"), "w") as f:
        json.dump(records, f, default=str)
    return records


def _check(n=300, seed=123):
    """Self-check: answers agree with the table, and v1 draws are unchanged by the v2 options."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        t = sample_table(rng, p_multi=0.4)
        for q in make_questions(t, rng, level="all"):
            if q["qtype"] == "count_above":
                thr = float(q["question"].split()[-1].rstrip("?%"))
                assert int(q["answer"]) == sum(x > thr for x in t["values"])
            if q["qtype"] in ("max", "s_which", "second_max", "s_max", "compare"):
                assert q["answer"] in t["categories"] + t.get("series", [])
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    assert sample_table(a) == sample_table(b, p_multi=0.0)
    assert make_questions(sample_table(a), a) == make_questions(sample_table(b), b, level="basic")
    print("chartgen self-check passed")


if __name__ == "__main__":
    _check()
    recs = build_split(6, seed=0, out_dir="chartgen_demo", styles="diverse", p_multi=0.5, level="all", v2_styles=True)
    for r in recs:
        print(r["table_id"], r["qtype"], "|", r["question"], "->", r["answer"])
