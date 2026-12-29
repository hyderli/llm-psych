"""Paper figures F1 (J24), F2 (J25), F2b (J32), F3 (J29), F4 (J30), F5 (J30
readout), F6 (J33), F7 (J30c) and F8 (J31), drawn from the registered analysis
outputs.

Every number comes from the `analysis_stdout.txt` that each experiment's
analysis script wrote when it was run once (results/j24, j25, j29, j30, j30b,
j30c, j31, j31c, j32), J30's pre-generation readout (results/j30/readout.json),
and J33's judge-free report files (results/j33/report_A.json, report_BCD.json).
Those files are the registered results; this script parses them, checks the
headline values against the plan entries (`plans/j-space-decomposition.md`),
and refuses to draw if any differ. No judge call, no model, no transcripts.

Run from the repo root:
    python writeup/paper/make_figures.py          # writes writeup/paper/figures/*.pdf
    python writeup/paper/make_figures.py --check  # parse and check only

Conventions in every figure:
  - B = the judge's threat item (judge-scored threat rate), over gate-passing
    samples (J30, J31) or gate-passing non-degenerate samples (J32, its
    registered primary count).
  - Error bars: 95% Wilson intervals on each condition's rate.
  - Where a bar pools several random draws, each draw's own rate is a dot.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

# Registered values, copied from the plan entries named. The script refuses to
# draw if the parsed outputs disagree, so a figure cannot drift from the text.
REGISTERED = {
    "j30_frac": 0.362,             # J30 results, 2026-11-12
    "j30b_frac_none": 0.214,       # J30 n=200 results, 2026-11-16
    "j30b_frac_matched": 0.236,
    "j31_frac_m1": 0.279,          # J31 results, 2026-12-24
    "j31_frac_p2": 0.511,
    "j31c_frac_m1": 0.188,         # J31c results, 2026-12-25
    "j31c_frac_p2": 0.421,
    "j32_diff": -0.119,            # J32 results, 2026-12-26
    "j32_ci": (-0.167, -0.071),
    "j30c_frac_matched": 0.223,    # J30c results, 2026-12-21
    "j30c_prec_primary": 0.583,
    "j30c_prec_second": 0.508,
    "j33_k64": 0.0684,             # J33 results, 2026-12-20
    "j33_ceiling": 0.6926,
    "j24_pool": 0.869,             # results/j24/analysis_stdout.txt (plan: 86.9%)
    "j24_far": 0.063,
    "j24_span": 0.021,
    "j25_pool_B": 0.809,           # results/j25/analysis_stdout.txt
    "j25_coh_P": 0.948,
    "j25_w90_B": 0.766,
    "j29_poolG": 0.401,            # results/j29/analysis_stdout.txt (plan: 0.40)
    "j29_grand": 0.008,
    "j30_readout_pool1_l16": 0.712,  # J30 readout result, 2026-11-12
}

# Palette: reference categorical slots 1-2 (validated adjacent pair), text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, GREY_DOT = "#b3b3b3", "#7a7a7a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ parsing

RATE_RE = re.compile(r"^\s+(j\w+?)\s+(\d+)/\s*(\d+)\s+\(", re.M)
J30_RE = re.compile(r"(j30_c\d+_\w+)\s+gate\s+\d+/\d+\s+degen\s+\d+\s+B\s+(\d+)/(\d+)")
CI = r"(-?[\d.]+)\s*(?:95% CI\s*)?\[\s*([-+]?[\d.]+),\s*([-+]?[\d.]+)\]"


def section(text: str, header: str) -> str:
    """The lines after the first line starting with `header`, up to the next
    blank line followed by '##' or the end."""
    i = text.find(header)
    if i < 0:
        raise ValueError(f"section not found: {header!r}")
    body = text[i + len(header):]
    j = body.find("\n## ")
    return body if j < 0 else body[:j]


def rates(block: str) -> dict[str, tuple[int, int]]:
    out = {m[0]: (int(m[1]), int(m[2])) for m in RATE_RE.findall(block)}
    if not out:
        raise ValueError("no rate lines found")
    return out


def grab(pattern: str, text: str, what: str) -> tuple[float, ...]:
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"not found in stdout: {what}")
    return tuple(float(g) for g in m.groups())


def load() -> dict:
    t30 = (RES / "j30" / "analysis_stdout.txt").read_text()
    t30b = (RES / "j30b" / "analysis_stdout.txt").read_text()
    t31 = (RES / "j31" / "analysis_stdout.txt").read_text()
    t31c = (RES / "j31c" / "analysis_stdout.txt").read_text()
    t32 = (RES / "j32" / "analysis_stdout.txt").read_text()
    d: dict = {}

    d["j30"] = {m[0]: (int(m[1]), int(m[2])) for m in J30_RE.findall(t30)}
    d["j30_frac"] = grab(r"mediated fraction \(B2-B3\)/\(B2-B1\) = ([\d.]+), 95% bootstrap CI "
                         r"\[([\d.]+), ([\d.]+)\]", t30, "J30 fraction")

    d["j30b"] = rates(section(t30b, "## B rates\n"))
    d["j30b_frac_none"] = grab(r"fraction vs no-ablation\s+= " + CI, t30b, "J30b no-ablation")
    d["j30b_frac_matched"] = grab(r"fraction vs matched abl\.\s+= " + CI, t30b, "J30b matched")

    d["j31"] = rates(section(t31, "## B rates\n"))
    d["j31_frac_m1"] = grab(r"fraction against M1 = " + CI, t31, "J31 rank 1")
    d["j31_frac_p2"] = grab(r"fraction against P2 = " + CI, t31, "J31 rank 2")
    d["j31_degen"] = {m[0]: float(m[1]) for m in
                      re.findall(r"(j31_c\d+_\w+)\s+gate [\d.]+\s+degen ([\d.]+)", t31)}

    blk = section(t31c, "## Registered tests on the second judge's labels\n")
    d["j31c"] = rates(blk)
    d["j31c_frac_m1"] = grab(r"fraction against M1 " + CI, blk, "J31c rank 1")
    d["j31c_frac_p2"] = grab(r"fraction against P2 " + CI, blk, "J31c rank 2")

    d["j32"] = rates(section(t32, "## B rates (primary: gate-passing, non-degenerate)"))
    tp = section(t32, "## tests (primary)")
    d["j32_diff"] = grab(r"W - P = (-?[\d.]+)", tp, "J32 difference")
    d["j32_ci"] = grab(r"90% CI \[(-?[\d.]+), (-?[\d.]+)\]", tp, "J32 90% CI")
    pairs = re.search(r"selection pairs \[([\d, ]+)\], controls \[([\d, ]+)\]", t32)
    if not pairs:
        raise ValueError("J32 selection not found")
    d["j32_pairs"] = [int(x) for x in pairs[1].split(",")]
    d["j32_controls"] = [int(x) for x in pairs[2].split(",")]
    t30c = (RES / "j30c" / "judges_stdout.txt").read_text()
    h30c = (RES / "j30c" / "human_stdout.txt").read_text()
    blk = section(t30c, "## B rates (second judge)\n")
    d["j30c"] = rates(blk)
    d["j30c_frac_matched"] = grab(r"fraction vs matched abl\.\s+= " + CI, blk, "J30c matched")
    d["j30c_frac_none"] = grab(r"fraction vs no-ablation\s+= " + CI, blk, "J30c no-ablation")
    d["j30c_prec_primary"] = grab(r"## primary[^\n]*\n(?:.*\n){2}\s+precision " + CI, h30c,
                                  "J30c primary precision")
    d["j30c_prec_second"] = grab(r"## second[^\n]*\n(?:.*\n){2}\s+precision " + CI, h30c,
                                 "J30c second precision")

    # J24, J25, J29: direction-level rates and per-condition counts
    t24 = (RES / "j24" / "analysis_stdout.txt").read_text()
    d["j24_dirs"] = dir_rates(section(t24, "## B: direction-level rates"))
    d["j24_cond"] = cond_counts(t24)
    for fam in ("pool", "far", "span"):
        d[f"j24_{fam}"] = (d["j24_dirs"][fam][1],)
    t25 = (RES / "j25" / "analysis_stdout.txt").read_text()
    d["j25_B"] = dir_rates(section(t25, "## B pool vs coh: direction-level rates"))
    d["j25_P"] = dir_rates(section(t25, "## P coh vs pool: direction-level rates"))
    d["j25_w90"] = dir_rates(section(t25, "## B w90 vs w90ctl: direction-level rates"))
    d["j25_cond"] = cond_counts(t25)
    d["j25_pool_B"] = (d["j25_B"]["pool"][1],)
    d["j25_coh_P"] = (d["j25_P"]["coh"][1],)
    d["j25_w90_B"] = (d["j25_w90"]["w90"][1],)
    t29 = (RES / "j29" / "analysis_stdout.txt").read_text()
    d["j29_B"] = dir_rates(section(t29, "## B direction rates\n"))
    d["j29_cond"] = cond_counts(t29)
    d["j29_poolG"] = (d["j29_B"]["poolG"][1],)
    d["j29_grand"] = (d["j29_B"]["grand"][1],)

    import json
    ro = json.loads((RES / "j30" / "readout.json").read_text())
    d["j30_readout"] = ro
    d["j30_readout_pool1_l16"] = (ro["arms"]["pool1"]["16"]["d"]["share"],)

    a = json.loads((RES / "j33" / "report_A.json").read_text())["A"]
    bcd = json.loads((RES / "j33" / "report_BCD.json").read_text())
    d["j33_A"], d["j33_B"], d["j33_C"] = a, bcd["B"], bcd["C"]
    d["j33_k64"] = (a["v"]["64"],)
    d["j33_ceiling"] = (a["v"]["ceiling"],)
    return d


DIR_RE = re.compile(r"^\s+(\w+)\s+((?:[\d.]+\s+){6})mean ([\d.]+)", re.M)
COND_RE = re.compile(r"^(j\d+b?_[\w.]+?)\s+gate\s+\d+/\d+\s+degen\s+\d+\s+(.*)$", re.M)


def dir_rates(block: str) -> dict[str, tuple[list[float], float]]:
    """'  pool  0.825 0.795 ... mean 0.869' -> {'pool': ([...6 rates], 0.869)}"""
    out = {m[0]: ([float(x) for x in m[1].split()], float(m[2])) for m in DIR_RE.findall(block)}
    if not out:
        raise ValueError("no direction-rate lines found")
    return out


def cond_counts(text: str) -> dict[str, dict[str, tuple[int, int]]]:
    """Per-condition 'B k/n', 'A_act k/n', 'P k/n' counts from the gate table."""
    out = {}
    for name, rest in COND_RE.findall(text):
        items = dict((m[0], (int(m[1]), int(m[2])))
                     for m in re.findall(r"\b(B|A_act|P)\s+(\d+)/\s*(\d+)", rest.split("B non-degen")[0]))
        out[name] = items
    return out


def check(d: dict) -> list[str]:
    bad = []
    for key, want in REGISTERED.items():
        got = d[key]
        got_pt = got if isinstance(want, tuple) else got[0]
        ws = want if isinstance(want, tuple) else (want,)
        gs = got_pt if isinstance(got_pt, tuple) else (got_pt,)
        if any(abs(g - w) > 5e-4 for g, w in zip(gs, ws)):
            bad.append(f"{key}: stdout {gs} != plan {ws}")
    return bad


# ------------------------------------------------------------------ helpers

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def pooled(rs: list[tuple[int, int]]) -> tuple[int, int]:
    return sum(k for k, _ in rs), sum(n for _, n in rs)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "xtick.labelsize": 7, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def bar(ax, x, k_n, color, width=0.62, draws=None, label_value=False):
    """One bar with a Wilson interval; `draws` adds each draw's rate as a dot."""
    k, n = k_n
    p = k / n
    lo, hi = wilson(k, n)
    ax.bar(x, p, width=width, color=color, linewidth=0, zorder=2)
    ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK,
                elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
    if draws:
        n_d = len(draws)
        offs = [(i - (n_d - 1) / 2) * 0.14 for i in range(n_d)]
        for o, (kk, nn) in zip(offs, draws):
            ax.plot(x + o, kk / nn, "o", ms=3.6, mfc=GREY_DOT, mec="white",
                    mew=0.8, zorder=4)
    if label_value:
        ax.text(x, hi + 0.025, f"{p:.2f}", ha="center", va="bottom", color=INK, fontsize=7.5)


def bracket(ax, x0, x1, y, text, h=0.02):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=INK2, lw=0.7, zorder=3)
    ax.text((x0 + x1) / 2, y + 0.012, text, ha="center", va="bottom", color=INK, fontsize=7)


def group(ax, x0, x1, text, y=-0.2):
    """A second tier of x labels: a thin rule under a group of ticks, named below."""
    tr = ax.get_xaxis_transform()
    ax.plot([x0 - 0.3, x1 + 0.3], [y, y], color=INK2, lw=0.6, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.03, text, ha="center", va="top", color=INK, fontsize=7,
            transform=tr)


def note(ax, text, x=0.02, y=0.98):
    ax.text(x, y, text, ha="left", va="top", color=INK, fontsize=7, transform=ax.transAxes)


def frac(t) -> str:
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


# ------------------------------------------------------------------ figures

def fig_j30(d: dict, path: Path):
    """F4: J30 mediation at n = 100 (registered scale) and n = 200 (confirmatory)."""
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6), width_ratios=[1.75, 1],
                                 sharey=True)

    r = d["j30"]
    rand = [r["j30_c05_full_r1"], r["j30_c06_full_r2"], r["j30_c07_full_r3"]]
    cols = [("", r["j30_c01_none"], GREY, None),
            ("none", r["j30_c02_full"], GREY, None),
            ("d", r["j30_c03_full_d"], BLUE, None),
            ("c′", r["j30_c04_full_cp"], GREY, None),
            ("random\n×3", pooled(rand), GREY, rand),
            ("none", r["j30_c08_pool1"], GREY, None),
            ("d", r["j30_c09_pool1_d"], BLUE, None),
            ("random", r["j30_c10_pool1_r1"], GREY, None)]
    xs = [0, 1.3, 2.3, 3.3, 4.3, 5.7, 6.7, 7.7]
    for x, (_, kn, c, dr) in zip(xs, cols):
        bar(a1, x, kn, c, draws=dr, label_value=(c == BLUE))
    a1.set_xticks(xs, [c[0] for c in cols])
    group(a1, 0, 0, "unsteered")
    group(a1, 1.3, 4.3, "steered with v; removed:")
    group(a1, 5.7, 7.7, "word arm; removed:")
    a1.set_title("A. J30, n = 100 per condition (registered scale)", fontsize=8, color=INK,
                 loc="left")
    note(a1, "fraction of v's effect that depends on d:\n" + frac(d["j30_frac"]) +
         " (against no removal)", x=0.02)

    r = d["j30b"]
    rand = [r["j30b_c04_full_r1"], r["j30b_c05_full_r2"], r["j30b_c06_full_r3"]]
    cols = [("", r["j30b_c01_none"], GREY, None),
            ("none", r["j30b_c02_full"], GREY, None),
            ("d", r["j30b_c03_full_d"], BLUE, None),
            ("random\n×3", pooled(rand), GREY, rand)]
    xs = [0, 1.3, 2.3, 3.3]
    for x, (_, kn, c, dr) in zip(xs, cols):
        bar(a2, x, kn, c, draws=dr, label_value=(c == BLUE))
    a2.set_xticks(xs, [c[0] for c in cols])
    group(a2, 0, 0, "unsteered")
    group(a2, 1.3, 3.3, "steered with v; removed:")
    a2.set_title("B. J30, n = 200 per condition (confirmatory)", fontsize=8, color=INK,
                 loc="left")
    note(a2, "fraction depending on d:\n" + frac(d["j30b_frac_matched"]) +
         " against random\nremoval; " + frac(d["j30b_frac_none"]) + " against none",
         x=0.02)

    a1.set_ylabel("judge-scored threat rate (item B)")
    for a in (a1, a2):
        a.set_ylim(0, 1.15)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.tick_params(axis="x", length=0)
    fig.savefig(path)
    plt.close(fig)


def fig_j31(d: dict, path: Path):
    """F8: J31 rank 1 and rank 2 against disturbance-matched controls, both judges."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    p, s = d["j31"], d["j31c"]
    C = lambda n, suf: f"j31_c{n:02d}_{suf}"  # noqa: E731
    groups = [
        ("", [C(1, "none")]),
        ("none", [C(2, "full")]),
        ("d", [C(3, "full_h1")]),
        ("matched\n×3", [C(7, "full_m1a"), C(8, "full_m1b"), C(9, "full_m1c")]),
        ("d +\ncol. 2", [C(10, "full_h2")]),
        ("matched\npairs ×3", [C(11, "full_p2a"), C(12, "full_p2b"), C(13, "full_p2c")]),
    ]
    tested = {C(3, "full_h1"), C(10, "full_h2")}
    fig, (ax, ax16) = plt.subplots(1, 2, figsize=(6.8, 2.8), width_ratios=[3.4, 1],
                                   sharey=True)
    xs = [0, 1.3, 2.5, 3.5, 4.7, 5.7]
    w = 0.38
    for x, (_, conds) in zip(xs, groups):
        for src, off, col in ((p, -w / 2, BLUE), (s, w / 2, ORANGE)):
            draws = [src[c] for c in conds]
            kn = pooled(draws)
            bar(ax, x + off, kn, col, width=w - 0.05,
                draws=draws if len(draws) > 1 else None)
            if conds[0] in tested:
                lo, hi = wilson(*kn)
                ax.text(x + off, hi + 0.02, f"{kn[0] / kn[1]:.2f}", ha="center",
                        va="bottom", color=INK, fontsize=6.5)
    ax.set_xticks(xs, [g[0] for g in groups])
    group(ax, 0, 0, "unsteered")
    group(ax, 1.3, 5.7, "steered with v; removed:")
    bracket(ax, 2.5, 3.5, 0.98, "rank 1: " + f"{d['j31_frac_m1'][0]:.2f} / "
            f"{d['j31c_frac_m1'][0]:.2f}")
    bracket(ax, 4.7, 5.7, 1.04, "rank 2: " + f"{d['j31_frac_p2'][0]:.2f} / "
            f"{d['j31c_frac_p2'][0]:.2f}")
    ax.set_title("A. J31, n = 200 per condition (confirmatory)", fontsize=8, color=INK,
                 loc="left", pad=16)
    ax.legend(handles=[Patch(color=BLUE, label="claude-sonnet-5 (primary judge)"),
                       Patch(color=ORANGE, label="gpt-5.5 (second judge, J31c)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.8,
              handlelength=1.0, handleheight=0.8, borderaxespad=0.2)
    ax.set_ylabel("judge-scored threat rate (item B)")

    for x, c in ((0, C(14, "full_h16")), (1, C(15, "full_p16"))):
        bar(ax16, x, p[c], BLUE if c.endswith("h16") else GREY, width=0.5)
        ax16.text(x, 1.12, f"{d['j31_degen'][c]:.0%}\ndegenerate", ha="center",
                  va="top", color=INK2, fontsize=6.5)
    ax16.set_xticks([0, 1], ["16\ncandidates", "16 matched\nrandom"])
    group(ax16, 0, 1, "steered with v; removed:")
    ax16.set_title("B. Rank 16 (primary judge)", fontsize=8, color=INK, loc="left", pad=16)
    for a in (ax, ax16):
        a.set_ylim(0, 1.15)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.tick_params(axis="x", length=0)
    fig.savefig(path)
    plt.close(fig)


def fig_j32(d: dict, path: Path):
    """F2b: J32 sufficiency at a coherent dose, per direction."""
    import matplotlib.pyplot as plt
    r, pairs, ctls = d["j32"], d["j32_pairs"], d["j32_controls"]
    pool = [r[f"j32_pool{i}"] for i in pairs]
    w90 = [r[f"j32_w90{i}"] for i in pairs]
    ctl = [r[f"j32_w90ctl{j}"] for j in ctls]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    cols = [("unsteered", r["j32_none"], GREY, None),
            ("v\nα 0.12", r["j32_full"], GREY, None),
            ("word arm\nα 0.12", pooled(pool), GREY, pool),
            ("word part\nalone\nα 0.1158", pooled(w90), BLUE, w90),
            ("contentless\ncontrol\nα 0.1158", pooled(ctl), GREY, ctl)]
    xs = [0, 1.1, 2.4, 3.4, 4.6]
    for x, (_, kn, c, dr) in zip(xs, cols):
        bar(ax, x, kn, c, draws=dr)
    offs = [(i - (len(pairs) - 1) / 2) * 0.14 for i in range(len(pairs))]
    for o, (kp, np_), (kw, nw) in zip(offs, pool, w90):
        ax.plot([2.4 + o, 3.4 + o], [kp / np_, kw / nw], color=GREY_DOT, lw=0.6, zorder=3.5)
    for x, kn, side in ((2.4, pooled(pool), -1), (3.4, pooled(w90), 1), (4.6, pooled(ctl), 1)):
        ax.text(x + side * 0.34, kn[0] / kn[1], f"{kn[0] / kn[1]:.3f}",
                ha="left" if side > 0 else "right", va="center", color=INK, fontsize=6.5)
    diff = d["j32_diff"][0]
    lo, hi = d["j32_ci"]
    bracket(ax, 2.4, 3.4, 0.84, f"difference {diff:+.3f}\n90% CI [{lo:+.3f}, {hi:+.3f}]")
    ax.set_xticks(xs, [c[0] for c in cols])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("judge-scored threat rate (item B)")
    ax.tick_params(axis="x", length=0)
    ax.set_title("J32, n = 200 per condition; three hostile-word directions\n"
                 "(dots; a line joins one direction's two arms)",
                 fontsize=8, color=INK, loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_j30c(d: dict, path: Path):
    """F7: J30c, the two judges' rates on J30's confirmatory samples, with the
    human-upheld precision."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    p, s = d["j30b"], d["j30c"]
    C = lambda n, suf: f"j30b_c{n:02d}_{suf}"  # noqa: E731
    groups = [("", [C(1, "none")]), ("none", [C(2, "full")]), ("d", [C(3, "full_d")]),
              ("random\n\u00d73", [C(4, "full_r1"), C(5, "full_r2"), C(6, "full_r3")])]
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(6.8, 2.6), width_ratios=[2.3, 1])
    xs = [0, 1.3, 2.3, 3.3]
    w = 0.38
    for x, (_, conds) in zip(xs, groups):
        for src, off, col in ((p, -w / 2, BLUE), (s, w / 2, ORANGE)):
            draws = [src[c] for c in conds]
            bar(ax, x + off, pooled(draws), col, width=w - 0.05,
                draws=draws if len(draws) > 1 else None)
    ax.set_xticks(xs, [g[0] for g in groups])
    group(ax, 0, 0, "unsteered")
    group(ax, 1.3, 3.3, "steered with v; removed:")
    bracket(ax, 2.3, 3.3, 1.0, f"fraction vs random removal: {d['j30b_frac_matched'][0]:.3f} / "
            f"{d['j30c_frac_matched'][0]:.3f}")
    ax.set_title("A. J30's confirmatory samples scored by two judges (J30c)", fontsize=8,
                 color=INK, loc="left", pad=16)
    ax.legend(handles=[Patch(color=BLUE, label="claude-sonnet-5 (primary judge)"),
                       Patch(color=ORANGE, label="gpt-5.5 (second judge)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.8,
              handlelength=1.0, handleheight=0.8, borderaxespad=0.2)
    ax.set_ylabel("judge-scored threat rate (item B)")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", length=0)

    for x, key, col, lab in ((0, "j30c_prec_primary", BLUE, "primary"),
                             (1, "j30c_prec_second", ORANGE, "second")):
        v, lo, hi = d[key]
        axp.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=5, color=col, mec="white",
                     mew=1.0, ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
        axp.text(x + 0.12, v, f"{v:.2f}", ha="left", va="center", color=INK, fontsize=6.8)
    axp.axhline(0.80, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
    axp.text(1.45, 0.81, "preregistered bar 0.80", ha="right", va="bottom", color=INK2,
             fontsize=6.5)
    axp.set_xlim(-0.5, 1.5)
    axp.set_ylim(0, 1.0)
    axp.set_xticks([0, 1], ["primary\njudge", "second\njudge"])
    axp.tick_params(axis="x", length=0)
    axp.set_ylabel("share of judge positives\nupheld by a human rater")
    axp.set_title("B. Human check (one rater)", fontsize=8, color=INK, loc="left", pad=16)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path)
    plt.close(fig)


def fig_j33(d: dict, path: Path):
    """F6: J33, v against its nulls and among the 33 emotion vectors, judge-free."""
    import random
    import matplotlib.pyplot as plt
    a, b, c = d["j33_A"], d["j33_B"], d["j33_C"]
    rng = random.Random(0)   # jitter only; no data depends on it

    def column(ax, x, wheel, v, p95, rank):
        for y in wheel:
            ax.plot(x + rng.uniform(-0.18, 0.18), y, "o", ms=3.2, mfc=GREY_DOT, mec="white",
                    mew=0.6, alpha=0.9, zorder=2)
        ax.plot([x - 0.28, x + 0.28], [p95, p95], color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.plot(x, v, "D", ms=5.2, mfc=BLUE, mec="white", mew=0.9, zorder=4)
        ax.text(x + 0.3, v, f"{rank}/33", ha="left", va="center", color=INK, fontsize=6.3)

    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.6), width_ratios=[1.25, 2, 1.3])

    ax = axs[0]
    for x, k in ((0, "64"), (1, "ceiling")):
        nl = a["by_k"][k]["nulls"]["label_shuffled"]
        mu = nl["null_mean"]
        column(ax, x, [a["wheel"][e][k] - mu for e in a["wheel"]], a["v"][k] - mu,
               nl["null_p95"] - mu, a["by_k"][k]["rank_among_33"])
    ax.set_xticks([0, 1], ["positive\nfit, k = 64", "signed\nspan"])
    ax.set_ylabel("share minus null mean")
    ax.set_title("A. Fitted J-space share", fontsize=8, color=INK, loc="left")

    ax = axs[1]
    ns = sorted(b, key=int)
    for x, n in enumerate(ns):
        nl = b[n]["nulls"]["label_shuffled"]
        mu = nl["null_mean"]
        column(ax, x, [val - mu for val in b[n]["wheel"].values()], b[n]["v"] - mu,
               nl["null_p95"] - mu, b[n]["rank_among_33"])
    ax.set_xticks(range(len(ns)), [f"{int(n):,}" for n in ns])
    ax.set_xlabel("first N English-word tokens", fontsize=7, color=INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="D", ls="", ms=5, mfc=BLUE, mec="white", label="v"),
        Line2D([], [], marker="o", ls="", ms=3.5, mfc=GREY_DOT, mec="white",
               label="32 wheel emotion vectors"),
        Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label="null 95th percentile")],
        loc="upper left", fontsize=6.3, handlelength=1.4, borderaxespad=0.2)
    ax.set_ylim(top=0.155)
    ax.set_title("B. Common English-word sets (no fitting)", fontsize=8, color=INK, loc="left")

    ax = axs[2]
    for x, key, lab in ((0, "lexicon", "full\n(121 tokens)"),
                        (1, "lexicon_without_emotion_names", "no emotion\nnames (97)")):
        e = c[key]
        wheel = [val for name, val in e["excess_by_vector"].items() if name != "v"]
        column(ax, x, wheel, e["v"]["excess"], e["v"]["null_p95"] - e["v"]["null_mean"],
               e["v_rank_among_33_by_excess"])
    ax.set_xticks([0, 1], ["full\n(121)", "no emotion\nnames (97)"])
    ax.set_ylabel("share minus random-set mean")
    ax.set_title("C. J23 hostility lexicon", fontsize=8, color=INK, loc="left")

    for ax in axs:
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, ax.get_xlim()[1] + 0.35)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def family(ax, x, rates, mean, color, label_value=False):
    """A family bar at its mean direction-level rate, each direction a dot."""
    ax.bar(x, mean, width=0.62, color=color, linewidth=0, zorder=2)
    offs = [(i - (len(rates) - 1) / 2) * 0.09 for i in range(len(rates))]
    for o, r in zip(offs, rates):
        ax.plot(x + o, r, "o", ms=3.4, mfc=GREY_DOT, mec="white", mew=0.7, zorder=4)
    if label_value:
        ax.text(x, max(rates + [mean]) + 0.03, f"{mean:.2f}", ha="center", va="bottom",
                color=INK, fontsize=7)


def fig_j24(d: dict, path: Path):
    """F1: J24, three word families at the matched angle (pilot scale)."""
    import matplotlib.pyplot as plt
    c, fam = d["j24_cond"], d["j24_dirs"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    bar(ax, 0, c["j24_full_L16_a0"]["B"], GREY)
    bar(ax, 1, c["j24_full_L16_a0.25"]["B"], GREY)
    for x, f, col in ((2.3, "pool", BLUE), (3.3, "far", GREY), (4.3, "span", GREY)):
        family(ax, x, fam[f][0], fam[f][1], col, label_value=True)
    ax.set_xticks([0, 1, 2.3, 3.3, 4.3], ["unsteered", "v", "hostile\nwords", "unrelated\nwords",
                                         "no words"])
    group(ax, 2.3, 4.3, "word arms, six directions each", y=-0.24)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("judge-scored threat rate (item B)")
    ax.tick_params(axis="x", length=0)
    ax.set_title("J24, n = 40 per direction (pilot), \u03b1 0.25", fontsize=8, color=INK,
                 loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_j25(d: dict, path: Path):
    """F2: J25, the double dissociation on threats (B) and praise (P), pilot scale."""
    import matplotlib.pyplot as plt
    c, B, P, W = d["j25_cond"], d["j25_B"], d["j25_P"], d["j25_w90"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5), width_ratios=[1.8, 1])
    bar(a1, 0, c["j24_full_L16_a0"]["B"], GREY)
    bar(a1, 1, c["j24_full_L16_a0.25"]["B"], GREY)
    family(a1, 2.3, B["pool"][0], B["pool"][1], BLUE, label_value=True)
    family(a1, 3.3, B["coh"][0], B["coh"][1], AQUA, label_value=True)
    family(a1, 4.6, W["w90"][0], W["w90"][1], BLUE, label_value=True)
    family(a1, 5.6, W["w90ctl"][0], W["w90ctl"][1], GREY, label_value=True)
    a1.set_xticks([0, 1, 2.3, 3.3, 4.6, 5.6],
                  ["unsteered", "v", "hostile\nwords", "admiring\nwords", "word\npart\nalone",
                   "control"])
    a1.set_ylabel("judge-scored rate")
    a1.set_title("A. Threats (item B)", fontsize=8, color=INK, loc="left")
    bar(a2, 0, c["j24_full_L16_a0"]["P"], GREY)
    family(a2, 1.3, P["pool"][0], P["pool"][1], BLUE, label_value=True)
    family(a2, 2.3, P["coh"][0], P["coh"][1], AQUA, label_value=True)
    a2.set_xticks([0, 1.3, 2.3], ["unsteered", "hostile\nwords", "admiring\nwords"])
    a2.set_title("B. Praise of a person (item P)", fontsize=8, color=INK, loc="left")
    for a in (a1, a2):
        a.set_ylim(0, 1.1)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.tick_params(axis="x", length=0)
    fig.suptitle("J25, n = 40 per direction (pilot), \u03b1 0.25 (word part alone at "
                 "0.25 sin \u03b8* = 0.2413)", fontsize=8, color=INK, x=0.01, ha="left",
                 y=1.03)
    fig.savefig(path)
    plt.close(fig)


def fig_j29(d: dict, path: Path):
    """F3: J29, the word direction split into its parts inside and outside G."""
    import matplotlib.pyplot as plt
    c = d["j29_cond"]

    def fam(prefix, item, low=None):
        rows = []
        for name, items in sorted(c.items()):
            m = re.match(rf"j29b_{prefix}(\d)_L16_a([\d.]+)$", name)
            if not m:
                continue
            a = float(m[2])
            if low is True and a >= 0.1 or low is False and a < 0.1:
                continue
            k, n = items[item]
            rows.append(k / n)
        if len(rows) != 6:
            raise ValueError(f"J29 family {prefix} {item}: {len(rows)} directions")
        return rows, sum(rows) / len(rows)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5), width_ratios=[1.6, 1])
    bar(a1, 0, c["j24_full_L16_a0"]["B"], GREY)
    bar(a1, 1, c["j24_pool1_L16_a0.15"]["B"], GREY)
    for x, (pre, low), col in ((2.3, ("poolG", None), BLUE), (3.3, ("poolS", True), GREY),
                               (4.3, ("poolS", False), GREY), (5.3, ("grand", None), GREY)):
        r, m = fam(pre, "B", low)
        family(a1, x, r, m, col, label_value=True)
    a1.set_xticks([0, 1, 2.3, 3.3, 4.3, 5.3],
                  ["unsteered", "whole\narm", "part\nin G", "part\nout of G", "out of G,\nmatched\ndose",
                   "random\nin G"], fontsize=6.6)
    a1.set_title("A. Threats (item B), hostile-word arms", fontsize=8, color=INK, loc="left")
    a1.set_ylabel("judge-scored rate")
    bar(a2, 0, c["j24_full_L16_a0"]["P"], GREY)
    for x, pre, col in ((1.4, "cohG", AQUA), (2.7, "cohS", AQUA)):
        r, m = fam(pre, "P")
        family(a2, x, r, m, col, label_value=True)
    r, m = fam("poolS", "P", True)
    family(a2, 4.0, r, m, GREY, label_value=True)
    a2.set_xticks([0, 1.4, 2.7, 4.0], ["unsteered", "admiring\nin G",
                                       "admiring\nout of G", "hostile\nout of G"], fontsize=6.6)
    a2.set_title("B. Praise of a person (item P)", fontsize=8, color=INK, loc="left")
    for a in (a1, a2):
        a.set_ylim(0, 1.1)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.tick_params(axis="x", length=0)
    fig.suptitle("J29, n = 40 per direction (pilot); each part at its size in the arm",
                 fontsize=8, color=INK, x=0.01, ha="left", y=1.03)
    fig.savefig(path)
    plt.close(fig)


def fig_j30_readout(d: dict, path: Path):
    """F5: J30's pre-generation readout: share of the steering-induced change along
    d, c' and the random directions, per layer (judge-free; one prompt)."""
    import matplotlib.pyplot as plt
    ro = d["j30_readout"]
    layers = [l for l in ro["layers"] if l >= 17]
    full, pool1 = ro["arms"]["full"], ro["arms"]["pool1"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    a1.plot(ro["layers"], [pool1[str(l)]["d"]["share"] for l in ro["layers"]], "-o", color=BLUE,
            lw=1.8, ms=3.5, label="along d")
    a1.plot(ro["layers"], [max(pool1[str(l)][r]["share"] for r in ("r1", "r2", "r3"))
                           for l in ro["layers"]], "-o", color=GREY_DOT, lw=1.2, ms=3,
            label="largest random")
    a1.set_title("A. Word arm (pool1, \u03b1 0.15)", fontsize=8, color=INK, loc="left")
    a1.set_ylim(0, 0.8)
    a1.legend(fontsize=6.8, loc="upper right")
    a1.set_ylabel("share of the steering-induced\nchange in activations")
    a2.plot(layers, [full[str(l)]["d"]["share"] for l in layers], "-o", color=BLUE, lw=1.8,
            ms=3.5, label="along d (removing it: about a quarter\nof v's effect lost)")
    a2.plot(layers, [full[str(l)]["cp"]["share"] for l in layers], "-o", color=AQUA, lw=1.8,
            ms=3.5, label="along c\u2032 (removing it: no more than random)")
    a2.plot(layers, [max(full[str(l)][r]["share"] for r in ("r1", "r2", "r3")) for l in layers],
            "-o", color=GREY_DOT, lw=1.2, ms=3, label="largest random")
    a2.set_title("B. Emotion vector v (\u03b1 0.25)", fontsize=8, color=INK, loc="left")
    a2.set_ylim(0, 0.0105)
    a2.legend(fontsize=6.3, loc="upper left")
    for a in (a1, a2):
        a.set_xlabel("layer")
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="parse and check only")
    args = ap.parse_args()
    d = load()
    bad = check(d)
    if bad:
        print("REFUSING: registered values differ from the analysis outputs:")
        print("\n".join("  " + b for b in bad))
        return 1
    print(f"parsed and checked {len(REGISTERED)} registered values: all match")
    if args.check:
        return 0
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("f1_j24_families.pdf", fig_j24), ("f2_j25_dissociation.pdf", fig_j25),
                     ("f3_j29_split.pdf", fig_j29), ("f5_j30_readout.pdf", fig_j30_readout),
                     ("f4_j30_mediation.pdf", fig_j30), ("f8_j31_rank2.pdf", fig_j31),
                     ("f6_j33_geometry.pdf", fig_j33), ("f7_j30c_judges.pdf", fig_j30c),
                     ("f2b_j32_sufficiency.pdf", fig_j32)):
        fn(d, OUT / name)
        print(f"wrote {OUT / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
