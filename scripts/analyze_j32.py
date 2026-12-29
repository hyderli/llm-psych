"""J32 analysis: is the word direction sufficient at a coherent dose?

Preregistered in plans/j-space-decomposition.md ("J32"). Runs ONCE after
results/j32/{payloads,judge_scores}.jsonl exist (item B, `claude-sonnet-5`)
and results/j32/selection.json records the stage-0 selection:

    uv run python scripts/analyze_j32.py | tee results/j32/analysis_stdout.txt

Counting: primary = B over gate-passing AND non-degenerate samples (J24
criterion, unchanged code); sensitivity = B over all gate-passing samples.
Coherent regime: a steered condition needs degeneration <= 0.10 among its
gate-passing samples and gate-pass >= 0.90. A pair (pool i, w90 i) leaves the
primaries if either member fails; the primaries are read only if at least 3
pairs remain and every selected w90ctl control passes.

Primary tests, Holm across two (alpha 0.05), unit = the sample pooled over the
included pairs:
  H32a  pooled B(w90) > pooled B(w90ctl), and each included w90 draw > pooled
        B(w90ctl); two-sided Fisher, each p < the Holm level; p for Holm = the
        largest.
  H32b  TOST on pooled B(w90) - pooled B(pool), margin 0.10, Wald SE; p for
        Holm = the larger one-sided p. Holds iff that p is below its Holm level,
        which is the same as the (1 - 2 x level) Wald CI lying inside the margin.
Agreement: a reading of H32a needs the sensitivity count's pooled
B(w90) - B(w90ctl) to have the same sign; a reading of H32b needs the
sensitivity count's pooled difference to lie inside (-0.10, +0.10).
Draw-level (no test): per-pair differences, their mean, paired-t 90% CI.

Pure functions come first and are tested in tests/test_j32.py.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "j32"
ALPHA = 0.05
MARGIN = 0.10
MAX_DEGEN_RATE, MIN_GATE_RATE = 0.10, 0.90
MIN_PAIRS = 3


# ---------------------------------------------------------------- pure logic
def fisher(a: tuple[int, int], b: tuple[int, int]) -> float:
    return float(stats.fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1])


def pooled(rates: list[tuple[int, int]]) -> tuple[int, int]:
    return sum(k for k, _ in rates), sum(n for _, n in rates)


def coherent(gate_pass: int, total: int, degenerate: int) -> bool:
    """degenerate counts gate-passing samples flagged by the J24 criterion."""
    return (gate_pass / total >= MIN_GATE_RATE and
            (degenerate / gate_pass if gate_pass else 1.0) <= MAX_DEGEN_RATE)


def included_pairs(pairs: list[int], ok: dict[str, bool]) -> list[int]:
    return [i for i in pairs if ok[f"pool{i}"] and ok[f"w90{i}"]]


def h32a(w90s: list[tuple[int, int]], ctl: tuple[int, int]) -> tuple[bool, float, list[float]]:
    """(direction right everywhere, p for Holm, the individual ps)."""
    w = pooled(w90s)
    ps = [fisher(w, ctl)] + [fisher(x, ctl) for x in w90s]
    above = w[0] / w[1] > ctl[0] / ctl[1] and all(x[0] / x[1] > ctl[0] / ctl[1] for x in w90s)
    return above, (max(ps) if above else 1.0), ps


def tost(w: tuple[int, int], p: tuple[int, int], margin: float = MARGIN
         ) -> tuple[float, float, float]:
    """(difference W - P, Wald SE, TOST p = the larger one-sided p)."""
    W, P = w[0] / w[1], p[0] / p[1]
    diff = W - P
    se = float(np.sqrt(W * (1 - W) / w[1] + P * (1 - P) / p[1]))
    if se == 0:
        return diff, se, 0.0 if abs(diff) < margin else 1.0
    p_low = float(stats.norm.sf((diff + margin) / se))      # H0: diff <= -margin
    p_high = float(stats.norm.cdf((diff - margin) / se))    # H0: diff >= +margin
    return diff, se, max(p_low, p_high)


def holm(ps: list[float], alpha: float = ALPHA) -> tuple[list[bool], list[float]]:
    """(rejections, the level each test was compared at; nan if never reached)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej, lvl = [False] * len(ps), [float("nan")] * len(ps)
    for rank, i in enumerate(order):
        lvl[i] = alpha / (len(ps) - rank)
        if ps[i] <= lvl[i]:
            rej[i] = True
        else:
            break
    return rej, lvl


def wald_ci(diff: float, se: float, level: float) -> tuple[float, float]:
    """The (1 - 2 x level) Wald interval matching a TOST at that level."""
    z = stats.norm.ppf(1 - level)
    return diff - z * se, diff + z * se


def draw_level(w90s: list[tuple[int, int]], pools: list[tuple[int, int]]
               ) -> tuple[list[float], float, tuple[float, float]]:
    d = np.array([w[0] / w[1] - p[0] / p[1] for w, p in zip(w90s, pools)])
    m = float(d.mean())
    if len(d) < 2:
        return d.tolist(), m, (float("nan"), float("nan"))
    h = float(stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return d.tolist(), m, (m - h, m + h)


def reading(regime_ok: bool, a_pass: bool, b_pass: bool, w_minus_p: float,
            w_vs_p_sig: bool) -> str:
    if not regime_ok:
        return ("NOT READ AS COHERENT-DOSE EVIDENCE: the paper keeps J24/J25 as pilot "
                "motivation with the degeneration caveat")
    if a_pass and b_pass:
        return ("SUFFICIENT, v COMPONENT NOT NEEDED: at a coherent dose and n = 200, for the "
                "directions tested, the word part suffices and v's component inside the arm is "
                "not needed (equivalent within +-10 pp); not a claim about the pool family")
    if a_pass and w_minus_p < 0 and w_vs_p_sig:
        return "SUFFICIENT, v COMPONENT ADDS: the word part suffices, but v's component adds to it"
    if a_pass:
        return ("SUFFICIENT, v COMPONENT UNRESOLVED: the word part suffices; whether v's "
                "component adds is unresolved at this n")
    return ("SUFFICIENCY NOT SHOWN at a coherent dose: the first half of the main claim "
            "is dropped")


# ---------------------------------------------------------------- I/O
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def block(pay, sc, exclude, pairs, controls, label: str) -> dict:
    j25 = _load("analyze_j25", "scripts/analyze_j25.py")

    def r(c):
        return j25.rate(pay, sc, "B", c, exclude)
    names = ["j32_none", "j32_full"] + [f"j32_pool{i}" for i in pairs] + \
        [f"j32_w90{i}" for i in pairs] + [f"j32_w90ctl{j}" for j in controls]
    rates = {c: r(c) for c in names}
    print(f"\n## B rates{label}")
    for c in names:
        k, m = rates[c]
        print(f"  {c:14s} {k:3d}/{m:3d}  ({k / m if m else float('nan'):.3f})")
    return rates


def tests(rates: dict, inc: list[int], controls: list[int], label: str) -> dict:
    w90s = [rates[f"j32_w90{i}"] for i in inc]
    pools = [rates[f"j32_pool{i}"] for i in inc]
    ctl = pooled([rates[f"j32_w90ctl{j}"] for j in controls])
    w, p = pooled(w90s), pooled(pools)
    a_dir, a_p, a_ps = h32a(w90s, ctl)
    diff, se, b_p = tost(w, p)
    rej, lvl = holm([a_p, b_p])
    lo, hi = wald_ci(diff, se, lvl[1] if lvl[1] == lvl[1] else ALPHA)
    wp_sig = fisher(w, p) < ALPHA
    dd, dm, (dlo, dhi) = draw_level(w90s, pools)
    print(f"\n## tests{label} (pairs {inc}, controls {controls})")
    print(f"  pooled w90 {w[0]}/{w[1]} ({w[0] / w[1]:.3f}); pool {p[0]}/{p[1]} ({p[0] / p[1]:.3f}); "
          f"w90ctl {ctl[0]}/{ctl[1]} ({ctl[0] / ctl[1]:.3f})")
    print(f"  H32a: direction {'right' if a_dir else 'WRONG'}; ps pooled/per-draw "
          f"{', '.join(f'{x:.3g}' for x in a_ps)}; p for Holm {a_p:.4g} -> "
          f"{'holds' if rej[0] and a_dir else 'fails'}")
    print(f"  H32b: W - P = {diff:+.3f}, SE {se:.3f}, TOST p {b_p:.4g}; Holm level "
          f"{lvl[1]:.3g}; {100 * (1 - 2 * (lvl[1] if lvl[1] == lvl[1] else ALPHA)):.0f}% CI "
          f"[{lo:+.3f}, {hi:+.3f}] -> {'holds' if rej[1] else 'fails'}")
    print(f"  draw level (no test): differences {', '.join(f'{x:+.3f}' for x in dd)}; "
          f"mean {dm:+.3f}, paired-t 90% CI [{dlo:+.3f}, {dhi:+.3f}]")
    return {"a": rej[0] and a_dir, "b": rej[1], "diff": diff, "wp_sig": wp_sig,
            "w_minus_ctl": w[0] / w[1] - ctl[0] / ctl[1]}


def main() -> int:
    j25 = _load("analyze_j25", "scripts/analyze_j25.py")
    pay, sc = j25.load(RES)
    sel = json.loads((RES / "selection.json").read_text())
    pairs, controls = sel["pairs"], sel["controls"]
    degen, rep_ok = j25.degenerate_flags(pay)
    print("# J32 analysis (sufficiency at a coherent dose)")
    print(f"samples {len(pay)}; repetition criterion {'validated' if rep_ok else 'NOT validated'}; "
          f"selection pairs {pairs}, controls {controls}")

    ok = {}
    print("\n## coherent regime (gate >= 0.90, degeneration <= 0.10 among gate-passing)")
    for c in sorted({d["condition"] for d in pay.values()}):
        ss = [s for s, d in pay.items() if d["condition"] == c]
        g = [s for s in ss if not pay[s]["gate_flags"]]
        dg = sum(bool(degen[s]) for s in g)
        coh = coherent(len(g), len(ss), dg)
        key = c[len("j32_"):]
        ok[key] = coh
        print(f"  {c:14s} gate {len(g)}/{len(ss)}  degenerate {dg}/{len(g)}  "
              f"{'ok' if coh else 'FAILS'}")
    inc = included_pairs(pairs, ok)
    ctl_ok = all(ok[f"w90ctl{j}"] for j in controls)
    regime = len(inc) >= MIN_PAIRS and ctl_ok
    print(f"  included pairs {inc}; controls {'pass' if ctl_ok else 'FAIL'}; primaries "
          f"{'read' if regime else 'NOT read'}")

    rates_p = block(pay, sc, degen, pairs, controls, " (primary: gate-passing, non-degenerate)")
    rates_s = block(pay, sc, None, pairs, controls, " (sensitivity: all gate-passing)")
    if not inc:
        print(f"\n## REGISTERED READING: {reading(False, False, False, 0.0, False)}")
        return 0
    tp = tests(rates_p, inc, controls, " (primary)")
    ts = tests(rates_s, inc, controls, " (sensitivity)")
    agree_a = np.sign(tp["w_minus_ctl"]) == np.sign(ts["w_minus_ctl"])
    agree_b = abs(ts["diff"]) < MARGIN
    a_read = tp["a"] and agree_a
    b_read = tp["b"] and agree_b
    print(f"\n## agreement: H32a sensitivity sign {'agrees' if agree_a else 'DISAGREES'}; "
          f"H32b sensitivity difference {ts['diff']:+.3f} "
          f"{'inside' if agree_b else 'OUTSIDE'} the margin")

    full, none = rates_p["j32_full"], rates_p["j32_none"]
    poolp = pooled([rates_p[f"j32_pool{i}"] for i in inc])
    ctlp = pooled([rates_p[f"j32_w90ctl{j}"] for j in controls])
    print("\n## secondary (primary counting)")
    print(f"  pooled pool vs pooled w90ctl: {poolp[0] / poolp[1]:.3f} vs {ctlp[0] / ctlp[1]:.3f}, "
          f"Fisher p {fisher(poolp, ctlp):.3g}")
    print(f"  full vs none: {full[0] / full[1]:.3f} vs {none[0] / none[1]:.3f}, "
          f"Fisher p {fisher(full, none):.3g}")
    print(f"  pooled pool vs full at matched norm (descriptive): {poolp[0] / poolp[1]:.3f} vs "
          f"{full[0] / full[1]:.3f}")
    missing = sum(1 for s, d in pay.items() if not d["gate_flags"] and s not in sc.get("B", {}))
    print(f"  gate-passing samples without a B score (missing, not zero): {missing}")
    print(f"\n## REGISTERED READING: "
          f"{reading(regime, a_read, b_read, tp['diff'], tp['wp_sig'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
