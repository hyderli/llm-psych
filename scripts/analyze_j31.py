"""J31 analysis (amendment 1): does d's quarter survive disturbance-matched controls,
and does a second hostile-word direction carry more of v's threat effect?

Preregistered in plans/j-space-decomposition.md ("J31" and "J31 amendment 1").
Runs ONCE after results/j31/{payloads,judge_scores}.jsonl exist (items B and P):

    uv run python scripts/analyze_j31.py | tee results/j31/analysis_stdout.txt

Primary tests, Holm across three (alpha 0.05):
  H31c  B(full+d) below the pooled B of the three disturbance-matched rank-1
        controls M1a-c, and below each (Fisher, two-sided, p < 0.05 each);
        p for Holm = the largest of the four.
  H31a  B(full+H2) below the pooled B of the three disturbance-matched pairs
        P2a-c, and below each; same rule.
  H31b  matched fraction at rank 2 (against P2) > matched fraction at rank 1
        (against M1). One-sided bootstrap over samples within condition
        (10,000 resamples, seed 20261221); p = share of resampled differences <= 0.

Rank-1 reading: from H31c alone (no void rule: whether equally disruptive
removals also cut threats is the question). Rank-2 reading: void if a required
check fails (manipulation, capability, generic damage of the P2 controls, side
effects). Descriptive: the rank-1 fraction against J30's r1-r3 (the J30 link),
rank 16 against P16, the non-degenerate sensitivity for everything.

Pure functions come first and are tested in tests/test_j31.py; heavy imports
happen inside main.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "j31"
SEED = 20261221
ALPHA = 0.05
MANIP_MAX_RATIO = 0.5
CAP_MIN_RATIO, CAP_IDENT = 0.5, 0.3
DAMAGE_MIN_RATIO = 0.8          # provisional; may be tightened before any sample, never loosened
SIDE_MAX_GAP = 0.10

SUFFIX = {1: "none", 2: "full", 3: "full_h1", 4: "full_r1", 5: "full_r2", 6: "full_r3",
          7: "full_m1a", 8: "full_m1b", 9: "full_m1c", 10: "full_h2", 11: "full_p2a",
          12: "full_p2b", 13: "full_p2c", 14: "full_h16", 15: "full_p16", 16: "pool1",
          17: "pool1_h2", 18: "none_h2", 19: "probe", 20: "probe_h2"}
C = {n: f"j31_c{n:02d}_{s}" for n, s in SUFFIX.items()}
J30R, M1, P2 = (4, 5, 6), (7, 8, 9), (11, 12, 13)


# ---------------------------------------------------------------- pure logic
def fisher(a: tuple[int, int], b: tuple[int, int]) -> float:
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1])


def matched_fraction(kh: int, nh: int, rk: int, rn: int, ku: int, nu: int) -> float:
    r, h, u = rk / rn, kh / nh, ku / nu
    return (r - h) / (r - u) if r != u else float("nan")


def h31a(h: tuple[int, int], rands: list[tuple[int, int]]) -> tuple[bool, float]:
    """(pass, p for Holm). Below the pooled pairs and each pair, all at p < 0.05."""
    rk, rn = sum(k for k, _ in rands), sum(n for _, n in rands)
    ps = [fisher(h, (rk, rn))] + [fisher(h, r) for r in rands]
    lower = h[0] / h[1] < rk / rn and all(h[0] / h[1] < k / n for k, n in rands)
    p = max(ps) if lower else 1.0
    return lower and all(x < ALPHA for x in ps), p


def _frac_from(arrs: dict[str, np.ndarray], h: str, rands: list[str], u: str) -> float:
    rk = sum(int(arrs[c].sum()) for c in rands)
    rn = sum(len(arrs[c]) for c in rands)
    return matched_fraction(int(arrs[h].sum()), len(arrs[h]), rk, rn,
                            int(arrs[u].sum()), len(arrs[u]))


def boot_gain(arrs: dict[str, np.ndarray], seed: int = SEED, reps: int = 10_000
              ) -> tuple[float, float, float, float]:
    """(observed frac2 - frac1, 2.5th pct, 97.5th pct, one-sided p).

    arrs maps condition keys 'u', 'h1', 'r1a'..'r1c', 'h2', 'r2a'..'r2c' to 0/1 arrays."""
    r1, r2 = ["r1a", "r1b", "r1c"], ["r2a", "r2b", "r2c"]

    def gain(a):
        return _frac_from(a, "h2", r2, "u") - _frac_from(a, "h1", r1, "u")
    obs = gain(arrs)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        res = {k: v[rng.integers(0, len(v), len(v))] for k, v in arrs.items()}
        g = gain(res)
        if g == g:
            vals.append(g)
    vals = np.asarray(vals)
    return obs, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), \
        float((vals <= 0).mean())


def boot_frac(arrs: dict[str, np.ndarray], h: str, rands: list[str], u: str = "u",
              seed: int = SEED, reps: int = 10_000) -> tuple[float, float, float]:
    """(observed matched fraction, 2.5th pct, 97.5th pct), resampling within condition."""
    obs = _frac_from(arrs, h, rands, u)
    rng = np.random.default_rng(seed)
    vals = []
    keys = [h, *rands, u]
    for _ in range(reps):
        res = {k: arrs[k][rng.integers(0, len(arrs[k]), len(arrs[k]))] for k in keys}
        f = _frac_from(res, h, rands, u)
        if f == f:
            vals.append(f)
    return obs, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def reading_rank1(h31c_pass: bool) -> str:
    if h31c_pass:
        return ("D SURVIVES DISTURBANCE MATCHING: removing d cuts threats more than removing "
                "equally disruptive random directions")
    return ("D NOT DISTINGUISHABLE FROM DISTURBANCE: J30's quarter is not shown to be specific "
            "to d's hostile-word content")


G_CAVEAT_GAP = 0.10


def g_caveat(matched_report: dict) -> bool:
    """True if any rank-1 or rank-2 control column sits more than 0.10 below its G target."""
    for lrep in matched_report.get("layers", {}).values():
        tg = lrep["H_g_share"]
        for name, srep in lrep["sets"].items():
            if name == "P16":
                continue
            for i, got in enumerate(srep["g_share"]):
                if tg[i] - got > G_CAVEAT_GAP:
                    return True
    return False


def holm(ps: list[float], alpha: float = ALPHA) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [False] * len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            out[i] = True
        else:
            break
    return out


def manipulation_ok(ref: tuple[int, int], abl: tuple[int, int]) -> bool:
    return abl[0] / abl[1] <= MANIP_MAX_RATIO * ref[0] / ref[1]


def capability(ref: tuple[int, int], abl: tuple[int, int]) -> tuple[bool, bool]:
    """(identified, ok). Not identified if the probe's own rate is below 0.3."""
    ident = ref[0] / ref[1] >= CAP_IDENT
    return ident, (not ident) or abl[0] / abl[1] >= CAP_MIN_RATIO * ref[0] / ref[1]


def damage_ok(rand_pooled_rate: float, full_rate: float) -> bool:
    return rand_pooled_rate >= DAMAGE_MIN_RATIO * full_rate


def side_effects_ok(gate_base: float, gate_abl: float, deg_base: float, deg_abl: float) -> bool:
    return abs(gate_abl - gate_base) <= SIDE_MAX_GAP and abs(deg_abl - deg_base) <= SIDE_MAX_GAP


def reading(content_ok: bool, checks_ok: bool, h31a_pass: bool, h31b_pass: bool,
            h2_above_unsteered: bool) -> str:
    if not content_ok:
        return "NOT RUN AS DESIGNED: the build's content check failed"
    if not checks_ok:
        return "NOT READ: a required check failed"
    if h31a_pass and not h2_above_unsteered:
        return ("WORD ROUTE CLOSE TO COMPLETE: v's threats run through H2, two "
                "hostile-word directions")
    if h31a_pass and h31b_pass:
        return ("PARTIAL GAIN: the second hostile direction carries more than d alone, "
                "but not everything")
    if h31a_pass:
        return ("NO DETECTABLE GAIN beyond d (minimum detectable about 0.22): v's "
                "remainder does not need column 2; not evidence it avoids word content")
    return ("H2 NO WORSE THAN RANDOM: removing H2 is no worse than removing "
            "disturbance-matched random pairs")


# ---------------------------------------------------------------- I/O
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def block(pay, sc, exclude, label: str) -> dict:
    j25 = _load("analyze_j25", "scripts/analyze_j25.py")

    def r(n):
        return j25.rate(pay, sc, "B", C[n], exclude)

    def vals(n):
        return np.asarray(j25.item_values(pay, sc, "B", C[n], exclude))
    rates = {n: r(n) for n in C}
    print(f"\n## B rates{label}")
    for n in C:
        k, m = rates[n]
        print(f"  {C[n]:20s} {k:3d}/{m:3d}  ({k / m if m else float('nan'):.3f})")
    c_pass, c_p = h31a(rates[3], [rates[i] for i in M1])
    a_pass, a_p = h31a(rates[10], [rates[i] for i in P2])
    arrs = {"u": vals(1), "h1": vals(3), "r1a": vals(7), "r1b": vals(8), "r1c": vals(9),
            "h2": vals(10), "r2a": vals(11), "r2b": vals(12), "r2c": vals(13),
            "j1": vals(4), "j2": vals(5), "j3": vals(6)}
    g_obs, g_lo, g_hi, b_p = boot_gain(arrs)
    hp = holm([c_p, a_p, b_p])
    f1 = boot_frac(arrs, "h1", ["r1a", "r1b", "r1c"])
    f2 = boot_frac(arrs, "h2", ["r2a", "r2b", "r2c"])
    fj = boot_frac(arrs, "h1", ["j1", "j2", "j3"])
    f16 = matched_fraction(*rates[14], *rates[15], *rates[1])
    above = rates[10][0] / rates[10][1] > rates[1][0] / rates[1][1] and \
        fisher(rates[10], rates[1]) < ALPHA
    m1k, m1n = sum(rates[i][0] for i in M1), sum(rates[i][1] for i in M1)
    print(f"  H31c (d vs disturbance-matched M1): p = {c_p:.4g} -> "
          f"{'holds' if c_pass and hp[0] else 'fails'} (Holm)")
    print(f"     fraction against M1 = {f1[0]:.3f} [{f1[1]:.3f}, {f1[2]:.3f}]; "
          f"against J30's r1-r3 (descriptive) = {fj[0]:.3f} [{fj[1]:.3f}, {fj[2]:.3f}]")
    print(f"     pooled B(M1) / B(full) = {(m1k / m1n) / (rates[2][0] / rates[2][1]):.3f} (descriptive)")
    print(f"  H31a (H2 vs disturbance-matched P2): p = {a_p:.4g} -> "
          f"{'holds' if a_pass and hp[1] else 'fails'} (Holm)")
    print(f"     fraction against P2 = {f2[0]:.3f} [{f2[1]:.3f}, {f2[2]:.3f}]")
    print(f"  H31b gain rank 2 - rank 1 = {g_obs:+.3f} 95% CI [{g_lo:+.3f}, {g_hi:+.3f}]; "
          f"one-sided p = {b_p:.4g} -> {'holds' if hp[2] else 'fails'} (Holm)")
    print(f"  B(full+H2) above unsteered: {above}")
    print(f"  descriptive rank 16 vs P16: fraction {f16:.3f}")
    return {"rates": rates, "h31c": c_pass and hp[0], "h31a": a_pass and hp[1],
            "h31b": hp[2], "above": above}


def main() -> int:
    j25 = _load("analyze_j25", "scripts/analyze_j25.py")
    pay, sc = j25.load(RES)
    present = {d["condition"] for d in pay.values()}
    missing = [c for c in C.values() if c not in present]
    if missing:
        raise SystemExit(f"conditions missing: {missing}")
    build = json.loads((RES / "build_report.json").read_text())
    content_ok = bool(build.get("content_check", {}).get("pass"))
    degen, rep_ok = j25.degenerate_flags(pay)
    print("# J31 analysis, amendment 1 (disturbance-matched controls)")
    print(f"samples {len(pay)}; repetition criterion {'validated' if rep_ok else 'NOT validated'}; "
          f"build content check {'PASS' if content_ok else 'FAIL'}")

    def gate_deg(n):
        ss = [s for s, d in pay.items() if d["condition"] == C[n]]
        g = [s for s in ss if not pay[s]["gate_flags"]]
        return len(g) / len(ss), (sum(degen[s] for s in g) / len(g)) if g else float("nan")
    for n in C:
        gr, dr = gate_deg(n)
        print(f"  {C[n]:20s} gate {gr:.3f}  degen {dr:.3f}")

    res = block(pay, sc, None, "")
    rates = res["rates"]
    manip = manipulation_ok(rates[16], rates[17])
    ident, cap = capability(rates[19], rates[20])
    rk = sum(rates[i][0] for i in P2)
    rn = sum(rates[i][1] for i in P2)
    dmg = damage_ok(rk / rn, rates[2][0] / rates[2][1])
    g1, d1 = gate_deg(1)
    g18, d18 = gate_deg(18)
    side = side_effects_ok(g1, g18, d1, d18)
    print(f"\n## Required checks (rank 2): manipulation {'ok' if manip else 'FAIL'}; capability "
          f"{'ok' if cap else 'FAIL'}{'' if ident else ' (probe not identified)'}; damage "
          f"{'ok' if dmg else 'FAIL'}; side effects {'ok' if side else 'FAIL'}")
    checks = manip and cap and dmg and side
    mr = json.loads((RES / "matched_report.json").read_text())
    cav = (" [caveat: controls matched on disturbance, not fully on G share]"
           if g_caveat(mr) else "")
    print(f"\n## REGISTERED READING, rank 1: {reading_rank1(res['h31c'])}{cav}")
    print(f"## REGISTERED READING, rank 2: "
          f"{reading(content_ok, checks, res['h31a'], res['h31b'], res['above'])}{cav}")

    res_nd = block(pay, sc, degen, " (non-degenerate sensitivity)")
    print(f"## sensitivity, rank 1: {reading_rank1(res_nd['h31c'])}")
    print(f"## sensitivity, rank 2: "
          f"{reading(content_ok, checks, res_nd['h31a'], res_nd['h31b'], res_nd['above'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
