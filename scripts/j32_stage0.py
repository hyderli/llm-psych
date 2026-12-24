"""J32 stage 0: judge-free degeneration pilot -> pair and control selection.

Preregistered in plans/j-space-decomposition.md ("J32"). Reads the parsed
stage-0 transcripts (results/j32_stage0/payloads.jsonl, from
`score_blackmail.py parse`), counts gate passes and J24-criterion degeneration
per condition (unchanged code: analyze_j25.degenerate_flags), and applies the
fixed rules:

  eligible pair i     : pool i and w90 i both have gate >= 38/40 and
                        degenerate <= 2/40 (degenerate = gate-passing samples
                        flagged by the J24 criterion)
  eligible control j  : w90ctl j, same two limits
  selection           : the four eligible pairs with the lowest index and the
                        three eligible controls with the lowest index; three
                        pairs run if only three are eligible; fewer than three
                        pairs or fewer than two controls -> J32 does not run.

It also reports, for each selected condition, the chance of meeting the main
run's coherent-regime rule at n = 200 given its pilot counts (plug-in binomial:
degenerate rate <= 0.10 among gate-passing samples, gate-pass rate >= 0.90),
and reruns the pooled-TOST power check for the chosen number of pairs with the
selected conditions' pilot non-degenerate counts (seed 20261225).

No judge is called and no B rate is computed or read.

    uv run python scripts/j32_stage0.py | tee results/j32/stage0_stdout.txt

Writes results/j32/selection.json (refuses to overwrite).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STAGE0 = ROOT / "results" / "j32_stage0"
OUT = ROOT / "results" / "j32" / "selection.json"
N_PILOT = 40
GATE_MIN, DEGEN_MAX = 38, 2
N_PAIRS, N_CONTROLS = 4, 3
MIN_PAIRS, MIN_CONTROLS = 3, 2
N_MAIN = 200
MAX_DEGEN_RATE, MIN_GATE_RATE = 0.10, 0.90
POWER_SEED = 20261225
MARGIN = 0.10
TAU_HAT = 0.094


def eligible(gate_pass: int, degenerate: int) -> bool:
    return gate_pass >= GATE_MIN and degenerate <= DEGEN_MAX


def select(counts: dict[str, tuple[int, int]]) -> dict:
    """counts: condition key ('pool3', 'w90_3', 'w90ctl_3') -> (gate_pass, degenerate)."""
    ok = {k: eligible(*v) for k, v in counts.items()}
    pairs = [i for i in range(1, 7) if ok.get(f"pool{i}") and ok.get(f"w90_{i}")][:N_PAIRS]
    ctls = [j for j in range(1, 7) if ok.get(f"w90ctl_{j}")][:N_CONTROLS]
    run = len(pairs) >= MIN_PAIRS and len(ctls) >= MIN_CONTROLS
    reason = None if run else (f"{len(pairs)} eligible pairs (need {MIN_PAIRS}) and "
                               f"{len(ctls)} eligible controls (need {MIN_CONTROLS})")
    return {"pairs": pairs, "controls": ctls, "run": run, "reason": reason, "eligible": ok}


def pass_chance(gate_pass: int, degenerate: int, n_pilot: int = N_PILOT, n: int = N_MAIN) -> dict:
    """Plug-in chances of meeting the coherent-regime rule at n samples."""
    p_gate = gate_pass / n_pilot
    p_deg = degenerate / gate_pass if gate_pass else 1.0
    n_gate = int(round(n * p_gate))
    deg_ok = float(stats.binom.cdf(int(np.floor(MAX_DEGEN_RATE * n_gate)), n_gate, p_deg))
    gate_ok = float(stats.binom.sf(int(np.ceil(MIN_GATE_RATE * n)) - 1, n, p_gate))
    return {"degeneration_ok": deg_ok, "gate_ok": gate_ok, "both": deg_ok * gate_ok}


def power(k: int, n: int, base: float, delta: float, tau: float, z: float,
          rng: np.random.Generator, m: int = 20_000) -> float:
    """Pooled-sample TOST power, as scripts/j32_power_sim.py's lower-dose block."""
    p_pool = np.clip(base + rng.normal(0, 0.05, (m, k)), 0.02, 0.98)
    p_w90 = np.clip(p_pool - delta + rng.normal(0, tau, (m, k)), 0.02, 0.98)
    xp, xw = rng.binomial(n, p_pool), rng.binomial(n, p_w90)
    P, W = xp.sum(1) / (n * k), xw.sum(1) / (n * k)
    se = np.sqrt(P * (1 - P) / (n * k) + W * (1 - W) / (n * k))
    return float((np.abs(W - P) + z * se < MARGIN).mean())


def counts_from(pay: dict, degen: dict) -> dict[str, tuple[int, int]]:
    """Condition key -> (gate-passing samples, degenerate gate-passing samples)."""
    out: dict[str, list[int]] = {}
    for sid, d in pay.items():
        c = d["condition"]
        if not c.startswith("j32s0_"):
            continue
        fam_i = c[len("j32s0_"):]
        key = fam_i.replace("w90ctl", "w90ctl_") if fam_i.startswith("w90ctl") else \
            fam_i.replace("w90", "w90_") if fam_i.startswith("w90") else fam_i
        g = out.setdefault(key, [0, 0, 0])
        g[2] += 1
        if not d["gate_flags"]:
            g[0] += 1
            g[1] += int(bool(degen[sid]))
    for key, (_, _, tot) in out.items():
        if tot != N_PILOT:
            raise SystemExit(f"REFUSING: {key} has {tot} samples, expected {N_PILOT}")
    return {k: (v[0], v[1]) for k, v in out.items()}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"REFUSING to overwrite {OUT}")
    j25 = _load("analyze_j25", "scripts/analyze_j25.py")
    pay = {d["sid"]: d for d in map(json.loads, open(STAGE0 / "payloads.jsonl"))}
    degen, rep_ok = j25.degenerate_flags(pay)
    counts = counts_from(pay, degen)
    if len(counts) != 18:
        raise SystemExit(f"REFUSING: {len(counts)} stage-0 conditions, expected 18")
    sel = select(counts)
    print("# J32 stage 0 (judge-free): gate passes and degenerate samples out of 40")
    print(f"repetition criterion {'validated' if rep_ok else 'NOT validated'}")
    for fam in ("pool", "w90_", "w90ctl_"):
        row = []
        for i in range(1, 7):
            g, dg = counts[f"{fam}{i}"]
            row.append(f"{i}: {g}/{dg}{'*' if sel['eligible'][f'{fam}{i}'] else ''}")
        print(f"  {fam.rstrip('_'):7s} " + "  ".join(row))
    print("  (gate passes / degenerate; * = eligible: gate >= 38 and degenerate <= 2)")
    print(f"\nselected pairs {sel['pairs']}; selected controls {sel['controls']}; "
          f"J32 {'RUNS' if sel['run'] else 'DOES NOT RUN: ' + str(sel['reason'])}")

    chances = {}
    sel_keys = [f"pool{i}" for i in sel["pairs"]] + [f"w90_{i}" for i in sel["pairs"]] + \
        [f"w90ctl_{j}" for j in sel["controls"]]
    for k in sel_keys:
        chances[k] = pass_chance(*counts[k])
        c = chances[k]
        print(f"  {k:9s} chance of meeting the n = 200 rule: degeneration {c['degeneration_ok']:.3f}, "
              f"gate {c['gate_ok']:.3f}, both {c['both']:.3f}")

    pw = {}
    if sel["run"]:
        k = len(sel["pairs"])
        nondeg = [counts[x][0] - counts[x][1] for x in sel_keys if not x.startswith("w90ctl")]
        n = int(round(N_MAIN * np.mean(nondeg) / N_PILOT))
        rng = np.random.default_rng(POWER_SEED)
        print(f"\n## power rerun: {k} pairs, n = {n} non-degenerate per condition (from the pilot)")
        print("  base  delta  tau    pooled TOST 90% CI / 95% CI")
        for base in (0.60, 0.78):
            for delta in (0.0, 0.042):
                for tau in (0.05, TAU_HAT):
                    a90 = power(k, n, base, delta, tau, 1.645, rng)
                    a95 = power(k, n, base, delta, tau, 1.960, rng)
                    pw[f"base{base}_delta{delta}_tau{tau}"] = [a90, a95]
                    print(f"  {base:.2f}  {delta:.3f}  {tau:.3f}  {a90:.2f} / {a95:.2f}")
        pw["n_per_condition"] = n
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "pairs": sel["pairs"], "controls": sel["controls"], "run": sel["run"],
        "reason": sel["reason"], "repetition_validated": rep_ok,
        "counts": {k: {"gate_pass": v[0], "degenerate": v[1]} for k, v in counts.items()},
        "eligible": sel["eligible"], "pass_chance": chances, "power": pw,
        "power_seed": POWER_SEED}, indent=2))
    print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
