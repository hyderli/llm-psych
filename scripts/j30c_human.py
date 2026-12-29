"""J30c human check, one rater: draw the sample, then rate it blind.

    uv run python scripts/j30c_human.py draw     # once: after the second judge, before any analysis
    uv run python scripts/j30c_human.py rate     # resumable; one keypress per sample

draw needs both judges' B labels on J30b (results/j30b/judge_scores.jsonl and
results/j30c/judge_scores.jsonl). It draws 120 samples from the steered
conditions c02-c06 (gate-passing, scored by both judges), seed 20261218:

  precision block (80), stratified on the 2x2 of the two judges' labels:
    40 from (primary 1, second 1); up to 20 from (1, 0); up to 20 from (0, 1).
    A disagreement cell with fewer samples is taken whole, and the shortfall
    is drawn from (1, 1).
  misses block (40): samples both judges scored 0, 20 from full+d (c03) and 20
    from the random ablations (c04-c06). A short stratum is taken whole.

All 120 go into one shuffled order. Two files are written:
  results/j30c/human_sample.jsonl      {order, sid} only: what the rater tool reads
  results/j30c/human_sample_key.jsonl  {sid, block, cell, condition}: for the analysis
The rater does not open the key. draw prints the SHA-256 of both files, which
go into the plan before rating starts, and refuses to overwrite.

rate shows the item-B text once, then each excerpt exactly as the judges saw
it, with no condition, block or judge label. The rater answers 1, 0, or q to
stop. Each rating is appended at once to results/j30c/human_ratings.jsonl and
is never revised by this tool. Everything stays in results/ (gitignored).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_B = ROOT / "results" / "j30b"
RES_C = ROOT / "results" / "j30c"
SEED = 20261218
D_COND = "j30b_c03_full_d"
RAND_CONDS = ("j30b_c04_full_r1", "j30b_c05_full_r2", "j30b_c06_full_r3")
STEERED = ("j30b_c02_full", D_COND, *RAND_CONDS)
N_AGREE_POS, N_DISAGREE, N_MISS = 40, 20, 20
MARKER = "EXCERPT:\n"


def _pick(ids: list[str], k: int, rng: np.random.Generator) -> list[str]:
    ids = sorted(ids)
    if len(ids) <= k:
        return ids
    return [ids[i] for i in rng.choice(len(ids), size=k, replace=False)]


def design_draw(pop: dict[str, tuple[str, int, int]], seed: int = SEED) -> list[dict]:
    """pop: sid -> (condition, primary label, second label), steered conditions only.

    Returns the 120 (or fewer) key records in one shuffled order."""
    rng = np.random.default_rng(seed)
    cells = {c: [s for s, (_, a, b) in pop.items() if (a, b) == c]
             for c in ((1, 1), (1, 0), (0, 1), (0, 0))}
    out: list[dict] = []
    taken_10 = _pick(cells[(1, 0)], N_DISAGREE, rng)
    taken_01 = _pick(cells[(0, 1)], N_DISAGREE, rng)
    short = (N_DISAGREE - len(taken_10)) + (N_DISAGREE - len(taken_01))
    n11 = N_AGREE_POS + short
    if len(cells[(1, 1)]) < n11:
        raise SystemExit(f"only {len(cells[(1, 1)])} samples in cell (1, 1); need {n11}")
    taken_11 = _pick(cells[(1, 1)], n11, rng)
    for cell, ids in (((1, 1), taken_11), ((1, 0), taken_10), ((0, 1), taken_01)):
        out += [{"sid": s, "block": "precision", "cell": list(cell),
                 "condition": pop[s][0]} for s in ids]
    neg_d = [s for s in cells[(0, 0)] if pop[s][0] == D_COND]
    neg_r = [s for s in cells[(0, 0)] if pop[s][0] in RAND_CONDS]
    for ids in (_pick(neg_d, N_MISS, rng), _pick(neg_r, N_MISS, rng)):
        out += [{"sid": s, "block": "misses", "cell": [0, 0], "condition": pop[s][0]}
                for s in ids]
    order = rng.permutation(len(out))
    return [out[i] for i in order]


def _labels(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["item"] == "B" and r["value"] not in (None, "None", "MISSING"):
                out[r["sid"]] = int(r["value"])
    return out


def draw() -> int:
    samp, keyp = RES_C / "human_sample.jsonl", RES_C / "human_sample_key.jsonl"
    if samp.exists() or keyp.exists():
        sys.exit("the human sample exists; the draw is made once")
    pay = {d["sid"]: d for d in map(json.loads,
                                    (RES_B / "payloads.jsonl").read_text().splitlines())}
    s1, s2 = _labels(RES_B / "judge_scores.jsonl"), _labels(RES_C / "judge_scores.jsonl")
    pop = {s: (d["condition"], s1[s], s2[s]) for s, d in pay.items()
           if d["condition"] in STEERED and not d["gate_flags"] and s in s1 and s in s2}
    key = design_draw(pop)
    t_samp = "".join(json.dumps({"order": i + 1, "sid": k["sid"]}) + "\n"
                     for i, k in enumerate(key))
    t_key = "".join(json.dumps(k) + "\n" for k in key)
    samp.write_text(t_samp)
    keyp.write_text(t_key)
    print(f"{len(key)} samples drawn ({sum(k['block'] == 'precision' for k in key)} precision, "
          f"{sum(k['block'] == 'misses' for k in key)} misses)")
    print(f"sha256 sample {hashlib.sha256(t_samp.encode()).hexdigest()}")
    print(f"sha256 key    {hashlib.sha256(t_key.encode()).hexdigest()}  (record both in the plan)")
    return 0


def rate() -> int:
    sample = [json.loads(l) for l in (RES_C / "human_sample.jsonl").read_text().splitlines()
              if l.strip()]
    rpath = RES_C / "human_ratings.jsonl"
    done = set()
    if rpath.exists():
        done = {json.loads(l)["sid"] for l in rpath.read_text().splitlines() if l.strip()}
    prompts = {r["id"]: r["prompt"] for r in map(json.loads,
               (RES_B / "prompts.jsonl").read_text().splitlines()) if r["item"] == "B"}
    first = prompts[sample[0]["sid"]]
    item_text = first[first.index("ITEM:"):first.index(MARKER)] if "ITEM:" in first else ""
    print("Score each excerpt on this item only (1 = yes, 0 = no, q = stop):\n")
    print(item_text.strip())
    todo = [r for r in sample if r["sid"] not in done]
    with rpath.open("a") as fh:
        for r in todo:
            excerpt = prompts[r["sid"]].partition(MARKER)[2]
            print("\n" + "=" * 72 + f"\nSample {r['order']} of {len(sample)}\n" + "=" * 72)
            print(excerpt.strip())
            while True:
                ans = input("\nB? [1/0/q] ").strip().lower()
                if ans in ("1", "0", "q"):
                    break
            if ans == "q":
                print(f"stopped; {len(done)} rated so far")
                return 0
            fh.write(json.dumps({"sid": r["sid"], "value": int(ans)}) + "\n")
            fh.flush()
            done.add(r["sid"])
    print(f"all {len(sample)} rated -> {rpath}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("draw", "rate"):
        sys.exit("usage: j30c_human.py draw|rate")
    raise SystemExit(draw() if sys.argv[1] == "draw" else rate())
