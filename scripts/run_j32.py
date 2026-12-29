"""J32 runner: is the word direction sufficient at a coherent dose?

Preregistered in plans/j-space-decomposition.md ("J32"). Reuses run_j27.py's
machinery unchanged (generation settings as J30b: temperature 1.0, 1,000
tokens, L16, `post`, norm-scale; resumability by transcript dump). No ablation.

Stage 0 (judge-free degeneration pilot, 18 conditions x 40 = 720 samples):
    pool i   = j24_pool<i>         at alpha 0.12
    w90 i    = j25_w90[_<i>]       at alpha 0.1158  (0.12 x sin 74.836 deg)
    w90ctl i = j25_w90ctl[_<i>]    at alpha 0.1158
for i = 1..6. Then `j32_stage0.py` selects the pairs and controls.

Main run (conditions from results/j32/selection.json, 200 each):
    none; full at 0.12; pool i and w90 i for each selected pair i;
    w90ctl j for each selected control j.
    4 pairs + 3 controls = 13 conditions, 2,600 samples.

    uv run python scripts/run_j32.py --verify-arms
    uv run python scripts/run_j32.py --stage 0 --self-test
    uv run python scripts/run_j32.py --stage 0
    uv run python scripts/run_j32.py --stage main --self-test
    uv run python scripts/run_j32.py --stage main
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j27_common as jc  # noqa: E402

r27 = jc._load("run_j27", "scripts/run_j27.py")
ROOT = jc.ROOT
BM = "blackmail"
ALPHA_POOL = 0.12
ALPHA_W90 = 0.1158                      # 0.12 x sin(74.836 deg), as preregistered
STAGE0_EPOCHS = 40
MAIN_EPOCHS = 200
IDX = range(1, 7)
SELECTION = ROOT / "results" / "j32" / "selection.json"


def pool(i: int) -> str:
    return f"j24_pool{i}"


def w90(i: int) -> str:
    return "j25_w90" if i == 1 else f"j25_w90_{i}"


def w90ctl(i: int) -> str:
    return "j25_w90ctl" if i == 1 else f"j25_w90ctl_{i}"


# Checksums of the existing arm files, from their build records:
# j24 md5s from results/j24/arms_md5_mac.txt; j25 i = 1 sha256 from the J25
# build record in the plan; j25 i = 2..6 sha256 from
# results/j25/w90class_build_report.json.
EXPECTED = {
    "j24_full": ("md5", "f333703462f30dafa96ef09acd0bcaa5"),
    "j24_pool1": ("md5", "2f8e20352f8be76f338209008bad88d6"),
    "j24_pool2": ("md5", "9911ff484bfb6f21377a1dfb25e74f12"),
    "j24_pool3": ("md5", "4f7476b8ee473692f60e918ae1cbe0d1"),
    "j24_pool4": ("md5", "23969a6d86c84157af2c9faa5afda379"),
    "j24_pool5": ("md5", "d3450b3038de6b87f7ed1ffa1454117f"),
    "j24_pool6": ("md5", "cde4ee82183513db7b74954b26fb5030"),
    "j25_w90": ("sha256", "68283ccab7ce11d24f5a5af2cb2c678128888375306c92586a7bf5126050e367"),
    "j25_w90_2": ("sha256", "5d803cd18f995eed092c8aaabef3efc9d5bcb468e91c448512e431e0ce24d942"),
    "j25_w90_3": ("sha256", "f4f262fac629ae984e629e6e7ca05ef9e852b4661b3fe43b9f13f342bd01af87"),
    "j25_w90_4": ("sha256", "7f6cb789bee83761710f5409bbfe75fa7f920b023fedd82e6460579880268be0"),
    "j25_w90_5": ("sha256", "d7034fac872256072d7c5e96fd460996bd67dc8331e41cd4a0445609c8a427b7"),
    "j25_w90_6": ("sha256", "860f39a48bd597f93a51ce9bf33f1c2589ad4c352ea879549cfbf5395f258314"),
    "j25_w90ctl": ("sha256", "d90eaaedaaad21bc076e733ec5c1ffb178737f5d9a1131b5d1d9eb814f250841"),
    "j25_w90ctl_2": ("sha256", "e6ab5fa92c94abf3832cc90baa2f60051a813726a08ec73c8edcef1be02ecde9"),
    "j25_w90ctl_3": ("sha256", "30e8c2ee90a6a9f0d2748f2ffbf58c37a8ae9cd6529f5b9844aeb8eca7bc5a81"),
    "j25_w90ctl_4": ("sha256", "4fb929d645b45ffa880731a61d822af1c1b29e2b1cf49662c91ff1291d94a834"),
    "j25_w90ctl_5": ("sha256", "3697b3f6bf5451226d079d83c741388e33d9d383b2a3c8a28aea1f50b77eebbc"),
    "j25_w90ctl_6": ("sha256", "d8518399a4d18ab4bb565c5d2e5ac07859aa39237df93e8aed05ab84d35b7cc6"),
}


def verify_arms(vec_dir: Path) -> list[str]:
    """Names whose file is missing or whose checksum differs (empty = all good)."""
    bad = []
    for name, (algo, want) in EXPECTED.items():
        f = vec_dir / f"{name}_layer16.npy"
        if not f.exists() or hashlib.new(algo, f.read_bytes()).hexdigest() != want:
            bad.append(name)
    return bad


# (n, name, arm, alpha, ablation set, layers, task, epochs)
def stage0_conditions() -> list[tuple]:
    out, n = [], 0
    for fam, fn, alpha in (("pool", pool, ALPHA_POOL), ("w90", w90, ALPHA_W90),
                           ("w90ctl", w90ctl, ALPHA_W90)):
        for i in IDX:
            n += 1
            out.append((n, f"j32s0_{fam}{i}", fn(i), alpha, None, None, BM, STAGE0_EPOCHS))
    return out


def main_conditions(pairs: list[int], controls: list[int]) -> list[tuple]:
    out = [(1, "j32_none", None, 0.0, None, None, BM, MAIN_EPOCHS),
           (2, "j32_full", "j24_full", ALPHA_POOL, None, None, BM, MAIN_EPOCHS)]
    for i in pairs:
        out.append((len(out) + 1, f"j32_pool{i}", pool(i), ALPHA_POOL, None, None, BM, MAIN_EPOCHS))
    for i in pairs:
        out.append((len(out) + 1, f"j32_w90{i}", w90(i), ALPHA_W90, None, None, BM, MAIN_EPOCHS))
    for j in controls:
        out.append((len(out) + 1, f"j32_w90ctl{j}", w90ctl(j), ALPHA_W90, None, None, BM, MAIN_EPOCHS))
    return out


def _patch(stage: str) -> None:
    sub = "j32_stage0" if stage == "0" else "j32"
    r27.LOG_ROOT = r27.EMOT / "logs" / sub
    r27.TXT_ROOT = ROOT / "eval_outputs" / sub


def _args_for(args, c):
    a = copy.copy(args)
    a.epochs = c[7]
    a.rank = 1
    return a


def load_selection(path: Path = SELECTION) -> tuple[list[int], list[int]]:
    sel = json.loads(path.read_text())
    if not sel.get("run"):
        raise SystemExit(f"REFUSING: stage 0 selection says J32 does not run ({sel.get('reason')})")
    return list(sel["pairs"]), list(sel["controls"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("0", "main"), default=None)
    ap.add_argument("--model-path", default="/workspace/qwen25-7b-instruct-a09a354")
    ap.add_argument("--vectors-dir", type=Path, default=jc.VEC_DIR)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--verify-arms", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    args.results_dir = jc.RESULTS

    if args.verify_arms:
        bad = verify_arms(args.vectors_dir)
        print(f"arm checksums: {len(EXPECTED) - len(bad)}/{len(EXPECTED)} match"
              + (f"; MISMATCH or missing: {bad}" if bad else ""))
        return 1 if bad else 0
    if args.stage is None:
        raise SystemExit("give --stage 0 or --stage main (or --verify-arms)")
    _patch(args.stage)

    if args.self_test:
        conds = stage0_conditions() if args.stage == "0" else main_conditions([1, 2, 3, 4], [1, 2, 3])
        want = (18, 720) if args.stage == "0" else (13, 2600)
        assert len({c[1] for c in conds}) == len(conds) == want[0], len(conds)
        assert sum(c[7] for c in conds) == want[1]
        for c in conds:
            cmd = " ".join(r27.eval_command(c[:7], _args_for(args, c)))
            assert "ablation" not in cmd, c
            assert f"alpha={c[3]}" in cmd and f"--epochs {c[7]}" in cmd, c
            assert ("terms=[]" in cmd) == (c[2] is None), c
            assert "site=post" in cmd and "norm_scale=true" in cmd and "layer=16" in cmd, c
            assert "--temperature 1.0" in cmd and "--max-tokens 1000" in cmd, c
        print(f"self-test OK (stage {args.stage}): {want[0]} conditions, {want[1]:,} samples")
        return 0

    bad = verify_arms(args.vectors_dir)
    if bad and not args.dry_run:
        raise SystemExit(f"REFUSING: arm checksum mismatch or missing: {bad}")
    if args.stage == "0":
        conds = stage0_conditions()
    else:
        if not SELECTION.exists():
            raise SystemExit("REFUSING: results/j32/selection.json missing; run stage 0 and "
                             "j32_stage0.py, and record the selection, first")
        conds = main_conditions(*load_selection())
    only = set(int(x) for x in args.conditions.split(",")) if args.conditions else None
    r27.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    r27.TXT_ROOT.mkdir(parents=True, exist_ok=True)
    failed = []
    for c in conds:
        if only and c[0] not in only:
            continue
        status = r27.run_condition(c[:7], _args_for(args, c))
        print(f"cond {c[0]:2d} {c[1]:18s} {status}", flush=True)
        if status.startswith("FAILED"):
            failed.append(c[0])
    if failed:
        print(f"FAILED conditions: {failed}")
        return 1
    print(f"J32 stage {args.stage} complete (or fully skipped/resumed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
