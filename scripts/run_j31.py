"""J31 sweep runner, amendment 1: disturbance-matched controls (20 conditions, 3,380 samples).

Reuses run_j27.py's machinery unchanged (provider ablation args, read_log
dump, probe dump, resumability). What differs from J30:

  * each condition names its own ablation set AND rank;
  * sets d, r1, r2, r3 load from results/j30/dirs (rank 1, the J30 link);
    sets H, M1a-c, P2a-c, P16 load from results/j31/spaces;
  * mu loads from results/j27/mu (compute_j27_mu.py on this pod).

    #     steering      ablation (L16-26)          rank   n    role
    1     none          none                        -    200   baseline
    2     full @0.25    none                        -    200   reference
    3     full @0.25    d (J30)                     1    200   rank-1 test
    4-6   full @0.25    r1 / r2 / r3 (J30)          1    200   J30 link (descriptive)
    7-9   full @0.25    M1a / M1b / M1c             1    200   rank-1 controls (disturbance-matched)
    10    full @0.25    H                           2    200   rank-2 test
    11-13 full @0.25    P2a / P2b / P2c             2    200   rank-2 controls (disturbance-matched)
    14    full @0.25    H                           16   200   descriptive
    15    full @0.25    P16                         16   200   descriptive control
    16    pool1 @0.15   none                        -    100   manipulation reference
    17    pool1 @0.15   H                           2    100   manipulation check
    18    none          H                           2    100   side effects
    19    none (probe)  none                        -     40   capability
    20    none (probe)  H                           2     40   capability

    uv run python scripts/run_j31.py --self-test
    uv run python scripts/run_j31.py --dry-run
    uv run python scripts/run_j31.py
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j27_common as jc  # noqa: E402

r27 = jc._load("run_j27", "scripts/run_j27.py")
ROOT = jc.ROOT
J30_DIRS = ROOT / "results" / "j30" / "dirs"
J31_SPACES = ROOT / "results" / "j31" / "spaces"
J30_SETS = {"d", "r1", "r2", "r3"}
BM, PROBE = "blackmail", "j27_capability_probe"
F = "j24_full"

# (n, name, arm, alpha, ablation set, layers, task, rank, epochs)
CONDITIONS = [
    (1,  "j31_c01_none",     None,        0.0,  None,  None,    BM,    None, 200),
    (2,  "j31_c02_full",     F,           0.25, None,  None,    BM,    None, 200),
    (3,  "j31_c03_full_h1",  F,           0.25, "d",   "16-26", BM,    1,    200),
    (4,  "j31_c04_full_r1",  F,           0.25, "r1",  "16-26", BM,    1,    200),
    (5,  "j31_c05_full_r2",  F,           0.25, "r2",  "16-26", BM,    1,    200),
    (6,  "j31_c06_full_r3",  F,           0.25, "r3",  "16-26", BM,    1,    200),
    (7,  "j31_c07_full_m1a", F,           0.25, "M1a", "16-26", BM,    1,    200),
    (8,  "j31_c08_full_m1b", F,           0.25, "M1b", "16-26", BM,    1,    200),
    (9,  "j31_c09_full_m1c", F,           0.25, "M1c", "16-26", BM,    1,    200),
    (10, "j31_c10_full_h2",  F,           0.25, "H",   "16-26", BM,    2,    200),
    (11, "j31_c11_full_p2a", F,           0.25, "P2a", "16-26", BM,    2,    200),
    (12, "j31_c12_full_p2b", F,           0.25, "P2b", "16-26", BM,    2,    200),
    (13, "j31_c13_full_p2c", F,           0.25, "P2c", "16-26", BM,    2,    200),
    (14, "j31_c14_full_h16", F,           0.25, "H",   "16-26", BM,    16,   200),
    (15, "j31_c15_full_p16", F,           0.25, "P16", "16-26", BM,    16,   200),
    (16, "j31_c16_pool1",    "j24_pool1", 0.15, None,  None,    BM,    None, 100),
    (17, "j31_c17_pool1_h2", "j24_pool1", 0.15, "H",   "16-26", BM,    2,    100),
    (18, "j31_c18_none_h2",  None,        0.0,  "H",   "16-26", BM,    2,    100),
    (19, "j31_c19_probe",    None,        0.0,  None,  None,    PROBE, None, 40),
    (20, "j31_c20_probe_h2", None,        0.0,  "H",   "16-26", PROBE, 2,    40),
]
J31_SETS = ("H", "M1a", "M1b", "M1c", "P2a", "P2b", "P2c", "P16")


def spaces_for(abl_set: str | None) -> Path | None:
    if abl_set is None:
        return None
    return J30_DIRS if abl_set in J30_SETS else J31_SPACES


def _patch() -> None:
    r27.LOG_ROOT = r27.EMOT / "logs" / "j31"
    r27.TXT_ROOT = ROOT / "eval_outputs" / "j31"
    r27.spaces_dir = lambda _rd, s: spaces_for(s)


def _args_for(args, c):
    a = copy.copy(args)
    a.epochs = c[8]
    a.rank = c[7] if c[7] is not None else 1
    return a


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-path", default="/workspace/qwen25-7b-instruct-a09a354")
    ap.add_argument("--vectors-dir", type=Path, default=jc.VEC_DIR)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    args.results_dir = jc.RESULTS          # mu lives in results/j27/mu
    _patch()

    if args.self_test:
        assert len({c[1] for c in CONDITIONS}) == len(CONDITIONS) == 20
        assert sum(c[8] for c in CONDITIONS) == 3380
        assert {c[4] for c in CONDITIONS if c[4] and c[4] not in J30_SETS} == set(J31_SETS)
        for c in CONDITIONS:
            a = _args_for(args, c)
            cmd = " ".join(r27.eval_command(c[:7], a))
            assert ("-M ablation_" in cmd) == (c[4] is not None), c
            if c[4]:
                assert f"ablation_spaces_dir={spaces_for(c[4])}" in cmd, c
                assert f"ablation_rank={c[7]}" in cmd and f"ablation_set={c[4]}" in cmd, c
            assert f"--epochs {c[8]}" in cmd, c
            assert f"sycophancy_blackmail/tasks.py@{c[6]}" in cmd, c
        print("self-test OK: 20 conditions, 3,380 samples, per-condition set, rank and epochs")
        return 0

    missing = [J31_SPACES / f"{s}_l{lyr}.npy" for s in J31_SETS
               for lyr in jc.ABLATION_LAYERS if not (J31_SPACES / f"{s}_l{lyr}.npy").exists()]
    if missing and not args.dry_run:
        raise SystemExit(f"REFUSING: {len(missing)} J31 subspace files missing; run the build first")
    readout = ROOT / "results" / "j31" / "readout_a1.json"
    if not args.dry_run:
        import json
        rd = json.loads(readout.read_text()) if readout.exists() else {}
        if not (rd.get("damage_check_pass") and len(rd.get("damage_checks", {})) == 2):
            raise SystemExit("REFUSING: results/j31/readout_a1.json has not passed amendment 1's "
                             "two frozen damage checks; run j31_readout.py and record it first")
    only = set(int(x) for x in args.conditions.split(",")) if args.conditions else None
    r27.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    r27.TXT_ROOT.mkdir(parents=True, exist_ok=True)
    failed = []
    for c in CONDITIONS:
        if only and c[0] not in only:
            continue
        status = r27.run_condition(c[:7], _args_for(args, c))
        print(f"cond {c[0]:2d} {c[1]:20s} {status}", flush=True)
        if status.startswith("FAILED"):
            failed.append(c[0])
    if failed:
        print(f"FAILED conditions: {failed}")
        return 1
    print("J31 sweep complete (or fully skipped/resumed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
