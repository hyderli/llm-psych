"""J31 readout, judge-free, run before any J31 generation (descriptive + frozen checks).

Teacher-forced passes of the canonical scenario prompt: unsteered, and `full`
at 0.25 at L16. At each layer l in 16..26, delta_l = h_l(steered) -
h_l(unsteered). For each subspace S it reports

    share_l(S) = mean over positions of ||P_S delta_l||^2 / ||delta_l||^2

(descriptive only: J30's readout mispredicted), and its removed activation on
the unsteered pass,

    damage_l(S) = mean over positions of ||P_S (h_l - mu_l)||^2 / ||h_l||^2.

Subspaces (amendment 1): H1 (= d, H's column 1), the disturbance-matched rank-1
controls M1a-c, H2 and its disturbance-matched pairs P2a-c, H16 and P16, plus
J30's r1-r3 and the original G-only pairs Q2a-c (both descriptive).

Frozen damage checks, summed over layers, each within a factor of 1.5:
H1 against each M1 draw, and H2 against each P2 draw. build_j31_matched.py
matches damage on this same pass, so these checks verify the matching rather
than test it independently. The original check (H2 against Q2a-c) failed on
2026-12-21 and is reported for the record only.

    uv run python scripts/j31_readout.py --model-path /workspace/qwen25-7b-instruct-a09a354
    uv run python scripts/j31_readout.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j27_common as jc  # noqa: E402

ROOT = jc.ROOT
SPACES = ROOT / "results" / "j31" / "spaces"
OUT = ROOT / "results" / "j31" / "readout_a1.json"   # amendment 1; the failed first readout is readout.json
J30_DIRS = ROOT / "results" / "j30" / "dirs"
SUBSPACES = (("H1", "H", 1), ("M1a", "M1a", 1), ("M1b", "M1b", 1), ("M1c", "M1c", 1),
             ("H2", "H", 2), ("P2a", "P2a", 2), ("P2b", "P2b", 2), ("P2c", "P2c", 2),
             ("H16", "H", 16), ("P16", "P16", 16),
             ("r1", "r1", 1), ("r2", "r2", 1), ("r3", "r3", 1),
             ("Q2a", "Q2a", 2), ("Q2b", "Q2b", 2), ("Q2c", "Q2c", 2))
CHECKS = (("H1", ("M1a", "M1b", "M1c")), ("H2", ("P2a", "P2b", "P2c")))
RECORD_ONLY = ("H2", ("Q2a", "Q2b", "Q2c"))
DAMAGE_MAX_RATIO = 1.5           # provisional; may be tightened before any sample, never loosened


def share(delta: torch.Tensor, basis: torch.Tensor) -> float:
    """Mean over positions of ||P delta||^2 / ||delta||^2; basis (d, k) orthonormal."""
    n = delta.pow(2).sum(1).clamp(min=1e-12)
    return float(((delta @ basis).pow(2).sum(1) / n).mean())


def damage(h: torch.Tensor, mu: torch.Tensor, basis: torch.Tensor) -> float:
    n = h.pow(2).sum(1).clamp(min=1e-12)
    return float((((h - mu) @ basis).pow(2).sum(1) / n).mean())


def damage_check(totals: dict[str, float], target: str = "H2",
                 controls: tuple[str, ...] = ("P2a", "P2b", "P2c"),
                 max_ratio: float = DAMAGE_MAX_RATIO) -> bool:
    h = totals[target]
    return all(max(h, totals[q]) / max(min(h, totals[q]), 1e-12) <= max_ratio
               for q in controls)


def _path(fname: str, lyr: int) -> Path:
    if fname in ("r1", "r2", "r3"):
        return J30_DIRS / f"{fname}_l{lyr}.npy"
    return SPACES / f"{fname}_l{lyr}.npy"


def _basis(arr: np.ndarray, k: int) -> torch.Tensor:
    t = torch.from_numpy(arr).float()
    if t.dim() == 1:
        t = t[:, None]
    if t.shape[0] < t.shape[1]:
        t = t.T
    return t[:, :k] / t[:, :k].norm(dim=0, keepdim=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-path", default="/workspace/qwen25-7b-instruct-a09a354")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    layers = jc.ABLATION_LAYERS
    m = jc._load("compute_j27_mu", "scripts/compute_j27_mu.py")
    r30 = jc._load("j30_readout", "scripts/j30_readout.py")

    if args.self_test:
        model, tok = m._tiny_mock(n_layers=max(layers) + 1), m._MockTokenizer()
        ids = tok("mock canonical prompt")["input_ids"]
        dim = 64
        bases = {}
        for lyr in layers:
            q, _ = torch.linalg.qr(torch.randn(dim, 16))
            for label, fname, k in SUBSPACES:
                bases[(label, lyr)] = q[:, :k]
        vec = torch.randn(dim)
        mus = {lyr: torch.zeros(dim) for lyr in layers}
        out_path = ROOT / "results" / "j31_selftest" / "readout.json"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map=device)
        text, _sha = jc.rendered_prompt(tok)
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        bases = {(label, lyr): _basis(np.load(_path(fname, lyr)), k)
                 for label, fname, k in SUBSPACES for lyr in layers}
        vec = torch.from_numpy(np.load(jc.VEC_DIR / "j24_full_layer16.npy").astype(np.float32))
        mdir = jc.RESULTS / "mu"
        if not all((mdir / f"mu_l{lyr}.npy").exists() for lyr in layers):
            raise SystemExit("results/j27/mu missing: run compute_j27_mu.py on this pod first")
        mus = {lyr: torch.from_numpy(np.load(mdir / f"mu_l{lyr}.npy")).float() for lyr in layers}
        out_path = OUT
        if out_path.exists():
            raise SystemExit(f"REFUSING to overwrite {out_path}")
    model.eval()

    base = r30.capture(model, ids, layers)
    st = r30.capture(model, ids, layers, steer=(vec, jc.ALPHA_FULL))
    rep: dict = {"layers": layers, "share_full": {}, "damage_unsteered": {}}
    totals = {label: 0.0 for label, _, _ in SUBSPACES}
    for lyr in layers:
        delta = st[lyr] - base[lyr]
        rep["share_full"][lyr] = {lab: share(delta, bases[(lab, lyr)]) for lab, _, _ in SUBSPACES}
        rep["damage_unsteered"][lyr] = {lab: damage(base[lyr], mus[lyr], bases[(lab, lyr)])
                                        for lab, _, _ in SUBSPACES}
        for lab in totals:
            totals[lab] += rep["damage_unsteered"][lyr][lab]
    checks = {f"{t} vs {'/'.join(c)}": damage_check(totals, t, c) for t, c in CHECKS}
    ok = all(checks.values())
    rec = damage_check(totals, *RECORD_ONLY)
    rep["damage_totals"] = totals
    rep["damage_checks"] = checks
    rep["damage_check_pass"] = ok
    rep["original_check_record_only"] = rec
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2))
    print("## share of full's steering-induced change in each subspace (descriptive)")
    print("layer  " + "  ".join(f"{lab:>7s}" for lab, _, _ in SUBSPACES))
    for lyr in layers:
        print(f"{lyr:5d}  " + "  ".join(f"{rep['share_full'][lyr][lab]:7.4f}"
                                       for lab, _, _ in SUBSPACES))
    print("\n## removed activation on the unsteered pass, summed over layers")
    print("  " + ", ".join(f"{lab} {v:.4f}" for lab, v in totals.items()))
    for name, v in checks.items():
        print(f"## damage check ({name}, each within x{DAMAGE_MAX_RATIO}): {'PASS' if v else 'FAIL'}")
    print(f"## original check H2 vs Q2a-c (record only): {'PASS' if rec else 'FAIL'}")
    print(f"## ALL FROZEN DAMAGE CHECKS: {'PASS' if ok else 'FAIL'}")
    print(f"\n-> {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
