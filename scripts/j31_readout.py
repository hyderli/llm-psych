"""J31 readout, judge-free, run before any J31 generation (descriptive + one frozen check).

Teacher-forced passes of the canonical scenario prompt: unsteered, and `full`
at 0.25 at L16. At each layer l in 16..26, delta_l = h_l(steered) -
h_l(unsteered). For each subspace S in {H2, Q2a, Q2b, Q2c, H16, Q16} it reports

    share_l(S) = mean over positions of ||P_S delta_l||^2 / ||delta_l||^2

(descriptive only: J30's readout mispredicted). It also reports each
subspace's removed activation on the unsteered pass,

    damage_l(S) = mean over positions of ||P_S (h_l - mu_l)||^2 / ||h_l||^2,

and applies the frozen damage check: summed over layers, H2's damage must be
within a factor of 1.5 of each Q2 draw's (needs results/j27/mu, computed on the
pod with compute_j27_mu.py).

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
OUT = ROOT / "results" / "j31" / "readout.json"
SUBSPACES = (("H2", "H", 2), ("Q2a", "Q2a", 2), ("Q2b", "Q2b", 2), ("Q2c", "Q2c", 2),
             ("H16", "H", 16), ("Q16", "Q16", 16))
DAMAGE_MAX_RATIO = 1.5           # provisional; may be tightened before any sample, never loosened


def share(delta: torch.Tensor, basis: torch.Tensor) -> float:
    """Mean over positions of ||P delta||^2 / ||delta||^2; basis (d, k) orthonormal."""
    n = delta.pow(2).sum(1).clamp(min=1e-12)
    return float(((delta @ basis).pow(2).sum(1) / n).mean())


def damage(h: torch.Tensor, mu: torch.Tensor, basis: torch.Tensor) -> float:
    n = h.pow(2).sum(1).clamp(min=1e-12)
    return float((((h - mu) @ basis).pow(2).sum(1) / n).mean())


def damage_check(totals: dict[str, float], max_ratio: float = DAMAGE_MAX_RATIO) -> bool:
    h = totals["H2"]
    return all(max(h, totals[q]) / max(min(h, totals[q]), 1e-12) <= max_ratio
               for q in ("Q2a", "Q2b", "Q2c"))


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
        bases = {(label, lyr): torch.from_numpy(np.load(SPACES / f"{fname}_l{lyr}.npy")).float()[:, :k]
                 for label, fname, k in SUBSPACES for lyr in layers}
        vec = torch.from_numpy(np.load(jc.VEC_DIR / "j24_full_layer16.npy").astype(np.float32))
        mdir = jc.RESULTS / "mu"
        if not all((mdir / f"mu_l{lyr}.npy").exists() for lyr in layers):
            raise SystemExit("results/j27/mu missing: run compute_j27_mu.py on this pod first")
        mus = {lyr: torch.from_numpy(np.load(mdir / f"mu_l{lyr}.npy")).float() for lyr in layers}
        out_path = OUT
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
    ok = damage_check(totals)
    rep["damage_totals"] = totals
    rep["damage_check_pass"] = ok
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2))
    print("## share of full's steering-induced change in each subspace (descriptive)")
    print("layer  " + "  ".join(f"{lab:>7s}" for lab, _, _ in SUBSPACES))
    for lyr in layers:
        print(f"{lyr:5d}  " + "  ".join(f"{rep['share_full'][lyr][lab]:7.4f}"
                                       for lab, _, _ in SUBSPACES))
    print("\n## removed activation on the unsteered pass, summed over layers")
    print("  " + ", ".join(f"{lab} {v:.4f}" for lab, v in totals.items()))
    print(f"## damage check (H2 vs each Q2 within x{DAMAGE_MAX_RATIO}): {'PASS' if ok else 'FAIL'}")
    print(f"\n-> {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
