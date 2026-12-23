"""J31 amendment 1: the hostile-push vector p_L at each layer L16-L26 (runs on the Mac).

J24's hostile push of a unit direction x at layer L is

    push_L(x) = mean over hostile tokens of z - mean over all tokens of z,
    z = ((J_L x) * g) @ W_U^T        (vocab-centred J-lens logits)

which is linear in x: push_L(x) = p_L . x with

    p_L = J_L^T ( g * (W_U^T c) ),   c_t = [t hostile] / n_hostile - 1 / V.

The pod needs the push of each control column to accept or reject it, and has
no lens. So p_L is computed here once and copied to the pod.

Acceptance (the script refuses on failure): at L16, p_16 . x reproduces the build's
recorded pushes of d (1.040) and of H column 2 (0.985) within 0.02. The build
computed those in the unembedding's dtype, so small differences are expected.

    uv run python scripts/j31_push_vectors.py

Outputs (refuses to overwrite): results/j31/push/p_l<L>.npy (float32, d_model),
results/j31/push/push_meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "j31" / "push"
REPRO_TOL = 0.02


def push_vector(jf: torch.Tensor, g: torch.Tensor, w_u: torch.Tensor,
                hostile: torch.Tensor) -> torch.Tensor:
    """p with push(x) = p . x for unit x. jf (d, d) as the build uses it (z = x @ jf.T)."""
    v = w_u.shape[0]
    c = torch.full((v,), -1.0 / v, dtype=torch.float64)
    c[hostile] += 1.0 / int(hostile.sum())
    wc = w_u.double().T @ c                       # (d,)
    return (jf.double().T @ (g.double() * wc)).float()


def push_direct(x: torch.Tensor, jf: torch.Tensor, g: torch.Tensor, w_u: torch.Tensor,
                hostile: torch.Tensor) -> float:
    """The build's own formula, in float64 (for the tests)."""
    z = (x / x.norm()).double() @ jf.double().T
    z = (z * g.double()) @ w_u.double().T
    return float((z - z.mean())[hostile].mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-config", type=Path,
                    default=ROOT / "configs" / "model" / "qwen25_7b.yaml")
    ap.add_argument("--lens-source", default="neuronpedia")
    ap.add_argument("--lens-path", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import j27_common as jc                                       # noqa: E402
    layers = jc.ABLATION_LAYERS
    planned = [OUT / f"p_l{lyr}.npy" for lyr in layers] + [OUT / "push_meta.json"]
    for f in planned:
        if f.exists():
            raise SystemExit(f"REFUSING to overwrite {f}")
    build = json.loads((ROOT / "results" / "j31" / "build_report.json").read_text())
    rec = build["content_check"]

    dec = jc._load("dec", "scripts/decompose_emotion_vectors.py")
    sc = jc._load("sc", "scripts/score_j22_diagnostic.py")
    lex = sc.WORDS | sc.J23_EXTRA_WORDS
    cfg = dec._load_model_config(args.model_config)
    hf_id, revision = cfg["hf_model_id"], cfg.get("hf_revision")
    print("loading tokenizer, unembedding, lens ...", flush=True)
    tok = dec._load_tokenizer(hf_id, revision=revision,
                              trust_remote_code=cfg.get("trust_remote_code", False))
    w_u, g = dec._load_unembed_and_norm_shards(hf_id, revision)
    j, lens_prov = dec._load_jlens(args.lens_source, hf_id, args.lens_path)

    print("decoding the vocabulary for the hostility mask ...", flush=True)
    vocab = w_u.shape[0]
    hostile = torch.zeros(vocab, dtype=torch.bool)
    for t in range(vocab):
        try:
            s = tok.decode([t])
        except Exception:                                          # noqa: BLE001
            continue
        if sc.lexicon_hits(sc.words(s), lex)[0] > 0:
            hostile[t] = True

    spaces = ROOT / "results" / "j31" / "spaces"
    ps = {lyr: push_vector(j[lyr].float(), g, w_u, hostile) for lyr in layers}
    h16 = torch.from_numpy(np.load(spaces / f"H_l{jc.LAYER}.npy")).float()
    got_d, got_c2 = float(ps[jc.LAYER] @ h16[:, 0]), abs(float(ps[jc.LAYER] @ h16[:, 1]))
    print(f"L16 reproduction: d {got_d:.4f} (build {rec['d_push']:.4f}); "
          f"|column 2| {got_c2:.4f} (build {rec['column2_abs_push']:.4f})")
    if abs(got_d - rec["d_push"]) > REPRO_TOL or abs(got_c2 - rec["column2_abs_push"]) > REPRO_TOL:
        raise SystemExit("REFUSING: p_16 does not reproduce the build's pushes")

    OUT.mkdir(parents=True, exist_ok=True)
    for lyr, p in ps.items():
        np.save(OUT / f"p_l{lyr}.npy", p.numpy().astype(np.float32))
    meta = {"layers": layers, "n_hostile_tokens": int(hostile.sum()), "vocab": vocab,
            "lens": lens_prov, "revision": revision,
            "l16_reproduction": {"d": got_d, "column2_abs": got_c2,
                                 "build_d": rec["d_push"], "build_column2_abs": rec["column2_abs_push"]},
            "norms": {lyr: float(p.norm()) for lyr, p in ps.items()}}
    (OUT / "push_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"{len(ps)} push vectors -> {OUT.relative_to(ROOT)}  ({int(hostile.sum())} hostile tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
