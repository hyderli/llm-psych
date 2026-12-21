"""J31 build: the rank-2 hostile-word subspace, its matched random pairs, and rank 16.

Preregistered in plans/j-space-decomposition.md ("J31"). Needs the J-lens,
lm_head, final norm and tokenizer, so it runs on the Mac (`uv run`) or a pod.

At each layer L in 16..26:
  H_L (d, 16): column 1 = d_L (results/j30/dirs/d_l<L>.npy); columns 2-16 = the
      top 15 UNCENTRED principal components of the 264 pool tokens' unit J-lens
      atoms minus the English-word centre, after removing v_hat and d_L, made
      perpendicular to v_hat, d_L and each other (J33's "uncentred" variant).
  Q2a/Q2b/Q2c_L (d, 2): three fresh random pairs. Column 1 matched to d_L's
      share inside G_L, column 2 to H column 2's share, each within +-0.02
      after orthogonalisation; perpendicular to v_hat, to all of H_L and to
      each other.
  Q16_L (d, 16): one fresh random draw, column i matched to H column i's share
      within +-0.02; perpendicular to v_hat, to H_L and to each other.
The rank-1 controls are J30's r1-r3 (results/j30/dirs), unchanged.

Content check (layer 16): H column 2's absolute hostile push (J24's measure)
must exceed the 95th percentile of 200 random columns matched to its G share
within +-0.02 and perpendicular to v_hat and d_16. On failure the build writes
its report and NO subspace files.

Acceptance (the build refuses on any failure): |cos(column, v_hat)| < 1e-6;
H orthonormal; every random column orthonormal within its draw and
perpendicular to H (< 1e-5); every achieved G share within +-0.02 of target.

Outputs (refuses to overwrite): results/j31/spaces/{H,Q2a,Q2b,Q2c,Q16}_l<L>.npy,
float32, loadable by the J27 AblationHook (first k columns used);
results/j31/build_report.json.

    uv run python scripts/build_j31_subspaces.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

# --- frozen by J31 ------------------------------------------------------------
SEED = 20261221
N_PC = 15
G_TOL = 0.02
N_CONTENT_NULL = 200
MAX_TRIES = 50
ORTHO_TOL = 1e-5
V_TOL = 1e-6
PAIRS = ("Q2a", "Q2b", "Q2c")
# ------------------------------------------------------------------------------


def _j33():
    import importlib.util
    spec = importlib.util.spec_from_file_location("j33", ROOT / "scripts" / "j33_word_geometry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


j33 = _j33()
unit, perp, g_share = j33.unit, j33.perp, j33.g_share


def g_matched_exact(target: float, g_basis: torch.Tensor, against: list[torch.Tensor],
                    rng: np.random.Generator, tol: float = G_TOL,
                    max_tries: int = MAX_TRIES) -> tuple[torch.Tensor, float]:
    """A unit column whose share inside span(G), measured AFTER orthogonalising
    against `against`, is within tol of target. Bisection on the G/non-G mix;
    fresh random directions if the target is out of reach for this draw."""
    d, m = g_basis.shape
    for _ in range(max_tries):
        zg = unit(g_basis @ torch.from_numpy(rng.standard_normal(m).astype(np.float32)))
        zo = torch.from_numpy(rng.standard_normal(d).astype(np.float32))
        zo = unit(zo - g_basis @ (g_basis.T @ zo))

        def col(t: float) -> torch.Tensor:
            return unit(perp((t ** 0.5) * zg + ((1 - t) ** 0.5) * zo, against))
        lo_s, hi_s = g_share(col(0.0), g_basis), g_share(col(1.0), g_basis)
        if not (lo_s - tol <= target <= hi_s + tol):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            s = g_share(col(mid), g_basis)
            if abs(s - target) <= tol / 2:
                return col(mid), s
            lo, hi = (mid, hi) if s < target else (lo, mid)
        c = col((lo + hi) / 2)
        s = g_share(c, g_basis)
        if abs(s - target) <= tol:
            return c, s
    raise ValueError(f"could not hit G share {target:.3f} within {tol} in {max_tries} tries")


def matched_draw(targets: list[float], g_basis: torch.Tensor, against: list[torch.Tensor],
                 rng: np.random.Generator) -> tuple[list[torch.Tensor], list[float]]:
    cols, shares = [], []
    for t in targets:
        c, s = g_matched_exact(t, g_basis, [*against, *cols], rng)
        cols.append(c)
        shares.append(s)
    return cols, shares


def check_draw(cols: list[torch.Tensor], targets: list[float], shares: list[float],
               vhat: torch.Tensor, H: list[torch.Tensor]) -> None:
    m = torch.stack(cols)
    if torch.abs(m @ m.T - torch.eye(len(cols))).max() > ORTHO_TOL:
        raise SystemExit("REFUSING: random columns not orthonormal")
    if torch.abs(m @ torch.stack(H).T).max() > ORTHO_TOL:
        raise SystemExit("REFUSING: random columns not perpendicular to H")
    if torch.abs(m @ vhat).max() > V_TOL:
        raise SystemExit("REFUSING: random column not perpendicular to v")
    if any(abs(s - t) > G_TOL for s, t in zip(shares, targets)):
        raise SystemExit("REFUSING: a random column missed its G share")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-config", type=Path,
                    default=ROOT / "configs" / "model" / "qwen25_7b.yaml")
    ap.add_argument("--lens-source", default="neuronpedia")
    ap.add_argument("--lens-path", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import j27_common as jc                                       # noqa: E402
    out_dir = ROOT / "results" / "j31"
    spaces = out_dir / "spaces"
    names = ("H", *PAIRS, "Q16")
    planned = [spaces / f"{n}_l{lyr}.npy" for n in names for lyr in jc.ABLATION_LAYERS]
    for f in planned:
        if f.exists():
            raise SystemExit(f"REFUSING to overwrite {f}")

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

    vhat = unit(torch.from_numpy(np.load(jc.VEC_DIR / "j24_full_layer16.npy").astype(np.float32)))
    j24 = json.loads((ROOT / "results/jspace_gate/"
                      "arms_Qwen2.5-7B-Instruct_story-wheel32_L16_j24.json").read_text())["arms"]
    tids = torch.tensor([t for i in range(1, 7) for t in j24[f"pool{i}"]["token_ids"]])
    if tids.numel() != 264 or len(set(tids.tolist())) != 264:
        raise SystemExit("REFUSING: expected 264 distinct pool tokens")

    layer_rngs = dict(zip(jc.ABLATION_LAYERS,
                          (np.random.default_rng(s) for s in
                           np.random.SeedSequence(SEED).spawn(len(jc.ABLATION_LAYERS) + 1))))
    content_rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(
        len(jc.ABLATION_LAYERS) + 1)[-1])

    rep: dict = {"experiment": "J31", "seed": SEED, "lens": lens_prov, "revision": revision,
                 "variant": "uncentred", "g_tolerance": G_TOL, "layers": {}}
    out: dict[tuple[str, int], np.ndarray] = {}
    H16 = None
    for lyr in jc.ABLATION_LAYERS:
        rng = layer_rngs[lyr]
        jf = j[lyr].float()
        centre = torch.from_numpy(np.load(jc.RESULTS / f"english_centre_l{lyr}.npy")).float()
        gb = torch.from_numpy(np.load(jc.RESULTS / "subspaces_clean" / "_G" / f"G_l{lyr}.npy")).float()
        d = unit(torch.from_numpy(np.load(ROOT / "results/j30/dirs" / f"d_l{lyr}.npy")
                                  .astype(np.float32).reshape(-1)))
        a = (w_u[tids].float() * g.float()) @ jf
        a = a / torch.clamp(a.norm(dim=1, keepdim=True), min=1e-12)
        H = [d, *j33.top_pcs(a - centre, [vhat, d], N_PC, centre=False)]
        Hm = torch.stack(H)
        if torch.abs(Hm @ Hm.T - torch.eye(len(H))).max() > ORTHO_TOL:
            raise SystemExit(f"REFUSING: H_l{lyr} not orthonormal")
        if torch.abs(Hm @ vhat).max() > V_TOL:
            raise SystemExit(f"REFUSING: H_l{lyr} not perpendicular to v")
        sh = [g_share(c, gb) for c in H]
        lrep = {"H_g_share": sh, "pairs": {}}
        for name in PAIRS:
            cols, got = matched_draw(sh[:2], gb, [vhat, *H], rng)
            check_draw(cols, sh[:2], got, vhat, H)
            out[(name, lyr)] = torch.stack(cols, 1).numpy()
            lrep["pairs"][name] = got
        cols, got = matched_draw(sh, gb, [vhat, *H], rng)
        check_draw(cols, sh, got, vhat, H)
        out[("Q16", lyr)] = torch.stack(cols, 1).numpy()
        lrep["Q16_g_share"] = got
        out[("H", lyr)] = Hm.T.numpy()
        if lyr == jc.LAYER:
            H16 = (H, gb, d, jf)
        rep["layers"][lyr] = lrep
        print(f"l{lyr}: H G-shares {sh[0]:.2f} {sh[1]:.2f}; pairs "
              + "; ".join(f"{n} {v[0]:.2f}/{v[1]:.2f}" for n, v in lrep["pairs"].items()),
              flush=True)

    # ---- content check at layer 16 --------------------------------------------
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
    H, gb, d, jf = H16

    def push(x: torch.Tensor) -> float:
        z = (x / x.norm()).float() @ jf.T
        z = ((z.to(w_u.dtype) * g.to(w_u.dtype)) @ w_u.T).float()
        return float((z - z.mean())[hostile].mean())

    target = g_share(H[1], gb)
    null, null_sh = [], []
    for _ in range(N_CONTENT_NULL):
        c, s = g_matched_exact(target, gb, [vhat, d], content_rng)
        null.append(abs(push(c)))
        null_sh.append(s)
    col2 = abs(push(H[1]))
    p95 = float(np.quantile(null, 0.95))
    ok = col2 > p95
    rep["content_check"] = {"column2_abs_push": col2, "d_push": push(H[0]),
                            "null_p95": p95, "null_median": float(np.median(null)),
                            "null_g_share_range": [float(min(null_sh)), float(max(null_sh))],
                            "target_g_share": target, "pass": ok}
    print(f"content check: |push| column 2 {col2:.3f} vs matched-random 95th pct {p95:.3f} "
          f"-> {'PASS' if ok else 'FAIL'}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "build_report.json").write_text(json.dumps(rep, indent=2, default=float))
    if not ok:
        print("content check FAILED: no subspace files written; J31 is redesigned first")
        return 1
    spaces.mkdir(parents=True, exist_ok=True)
    for (n, lyr), arr in out.items():
        np.save(spaces / f"{n}_l{lyr}.npy", arr.astype(np.float32))
    print(f"{len(out)} subspace files -> {spaces.relative_to(ROOT)}; report -> "
          f"{(out_dir / 'build_report.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
