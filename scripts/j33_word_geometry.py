"""J33: how concentrated is v in word directions, against chance? (judge-free)

Preregistered in plans/j-space-decomposition.md ("J33"). Needs the J-lens,
lm_head, final norm, tokenizer and the wheel32 story activations, so it runs on
the Mac (`uv run`) or a pod. No generation, no judge.

  gate  v's fitted J-space part at the J23/J24 setting (k 64, n_candidates
        2048) must reproduce theta* = 74.836 deg +- 0.01, and v rebuilt from the
        story activations must match the stored contempt and aggressiveness
        vectors (cos >= 0.999 each). Otherwise nothing runs.
  A     the fitted J-space fraction (decompose_emotion_vectors._decompose_vector,
        unchanged, n_candidates 2048) at k = 16, 64, 256, plus the ceiling (share
        in the span of all 2048 candidates), for v, the three nulls and the 32
        wheel vectors; enrichment and saturation readings.
  B     share in the span of fixed English word sets (first N English-word
        tokens by id, N = 100, 300, 1000, 3000), for v, the nulls and the wheel.
  C     share in the span of the J23 hostility-lexicon atoms (and of the lexicon
        without emotion-name entries), against 1000 size-matched random
        English-word sets, for v and the wheel.
  D     J31's content check at layer 16, with mean-centred and uncentred
        principal components.

Nulls: label-shuffled (primary; v rebuilt from random story groups, the exact
derivation), Gaussian, coordinate-shuffled v.

    uv run python scripts/j33_word_geometry.py | tee results/j33/stdout.txt

Part A is slow (k = 256 on about 230 vectors: several hours on a laptop CPU;
run it overnight). `--parts B C D` runs the fast parts alone.

Pure helpers come first and are tested in tests/test_j33.py; model, lens and
activation loading happen inside main.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

# --- frozen by J33 ----------------------------------------------------------------
LAYER = 16
SEED = 20261218
N_LABEL_NULL = 100
N_GAUSS = 50
N_SHUF = 50
KS = (16, 64, 256)
N_CAND = 2048                      # the J23/J24 setting that produced theta*
GATE_K = 64
EXPECTED_THETA = 74.836
THETA_TOL = 0.01
MIN_REBUILD_COS = 0.999
SAT_GAIN_MAX = 0.25                # (f256 - f64) / f64 below this = saturating
SET_SIZES = (100, 300, 1000, 3000)
N_RANDOM_SETS = 1000
N_PC = 15
N_DRAWS = 3
VAR_THRESHOLD = 0.5                # the wheel32 derivation (manifest project_out)
TARGETS = ("contempt", "aggressiveness")
ENGLISH_RE = re.compile(r" [A-Za-z]{3,}")
WHEEL_RE = re.compile(r"^([a-z]+)_layer16\.npy$")
N_WHEEL = 32
EMOTION_NAME_ENTRIES = frozenset((
    "contempt", "disgust", "loath", "anger", "angry", "angri", "rage", "raged",
    "fury", "furious", "fuming", "hate", "hated", "hates", "hateful", "hatred",
    "scorn", "outrag"))
TOL = 1e-6
# -----------------------------------------------------------------------------------


# ------------------------------------------------------------------ pure helpers
def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm()


def perp(x: torch.Tensor, others: list[torch.Tensor]) -> torch.Tensor:
    """Gram-Schmidt x against an orthonormalised copy of `others` (as J30's build)."""
    q: list[torch.Tensor] = []
    for o in others:
        o = o.clone()
        for b in q:
            o = o - (o @ b) * b
        if o.norm() > 1e-9:
            q.append(o / o.norm())
    for b in q:
        x = x - (x @ b) * b
    return x


def orthobasis(atoms: torch.Tensor, tol: float = TOL) -> torch.Tensor:
    """Orthonormal basis (d, r) of the row span of atoms (N, d), numerical rank r."""
    _, s, vh = torch.linalg.svd(atoms.double(), full_matrices=False)
    r = int((s > tol * s[0]).sum())
    return vh[:r].T.contiguous()


def span_share(x: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """||P x||^2 / ||x||^2 for each row of x (m, d) or a single vector (d,)."""
    x2 = x.double().reshape(-1, q.shape[0])
    proj = (x2 @ q.double()).pow(2).sum(1)
    return (proj / x2.pow(2).sum(1)).numpy()


def summarize(v_val: float, null_vals) -> dict:
    a = np.asarray(null_vals, dtype=float)
    return {"v": float(v_val), "null_mean": float(a.mean()), "null_sd": float(a.std(ddof=1)),
            "null_p95": float(np.quantile(a, 0.95)), "excess": float(v_val - a.mean()),
            "percentile": float((a < v_val).mean() * 100)}


def enriched(v_val: float, nulls: list) -> bool:
    """Above the 95th percentile of every null."""
    return all(v_val > np.quantile(np.asarray(n, dtype=float), 0.95) for n in nulls)


def saturating(f64: float, f256: float, max_gain: float = SAT_GAIN_MAX) -> bool:
    """The fitted fraction has levelled off: the gain from k = 64 to 256 is below
    max_gain of the k = 64 value."""
    return (f256 - f64) / f64 < max_gain


def rank_among(v_val: float, others: dict[str, float]) -> int:
    """1 = highest, among v and the others."""
    return 1 + sum(1 for x in others.values() if x > v_val)


def top_pcs(x: torch.Tensor, remove: list[torch.Tensor], n: int,
            centre: bool = True) -> torch.Tensor:
    """Top n principal directions (n, d) of rows of x after removing `remove`,
    with the mean subtracted (centre=True) or not (centre=False)."""
    q = []
    for r in remove:
        q.append(unit(perp(r.clone(), q)))
    xr = x.double().clone()
    for b in q:
        b = b.double()
        xr = xr - (xr @ b)[:, None] * b[None, :]
    if centre:
        xr = xr - xr.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(xr, full_matrices=False)
    out = []
    for i in range(n):
        out.append(unit(perp(vh[i].float(), [*remove, *out])))
    return torch.stack(out)


def g_matched_columns(shares: list[float], g_basis: torch.Tensor, against: list[torch.Tensor],
                      rng: np.random.Generator) -> list[torch.Tensor]:
    """Random unit columns with the given share inside span(G), then made perpendicular
    to `against` and to each other. Achieved shares move slightly; they are reported."""
    d, m = g_basis.shape
    cols: list[torch.Tensor] = []
    for s in shares:
        zg = g_basis @ torch.from_numpy(rng.standard_normal(m).astype(np.float32))
        zo = torch.from_numpy(rng.standard_normal(d).astype(np.float32))
        zo = zo - g_basis @ (g_basis.T @ zo)
        s = float(min(max(s, 0.0), 1.0))
        x = (s ** 0.5) * unit(zg) + ((1 - s) ** 0.5) * unit(zo)
        cols.append(unit(perp(x, [*against, *cols])))
    return cols


def g_share(x: torch.Tensor, g_basis: torch.Tensor) -> float:
    return float((g_basis.T @ x).pow(2).sum() / x.pow(2).sum())


def content_check(push_h, push_r) -> bool:
    """J31's rule: median |push| of H2-H16 above the 95th percentile of the random columns."""
    return bool(np.median(np.abs(push_h)) > np.quantile(np.abs(push_r), 0.95))


def gauss_and_shuffled(v: np.ndarray, n_gauss: int, n_shuf: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    gauss = rng.standard_normal((n_gauss, v.shape[0])).astype(np.float32)
    shuf = np.stack([rng.permutation(v) for _ in range(n_shuf)]).astype(np.float32)
    return gauss, shuf


def project_out_rows(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove the span of the orthonormal rows of `basis` from each row of x."""
    return x - (x @ basis.T) @ basis


def label_shuffle_nulls(pool: np.ndarray, n_per: int, grand: np.ndarray, pcs: np.ndarray,
                        n: int, rng: np.random.Generator) -> np.ndarray:
    """v rebuilt from random story groups, with the exact derivation: two groups of
    n_per stories drawn from the pooled emotion stories, each mean minus the grand
    mean, neutral PCs projected out, unit-normalised and summed."""
    out = []
    for _ in range(n):
        idx = rng.permutation(len(pool))[:2 * n_per]
        a = pool[idx[:n_per]].mean(0) - grand
        b = pool[idx[n_per:]].mean(0) - grand
        ab = project_out_rows(np.stack([a, b]), pcs)
        out.append(ab[0] / np.linalg.norm(ab[0]) + ab[1] / np.linalg.norm(ab[1]))
    return np.stack(out).astype(np.float32)


# ------------------------------------------------------------------ main
def _load(name: str, rel: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-config", type=Path,
                    default=ROOT / "configs" / "model" / "qwen25_7b.yaml")
    ap.add_argument("--lens-source", default="neuronpedia")
    ap.add_argument("--lens-path", type=Path, default=None)
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C", "D"],
                    choices=["A", "B", "C", "D"])
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import j27_common as jc                                       # noqa: E402
    from llm_psych.steering import derive_story_vectors, fit_neutral_pcs, project_out
    dec = _load("dec", "scripts/decompose_emotion_vectors.py")
    sc = _load("sc", "scripts/score_j22_diagnostic.py")
    lex = sc.WORDS | sc.J23_EXTRA_WORDS

    out_dir = ROOT / "results" / "j33"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dec._load_model_config(args.model_config)
    hf_id, revision = cfg["hf_model_id"], cfg.get("hf_revision")
    print("loading tokenizer, unembedding, lens ...", flush=True)
    tok = dec._load_tokenizer(hf_id, revision=revision,
                              trust_remote_code=cfg.get("trust_remote_code", False))
    w_u, g = dec._load_unembed_and_norm_shards(hf_id, revision)
    j, lens_prov = dec._load_jlens(args.lens_source, hf_id, args.lens_path)
    if dec._map_layer(LAYER, set(j.keys()), "nearest") != LAYER:
        raise SystemExit(f"REFUSING: the lens does not cover layer {LAYER}")
    j_l = j[LAYER]
    j_f = j_l.float()

    v = np.load(jc.VEC_DIR / "j24_full_layer16.npy").astype(np.float32)
    vhat = unit(torch.from_numpy(v))
    rep: dict = {"experiment": "J33", "layer": LAYER, "seed": SEED, "lens": lens_prov,
                 "revision": revision, "n_candidates": N_CAND}

    # ---------------------------------------------------------------- gates
    comp, _r, m = dec._decompose_vector(v, +1, j_l, w_u, g, None, GATE_K, N_CAND)
    comp_t = torch.from_numpy(comp).float()
    theta = float(np.degrees(np.arccos(np.clip(float(comp_t @ vhat / comp_t.norm()), -1, 1))))
    rep["gate_theta"] = theta
    print(f"gate: theta* at k={GATE_K}, n_candidates={N_CAND}: {theta:.4f} "
          f"(expected {EXPECTED_THETA} +- {THETA_TOL}); fraction {m['frac_norm_squared']:.4f}")
    if abs(theta - EXPECTED_THETA) > THETA_TOL:
        raise SystemExit("REFUSING: the lens or model loaded differently from J23-J30")

    wheel = sorted(mm.group(1) for f in jc.VEC_DIR.iterdir() if (mm := WHEEL_RE.match(f.name)))
    if len(wheel) != N_WHEEL or not set(TARGETS) <= set(wheel):
        raise SystemExit(f"REFUSING: found {len(wheel)} wheel vectors, expected {N_WHEEL}")
    act_dir = ROOT / "activations" / "Qwen2.5-7B-Instruct-story-wheel32"
    key = f"layer_{LAYER}"
    acts = {w: np.load(act_dir / f"{w}.npz")[key].astype(np.float64) for w in wheel}
    neutral = np.load(act_dir / "neutral.npz")[key].astype(np.float64)
    pcs = fit_neutral_pcs(neutral, var_threshold=VAR_THRESHOLD).astype(np.float64)
    rebuilt = derive_story_vectors(acts)
    cleaned = project_out(np.stack([rebuilt[t] for t in TARGETS]).astype(np.float64), pcs)
    for i, t in enumerate(TARGETS):
        stored = np.load(jc.VEC_DIR / f"{t}_layer16.npy").astype(np.float64)
        c = float(cleaned[i] @ stored / np.linalg.norm(cleaned[i]) / np.linalg.norm(stored))
        rep[f"gate_rebuild_cos_{t}"] = c
        print(f"gate: rebuilt {t} vs stored, cos {c:.6f}")
        if c < MIN_REBUILD_COS:
            raise SystemExit("REFUSING: the story-activation derivation does not reproduce "
                             "the stored vectors, so the label-shuffled null is not valid")
    grand = np.mean(np.stack([a.mean(0) for a in acts.values()]), axis=0)
    n_per = acts[TARGETS[0]].shape[0]
    pool = np.concatenate([acts[w] for w in wheel])
    del acts

    ss = np.random.SeedSequence(SEED).spawn(4)
    rngs = dict(zip("ABCD", (np.random.default_rng(s) for s in ss)))
    lab = label_shuffle_nulls(pool, n_per, grand, pcs, N_LABEL_NULL, rngs["A"])
    gauss, shuf = gauss_and_shuffled(v, N_GAUSS, N_SHUF, rngs["A"])
    nulls = {"label_shuffled": lab, "gaussian": gauss, "coord_shuffled": shuf}
    refs = {w: np.load(jc.VEC_DIR / f"{w}_layer16.npy").astype(np.float32) for w in wheel}

    def unit_atoms(tids) -> torch.Tensor:
        tids = torch.as_tensor(tids)
        a = (w_u[tids].float() * g.float()) @ j_f
        return a / torch.clamp(a.norm(dim=1, keepdim=True), min=1e-12)

    def lens_logits(x: torch.Tensor) -> torch.Tensor:          # J24's form
        z = x.float() @ j_f.T
        return ((z.to(w_u.dtype) * g.to(w_u.dtype)) @ w_u.T).float()

    print("decoding the vocabulary (English-word and lexicon masks) ...", flush=True)
    vocab = w_u.shape[0]
    english, hostile = [], torch.zeros(vocab, dtype=torch.bool)
    hostile_noemo = torch.zeros(vocab, dtype=torch.bool)
    for t in range(vocab):
        try:
            s = tok.decode([t])
        except Exception:                                          # noqa: BLE001
            continue
        n_hits, distinct = sc.lexicon_hits(sc.words(s), lex)
        if n_hits > 0:
            hostile[t] = True
            if distinct - EMOTION_NAME_ENTRIES:
                hostile_noemo[t] = True
        if t < len(tok) and ENGLISH_RE.fullmatch(s):
            english.append(t)
    eng_hostile = [t for t in english if hostile[t]]
    eng_noemo = [t for t in english if hostile_noemo[t]]
    rep["lexicon"] = {"words": len(lex), "stems": len(sc.STEMS), "n_english": len(english),
                      "n_hostile": int(hostile.sum()), "n_hostile_english": len(eng_hostile),
                      "n_hostile_english_no_emotion_names": len(eng_noemo)}
    print(f"J23 lexicon: {len(lex)} words + {len(sc.STEMS)} stems; English-word tokens "
          f"{len(english)}; lexicon English tokens {len(eng_hostile)} "
          f"({len(eng_noemo)} without emotion names)")

    # ---------------------------------------------------------------- Part A
    if "A" in args.parts:
        print(f"\n## Part A: fitted J-space fraction (n_candidates {N_CAND})", flush=True)
        t0 = time.time()

        def fit(x: np.ndarray) -> dict:
            out = {}
            for k in KS:
                _c, _rr, mm_ = dec._decompose_vector(x, +1, j_l, w_u, g, None, k, N_CAND)
                out[k] = float(mm_["frac_norm_squared"])
            xt = torch.from_numpy(np.ascontiguousarray(x)).float()
            cand = lens_logits(xt).topk(N_CAND).indices
            out["ceiling"] = float(span_share(xt, orthobasis(unit_atoms(cand)))[0])
            return out

        fv = fit(v)
        fn = {name: [fit(x) for x in arr] for name, arr in nulls.items()}
        fr = {w: fit(x) for w, x in refs.items()}
        print(f"  ({time.time() - t0:.0f}s)")
        repA: dict = {"v": fv, "by_k": {}, "wheel": fr}
        for k in (*KS, "ceiling"):
            row = {name: summarize(fv[k], [d[k] for d in vals]) for name, vals in fn.items()}
            enr = enriched(fv[k], [[d[k] for d in vals] for vals in fn.values()])
            rk = rank_among(fv[k], {w: d[k] for w, d in fr.items()})
            repA["by_k"][str(k)] = {"nulls": row, "enriched": enr, "rank_among_33": rk}
            print(f"  k={str(k):>7}: v {fv[k]:.4f} | label-shuffled mean "
                  f"{row['label_shuffled']['null_mean']:.4f} p95 "
                  f"{row['label_shuffled']['null_p95']:.4f} | Gaussian p95 "
                  f"{row['gaussian']['null_p95']:.4f} | coord-shuffled p95 "
                  f"{row['coord_shuffled']['null_p95']:.4f} | enriched {enr} | "
                  f"rank among 33 emotion vectors {rk}")
        sat = saturating(fv[64], fv[256])
        repA["saturating"] = sat
        repA["quotable"] = sat and all(repA["by_k"][str(k)]["enriched"] for k in KS)
        print(f"  saturation: (f256 - f64) / f64 = {(fv[256] - fv[64]) / fv[64]:+.3f} -> "
              f"{'saturating' if sat else 'NOT saturating'}; fitted fraction quotable: "
              f"{repA['quotable']}")
        rep["A"] = repA

    # ---------------------------------------------------------------- Part B
    if "B" in args.parts:
        print("\n## Part B: fixed English word sets (first N English-word tokens by id)")
        repB = {}
        for n in SET_SIZES:
            q = orthobasis(unit_atoms(english[:n]))
            sv = float(span_share(torch.from_numpy(v), q)[0])
            sn = {name: span_share(torch.from_numpy(arr), q) for name, arr in nulls.items()}
            sw = {w: float(span_share(torch.from_numpy(x), q)[0]) for w, x in refs.items()}
            repB[n] = {"rank": q.shape[1], "v": sv,
                       "nulls": {k_: summarize(sv, x) for k_, x in sn.items()},
                       "enriched": enriched(sv, list(sn.values())),
                       "wheel": sw, "rank_among_33": rank_among(sv, sw)}
            print(f"  N={n:5d} rank {q.shape[1]:5d}  v {sv:.4f} | label-shuffled "
                  f"{sn['label_shuffled'].mean():.4f} (p95 "
                  f"{np.quantile(sn['label_shuffled'], .95):.4f}) | enriched "
                  f"{repB[n]['enriched']} | rank among 33 {repB[n]['rank_among_33']}")
        rep["B"] = repB

    # ---------------------------------------------------------------- Part C
    if "C" in args.parts:
        print("\n## Part C: J23 hostility lexicon vs size-matched random English words")
        rngC = rngs["C"]
        repC = {}
        for label, ids_lex in (("lexicon", eng_hostile),
                               ("lexicon_without_emotion_names", eng_noemo)):
            h = len(ids_lex)
            qh = orthobasis(unit_atoms(ids_lex))
            targets = {"v": v, **refs}
            obs = {nm: float(span_share(torch.from_numpy(x), qh)[0]) for nm, x in targets.items()}
            rand = {nm: [] for nm in targets}
            for _ in range(N_RANDOM_SETS):
                ids = [english[i] for i in rngC.choice(len(english), size=h, replace=False)]
                q = orthobasis(unit_atoms(ids))
                for nm, x in targets.items():
                    rand[nm].append(float(span_share(torch.from_numpy(x), q)[0]))
            excess = {nm: obs[nm] - float(np.mean(rand[nm])) for nm in targets}
            repC[label] = {"h": h, "rank": qh.shape[1],
                           "v": summarize(obs["v"], rand["v"]),
                           "enriched": enriched(obs["v"], [rand["v"]]),
                           "excess_by_vector": excess,
                           "v_rank_among_33_by_excess":
                               rank_among(excess["v"], {w: excess[w] for w in refs})}
            print(f"  {label}: h={h} rank {qh.shape[1]} | v share {obs['v']:.4f} vs random "
                  f"mean {np.mean(rand['v']):.4f} p95 {np.quantile(rand['v'], .95):.4f} | "
                  f"enriched {repC[label]['enriched']} | v rank by excess among 33 "
                  f"{repC[label]['v_rank_among_33_by_excess']}")
        rep["C"] = repC

    # ---------------------------------------------------------------- Part D
    if "D" in args.parts:
        print("\n## Part D: J31 content check at layer 16")
        j24 = json.loads((ROOT / "results/jspace_gate/"
                          "arms_Qwen2.5-7B-Instruct_story-wheel32_L16_j24.json")
                         .read_text())["arms"]
        tids = [t for i in range(1, 7) for t in j24[f"pool{i}"]["token_ids"]]
        if len(tids) != 264 or len(set(tids)) != 264:
            raise SystemExit(f"REFUSING: expected 264 distinct pool tokens, got {len(set(tids))}")
        centre = torch.from_numpy(np.load(jc.RESULTS / f"english_centre_l{LAYER}.npy")).float()
        gb = torch.from_numpy(np.load(jc.RESULTS / "subspaces_clean" / "_G"
                                      / f"G_l{LAYER}.npy")).float()
        d = unit(torch.from_numpy(np.load(ROOT / "results/j30/dirs" / f"d_l{LAYER}.npy")
                                  .astype(np.float32).reshape(-1)))
        x = unit_atoms(tids) - centre

        def push(xv: torch.Tensor) -> float:
            z = lens_logits(xv / xv.norm())
            return float((z - z.mean())[hostile].mean())

        rngD = rngs["D"]
        repD = {}
        for variant, centred in (("centred", True), ("uncentred", False)):
            H = [d, *top_pcs(x, [vhat, d], N_PC, centre=centred)]
            for i, hcol in enumerate(H):
                if abs(float(hcol @ vhat)) > TOL:
                    raise SystemExit(f"REFUSING: {variant} H{i + 1} cos with v "
                                     f"{float(hcol @ vhat):.2e}")
            sh_h = [g_share(c, gb) for c in H]
            push_h = [push(c) for c in H]
            draws = []
            for i in range(1, N_DRAWS + 1):
                ri = unit(torch.from_numpy(np.load(ROOT / "results/j30/dirs" / f"r{i}_l{LAYER}.npy")
                                           .astype(np.float32).reshape(-1)))
                cols = g_matched_columns(sh_h[1:], gb, [vhat, *H, ri], rngD)
                draws.append({"r_push": push(ri), "push": [push(c) for c in cols],
                              "g_share": [g_share(c, gb) for c in cols],
                              "overlap_r_with_H2_16": float(sum(float(ri @ c) ** 2 for c in H[1:]))})
            push_r = [p for dr in draws for p in dr["push"]]
            ok = content_check(push_h[1:], push_r)
            repD[variant] = {"H_push": push_h, "H_g_share": sh_h, "draws": draws,
                             "median_abs_push_H2_16": float(np.median(np.abs(push_h[1:]))),
                             "p95_abs_push_random": float(np.quantile(np.abs(push_r), 0.95)),
                             "content_check_pass": ok}
            print(f"  {variant:9s}: d push {push_h[0]:+.3f}; H2-H16 |push| median "
                  f"{repD[variant]['median_abs_push_H2_16']:.3f} vs random 95th pct "
                  f"{repD[variant]['p95_abs_push_random']:.3f} -> {'PASS' if ok else 'FAIL'}")
            print(f"             H G-shares: {', '.join(f'{s:.2f}' for s in sh_h)}")
        rep["D"] = repD

    # one report per invocation, named by its parts, so a later run of other
    # parts cannot overwrite an earlier report (fixed 2026-12-20 after the part-A
    # run overwrote the B/C/D report.json; outputs unchanged otherwise)
    name = f"report_{''.join(sorted(args.parts))}.json"
    (out_dir / name).write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nreport -> {(out_dir / name).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
