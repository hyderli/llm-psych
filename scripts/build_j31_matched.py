"""J31 amendment 1: random controls matched on G share AND on disturbance (runs on the pod).

Preregistered in plans/j-space-decomposition.md ("J31 amendment 1"). The first
readout failed its damage check because d removes about 2.3x as much of the
ordinary activation as a G-matched random direction. This build draws controls
that match each H column on two things:

  * its share inside G_L, exactly where possible (G_TOL), and
  * its damage on the canonical prompt's unsteered pass,
        damage_L(x) = mean over positions of ((h - mu_L) . x)^2 / ||h||^2,
    within DAM_TOL relative (the same quantity j31_readout.py checks; so the
    readout's frozen x1.5 check becomes a verification of this matching, not an
    independent test).

Sets, at each layer L16-L26, all perpendicular to v_hat and to all 16 columns of H:
  M1a, M1b, M1c (d, 1): matched to d (H column 1). Rank-1 controls.
  P2a, P2b, P2c (d, 2): matched to H columns 1 and 2. Rank-2 controls.
  P16 (d, 16): matched to every H column. Descriptive rank-16 control.

Construction of one column (target G share t, target damage q), inside
S = (v_hat, H, earlier columns of the set)-perp: a G part y from the span of G's
directions in S whose share is >= t (so its share s_y >= t), and a part z of S
that carries no G, mixed as x = sqrt(t/s_y) y + sqrt(1 - t/s_y) z (share exactly
t). y and z each slide along one parameter tau in [-1, 1] between a random
direction (tau = 0) and a random high-damage (tau > 0) or low-damage (tau < 0)
direction; tau is found by bisection on damage. The high end is a random
direction drawn from the activation covariance (power 1), sharpened by higher
powers only if the target is out of reach; the low end is a random direction with
the top K_LOW damage directions removed. If no tau reaches q, fresh random
directions are drawn (MAX_TRIES); then the G target is lowered in steps
(G_RELAX). Every relaxation and power is recorded.

Content acceptance: each control column's absolute hostile push at its layer,
|p_L . x| (p_L from j31_push_vectors.py), must not exceed the 95th percentile of
200 random columns matched to H column 2's G share and perpendicular to v_hat and
d_L (the original content check's null, now at every layer). A column that fails
is redrawn; the number of redraws is recorded.

    uv run python scripts/build_j31_matched.py --model-path /workspace/qwen25-7b-instruct-a09a354

Needs results/j27/mu (this pod), results/j31/spaces/H_l<L>.npy,
results/j27/subspaces_clean/_G, results/j31/push. Outputs (refuses to
overwrite): results/j31/spaces/{M1a,M1b,M1c,P2a,P2b,P2c,P16}_l<L>.npy and
results/j31/matched_report.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261222                   # amendment 1's seed; the original build used 20261221
G_TOL = 0.02
G_RELAX = (0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)  # G target lowered by these, in order,
                                                     # only if no draw matches both; recorded
DAM_TOL = 0.05                    # relative
MAX_TRIES = 50
MAX_CONTENT_REDRAWS = 200
N_NULL = 200
ORTHO_TOL = 1e-5
V_TOL = 1e-6
SETS = (("M1a", 1), ("M1b", 1), ("M1c", 1), ("P2a", 2), ("P2b", 2), ("P2c", 2), ("P16", 16))


def _b31():
    spec = importlib.util.spec_from_file_location("b31", ROOT / "scripts" / "build_j31_subspaces.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b31 = _b31()
unit, perp, g_share, g_spectrum = b31.unit, b31.perp, b31.g_share, b31.g_spectrum


# ---------------------------------------------------------------- pure functions
def damage(x: torch.Tensor, xs: torch.Tensor) -> float:
    """xs: rows (h - mu)/||h|| (n, d). Mean of (row . x)^2 for unit x."""
    x = x.double() / x.double().norm()
    return float((xs.double() @ x).pow(2).mean())


def _rand_in(basis: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    v = basis @ torch.from_numpy(rng.standard_normal(basis.shape[1]))
    return v / v.norm()


K_LOW = 320                       # top damage directions removed to make the low end


def _dev() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def prepare(g_basis: torch.Tensor, xs: torch.Tensor, against: list[torch.Tensor],
            k_low: int = K_LOW) -> dict:
    """Everything one column position needs, computed once and reused across redraws:
    S's basis A, G's directions in S with their shares, and the top damage directions
    of N = S minus span(G's directions)."""
    a, dirs, lam = g_spectrum(g_basis, against)
    xd = xs.double()
    xn = xd - (xd @ a) @ a.T
    xn = xn - (xn @ dirs) @ dirs.T
    n_dim = xd.shape[1] - a.shape[1] - dirs.shape[1]          # dimension of N
    q = max(1, min(k_low, n_dim // 2, min(xn.shape) - 1))
    torch.manual_seed(0)
    _, _, v = torch.svd_lowrank(xn.float().to(_dev()), q=q, niter=4)
    top = torch.linalg.qr(v.double().cpu())[0]
    top = top - a @ (a.T @ top)
    top = top - dirs @ (dirs.T @ top)
    u, sv, _ = torch.linalg.svd(top, full_matrices=False)
    top = u[:, sv > sv[0] * 1e-6]                 # drop columns that projected to nothing
    return {"a": a, "dirs": dirs, "lam": lam, "top": top, "xd": xd, "xn": xn}


POWERS = (1, 2, 4, 8, 16)          # sharpness of the high-damage end, tried in order


def dg_column(t: float, q: float, g_basis: torch.Tensor, prep: dict,
              rng: np.random.Generator, dam_tol: float = DAM_TOL
              ) -> tuple[torch.Tensor, int] | None:
    """(unit column with G share exactly t and damage within dam_tol of q, power), or None.

    High end: a random direction drawn from the activation covariance raised to a
    power (power 1 = a random combination of the activation rows themselves);
    higher powers are tried only if the target is out of reach. Low end: a random
    direction with the top K_LOW damage directions removed (N), or the least
    disturbed half of the eligible G span (G part)."""
    a, dirs, lam, top, xd, xn = (prep[k] for k in ("a", "dirs", "lam", "top", "xd", "xn"))
    elig = dirs[:, lam >= t + 1e-6]
    if elig.shape[1] == 0:
        return None
    xe = xd @ elig
    me = xe.T @ xe / xd.shape[0]
    _, ee = torch.linalg.eigh(me)                                    # ascending damage
    k = max(1, elig.shape[1] // 2)
    y_lo = _rand_in(elig @ ee[:, :k], rng)

    def in_n(v: torch.Tensor) -> torch.Tensor:
        v = v - a @ (a.T @ v)
        return v - dirs @ (dirs.T @ v)

    dn = xd.shape[1]
    y_r = _rand_in(elig, rng)
    z_r = in_n(torch.from_numpy(rng.standard_normal(dn)))
    z_r = z_r / z_r.norm()
    z_lo = z_r - top @ (top.T @ z_r)
    z_lo = z_lo / z_lo.norm()
    xi_g = torch.from_numpy(rng.standard_normal(elig.shape[1]))
    xi_n = torch.from_numpy(rng.standard_normal(xd.shape[0]))
    gd = g_basis.double()

    for power in POWERS:
        yc = xi_g.clone()
        for _ in range(power):
            yc = me @ yc
            yc = yc / yc.norm()
        y_hi = elig @ yc
        y_hi = y_hi / y_hi.norm()
        zc = xn.T @ xi_n                                             # a random activation-like direction
        zc = zc / zc.norm()
        for _ in range(power - 1):
            zc = xn.T @ (xn @ zc)
            zc = zc / zc.norm()
        z_hi = in_n(zc)
        z_hi = z_hi / z_hi.norm()

        def col(tau: float) -> torch.Tensor:
            ye, ze = (y_hi, z_hi) if tau >= 0 else (y_lo, z_lo)
            s = abs(tau)
            y = (1 - s) * y_r + s * ye
            y = y / y.norm()
            z = (1 - s) * z_r + s * ze
            z = z / z.norm()
            s_y = float((gd.T @ y).pow(2).sum())
            w = min(1.0, t / s_y)
            x = (w ** 0.5) * y + ((1 - w) ** 0.5) * z
            x = x - a @ (a.T @ x)
            return x / x.norm()

        def f(tau: float) -> float:
            return damage(col(tau), xd) - q

        if f(-1.0) > 0:
            return None
        if f(1.0) < 0:
            continue
        lo, hi = -1.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            fm = f(mid)
            if abs(fm) <= dam_tol * q / 2:
                return col(mid).float(), power
            lo, hi = (mid, hi) if fm < 0 else (lo, mid)
        c = col((lo + hi) / 2)
        if abs(damage(c, xd) - q) <= dam_tol * q:
            return c.float(), power
        return None
    return None


def push_null_p95(p: torch.Tensor, target: float, g_basis: torch.Tensor,
                  against: list[torch.Tensor], rng: np.random.Generator,
                  n: int = N_NULL) -> float:
    vals = [abs(float(p @ b31.g_matched_exact(target, g_basis, against, rng)[0]))
            for _ in range(n)]
    return float(np.quantile(vals, 0.95))


def matched_set(g_targets: list[float], d_targets: list[float], g_basis: torch.Tensor,
                xs: torch.Tensor, against: list[torch.Tensor], rng: np.random.Generator,
                p: torch.Tensor | None = None, push_max: float = float("inf"),
                max_tries: int = MAX_TRIES) -> tuple[list[torch.Tensor], dict]:
    """Columns in target order. Drawn in descending G-share order. Returns (cols, info)."""
    order = sorted(range(len(g_targets)), key=lambda i: -g_targets[i])
    cols: dict[int, torch.Tensor] = {}
    info = {"g_relax": [0.0] * len(g_targets), "power": [0] * len(g_targets),
            "content_redraws": 0}
    for i in order:
        got = None
        prep = prepare(g_basis, xs, [*against, *cols.values()])
        for relax in G_RELAX:
            for _ in range(max_tries):
                r = dg_column(g_targets[i] - relax, d_targets[i], g_basis, prep, rng)
                if r is None:
                    continue
                c, power = r
                if p is not None and abs(float(p @ c)) > push_max:
                    info["content_redraws"] += 1
                    if info["content_redraws"] > MAX_CONTENT_REDRAWS:
                        raise ValueError("too many content redraws")
                    continue
                got = c
                break
            if got is not None:
                info["g_relax"][i] = relax
                info["power"][i] = power
                break
        if got is None:
            raise ValueError(f"column {i + 1}: no draw reaches G {g_targets[i]:.3f} "
                             f"and damage {d_targets[i]:.3g}")
        cols[i] = got
    return [cols[i] for i in range(len(g_targets))], info


def accept(cols: list[torch.Tensor], g_t: list[float], d_t: list[float], info: dict,
           g_basis: torch.Tensor, xs: torch.Tensor, vhat: torch.Tensor,
           H: list[torch.Tensor]) -> dict:
    m = torch.stack(cols)
    if torch.abs(m @ m.T - torch.eye(len(cols))).max() > ORTHO_TOL:
        raise SystemExit("REFUSING: control columns not orthonormal")
    if torch.abs(m @ torch.stack(H).T).max() > ORTHO_TOL:
        raise SystemExit("REFUSING: control columns not perpendicular to H")
    if torch.abs(m @ vhat).max() > V_TOL:
        raise SystemExit("REFUSING: control column not perpendicular to v")
    gs = [g_share(c, g_basis) for c in cols]
    ds = [damage(c, xs) for c in cols]
    for i in range(len(cols)):
        if abs(gs[i] - (g_t[i] - info["g_relax"][i])) > G_TOL:
            raise SystemExit(f"REFUSING: column {i + 1} missed its G share")
        if abs(ds[i] - d_t[i]) > DAM_TOL * d_t[i]:
            raise SystemExit(f"REFUSING: column {i + 1} missed its damage")
    return {"g_share": gs, "damage": ds, **info}


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-path", default="/workspace/qwen25-7b-instruct-a09a354")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    import j27_common as jc                                       # noqa: E402
    r30 = jc._load("j30_readout", "scripts/j30_readout.py")
    layers = jc.ABLATION_LAYERS
    spaces = ROOT / "results" / "j31" / "spaces"
    report_path = ROOT / "results" / "j31" / "matched_report.json"
    planned = [spaces / f"{n}_l{lyr}.npy" for n, _ in SETS for lyr in layers] + [report_path]
    for f in planned:
        if f.exists():
            raise SystemExit(f"REFUSING to overwrite {f}")
    mdir, pdir = jc.RESULTS / "mu", ROOT / "results" / "j31" / "push"
    for lyr in layers:
        for f in (mdir / f"mu_l{lyr}.npy", pdir / f"p_l{lyr}.npy", spaces / f"H_l{lyr}.npy"):
            if not f.exists():
                raise SystemExit(f"missing {f}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map=device)
    model.eval()
    text, prompt_sha = jc.rendered_prompt(tok)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    base = r30.capture(model, ids, layers)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vhat = unit(torch.from_numpy(np.load(jc.VEC_DIR / "j24_full_layer16.npy").astype(np.float32)))
    rngs = dict(zip(layers, (np.random.default_rng(s) for s in
                             np.random.SeedSequence(SEED).spawn(len(layers)))))
    rep: dict = {"experiment": "J31 amendment 1", "seed": SEED, "prompt_sha256": prompt_sha,
                 "g_tol": G_TOL, "damage_tol_rel": DAM_TOL, "powers": list(POWERS), "k_low": K_LOW, "g_relax_steps": list(G_RELAX), "layers": {}}
    out: dict[tuple[str, int], np.ndarray] = {}
    for lyr in layers:
        rng = rngs[lyr]
        h = base[lyr].double()
        mu = torch.from_numpy(np.load(mdir / f"mu_l{lyr}.npy")).double()
        xs = (h - mu) / h.norm(dim=1, keepdim=True).clamp(min=1e-12)
        gb = torch.from_numpy(np.load(jc.RESULTS / "subspaces_clean" / "_G" / f"G_l{lyr}.npy")).float()
        Hm = torch.from_numpy(np.load(spaces / f"H_l{lyr}.npy")).float()
        H = [Hm[:, i] for i in range(Hm.shape[1])]
        p = torch.from_numpy(np.load(pdir / f"p_l{lyr}.npy")).float()
        g_t = [g_share(c, gb) for c in H]
        d_t = [damage(c, xs) for c in H]
        p95 = push_null_p95(p, g_t[1], gb, [vhat, H[0]], rng)
        lrep = {"H_g_share": g_t, "H_damage": d_t, "H_abs_push": [abs(float(p @ c)) for c in H],
                "push_null_p95": p95, "n_positions": int(xs.shape[0]), "sets": {}}
        for name, k in SETS:
            cols, info = matched_set(g_t[:k], d_t[:k], gb, xs, [vhat, *H], rng, p, p95)
            lrep["sets"][name] = {**accept(cols, g_t[:k], d_t[:k], info, gb, xs, vhat, H),
                                  "abs_push": [abs(float(p @ c)) for c in cols]}
            out[(name, lyr)] = torch.stack(cols, 1).numpy()
        rep["layers"][lyr] = lrep
        s = lrep["sets"]
        relaxed = sum(1 for n, _ in SETS for r in s[n]["g_relax"] if r > 0)
        redraws = sum(s[n]["content_redraws"] for n, _ in SETS)
        def dm(names, i):
            return "/".join("%.5f" % s[n]["damage"][i] for n in names)
        print(f"l{lyr}: damage d {d_t[0]:.5f} col2 {d_t[1]:.5f}; "
              f"M1 {dm(('M1a', 'M1b', 'M1c'), 0)}; "
              f"P2 col1 {dm(('P2a', 'P2b', 'P2c'), 0)} col2 {dm(('P2a', 'P2b', 'P2c'), 1)}; "
              f"P16 sum {sum(s['P16']['damage']):.5f} vs H16 {sum(d_t):.5f}; "
              f"push p95 {p95:.3f}; G relaxed {relaxed}; content redraws {redraws}", flush=True)

    spaces.mkdir(parents=True, exist_ok=True)
    for (n, lyr), arr in out.items():
        np.save(spaces / f"{n}_l{lyr}.npy", arr.astype(np.float32))
    report_path.write_text(json.dumps(rep, indent=2, default=float))
    print(f"{len(out)} control files -> {spaces.relative_to(ROOT)}; "
          f"report -> {report_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
