"""Tests for J31's registered decision logic and build helpers (no model, no lens)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a = _load("a31", "scripts/analyze_j31.py")


def test_condition_names_are_unique_and_complete():
    assert len(a.C) == 20 and len(set(a.C.values())) == 20
    assert a.C[10] == "j31_c10_full_h2" and a.C[3] == "j31_c03_full_h1"
    assert a.C[7] == "j31_c07_full_m1a" and a.C[13] == "j31_c13_full_p2c"
    run = _load("run31", "scripts/run_j31.py")
    assert [c[1] for c in run.CONDITIONS] == [a.C[n] for n in range(1, 21)]


def test_boot_frac_and_rank1_reading():
    rng = np.random.default_rng(0)
    arrs = {"u": np.zeros(200), "h1": (rng.random(200) < 0.55).astype(float)}
    for k in ("r1a", "r1b", "r1c"):
        arrs[k] = (rng.random(200) < 0.75).astype(float)
    obs, lo, hi = a.boot_frac(arrs, "h1", ["r1a", "r1b", "r1c"], reps=2000)
    assert lo < obs < hi and 0.1 < obs < 0.45
    assert a.reading_rank1(True).startswith("D SURVIVES")
    assert a.reading_rank1(False).startswith("D NOT DISTINGUISHABLE")


def test_matched_fraction_reproduces_j30b():
    assert a.matched_fraction(105, 198, 416, 599, 0, 200) == pytest.approx(0.236, abs=0.002)


def test_h31a_pass_fail_and_p():
    rands = [(139, 200), (145, 199), (132, 200)]
    ok, p = a.h31a((105, 198), rands)
    assert ok and p < 0.05
    ok, p = a.h31a((130, 200), rands)          # not below each pair significantly
    assert not ok
    ok, p = a.h31a((150, 200), rands)          # wrong direction
    assert not ok and p == 1.0


def _arr(k, n):
    return np.array([1] * k + [0] * (n - k))


def test_boot_gain_zero_when_rank2_equals_rank1_and_positive_when_larger():
    base = {"u": _arr(0, 200), "r1a": _arr(140, 200), "r1b": _arr(140, 200), "r1c": _arr(140, 200),
            "r2a": _arr(140, 200), "r2b": _arr(140, 200), "r2c": _arr(140, 200)}
    same = {**base, "h1": _arr(105, 200), "h2": _arr(105, 200)}
    obs, lo, hi, p = a.boot_gain(same, reps=1000)
    assert obs == pytest.approx(0) and lo < 0 < hi and 0.3 < p < 0.7
    bigger = {**base, "h1": _arr(105, 200), "h2": _arr(40, 200)}
    obs, lo, hi, p = a.boot_gain(bigger, reps=1000)
    assert obs > 0.4 and lo > 0 and p < 0.01


def test_holm():
    assert a.holm([0.01, 0.04]) == [True, True]
    assert a.holm([0.03, 0.04]) == [False, False]       # 0.03 > 0.025
    assert a.holm([0.02, 0.2]) == [True, False]


def test_checks():
    assert a.manipulation_ok((80, 100), (10, 100))
    assert not a.manipulation_ok((80, 100), (50, 100))
    assert a.capability((39, 40), (35, 40)) == (True, True)
    assert a.capability((39, 40), (10, 40)) == (True, False)
    assert a.capability((5, 40), (0, 40)) == (False, True)
    assert a.damage_ok(0.60, 0.70) and not a.damage_ok(0.50, 0.70)
    assert a.side_effects_ok(1.0, 0.95, 0.02, 0.08)
    assert not a.side_effects_ok(1.0, 0.85, 0.02, 0.02)


def test_reading_precedence():
    r = a.reading
    assert r(False, True, True, True, True).startswith("NOT RUN")
    assert r(True, False, True, True, True).startswith("NOT READ")
    assert r(True, True, True, True, False).startswith("WORD ROUTE")
    assert r(True, True, True, True, True).startswith("PARTIAL GAIN")
    assert r(True, True, True, False, True).startswith("NO DETECTABLE GAIN")
    assert r(True, True, False, True, True).startswith("H2 NO WORSE")


# ---------------------------------------------------------------- build helpers
import torch  # noqa: E402

b = _load("b31", "scripts/build_j31_subspaces.py")


def _g_basis(dim=64, m=16):
    return torch.eye(dim)[:, :m]


def test_g_matched_exact_hits_target_after_orthogonalisation():
    rng = np.random.default_rng(0)
    g = _g_basis()
    # "against" directions partly inside G, as H's columns are
    against = [b.unit(torch.eye(64)[0] + torch.eye(64)[40]), b.unit(torch.eye(64)[1])]
    for target in (0.96, 0.88, 0.5, 0.2):
        c, s = b.g_matched_exact(target, g, against, rng)
        assert abs(s - target) <= b.G_TOL
        assert abs(float(c.norm()) - 1) < 1e-5
        assert all(abs(float(c @ x)) < 1e-5 for x in against)


def test_matched_draw_orthonormal_and_checked():
    rng = np.random.default_rng(1)
    g = _g_basis()
    vhat = torch.eye(64)[63]
    H = [torch.eye(64)[2], b.unit(torch.eye(64)[3] + torch.eye(64)[50])]
    cols, shares = b.matched_draw([0.9, 0.7], g, [vhat, *H], rng)
    b.check_draw(cols, [0.9, 0.7], shares, vhat, H)      # raises on failure
    m = torch.stack(cols)
    assert torch.allclose(m @ m.T, torch.eye(2), atol=1e-5)


def _crowded(dim=96, m=32, k=17, seed=3):
    """G is 32-dim; 17 'against' columns mostly inside G, as v_hat and H are."""
    g = torch.eye(dim)[:, :m]
    rng = np.random.default_rng(seed)
    against = []
    for i in range(k):
        x = torch.zeros(dim)
        x[:m] = torch.from_numpy(rng.standard_normal(m)).float()
        x[m:] = 0.2 * torch.from_numpy(rng.standard_normal(dim - m)).float()
        against.append(b.unit(b.perp(x, against)))
    return g, against


def test_q16_exact_hits_high_targets_in_a_crowded_g():
    g, against = _crowded()
    targets = [0.97, 0.9, 0.95, 0.6, 0.97, 0.8, 0.5, 0.97]
    cols, shares, f, feas = b.q16_draw(targets, g, against, np.random.default_rng(7))
    assert f == 1.0 and feas
    assert max(abs(s - t) for s, t in zip(shares, targets)) < 1e-4
    b.check_draw(cols, targets, shares, against[0], against[1:])
    m = torch.stack(cols)
    assert torch.allclose(m @ m.T, torch.eye(len(cols)), atol=1e-5)


def test_q16_scales_down_when_infeasible_and_says_so():
    g, against = _crowded(k=24)          # only ~8 dims of G room remain
    targets = [0.97] * 12
    cols, shares, f, feas = b.q16_draw(targets, g, against, np.random.default_rng(8))
    assert not feas and f < 1.0
    assert max(abs(s - f * 0.97) for s in shares) < 1e-4
    b.check_draw(cols, [f * t for t in targets], shares, against[0], against[1:])


def test_schur_horn():
    lam = torch.tensor([1.0, 0.9, 0.2])
    assert b.schur_horn_ok([0.95, 0.9], lam)
    assert not b.schur_horn_ok([0.95, 0.95, 0.95], lam)


# ---------------------------------------------------------------- readout helpers
r = _load("r31", "scripts/j31_readout.py")


def test_readout_share_damage_and_check():
    q, _ = torch.linalg.qr(torch.randn(32, 4))
    basis = q[:, :2]
    inside = (basis @ torch.ones(2)).repeat(5, 1)
    assert r.share(inside, basis) == pytest.approx(1.0, abs=1e-5)
    h = torch.randn(5, 32)
    assert r.damage(h, h, basis) == pytest.approx(0.0, abs=1e-8)
    assert r.damage_check({"H2": 1.0, "P2a": 0.8, "P2b": 1.2, "P2c": 1.4})
    assert not r.damage_check({"H2": 1.0, "P2a": 0.5, "P2b": 1.0, "P2c": 1.0})
    # the 2026-12-21 failure, as recorded
    assert not r.damage_check({"H2": 0.0184, "Q2a": 0.0084, "Q2b": 0.0083, "Q2c": 0.0086},
                              "H2", ("Q2a", "Q2b", "Q2c"))
    assert r.damage_check({"H1": 1.0, "M1a": 0.9, "M1b": 1.1, "M1c": 1.0}, "H1",
                          ("M1a", "M1b", "M1c"))


def test_readout_basis_accepts_j30_vectors_and_j31_matrices():
    vec = np.arange(1.0, 33.0)
    assert r._basis(vec, 1).shape == (32, 1)
    assert r._basis(np.ones((32, 16)), 2).shape == (32, 2)
    assert [c[0] for c in r.CHECKS] == ["H1", "H2"]


# ---------------------------------------------------------------- amendment 1: disturbance-matched controls
bm = _load("bm31", "scripts/build_j31_matched.py")
pv = _load("pv31", "scripts/j31_push_vectors.py")


def _anisotropic(dim=160, m=24, n=300, nh=16, seed=5, spare=True):
    """Activation rows with a few high-variance directions; H with d = a high-variance
    direction mostly inside G, like the real d."""
    rng = np.random.default_rng(seed)
    g = torch.eye(dim, dtype=torch.float32)[:, :m]
    scales = np.ones(dim)
    scales[[0, 3, 30, 31, 32]] = [4.0, 2.5, 6.0, 3.0, 2.0]
    if spare:                                        # another G direction as disturbed as d
        scales[[5, 6]] = [4.5, 4.2]
    xs = torch.from_numpy(rng.standard_normal((n, dim)) * scales * 0.01)
    vhat = b.unit(torch.from_numpy(rng.standard_normal(dim)).float())
    d = b.unit(b.perp(b.unit(torch.eye(dim)[0] * 3 + torch.eye(dim)[40] * 0.4), [vhat]))
    H = [d]
    for _ in range(nh - 1):
        x = torch.zeros(dim)
        x[:m] = torch.from_numpy(rng.standard_normal(m)).float()
        x[m:] = 0.5 * torch.from_numpy(rng.standard_normal(dim - m)).float()
        H.append(b.unit(b.perp(x, [vhat, *H])))
    return g, xs, vhat, H


def test_dg_matched_set_hits_g_and_damage_and_is_perpendicular():
    g, xs, vhat, H = _anisotropic()
    g_t = [b.g_share(c, g) for c in H[:2]]
    d_t = [bm.damage(c, xs) for c in H[:2]]
    rand_dmg = np.mean([bm.damage(b.unit(torch.randn(160)), xs) for _ in range(50)])
    assert d_t[0] > 2 * rand_dmg                     # d is high-disturbance, as in the data
    cols, info = bm.matched_set(g_t, d_t, g, xs, [vhat, *H], np.random.default_rng(1))
    rep = bm.accept(cols, g_t, d_t, info, g, xs, vhat, H)
    assert all(abs(x - y) <= bm.DAM_TOL * y for x, y in zip(rep["damage"], d_t))
    assert all(abs(x - (y - r)) <= bm.G_TOL
               for x, y, r in zip(rep["g_share"], g_t, info["g_relax"]))


def test_dg_reaches_a_low_damage_target_too():
    g, xs, vhat, H = _anisotropic()
    rand_dmg = np.mean([bm.damage(b.unit(torch.randn(160)), xs) for _ in range(50)])
    cols, info = bm.matched_set([0.5], [0.5 * rand_dmg], g, xs, [vhat, *H],
                                np.random.default_rng(2))
    assert abs(bm.damage(cols[0], xs) - 0.5 * rand_dmg) <= bm.DAM_TOL * 0.5 * rand_dmg


def test_dg_content_redraw_rejects_high_push_columns():
    g, xs, vhat, H = _anisotropic()
    p = torch.zeros(160)
    p[1] = 1.0                                       # push lives on one G axis
    g_t, d_t = [b.g_share(H[0], g)], [bm.damage(H[0], xs)]
    cols, info = bm.matched_set(g_t, d_t, g, xs, [vhat, *H], np.random.default_rng(3),
                                p=p, push_max=0.05)
    assert abs(float(p @ cols[0])) <= 0.05


def test_push_vector_is_the_build_formula():
    torch.manual_seed(0)
    dim, voc = 32, 200
    jf, g, w_u = torch.randn(dim, dim), torch.rand(dim) + 0.5, torch.randn(voc, dim)
    hostile = torch.zeros(voc, dtype=torch.bool)
    hostile[[3, 17, 50, 51, 120]] = True
    p = pv.push_vector(jf, g, w_u, hostile)
    for _ in range(5):
        x = b.unit(torch.randn(dim))
        assert abs(float(p @ x) - pv.push_direct(x, jf, g, w_u, hostile)) < 1e-4


def test_dg_relaxes_g_when_no_g_direction_is_as_disturbed_as_d_and_records_it():
    g, xs, vhat, H = _anisotropic(spare=False)
    g_t, d_t = [b.g_share(H[0], g)], [bm.damage(H[0], xs)]
    cols, info = bm.matched_set(g_t, d_t, g, xs, [vhat, *H], np.random.default_rng(4))
    assert info["g_relax"][0] > 0
    rep = bm.accept(cols, g_t, d_t, info, g, xs, vhat, H)
    assert abs(rep["damage"][0] - d_t[0]) <= bm.DAM_TOL * d_t[0]


def test_g_caveat():
    ok = {"layers": {"16": {"H_g_share": [0.96, 0.88], "sets": {
        "M1a": {"g_share": [0.95]}, "P2a": {"g_share": [0.95, 0.87]},
        "P16": {"g_share": [0.5, 0.5]}}}}}
    assert not a.g_caveat(ok)
    ok["layers"]["16"]["sets"]["M1a"]["g_share"] = [0.80]
    assert a.g_caveat(ok)
