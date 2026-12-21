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
    assert len(a.C) == 17 and len(set(a.C.values())) == 17
    assert a.C[7] == "j31_c07_full_h2" and a.C[3] == "j31_c03_full_h1"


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
    assert r.damage_check({"H2": 1.0, "Q2a": 0.8, "Q2b": 1.2, "Q2c": 1.4})
    assert not r.damage_check({"H2": 1.0, "Q2a": 0.5, "Q2b": 1.0, "Q2c": 1.0})
