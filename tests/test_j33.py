"""Tests for J33's helpers (pure functions on synthetic vectors; no model, no lens)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("j33", ROOT / "scripts" / "j33_word_geometry.py")
j33 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j33)

D = 64


def _rng(s=0):
    return np.random.default_rng(s)


def test_orthobasis_rank_and_orthonormality():
    a = torch.from_numpy(_rng().standard_normal((5, D)).astype(np.float32))
    a = torch.cat([a, a[:2] * 3.0])                 # duplicates do not add rank
    q = j33.orthobasis(a)
    assert q.shape == (D, 5)
    assert torch.allclose(q.T @ q, torch.eye(5, dtype=q.dtype), atol=1e-8)


def test_span_share_inside_outside_and_random_expectation():
    q = j33.orthobasis(torch.eye(D)[:8])
    inside = torch.zeros(D); inside[3] = 2.0
    outside = torch.zeros(D); outside[20] = 1.0
    assert j33.span_share(inside, q)[0] == pytest.approx(1.0)
    assert j33.span_share(outside, q)[0] == pytest.approx(0.0)
    x = torch.from_numpy(_rng(1).standard_normal((4000, D)).astype(np.float32))
    assert j33.span_share(x, q).mean() == pytest.approx(8 / D, abs=0.01)


def test_summarize_and_enriched():
    nulls = np.linspace(0, 1, 101)
    s = j33.summarize(0.97, nulls)
    assert s["null_p95"] == pytest.approx(0.95)
    assert s["excess"] == pytest.approx(0.47)
    assert j33.enriched(0.97, [nulls, nulls * 0.5])
    assert not j33.enriched(0.90, [nulls, nulls * 0.5])


def test_saturation_and_rank():
    assert j33.saturating(0.068, 0.080)            # +18%
    assert not j33.saturating(0.068, 0.30)         # keeps climbing
    assert j33.rank_among(0.5, {"a": 0.6, "b": 0.4, "c": 0.7}) == 3
    assert j33.rank_among(0.9, {"a": 0.6}) == 1


def test_top_pcs_perpendicular_to_removed_and_orthonormal():
    rng = _rng(2)
    v = j33.unit(torch.from_numpy(rng.standard_normal(D).astype(np.float32)))
    d = j33.unit(j33.perp(torch.from_numpy(rng.standard_normal(D).astype(np.float32)), [v]))
    x = torch.from_numpy(rng.standard_normal((200, D)).astype(np.float32))
    pcs = j33.top_pcs(x, [v, d], 5)
    assert pcs.shape == (5, D)
    assert torch.abs(pcs @ v).max() < 1e-6 and torch.abs(pcs @ d).max() < 1e-6
    assert torch.allclose(pcs @ pcs.T, torch.eye(5), atol=1e-5)


def test_top_pcs_finds_dominant_axis():
    rng = _rng(3)
    axis = torch.zeros(D); axis[7] = 1.0
    x = torch.from_numpy(rng.standard_normal((300, D)).astype(np.float32)) * 0.1
    x = x + torch.from_numpy(rng.standard_normal(300).astype(np.float32))[:, None] * 5 * axis
    v = torch.zeros(D); v[0] = 1.0
    pcs = j33.top_pcs(x, [v], 1)
    assert abs(float(pcs[0] @ axis)) > 0.99


def test_g_matched_columns_shares_and_orthogonality():
    rng = _rng(4)
    g = j33.orthobasis(torch.eye(D)[:16])
    against = [torch.eye(D)[40], torch.eye(D)[41]]
    shares = [0.9, 0.5, 0.1, 0.7]
    cols = j33.g_matched_columns(shares, g.float(), against, rng)
    m = torch.stack(cols)
    assert torch.allclose(m @ m.T, torch.eye(4), atol=1e-5)
    assert all(abs(float(c @ a)) < 1e-6 for c in cols for a in against)
    for c, s in zip(cols, shares):
        assert j33.g_share(c, g.float()) == pytest.approx(s, abs=0.15)


def test_content_check_rule():
    rand = np.linspace(-0.05, 0.05, 45)            # |p95| about 0.045
    assert j33.content_check([0.2, -0.3, 0.1, 0.25, 0.4], rand)
    assert not j33.content_check([0.01, -0.02, 0.0, 0.3, 0.02], rand)


def test_gauss_and_shuffled_shapes_and_shuffle_preserves_values():
    v = np.arange(D, dtype=np.float32)
    gauss, shuf = j33.gauss_and_shuffled(v, 7, 10, _rng(5))
    assert gauss.shape == (7, D) and shuf.shape == (10, D)
    assert all(np.array_equal(np.sort(r), v) for r in shuf)
    g2, s2 = j33.gauss_and_shuffled(v, 7, 10, _rng(5))
    assert np.array_equal(gauss, g2) and np.array_equal(shuf, s2)


def test_top_pcs_uncentred_keeps_the_shared_mean_direction():
    rng = _rng(6)
    shared = torch.zeros(D); shared[9] = 1.0
    x = torch.from_numpy(rng.standard_normal((300, D)).astype(np.float32)) * 0.1 + 3.0 * shared
    v = torch.zeros(D); v[0] = 1.0
    unc = j33.top_pcs(x, [v], 1, centre=False)
    cen = j33.top_pcs(x, [v], 1, centre=True)
    assert abs(float(unc[0] @ shared)) > 0.99      # the mean survives without centring
    assert abs(float(cen[0] @ shared)) < 0.5       # centring removes it


def test_project_out_rows():
    basis = np.eye(D)[:3]
    x = np.ones((2, D))
    y = j33.project_out_rows(x, basis)
    assert np.allclose(y[:, :3], 0) and np.allclose(y[:, 3:], 1)


def test_label_shuffle_nulls_match_the_derivation_and_are_seeded():
    rng = _rng(7)
    pool = rng.standard_normal((32 * 20, D))
    grand = pool.mean(0)
    pcs = np.eye(D)[:4]
    nul = j33.label_shuffle_nulls(pool, 20, grand, pcs, 5, _rng(8))
    assert nul.shape == (5, D)
    assert np.allclose(nul[:, :4], 0, atol=1e-6)            # neutral PCs projected out
    norms = np.linalg.norm(nul, axis=1)
    assert np.all((norms > 0.5) & (norms < 2.01))          # sum of two unit vectors
    assert np.array_equal(nul, j33.label_shuffle_nulls(pool, 20, grand, pcs, 5, _rng(8)))
