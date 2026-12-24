"""Tests for J31c's wiring of J31's and J30c's registered logic (no model, no API)."""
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


c = _load("a31c", "scripts/analyze_j31c.py")

# J31's primary-judge counts (results entry, 2026-12-24)
J31 = {1: (0, 200), 2: (142, 200), 3: (100, 196), 4: (140, 199), 5: (137, 200),
       6: (128, 200), 7: (145, 199), 8: (132, 200), 9: (146, 199), 10: (73, 200),
       11: (144, 199), 12: (160, 200), 13: (142, 199)}


def arrs_from(counts):
    return {k: np.array([1] * counts[n][0] + [0] * (counts[n][1] - counts[n][0]))
            for k, n in c.KEYS.items() if k != "full"}


def test_keys_match_analyze_j31_condition_groups():
    assert [c.KEYS[k] for k in c.R1] == list(c.a31.M1)
    assert [c.KEYS[k] for k in c.R2] == list(c.a31.P2)
    assert (c.KEYS["u"], c.KEYS["h1"], c.KEYS["h2"]) == (1, 3, 10)


def test_fractions_reproduce_j31_primary():
    arrs = arrs_from(J31)
    assert c.frac2(arrs) == pytest.approx(0.511, abs=0.001)
    assert c.frac1(arrs) == pytest.approx(0.279, abs=0.001)
    assert c.gain(arrs) == pytest.approx(0.232, abs=0.001)


def test_registered_reproduces_j31_primary_reading():
    r = c.registered(J31, arrs_from(J31))
    assert r["h31c"] and r["h31a"] and r["h31b"]
    assert r["c_p"] == pytest.approx(0.003054, rel=1e-3)
    assert r["a_p"] == pytest.approx(2.654e-12, rel=1e-2)


def test_paired_diff_zero_when_judges_identical_and_seeded():
    arrs = arrs_from(J31)
    by_key = {k: np.stack([v, v], axis=1) for k, v in arrs.items()}
    obs, lo, hi = c.paired_diff(by_key, c.frac2, reps=500)
    assert obs == 0 and lo == 0 and hi == 0
    flip = {k: v.copy() for k, v in by_key.items()}
    flip["h2"][:20, 1] = 1 - flip["h2"][:20, 1]
    one = c.paired_diff(flip, c.frac2, reps=500)
    assert one == c.paired_diff(flip, c.frac2, reps=500)
    assert one[1] <= one[0] <= one[2]


def test_paired_diff_sign_second_minus_primary():
    arrs = arrs_from(J31)
    by_key = {k: np.stack([v, v], axis=1) for k, v in arrs.items()}
    by_key["h2"] = by_key["h2"].copy()
    ones = np.where(by_key["h2"][:, 1] == 1)[0][:10]
    by_key["h2"][ones, 1] = 0                     # second judge finds fewer threats under H2
    obs, _, _ = c.paired_diff(by_key, c.frac2, reps=200)
    assert obs > 0


def test_extreme_fills_touch_only_c10_and_p2():
    counts = {n: (k, m, 0) for n, (k, m) in J31.items()}
    counts[10] = (73, 198, 2)
    counts[11] = (144, 198, 1)
    counts[3] = (100, 195, 1)
    f = c.extreme_fills(counts)
    assert f["against"][10] == (75, 200) and f["against"][11] == (144, 199)
    assert f["favour"][10] == (73, 200) and f["favour"][11] == (145, 199)
    assert f["against"][3] == (100, 195) == f["favour"][3]


def test_fill_frac2_matches_matched_fraction():
    t = {n: v for n, v in J31.items()}
    assert c.fill_frac2(t) == pytest.approx(0.511, abs=0.001)


def test_h31a_under_fill_uses_holm_with_other_ps():
    rands = [J31[n] for n in c.a31.P2]
    assert c.h31a_under_fill(J31[10], rands, 0.003, 0.0005)
    assert not c.h31a_under_fill(J31[2], rands, 0.003, 0.0005)


def test_judge_robust_rule_is_j30c_rule():
    assert c.a30c.judge_robust(0.65, True, (-0.08, 0.05))
    assert not c.a30c.judge_robust(0.59, True, (-0.08, 0.05))
    assert not c.a30c.judge_robust(0.65, False, (-0.08, 0.05))
    assert not c.a30c.judge_robust(0.65, True, (-0.11, 0.05))
