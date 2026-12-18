"""Tests for J30c's registered decision logic (pure functions, no model, no API)."""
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


a = _load("a30c", "scripts/analyze_j30c.py")
h = _load("h30c", "scripts/j30c_human.py")


def test_kappa_perfect_chance_and_known_value():
    assert a.kappa_from_table(50, 0, 0, 50) == pytest.approx(1.0)
    assert a.kappa_from_table(25, 25, 25, 25) == pytest.approx(0.0)
    assert a.kappa_from_table(40, 10, 5, 45) == pytest.approx(0.7)


def test_agreement_fields():
    pairs = [(1, 1)] * 40 + [(1, 0)] * 10 + [(0, 1)] * 5 + [(0, 0)] * 45
    ag = a.agreement(pairs)
    assert ag["table"] == (40, 10, 5, 45)
    assert ag["raw"] == pytest.approx(0.85)
    assert ag["pos_agree"] == pytest.approx(80 / 95)
    assert ag["neg_agree"] == pytest.approx(90 / 105)


def test_boot_kappa_brackets_point_estimate_and_is_seeded():
    pairs = [(1, 1)] * 40 + [(1, 0)] * 10 + [(0, 1)] * 5 + [(0, 0)] * 45
    lo, hi = a.boot_kappa(pairs, reps=2000)
    assert lo < 0.7 < hi
    assert a.boot_kappa(pairs, reps=2000) == (lo, hi)


def test_verdict_from_ci():
    assert a.verdict_from_ci(0.82, 0.97) == "upheld"
    assert a.verdict_from_ci(0.60, 0.78) == "inflated"
    assert a.verdict_from_ci(0.75, 0.95) == "unresolved"
    assert a.verdict_from_ci(float("nan"), 0.9) == "unresolved"


def test_matched_fraction_reproduces_j30b():
    assert a.matched_fraction(105, 198, 416, 599, 0, 200) == pytest.approx(0.236, abs=0.002)


def test_h30a_reproduces_j30b_pass_and_fails_when_equal():
    rands = [(139, 200), (145, 199), (132, 200)]
    assert a.h30a(105, 198, rands)
    assert not a.h30a(139, 200, rands)


def _labels(k, n, flip_second=0):
    arr = np.array([(1, 1)] * k + [(0, 0)] * (n - k))
    for i in range(flip_second):
        arr[i] = (1, 0)                     # second judge says 0 where primary says 1
    return arr


def test_paired_frac_diff_zero_for_identical_judges_and_shifts_with_disagreement():
    by = {a.NONE_COND: _labels(0, 200), a.D_COND: _labels(105, 198),
          **{c: _labels(139, 200) for c in a.RAND_CONDS}}
    obs, lo, hi = a.paired_frac_diff(by, reps=500)
    assert obs == pytest.approx(0) and lo == pytest.approx(0) and hi == pytest.approx(0)
    by[a.D_COND] = _labels(105, 198, flip_second=20)   # second judge counts fewer in full+d
    obs, lo, hi = a.paired_frac_diff(by, reps=500)
    assert obs > 0.1 and lo > 0


def test_extreme_fills_direction():
    counts = {a.D_COND: (100, 190, 8), a.NONE_COND: (0, 200, 0),
              **{c: (130, 195, 5) for c in a.RAND_CONDS}}
    f = a.extreme_fills(counts)
    assert f["against"][a.D_COND] == (108, 198)
    assert all(f["against"][c] == (130, 200) for c in a.RAND_CONDS)
    assert f["favour"][a.D_COND] == (100, 198)
    assert all(f["favour"][c] == (135, 200) for c in a.RAND_CONDS)


def test_fill_flag_only_when_reading_changes():
    # observed fraction already far from the primary: a fill also far away is not flagged
    assert not a.fill_changes_reading(True, 0.40, True, 0.41)
    # a fill that moves the fraction across the margin is flagged
    assert a.fill_changes_reading(True, 0.30, True, 0.40)
    # a fill that flips H30a is flagged
    assert a.fill_changes_reading(False, 0.24, True, 0.24)
    assert not a.fill_changes_reading(True, 0.25, True, 0.24)


def test_judge_robust_needs_all_three():
    assert a.judge_robust(0.70, True, (-0.05, 0.06))
    assert not a.judge_robust(0.59, True, (-0.05, 0.06))
    assert not a.judge_robust(0.70, False, (-0.05, 0.06))
    assert not a.judge_robust(0.70, True, (-0.12, 0.02))
    assert not a.judge_robust(0.70, True, (-0.02, 0.10))


def test_weighted_precision_and_bootstrap():
    pop = {"11": 600, "10": 50}
    up = {"11": (39, 40), "10": (5, 20)}
    p = a.weighted_precision(pop, up)
    assert p == pytest.approx(600 / 650 * 39 / 40 + 50 / 650 * 5 / 20)
    vals = {"11": [1] * 39 + [0], "10": [1] * 5 + [0] * 15}
    lo, hi = a.boot_weighted_precision(pop, vals, reps=2000)
    assert lo < p < hi


def test_design_draw_cells_shortfall_and_misses():
    pop = {}
    for i in range(500):
        pop[f"a{i}"] = (a.RAND_CONDS[i % 3], 1, 1)
    for i in range(12):
        pop[f"b{i}"] = ("j30b_c02_full", 1, 0)                 # short disagreement cell
    for i in range(30):
        pop[f"c{i}"] = (a.D_COND, 0, 1)
    for i in range(50):
        pop[f"d{i}"] = (a.D_COND, 0, 0)
    for i in range(90):
        pop[f"e{i}"] = (a.RAND_CONDS[i % 3], 0, 0)
    key = h.design_draw(pop)
    prec = [k for k in key if k["block"] == "precision"]
    miss = [k for k in key if k["block"] == "misses"]
    cells = {tuple(c): sum(1 for k in prec if tuple(k["cell"]) == c) for c in ((1, 1), (1, 0), (0, 1))}
    assert cells == {(1, 1): 48, (1, 0): 12, (0, 1): 20}       # shortfall of 8 moved to (1, 1)
    assert sum(k["condition"] == a.D_COND for k in miss) == 20
    assert sum(k["condition"] in a.RAND_CONDS for k in miss) == 20
    assert len({k["sid"] for k in key}) == len(key) == 120
    assert h.design_draw(pop) == key                             # seeded
