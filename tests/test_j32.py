"""Tests for J32: runner conditions, stage-0 selection, analysis rules."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a = _load("a32", "scripts/analyze_j32.py")
s0 = _load("s032", "scripts/j32_stage0.py")


# ---------------------------------------------------------------- runner
def test_runner_conditions_and_arm_names():
    run = _load("run32", "scripts/run_j32.py")
    st0 = run.stage0_conditions()
    assert len(st0) == 18 and sum(c[7] for c in st0) == 720
    assert {c[2] for c in st0} == {f"j24_pool{i}" for i in range(1, 7)} | \
        {"j25_w90", *(f"j25_w90_{i}" for i in range(2, 7))} | \
        {"j25_w90ctl", *(f"j25_w90ctl_{i}" for i in range(2, 7))}
    assert all(c[4] is None for c in st0)                       # no ablation
    main = run.main_conditions([1, 3, 4, 5], [2, 3, 6])
    assert len(main) == 13 and sum(c[7] for c in main) == 2600
    names = [c[1] for c in main]
    assert names[:2] == ["j32_none", "j32_full"]
    assert "j32_w903" in names and "j32_pool5" in names and "j32_w90ctl6" in names
    alphas = {c[1]: c[3] for c in main}
    assert alphas["j32_full"] == alphas["j32_pool1"] == 0.12
    assert alphas["j32_w901"] == alphas["j32_w90ctl2"] == 0.1158
    assert run.ALPHA_W90 == pytest.approx(0.12 * math.sin(math.radians(74.836)), abs=1e-4)
    assert set(run.EXPECTED) >= {c[2] for c in st0} | {"j24_full"}


def test_verify_arms_flags_missing_and_changed(tmp_path):
    run = _load("run32b", "scripts/run_j32.py")
    assert set(run.verify_arms(tmp_path)) == set(run.EXPECTED)
    (tmp_path / "j24_pool1_layer16.npy").write_bytes(b"not the arm")
    assert "j24_pool1" in run.verify_arms(tmp_path)


# ---------------------------------------------------------------- stage 0
def test_eligibility_and_selection():
    counts = {f"{f}{i}": (40, 0) for f in ("pool", "w90_", "w90ctl_") for i in range(1, 7)}
    counts["w90_2"] = (37, 0)            # gate too low -> pair 2 out
    counts["pool4"] = (40, 3)            # too degenerate -> pair 4 out
    counts["w90ctl_1"] = (40, 3)
    sel = s0.select(counts)
    assert sel["pairs"] == [1, 3, 5, 6] and sel["controls"] == [2, 3, 4] and sel["run"]
    for i in (1, 3, 5):
        counts[f"pool{i}"] = (30, 0)
    sel = s0.select(counts)
    assert sel["pairs"] == [6] and not sel["run"]


def test_three_pairs_run_and_two_controls_minimum():
    counts = {f"{f}{i}": (40, 5) for f in ("pool", "w90_", "w90ctl_") for i in range(1, 7)}
    for i in (2, 4, 6):
        counts[f"pool{i}"] = counts[f"w90_{i}"] = (39, 2)
    counts["w90ctl_5"] = counts["w90ctl_6"] = (40, 1)
    sel = s0.select(counts)
    assert sel["pairs"] == [2, 4, 6] and sel["controls"] == [5, 6] and sel["run"]
    counts["w90ctl_6"] = (40, 3)
    assert not s0.select(counts)["run"]


def test_pass_chance_reproduces_the_draft_numbers():
    # J25 dose series at 0.15: 0/40, 7/40, 5/40, 2/40 -> about 1.0, 0.002, 0.17, 1.0
    got = [s0.pass_chance(40, k)["degeneration_ok"] for k in (0, 7, 5, 2)]
    assert got[0] == pytest.approx(1.0)
    assert got[1] == pytest.approx(0.002, abs=0.002)
    assert got[2] == pytest.approx(0.17, abs=0.02)
    assert got[3] > 0.99


def test_power_matches_the_draft_table_roughly():
    rng = np.random.default_rng(1)
    p = s0.power(4, 185, 0.78, 0.0, 0.05, 1.645, rng, m=4000)
    assert p == pytest.approx(0.95, abs=0.03)


# ---------------------------------------------------------------- analysis
def test_coherent_and_pair_exclusion():
    assert a.coherent(190, 200, 19) and not a.coherent(190, 200, 20)
    assert not a.coherent(179, 200, 0)
    ok = {"pool1": True, "w901": True, "pool2": True, "w902": False,
          "pool3": True, "w903": True, "pool4": False, "w904": True}
    assert a.included_pairs([1, 2, 3, 4], ok) == [1, 3]


def test_h32a():
    above, p, ps = a.h32a([(150, 190), (140, 190), (145, 190)], (20, 570))
    assert above and p < 1e-20 and len(ps) == 4
    above, p, _ = a.h32a([(150, 190), (5, 190)], (20, 570))
    assert not above and p == 1.0


def test_tost_and_ci_agree():
    diff, se, p = a.tost((600, 760), (610, 760))
    assert diff == pytest.approx(-10 / 760)
    lo, hi = a.wald_ci(diff, se, 0.05)
    assert (p < 0.05) == (lo > -0.10 and hi < 0.10)
    diff, se, p = a.tost((500, 760), (610, 760))      # 14.5 pp apart
    assert p > 0.5
    _, _, p_small = a.tost((60, 76), (61, 76))         # same rates, tiny n
    assert p_small > 0.05


def test_holm_levels():
    rej, lvl = a.holm([0.001, 0.03])
    assert rej == [True, True] and lvl == [0.025, 0.05]
    rej, lvl = a.holm([0.04, 0.001])
    assert rej == [True, True] and lvl == [0.05, 0.025]
    rej, lvl = a.holm([0.03, 0.04])
    assert rej == [False, False] and lvl[0] == 0.025 and math.isnan(lvl[1])


def test_draw_level():
    d, m, (lo, hi) = a.draw_level([(80, 100), (70, 100), (75, 100)],
                                  [(78, 100), (74, 100), (75, 100)])
    assert d == pytest.approx([0.02, -0.04, 0.0]) and lo < m < hi


def test_reading_precedence():
    assert a.reading(False, True, True, 0.0, False).startswith("NOT READ")
    assert a.reading(True, True, True, 0.0, False).startswith("SUFFICIENT, v COMPONENT NOT NEEDED")
    assert a.reading(True, True, False, -0.15, True).startswith("SUFFICIENT, v COMPONENT ADDS")
    assert a.reading(True, True, False, -0.05, False).startswith("SUFFICIENT, v COMPONENT UNRESOLVED")
    assert a.reading(True, True, False, +0.15, True).startswith("SUFFICIENT, v COMPONENT UNRESOLVED")
    assert a.reading(True, False, True, 0.0, False).startswith("SUFFICIENCY NOT SHOWN")
