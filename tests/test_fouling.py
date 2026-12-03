"""H6 (FSAR SG note Sec. 4.3; STATUS_LOG 2026-09-03): the `fouling="eoc"` switch -- the FSAR
Table 5.4-2 fouling resistance 1e-4 hr-ft2-F/BTU = 1.761e-5 m2 K/W on the inner (secondary)
surface, added to every region's inside conductance (1/UA'_i += R_foul / (pi d_i N)) under
both htc branches. "clean" (every preset, BOL best estimate) is bit-identical to before.

FINDING: the two designs are not equally fouling-sensitive in this model. On the plant's
program at 100 % (T_avg held, p_S and T_fw given, m_S solved) the DCA loses 1.9 K of steam
temperature (superheater 7.7 -> 6.7 m of 24.2), the US460 27 K (2.6 -> 0.9 m: its short
superheater is what fouling eats; superheat 46.7 -> 19.8 K, still 20 K above the low trip
and 45 K above the DWO boundary). At FIXED steam conditions (steady_state: p_S and m_S
given) the steam temperature cannot move and the primary runs hotter instead (T_avg +1.1 /
+3.0 K). Conductances here are the BOL fit (D18); the FSAR's design duty with 10 % plugging
and fouling (S-7) is a margin statement, not a printed EOC point, so these rows have a cited
BASIS and no cited result."""

import math

import numpy as np
import pytest

from smrsim import (
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_US460,
    SG_DCA2020,
    SG_DCA2020_FROZEN,
    SG_DCA2020_UNFITTED,
    SG_DISSERTATION_B1,
    SG_US460,
    SG_US460_FROZEN,
    Plant,
    SteamGenerator,
)
from smrsim.design_points import R_FOUL_INNER


def test_fouling_resistance_is_the_table_5_4_2_value():
    """1e-4 hr-ft2-F/BTU -> 1.761e-5 m2 K/W; as a bundle conductance per metre on the inner
    surface 3,283 kW/m/K (note Sec. 2.1), 3-9 % of the frozen inner-film resistances per
    region (2.8 % in the DCA superheater, whose film is the strongest of the six)."""
    assert R_FOUL_INNER == pytest.approx(1.761e-5, rel=1e-3)
    assert SG_US460.R_foul == R_FOUL_INNER and SG_DISSERTATION_B1.fouling == "clean"
    g = math.pi * SG_US460.d_i * SG_US460.N / R_FOUL_INNER
    assert g / 1e3 == pytest.approx(3283, abs=1)
    frozen = ((SG_DCA2020_FROZEN, (0.064, 0.075, 0.028)), (SG_US460_FROZEN, (0.088, 0.080, 0.041)))
    for sg, exp in frozen:  # the fitted 100 % conductances live in the FROZEN presets (Q7)
        added = [(1.0 / g) / (1.0 / v) for v in sg.UA_i]  # added / film resistance per region
        assert added == pytest.approx(exp, abs=0.002)


@pytest.mark.parametrize("sgp", [SG_DISSERTATION_B1, SG_DCA2020, SG_DCA2020_UNFITTED])
def test_clean_is_bit_identical(sgp):
    sg = SteamGenerator(sgp)
    x0, u0 = sg.steady_state()
    same = SteamGenerator(sgp.with_(fouling="clean"))
    assert np.array_equal(sg.rhs(0.0, x0, u0), same.rhs(0.0, x0, u0))
    x1 = x0.copy()
    x1[0] += 0.3
    x1[3] += 2e4
    assert np.array_equal(sg.rhs(0.0, x1, u0), same.rhs(0.0, x1, u0))


def test_unknown_fouling_raises():
    sg = SteamGenerator(SG_US460.with_(fouling="bol"))
    x0, u0 = SteamGenerator(SG_US460).steady_state()
    with pytest.raises(ValueError, match="fouling"):
        sg.rhs(0.0, x0, u0)


@pytest.mark.parametrize(
    ("sgp", "dT_So", "dQ", "L3"),
    [(SG_DCA2020, -1.76, -0.19, 6.79), (SG_US460, -13.50, -1.57, 1.53)],
    ids=["DCA2020", "US460"],
)
def test_eoc_at_the_rated_inputs(sgp, dT_So, dQ, L3):
    """SG alone at the design inputs (m_S, T_fw, T_hot, m_P, p_S fixed): fouling lowers the
    steam temperature and the duty. Tier 1: a three-region solution exists, T_So drops, the
    steam stays dry and below T_hot, the inside conductances are the clean ones in series
    with the fouling layer and the outside ones untouched; tier 2: the drops pinned (DCA
    -1.8 K / -0.2 %; US460 -13.5 K / -1.6 %: the short superheater; correlation branch
    since the step-6 gate Q7, the frozen branch gave -1.78 / -13.78 K)."""
    clean = SteamGenerator(sgp)
    x0, u0 = clean.steady_state()
    oc = clean.outputs(x0, u0)
    eoc = SteamGenerator(sgp.with_(fouling="eoc"))
    x1, u1 = eoc.steady_state(x_guess=x0)
    oe = eoc.outputs(x1, u1)
    assert oe["L3"] > 0.5 and oe["T_So"] > oe["Tsat"] and oe["T_So"] < sgp.T_Pi0
    assert oe["T_So"] < oc["T_So"] and oe["Q_total"] < oc["Q_total"]
    assert oe["T_So"] - oc["T_So"] == pytest.approx(dT_So, abs=0.05)
    assert (oe["Q_total"] / oc["Q_total"] - 1.0) * 100 == pytest.approx(dQ, abs=0.02)
    assert oe["L3"] == pytest.approx(L3, abs=0.02)
    # the correlation branch evaluates the clean conductances at the state (Q7): compare
    # the two branches AT THE SAME STATE, the fouled one is the clean one in series with r
    qc, qe = clean.evaluate(x1, u1), eoc.evaluate(x1, u1)
    r = R_FOUL_INNER / (math.pi * sgp.d_i * sgp.N)
    assert qe.UA_i == pytest.approx(tuple(1.0 / (1.0 / v + r) for v in qc.UA_i), rel=1e-12)
    assert qe.UA_o == pytest.approx(qc.UA_o, rel=1e-12)


@pytest.mark.parametrize(
    ("pp", "dT_avg"),
    [(PLANT_DCA2020, 1.22), (PLANT_US460, 3.00)],  # 1.14 / 2.98 until step 5e
    ids=["DCA2020", "US460"],
)
def test_eoc_at_fixed_steam_conditions_runs_the_primary_hotter(pp, dT_avg):
    """steady_state (p_S and C_L given -> m_S given): the outlet enthalpy is fixed by P / m_S,
    so T_So cannot move and the primary rises to push the same power through the poorer
    SG: T_avg +1.2 / +3.0 K. Pins: change detectors (re-pinned at step 5e)."""
    x0, u0, clean = Plant(pp).steady_state()
    x1, u1, eoc = Plant(pp.with_(sg=pp.sg.with_(fouling="eoc"))).steady_state()
    oc, oe = clean.outputs(x0, u0), eoc.outputs(x1, u1)
    assert oe["Q_SG"] == pytest.approx(pp.core.P0, rel=1e-6)
    assert oe["T_So"] == pytest.approx(oc["T_So"], abs=1e-3)
    assert oe["T_avg"] - oc["T_avg"] == pytest.approx(dT_avg, abs=0.05)
    assert x1[5] > x0[5] and x1[6] > x0[6]


@pytest.mark.parametrize(
    ("pp", "dT_So", "sh", "dm", "L3"),
    [(PLANT_DCA2020, -1.89, 63.03, 0.21, 6.71), (PLANT_US460, -24.29, 22.29, 2.94, 1.03)],
    ids=["DCA2020", "US460"],
)
def test_eoc_on_the_plants_program_at_rated_power(pp, dT_So, sh, dm, L3):
    """steady_state_on_program at 100 % (T_avg held by the rods, p_S and T_fw the design
    values, m_S solved): the steam side absorbs the fouling. Tier 1: a dry-steam solution
    exists, T_So drops, the feedwater flow rises, every constraint margin stays positive
    (the US460 keeps 20 K to the low-superheat trip and 45 K to the DWO boundary); tier 2:
    pins -- DCA -1.9 K (L3 7.7 -> 6.7 m), US460 -24 K (L3 2.6 -> 1.0 m, +2.9 % feedwater;
    the frozen branch gave -27 K / 0.9 m / +3.3 %; correlation branch since the step-6
    gate Q7)."""
    dp = pp.design_point
    args = (dp.P, dp.p_S, dp.T_avg, dp.T_fw)
    x0, u0, clean = Plant(pp).steady_state_on_program(*args)
    x1, u1, eoc = Plant(pp.with_(sg=pp.sg.with_(fouling="eoc"))).steady_state_on_program(*args)
    oc, oe = clean.outputs(x0, u0), eoc.outputs(x1, u1)
    assert oe["T_avg"] == pytest.approx(dp.T_avg, abs=1e-6) and x1[9] == pytest.approx(dp.p_S)
    assert oe["T_So"] < oc["T_So"] and oe["m_So"] > oc["m_So"] and oe["L3"] > 0.5
    assert oe["T_So"] - oc["T_So"] == pytest.approx(dT_So, abs=0.05)
    assert oe["superheat"] == pytest.approx(sh, abs=0.05)
    assert (oe["m_So"] / oc["m_So"] - 1.0) * 100 == pytest.approx(dm, abs=0.02)
    assert oe["L3"] == pytest.approx(L3, abs=0.02)
    assert all(v > 0.0 for v in eoc.constraints(x1, u1).values() if not math.isnan(v))


def test_legacy_plant_untouched_by_the_switch_default():
    x0, u0, plant = Plant(PLANT_DISSERTATION).steady_state()
    assert plant.p.sg.fouling == "clean"
    assert x0[5] == pytest.approx(290.3, abs=0.1)
