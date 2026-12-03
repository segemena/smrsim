"""Audit C5 (2026-09-03): the closure-switch bundles. Every switch on the parameter classes
exists to keep a legacy preset bit-identical; the meaningful combinations are the three
columns of the table in smrsim/plant.py's module docstring ("Closure bundles"). This file
(i) asserts that table against the shipped presets, so the docstring cannot go stale
silently, and (ii) smoke-tests the legacy values no other test exercised (the Table 3.2
`void_dp_term=False` form, the lump-cp plant `PLANT_DISSERTATION_LUMP_CP`, the three
`cp_C_mode` variants). Bit-identity of the 2016 presets themselves is guarded by
tests/test_regression_matlab.py; this file only checks that each legacy value is a working
configuration with the documented property."""

import numpy as np
import pytest

from smrsim import (
    CORE_DISSERTATION_A1,
    KEEPIN_U235_THERMAL,
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_DISSERTATION_LUMP_CP,
    PLANT_MATLAB_2016,
    PLANT_US460,
    SG_DISSERTATION_B1,
    Plant,
    ReactorCore,
    SteamGenerator,
)
from smrsim import units as U

# --------------------------------------------------------------------- the table, as data
SG = ("D_mode", "freeze_ho", "gamma_const", "void_dp_term", "interface_T", "interface_interp",
      "driving_force", "htc", "fouling", "cp_P", "cp_P_mode")  # fmt: skip
CORE = ("cp_C_mode", "rho_C_live", "p_props", "buoyancy_dT", "buoyancy_head", "groups",
        "decay_heat")  # fmt: skip
PZR = ("integrate_masses", "frozen_Tsat", "const_derivs", "h_at_p0", "surge_switch", "vapor")
PLANT = ("tau_mode", "downcomer_inlet", "surge_law", "surge_enthalpy", "surge_dp_term",
         "feedwater", "steam_sink", "turbine")  # fmt: skip

MATLAB_2016 = dict(
    sg=("matlab_ind", True, 0.8586, True, "table32", "length_weighted", "arith", "constant",
        "clean", None, "lump"),
    core=("live", True, 1850.0 * U.PSI_TO_PA, "TC1", "const_beta", None, None),
    pzr=(False, True, True, True, "sharp", "equilibrium"),
    plant=("constant", "T_P1", "matlab_2016", "frozen_2016", False, "fixed", "fixed", None),
    R_p_b_fitted=False,
    cp_F_poly=True,
    xenon=False,
)  # fmt: skip
DISSERTATION = dict(
    sg=("live", False, None, True, "table32", "length_weighted", "arith", "constant", "clean",
        None, "enthalpy"),
    core=("enthalpy_mean", True, None, "TC1", "const_beta", None, None),
    pzr=(True, False, False, False, "sharp", "equilibrium"),
    plant=("live", "T_Po", "physical", "live", False, "follow", "valve_law", "isentropic_live"),
    R_p_b_fitted=False,
    cp_F_poly=False,
    xenon=False,
)  # fmt: skip
MODERN = dict(
    DISSERTATION,
    sg=("live", False, None, True, "table32", "cascade", "lmtd", "correlation", "clean", None,
        "enthalpy"),  # htc="correlation" at the fitted f since the step-6 gate (Q7)
    core=("enthalpy_mean", True, None, "TC2", "live_rho", KEEPIN_U235_THERMAL, None),  # 5e
    pzr=(True, False, False, False, "sharp", "nonequilibrium"),
    R_p_b_fitted=True,
    xenon=True,
)  # fmt: skip
LUMP_CP = dict(
    DISSERTATION,
    sg=DISSERTATION["sg"][:-1] + ("lump",),
    core=("live", True, None, "TC1", "const_beta", None, None),
)

BUNDLES = [
    pytest.param(PLANT_MATLAB_2016, MATLAB_2016, id="PLANT_MATLAB_2016"),
    pytest.param(PLANT_DISSERTATION, DISSERTATION, id="PLANT_DISSERTATION"),
    pytest.param(PLANT_DISSERTATION_LUMP_CP, LUMP_CP, id="PLANT_DISSERTATION_LUMP_CP"),
    pytest.param(PLANT_DCA2020, MODERN, id="PLANT_DCA2020"),
    pytest.param(PLANT_US460, MODERN, id="PLANT_US460"),
]


@pytest.mark.parametrize(("pp", "exp"), BUNDLES)
def test_preset_switches_are_the_documented_bundle(pp, exp):
    """The 'Closure bundles' table of smrsim/plant.py against the preset's fields."""
    assert tuple(getattr(pp.sg, f) for f in SG) == exp["sg"]
    assert tuple(getattr(pp.core, f) for f in CORE) == exp["core"]
    assert tuple(getattr(pp.pressurizer, f) for f in PZR) == exp["pzr"]
    assert tuple(getattr(pp, f) for f in PLANT) == exp["plant"]
    assert (pp.core.R_p_b != 0.0) == exp["R_p_b_fitted"]
    assert (pp.core.cp_F_poly_F is not None) == exp["cp_F_poly"]
    assert (pp.xenon is not None) == exp["xenon"]


def test_modern_presets_never_mix_columns():
    """DCA-2020 and US460 share one bundle (the US460 is the DCA re-based, step 5b)."""
    for f in SG:
        assert getattr(PLANT_DCA2020.sg, f) == getattr(PLANT_US460.sg, f)
    for f in CORE + ("R_p_b",):
        same = getattr(PLANT_DCA2020.core, f) == getattr(PLANT_US460.core, f)
        assert same or f == "R_p_b"  # the exponent is fitted per ladder (D30)
    for f in PLANT:
        assert getattr(PLANT_DCA2020, f) == getattr(PLANT_US460, f)


# ------------------------------------------------------------ smoke tests of legacy values
def test_table_3_2_void_form_keeps_the_forcing_and_changes_only_the_mass_matrix():
    """D16: `void_dp_term=False` is the Table 3.2 form (no d gamma / dp in the secondary
    rows). The forcing f(x, u) is untouched, so the default preset's steady state is also a
    steady state of the legacy form; D(x, u) differs, and only in the p_S column of the
    secondary block (rows L1, L2, p_S, h_o)."""
    sg = SteamGenerator(SG_DISSERTATION_B1)
    sg_leg = SteamGenerator(SG_DISSERTATION_B1.with_(void_dp_term=False))
    x0, u0 = sg.steady_state()
    scale = np.maximum(np.abs(x0), 1.0)
    assert np.all(np.abs(sg_leg.rhs(0.0, x0, u0)) <= 1e-9 * scale)
    D, D_leg = sg.mass_matrix(x0, u0), sg_leg.mass_matrix(x0, u0)
    diff = np.abs(D - D_leg) > 1e-12 * np.maximum(np.abs(D), 1e-300)
    assert diff.any()
    rows, cols = np.nonzero(diff)
    assert set(cols) == {2} and set(rows) <= {0, 1, 2, 3}


def test_lump_cp_plant_removes_two_percent_more_heat_than_it_makes():
    """D24: the dissertation's lumped-cp convective terms (core cp at T_C1, SG cp at the
    region averages) make the coupled steady state remove ~2 % more heat in the SG than the
    reactor produces; the enthalpy-form default closes the balance."""
    x_l, u_l, pl_l = Plant(PLANT_DISSERTATION_LUMP_CP).steady_state()
    x_d, u_d, pl_d = Plant(PLANT_DISSERTATION).steady_state()
    ratio_lump = pl_l.outputs(x_l, u_l)["Q_SG"] / x_l[0]
    ratio_enth = pl_d.outputs(x_d, u_d)["Q_SG"] / x_d[0]
    assert ratio_enth == pytest.approx(1.0, abs=2e-3)
    assert 1.01 < ratio_lump < 1.03


@pytest.mark.parametrize("mode", ["constant", "live", "enthalpy_mean"])
def test_every_cp_c_mode_has_a_consistent_steady_state(mode):
    """The three core cp closures each give rhs = 0 at their own steady state, at the same
    power and inlet temperature; the fuel temperature is the same in all three (UA_FC and P
    fix it), the coolant temperatures differ by the cp definition (< 1 K here)."""
    core = ReactorCore(CORE_DISSERTATION_A1.with_(cp_C_mode=mode, rho_C_live=True, p_props=None))
    x0, u0 = core.steady_state()
    scale = np.maximum(np.abs(x0), 1.0)
    assert np.all(np.abs(core.rhs(0.0, x0, u0)) <= 1e-9 * scale)
    ref, _ = ReactorCore(CORE_DISSERTATION_A1).steady_state()
    assert x0[0] == ref[0]
    assert abs(x0[3] - ref[3]) < 1.0 and abs(x0[4] - ref[4]) < 1.0
