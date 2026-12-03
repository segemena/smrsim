"""smrsim.props: IAPWS-IF97 wrappers checked against standard steam-table values (SI)."""

import numpy as np
import pytest

from smrsim import props
from smrsim import units as U

# (p [Pa], T_sat [degC], v_f [m3/kg], h_f [J/kg], v_g [m3/kg], h_g [J/kg]) -- IAPWS-IF97 tables
SAT_TABLE = [
    (1.0e6, 179.88, 1.1272e-3, 762.68e3, 0.19436, 2777.1e3),
    (7.0e6, 285.83, 1.3513e-3, 1267.4e3, 0.027378, 2772.6e3),
    (12.41e6, 327.26, 1.5425e-3, 1507.9e3, 0.013635, 2676.5e3),
]


@pytest.mark.parametrize("p, T_sat_C, v_f, h_f, v_g, h_g", SAT_TABLE)
def test_saturation_line_matches_steam_tables(p, T_sat_C, v_f, h_f, v_g, h_g):
    assert props.T_sat(p) - 273.15 == pytest.approx(T_sat_C, abs=0.1)
    vf, hf = props.sat_liquid(p)
    vg, hg = props.sat_vapor(p)
    assert vf == pytest.approx(v_f, rel=2e-3)
    assert hf == pytest.approx(h_f, rel=2e-3)
    assert vg == pytest.approx(v_g, rel=2e-3)
    assert hg == pytest.approx(h_g, rel=2e-3)


def test_psat_tsat_round_trip():
    for p in (0.5e6, 5e6, 12.41e6, 15e6):
        assert props.p_sat(props.T_sat(p) - 273.15) == pytest.approx(p, rel=1e-6)


def test_subcooled_liquid_enthalpy_and_density():
    # compressed liquid at 1 MPa, 100 degC: h ~ 419.7 kJ/kg, rho ~ 958.6 kg/m3
    assert props.h_pT(1e6, 100.0) == pytest.approx(419.7e3, rel=2e-3)
    assert props.rho_pT(1e6, 100.0) == pytest.approx(958.6, rel=2e-3)
    # primary-side conditions of the plant: colder water is denser, both denser than saturated
    rho_hot = props.rho_pT(12.41e6, 291.0)
    rho_cold = props.rho_pT(12.41e6, 246.0)
    assert rho_cold > rho_hot > 1.0 / props.sat_liquid(12.41e6)[0]
    assert props.cp_pT(12.41e6, 291.0) > props.cp_pT(12.41e6, 246.0) > 4000.0


def test_superheated_steam_branch():
    # 3.45 MPa, 300 degC (NuScale main-steam conditions): h ~ 2980 kJ/kg, region 2
    assert props.h_pT(3.45e6, 300.0) == pytest.approx(2980e3, rel=2e-3)
    assert props.rho_pT(3.45e6, 300.0) == pytest.approx(14.4, rel=1e-2)


# IAPWS-IF97 (2007 revision) verification points for the backward equations T(p, h),
# Table 7 (region 1) and Table 24 (regions 2a, 2b, 2c): (p [MPa], h [kJ/kg], T [K])
T_PH_TABLE = [
    (3.0, 500.0, 391.798509),
    (80.0, 500.0, 378.108626),
    (80.0, 1500.0, 611.041229),
    (3.0, 3000.0, 575.373370),
    (3.0, 4000.0, 1010.77577),
    (5.0, 3500.0, 801.299102),
    (25.0, 3500.0, 875.279054),
    (40.0, 2700.0, 743.056411),
    (60.0, 3200.0, 882.756860),
]


@pytest.mark.parametrize("p_MPa, h_kJ, T_K", T_PH_TABLE)
def test_T_ph_matches_if97_verification_tables(p_MPa, h_kJ, T_K):
    assert props.T_ph(p_MPa * 1e6, h_kJ * 1e3) == pytest.approx(T_K, abs=1e-3)


@pytest.mark.parametrize("p", [3.10e6, 4.33e6, 7.0e6])
def test_ph_region_is_selected_from_h_at_the_saturation_line(p):
    """Just above h_g the backward equation returns exactly T_sat; the state must still be
    vapour. Before the 2026-08-25 fix (review R4) rho_ph(3.10 MPa, h_g + 5) returned the
    liquid density, 819 instead of 15.5 kg/m3, silently."""
    v_f, h_f = props.sat_liquid(p)
    v_g, h_g = props.sat_vapor(p)
    for dh in (1.0, 5.0, 30.0, 100.0):
        assert props.rho_ph(p, h_g + dh) == pytest.approx(1 / v_g, rel=1e-3)
        assert props.rho_ph(p, h_f - dh) == pytest.approx(1 / v_f, rel=1e-3)
        assert props.mu_ph(p, h_g + dh) < 5e-5 < props.mu_ph(p, h_f - dh)  # vapour | liquid
        assert props.k_ph(p, h_g + dh) < 0.2 < props.k_ph(p, h_f - dh)
    assert props.T_ph(p, h_g + 1.0) == pytest.approx(props.T_sat(p), abs=0.01)
    with pytest.raises(ValueError):
        props.T_ph(p, 0.5 * (h_f + h_g))


def test_ph_and_pT_functions_agree_away_from_saturation():
    for p, T in ((1e6, 100.0), (12.41e6, 291.0), (3.45e6, 300.0), (3.0e6, 400.0)):
        h = props.h_pT(p, T)
        assert props.T_ph(p, h) - 273.15 == pytest.approx(T, abs=0.05)
        assert props.rho_ph(p, h) == pytest.approx(props.rho_pT(p, T), rel=2e-4)
        assert props.cp_ph(p, h) == pytest.approx(props.cp_pT(p, T), rel=2e-4)
        assert props.mu_ph(p, h) == pytest.approx(props.mu_pT(p, T), rel=2e-4)
        assert props.k_ph(p, h) == pytest.approx(props.k_pT(p, T), rel=2e-4)


# steam-table values (IAPWS 2008 viscosity / 2011 conductivity releases, NIST tables):
# (p [Pa], T [degC], mu [Pa s], k [W/m/K])
TRANSPORT_TABLE = [
    (1.0e5, 20.0, 1001.6e-6, 0.5984),  # liquid water
    (1.0e6, 100.0, 281.8e-6, 0.6791),  # compressed liquid
    (1.0e5, 200.0, 16.18e-6, 0.03335),  # superheated steam
]


@pytest.mark.parametrize("p, T, mu, k", TRANSPORT_TABLE)
def test_transport_properties_match_steam_tables(p, T, mu, k):
    assert props.mu_pT(p, T) == pytest.approx(mu, rel=5e-3)
    assert props.k_pT(p, T) == pytest.approx(k, rel=5e-3)


def test_dsat_dp_consistent_with_2016_constants():
    # pressurizer2.m: dh_f/dp = 0.119 Btu/lb/psi, dv_f/dp = 4e-6 ft3/lb/psi,
    # dT_sat/dp = 0.0771 F/psi -- hand-picked constants at 1800 psi
    dh, dv, dT = props.dsat_dp(12.41e6)
    assert dh == pytest.approx(0.119 * U.BTU_LB_TO_J_KG / U.PSI_TO_PA, rel=0.05)
    assert dv == pytest.approx(4e-6 * U.FT3_LB_TO_M3_KG / U.PSI_TO_PA, rel=0.15)
    assert dT == pytest.approx(0.0771 / 1.8 / U.PSI_TO_PA, rel=0.05)
    # derivatives must be insensitive to the finite-difference step
    dh2, dv2, dT2 = props.dsat_dp(12.41e6, dp=1e4)
    assert np.allclose([dh, dv, dT], [dh2, dv2, dT2], rtol=1e-4)
