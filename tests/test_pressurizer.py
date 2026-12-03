"""smrsim.pressurizer: interface, hand-computed pressure response, ideal-gas closure,
physical-sign checks.

None of the tests here compares the model to itself: the pressure response is checked
against Eqs. 3.46-3.54 evaluated from literal steam-table numbers, and the evaporation rate
m_ec against the invariant it is defined to preserve (review 2026-08-25, R7).
"""

import numpy as np
import pytest

from smrsim import PRESSURIZER_DISSERTATION_C1, PRESSURIZER_MATLAB_2016, Pressurizer, props
from smrsim import units as U

# saturation-line derivative constants of pressurizer2.m, in SI (dv_f/dp is given per test)
_DH_F_DP = 0.119 * U.BTU_LB_TO_J_KG / U.PSI_TO_PA  # 0.119 Btu/lb/psi  [J/kg/Pa]
_DT_S_DP = 0.0771 / 1.8 / U.PSI_TO_PA  # 0.0771 F/psi      [K/Pa]


def _hand_dpdt(p, v_f, h_f, h_g, T_sat, R, V_v, m_l, m_v, dh_f, dv_f, dT_s, Q_h):
    """Eqs. 3.46-3.54 for a pure heater input, from literal numbers only: (dp/dt, m_ec)."""
    D = V_v - R * m_v * dT_s - p * m_l * dv_f
    A, B = R * T_sat / D, p * v_f / D
    dp = Q_h / (m_l * (dh_f - v_f) + (h_g - h_f) / (A - B))
    return dp, dp / (A - B)


def test_interface(pressurizer):
    pz = pressurizer
    assert pz.nx == len(pz.state_names) == 3
    assert pz.nu == len(pz.input_names) == 5
    x0, u0 = pz.steady_state()
    assert x0.shape == (3,) and u0.shape == (5,)
    assert pz.rhs(0.0, x0, u0).shape == (3,)


def test_heater_response_full_model_matches_hand_computation(pressurizer_full):
    """+100 kW at the Table C.1 nominal point: dp/dt and m_ec from steam-table values at
    12.41 MPa (v_f 1.5425e-3 m3/kg, h_f 1507.9, h_g 2676.5 kJ/kg, T_sat 327.26 C,
    v_g 0.013635 m3/kg) and the 2016 derivative constants (dv_f/dp = 4.4e-6 ft3/lb/psi, the
    iapws value). Hand 1176.2 Pa/s vs model 1176.6 Pa/s. Falsifiable: the review's mutant on
    the compliance D (sign flip, 7x/3x on its two terms) moves dp/dt by -38 % and m_ec by
    +220 %, and every previous unit test passed it (R7a).

    (Replaces test_steady_state_has_zero_rhs, which held for any parameters: with zero
    inputs the rhs numerator is identically zero.)"""
    p, v_f, h_f, h_g = 12.41e6, 1.5425e-3, 1507.9e3, 2676.5e3
    T_sat, v_g = 327.26 + 273.15, 0.013635
    R = p * v_g / T_sat  # ideal-gas closure fitted at the nominal point (R_eff=None)
    V_v = 2.9
    m_l, m_v = V_v / v_f, p * V_v / (R * T_sat)
    dv_f = 4.4e-6 * U.FT3_LB_TO_M3_KG / U.PSI_TO_PA
    dp_hand, m_ec_hand = _hand_dpdt(
        p, v_f, h_f, h_g, T_sat, R, V_v, m_l, m_v, _DH_F_DP, dv_f, _DT_S_DP, 1e5
    )
    pz = pressurizer_full
    x0, u0 = pz.steady_state()
    r = pz.rhs(0.0, x0, (1e5, 0.0, 0.0, u0[3], u0[4]))
    assert r[0] == pytest.approx(dp_hand, rel=5e-3)
    assert r[2] == pytest.approx(m_ec_hand, rel=5e-3)
    assert r[1] == pytest.approx(-r[2], abs=1e-12)


def test_heater_response_2016_preset_matches_hand_computation():
    """Same for PRESSURIZER_MATLAB_2016 with the code's own literal constants (Vs 102 ft3,
    mw 4129.55 lb, ms 458.57 lb, R 53.35 ft lbf/lb/R, Tsat 621.072 F + 460.67, vfP 4e-6) and
    XSteamUS values at 1800 psia (vf 0.0247084 ft3/lb, hf 648.27, hg 1150.69 Btu/lb).
    Nothing is rounded here, so the agreement is 1e-5."""
    p = 1800.0 * U.PSI_TO_PA
    v_f = 0.0247084 * U.FT3_LB_TO_M3_KG
    h_f, h_g = 648.27 * U.BTU_LB_TO_J_KG, 1150.69 * U.BTU_LB_TO_J_KG
    T_sat = (621.072 + 460.67) / 1.8
    R = 53.35 * U.FT_LBF_LB_R_TO_J_KG_K
    V_v, m_l, m_v = 102.0 * U.FT3_TO_M3, 4129.55 * U.LB_TO_KG, 458.57 * U.LB_TO_KG
    dv_f = 4e-6 * U.FT3_LB_TO_M3_KG / U.PSI_TO_PA
    dp_hand, _ = _hand_dpdt(
        p, v_f, h_f, h_g, T_sat, R, V_v, m_l, m_v, _DH_F_DP, dv_f, _DT_S_DP, 1e5
    )
    pz = Pressurizer(PRESSURIZER_MATLAB_2016)
    x0, u0 = pz.steady_state()
    r = pz.rhs(0.0, x0, (1e5, 0.0, 0.0, u0[3], u0[4]))
    assert r[0] == pytest.approx(dp_hand, rel=1e-4)
    assert r[1] == 0.0 and r[2] == 0.0  # masses frozen in the 2016 code


@pytest.mark.parametrize("p_P", [11.0e6, 13.5e6])
def test_steady_state_at_other_pressures_is_consistent(pressurizer, p_P):
    """steady_state(p_P) keeps the nominal liquid volume and the ideal-gas closure."""
    pz = pressurizer
    x0, u0 = pz.steady_state(p_P=p_P)
    p, m_l, m_v = x0
    assert p == p_P
    assert m_l * props.sat_liquid(p)[0] == pytest.approx(pz.p.V_T - pz.p.V_v0, rel=1e-10)
    assert p * pz.p.V_v0 == pytest.approx(m_v * pz.R * props.T_sat(p), rel=1e-10)
    assert np.all(pz.rhs(0.0, x0, u0) == 0.0)


def test_ideal_gas_closure_holds_at_nominal_point(pressurizer_full):
    pz = pressurizer_full
    x0, _ = pz.steady_state()
    p, m_l, m_v = x0
    V_v = pz.p.V_T - m_l * props.sat_liquid(p)[0]
    assert V_v == pytest.approx(pz.p.V_v0, rel=1e-10)
    assert p * V_v == pytest.approx(m_v * pz.R * props.T_sat(p), rel=1e-10)
    # R_eff = Z R_steam ~ 282 J/kg/K at 12.4 MPa (the 2016 code used R_air = 287)
    assert 270.0 < pz.R < 295.0
    assert Pressurizer(PRESSURIZER_MATLAB_2016).R == pytest.approx(287.05, abs=0.1)


def test_2016_preset_freezes_masses():
    pz = Pressurizer(PRESSURIZER_MATLAB_2016)
    x0, u0 = pz.steady_state()
    r = pz.rhs(0.0, x0, (1e5, 2.0, 1.0, u0[3], u0[4]))
    assert r[1] == 0.0 and r[2] == 0.0
    assert pz.p.V_T == pytest.approx(5.8, rel=0.05)  # 102 ft3 vapour + liquid ~ 5.8 m3


@pytest.mark.parametrize(
    "u_extra", [(1e5, 0, 0), (0, 2.0, 0), (0, -2.0, 0), (0, 0, 2.0), (5e4, -1.0, 0.5)]
)
def test_evaporation_rate_preserves_the_ideal_gas_closure(pressurizer_full, u_extra):
    """m_ec is defined (Eq. 3.54) so that p V_v = m_v R T_sat stays true while m_l, m_v and p
    move. Along 20 s transients the invariant drifts by < 1e-6 of p V_v (measured 3.5e-8);
    the review's D mutant breaks it immediately. Total mass follows the net inflow.

    (Replaces test_mass_conservation, which asserted dm_l + dm_v = m_su + m_sp -- an
    algebraic identity of the rhs that cancels m_ec, review R7b.)"""
    pz = pressurizer_full
    x0, u0 = pz.steady_state()
    Q, m_su, m_sp = u_extra
    t, X = pz.simulate(x0, lambda t: (Q, m_su, m_sp, u0[3], u0[4]), 20.0, dt_out=1.0)
    V_v = pz.p.V_T - X[:, 1] * np.array([props.sat_liquid(p)[0] for p in X[:, 0]])
    inv = X[:, 0] * V_v - X[:, 2] * pz.R * np.array([props.T_sat(p) for p in X[:, 0]])
    assert np.max(np.abs(inv - inv[0])) < 1e-6 * x0[0] * pz.p.V_v0
    assert np.allclose(X[:, 1] + X[:, 2], x0[1] + x0[2] + (m_su + m_sp) * t, atol=1e-6)
    assert V_v[-1] != pytest.approx(V_v[0], rel=1e-6) or (m_su == 0 and m_sp == 0 and Q == 0)


def test_physical_signs(pressurizer):
    pz = pressurizer
    x0, u0 = pz.steady_state()
    T_HL, T_DR = u0[3], u0[4]
    assert pz.rhs(0.0, x0, (1e5, 0, 0, T_HL, T_DR))[0] > 0  # heater raises pressure
    assert pz.rhs(0.0, x0, (0, 0, 2.0, T_HL, T_DR))[0] < 0  # cold spray lowers it
    assert pz.rhs(0.0, x0, (0, -2.0, 0, T_HL, T_DR))[0] < 0  # outsurge expands vapour
    # insurge of *saturated* liquid compresses the vapour -> pressure up
    T_sat_C = props.T_sat(x0[0]) - 273.15
    assert pz.rhs(0.0, x0, (0, 2.0, 0, T_sat_C - 1e-3, T_DR))[0] > 0
    # the 2016 hot-leg water is ~36 K subcooled: an insurge condenses steam and pressure falls
    assert pz.rhs(0.0, x0, (0, 2.0, 0, T_HL, T_DR))[0] < 0
    # heater response scales linearly with heater power
    r1 = pz.rhs(0.0, x0, (1e5, 0, 0, T_HL, T_DR))[0]
    r2 = pz.rhs(0.0, x0, (2e5, 0, 0, T_HL, T_DR))[0]
    assert r2 == pytest.approx(2 * r1, rel=1e-12)


def test_heater_transient_full_model(pressurizer_full):
    """100 kW for 20 s: mass conserved, vapour volume positive, pressure rises then holds."""
    pz = pressurizer_full
    x0, u0 = pz.steady_state()

    def u(t):
        return (1e5 if t < 20.0 else 0.0, 0.0, 0.0, u0[3], u0[4])

    t, X = pz.simulate(x0, u, 40.0, dt_out=0.1)
    assert X.shape == (401, 3) and np.all(np.isfinite(X))
    assert np.allclose(X[:, 1] + X[:, 2], x0[1] + x0[2], atol=1e-6)
    V_v = pz.p.V_T - X[:, 1] * np.array([props.sat_liquid(p)[0] for p in X[:, 0]])
    assert np.all(V_v > 0)
    i20 = np.searchsorted(t, 20.0)
    assert X[i20, 0] > x0[0] + 1e4  # > 0.01 MPa after 20 s at 100 kW
    assert X[-1, 0] == pytest.approx(X[i20, 0], rel=1e-4)  # no heat loss modelled: holds
    assert X[-1, 2] > x0[2]  # heater boils liquid -> more vapour


def test_euler_and_bdf_agree_for_slow_dynamics():
    pz = Pressurizer(PRESSURIZER_DISSERTATION_C1)
    x0, u0 = pz.steady_state()

    def u(t):
        return (0.0, 1.0, 0.0, u0[3], u0[4])

    _, XE = pz.simulate_euler(x0, u, 5.0, dt=0.005)
    _, XB = pz.simulate(x0, u, 5.0, dt_out=0.005)
    assert np.max(np.abs(XE[:, 0] - XB[:, 0])) < 50.0  # Pa, on a ~kPa response
