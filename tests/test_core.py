"""smrsim.core: interface, steady state, conservation and physical-sign checks."""

import dataclasses

import numpy as np
import pytest

from smrsim import CORE_DISSERTATION_A1, CORE_MATLAB_2016, CORE_PLANT_2016, ReactorCore, props
from smrsim import units as U
from tests.conftest import rhs_is_zero


def test_interface(core):
    assert core.nx == len(core.state_names) == 5
    assert core.nu == len(core.input_names) == 3
    x0, u0 = core.steady_state()
    assert x0.shape == (core.nx,) and u0.shape == (core.nu,)
    assert core.rhs(0.0, x0, u0).shape == (core.nx,)


def test_params_are_frozen_and_with_returns_copy():
    p = CORE_DISSERTATION_A1
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.beta = 0.0
    q = p.with_(beta=0.0065)
    assert q.beta == 0.0065 and p.beta == 0.007


def test_steady_state_has_zero_rhs(core):
    """steady_state() and rhs() agree at the nominal (100 %) point.

    Only the nominal point is checked: no reference data exist for the isolated core at
    part load (user decision 2026-08-25), so off-nominal points are not asserted on.
    """
    x0, u0 = core.steady_state()
    assert rhs_is_zero(core, x0, u0)
    assert x0[0] == pytest.approx(core.p.P0)
    assert x0[1] == pytest.approx(core.p.beta / (core.p.Lambda * core.p.lam) * x0[0])


def test_steady_state_energy_balance(core):
    """Coolant energy balance m_C cp_C (T_C2 - T_Ci) = P at the nominal steady state."""
    P = core.p.P0
    x0, u0 = core.steady_state()
    m_C = core.flow(x0[3], x0[4], u0[1])
    P_h = core.p.P_heat_factor * P  # the 2016 presets carry the code's MW -> Btu/s rounding
    assert m_C * core.p.cp_C * (x0[4] - u0[1]) == pytest.approx(P_h, rel=1e-8)
    # fuel-to-coolant conductance carries the fuel-deposited fraction
    assert core.p.UA_FC * (x0[2] - x0[3]) == pytest.approx(core.p.f_d * P_h, rel=1e-8)


def test_nominal_steady_state_close_to_table_4_3():
    """Table 4.3 / Table A.1 nominal point: T_F ~ 504 C, T_C2 ~ 291 C, m_C ~ 700 kg/s."""
    core = ReactorCore(CORE_DISSERTATION_A1)
    x0, u0 = core.steady_state()
    assert x0[4] == pytest.approx(291.1, abs=1.0)  # core outlet
    assert x0[2] == pytest.approx(504.2, abs=2.0)  # fuel
    assert core.flow(x0[3], x0[4], u0[1]) == pytest.approx(700.0, rel=0.03)
    assert abs(u0[0]) < 1e-3  # no external reactivity needed at nominal


def test_matlab_initial_condition_is_near_steady():
    """The 2016 script's initial conditions are (within its rounding) a steady state."""
    core = ReactorCore(CORE_MATLAB_2016)
    x = np.array(
        [
            160e6,
            0.007 / (20e-6 * 0.1) * 160e6,
            U.F_to_C(939.575),
            U.F_to_C(514.993),
            U.F_to_C(555.9861),
        ]
    )
    u = np.array([0.0, U.F_to_C(474.0), core.p.p_P0])
    r = core.rhs(0.0, x, u)
    assert abs(r[0]) / x[0] < 1e-6  # dP/P per second
    assert np.all(np.abs(r[2:]) < 1e-2)  # K/s


def test_power_derivative_sums_prompt_and_delayed(core):
    """dP/dt + dC/dt = rho P / Lambda: precursor bookkeeping conserves neutron production."""
    x0, u0 = core.steady_state()
    u = u0.copy()
    u[0] += 0.001
    r = core.rhs(0.0, x0, u)
    assert r[0] + r[1] == pytest.approx(core.reactivity(x0, u) * x0[0] / core.p.Lambda, rel=1e-9)


def test_feedback_signs(core):
    x0, u0 = core.steady_state()
    x = x0.copy()
    x[2] += 10.0  # hotter fuel
    assert core.reactivity(x, u0) < core.reactivity(x0, u0)
    x = x0.copy()
    x[3] += 5.0
    x[4] += 5.0  # hotter coolant
    assert core.reactivity(x, u0) < core.reactivity(x0, u0)
    u = u0.copy()
    u[2] += 1e5  # higher pressure: positive alpha_P
    assert core.reactivity(x0, u) > core.reactivity(x0, u0)


def test_pressure_reactivity_magnitude(core):
    """alpha_P = 0.6e-6 /psi (Complete_Model_Code_3.m: alphap*(pP - 1799.88), pP in psia).

    +20 psi inserts 20 * 0.6e-6 = 1.2e-5 absolute = 0.17143 cents at beta = 0.007. Pins the
    magnitude and the unit conversion of the pressure coefficient in both presets;
    test_feedback_signs pins only its sign (review 2026-08-25, R1/R8: CORE_MATLAB_2016 carried
    a spurious degF->K factor of 1.8 on this per-psi coefficient and no test noticed).
    """
    x0, u0 = core.steady_state()
    u = u0.copy()
    u[2] += 20.0 * 6894.757  # +20 psi, in Pa
    d_rho = core.reactivity(x0, u) - core.reactivity(x0, u0)
    assert d_rho == pytest.approx(20.0 * 0.6e-6, rel=1e-6)
    assert d_rho / 0.007 * 100.0 == pytest.approx(0.171428571, rel=1e-6)  # cents
    assert CORE_MATLAB_2016.alpha_P == CORE_DISSERTATION_A1.alpha_P


def test_natural_circulation_flow_law(core):
    x0, u0 = core.steady_state()
    m0 = core.flow(x0[3], x0[4], u0[1])
    assert m0 > 0
    # flow ~ sqrt(dT): quadrupling the driving dT doubles the flow
    T_Ci = u0[1]
    dT = (x0[3] if core.p.buoyancy_dT == "TC1" else x0[4]) - T_Ci
    T1 = T2 = T_Ci + 4 * dT
    assert core.flow(T1, T2, T_Ci) == pytest.approx(2 * m0, rel=1e-12)
    # no reverse flow
    assert core.flow(T_Ci - 1.0, T_Ci - 1.0, T_Ci) == 0.0


def test_buoyancy_switch_changes_flow():
    a = ReactorCore(CORE_DISSERTATION_A1.with_(buoyancy_dT="TC1"))
    b = ReactorCore(CORE_DISSERTATION_A1.with_(buoyancy_dT="TC2"))
    assert a.flow(270.0, 290.0, 245.0) < b.flow(270.0, 290.0, 245.0)


@pytest.mark.parametrize("cp", [CORE_MATLAB_2016, CORE_PLANT_2016, CORE_DISSERTATION_A1])
def test_buoyancy_head_const_beta_is_the_default_and_a_no_op(cp):
    """Step 5e (D40): every 2016 preset carries buoyancy_head="const_beta" and the explicit
    setting is bit-identical (flow, rhs, steady state); the head is rho_C beta_t (T_C1 -
    T_Ci) with rho_C per rho_C_live; "live_rho" changes the flow; an unknown value raises."""
    assert cp.buoyancy_head == "const_beta"
    a, b = ReactorCore(cp), ReactorCore(cp.with_(buoyancy_head="const_beta"))
    x0, u0 = a.steady_state()
    x1, u1 = b.steady_state()
    assert np.array_equal(x0, x1) and np.array_equal(u0, u1)
    assert a.flow(x0[3], x0[4], u0[1], u0[2]) == b.flow(x0[3], x0[4], u0[1], u0[2])
    assert np.array_equal(a.rhs(0.0, x0, u0), b.rhs(0.0, x0, u0))
    pp = u0[2] if cp.p_props is None else cp.p_props
    rho_C = props.rho_pT(pp, x0[3]) if cp.rho_C_live else cp.rho_C
    assert a.head(x0[3], x0[4], u0[1], u0[2]) == pytest.approx(
        rho_C * cp.beta_t * (x0[3] - u0[1]), rel=1e-12
    )
    c = ReactorCore(cp.with_(buoyancy_head="live_rho"))
    assert c.flow(x0[3], x0[4], u0[1], u0[2]) != a.flow(x0[3], x0[4], u0[1], u0[2])
    with pytest.raises(ValueError, match="buoyancy_head"):
        ReactorCore(cp.with_(buoyancy_head="boussinesq")).flow(x0[3], x0[4], u0[1], u0[2])


def test_buoyancy_head_live_rho_is_the_iapws_density_difference():
    """Under "live_rho" the driving term is rho(p, T_Ci) - rho(p, T_hot) at the property
    pressure, clipped at zero, and the flow follows the Reynolds closure from it; the
    level dependence has the physical sign (the same rise, a colder loop, less head)."""
    cp = CORE_DISSERTATION_A1.with_(buoyancy_head="live_rho", buoyancy_dT="TC2", p_props=None)
    core = ReactorCore(cp)
    p_P = 12.7e6
    drho = props.rho_pT(p_P, 250.0) - props.rho_pT(p_P, 300.0)
    assert core.head(275.0, 300.0, 250.0, p_P) == pytest.approx(drho, rel=1e-12)
    assert core.flow(275.0, 300.0, 250.0, p_P) == pytest.approx(
        np.sqrt(2.0 * cp.g * cp.dL * drho / cp.R_p), rel=1e-12
    )
    assert core.head(275.0, 300.0, 250.0, p_P) > core.head(275.0, 290.0, 250.0, p_P)
    assert core.flow(240.0, 240.0, 250.0, p_P) == 0.0  # no reverse flow
    assert core.head(265.0, 290.0, 240.0, p_P) < core.head(275.0, 300.0, 250.0, p_P)
    # the constant form answers the same shift the other way (D40)
    k = ReactorCore(cp.with_(buoyancy_head="const_beta", rho_C_live=True))
    assert k.head(265.0, 290.0, 240.0, p_P) > k.head(275.0, 300.0, 250.0, p_P)


def test_euler_holds_steady_state(core):
    x0, u0 = core.steady_state()
    t, X = core.simulate_euler(x0, lambda t: u0, 2.0, dt=0.005)
    assert X.shape == (401, core.nx)
    assert np.allclose(X[-1], x0, rtol=1e-9)


def test_one_cent_step_prompt_jump():
    """+1 cent at t=0: prompt jump to P0 beta/(beta - rho) = 161.6 MW, then feedback pulls down."""
    core = ReactorCore(CORE_MATLAB_2016)
    x0, u0 = core.steady_state()
    rho = 0.01 * core.p.beta
    t, X = core.simulate(x0, lambda t: (u0[0] + rho, u0[1], u0[2]), 30.0, dt_out=0.01)
    P = X[:, 0] / 1e6
    jump = 160.0 * core.p.beta / (core.p.beta - rho)
    assert P.max() == pytest.approx(jump, abs=0.2)
    assert P[-1] < P.max()  # negative temperature feedback
    assert P[-1] > 160.0  # but still above nominal after 30 s
    assert np.all(np.isfinite(X))
