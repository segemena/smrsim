"""smrsim.steam_generator: interface, D structure, steady state, closures, conservation."""

import numpy as np
import pytest

from smrsim import SG_DISSERTATION_B1, SG_MATLAB_2016, SGDomainError, SteamGenerator, props
from smrsim.steam_generator import _IND_2016, mean_void_fraction, ua_effective, valve_flow


@pytest.fixture(scope="module")
def sg_b1():
    return SteamGenerator(SG_DISSERTATION_B1)


@pytest.fixture(scope="module")
def ss_b1(sg_b1):
    return sg_b1.steady_state()


def test_interface(sg_b1, ss_b1):
    assert sg_b1.nx == len(sg_b1.state_names) == 10
    assert sg_b1.nu == len(sg_b1.input_names) == 5
    x0, u0 = ss_b1
    assert x0.shape == (10,) and u0.shape == (5,)
    assert sg_b1.rhs(0.0, x0, u0).shape == (10,)
    assert sg_b1.mass_matrix(x0, u0).shape == (10, 10)
    assert sg_b1.forcing(x0, u0).shape == (10,)


def test_geometry_matches_table_b1():
    p = SG_DISSERTATION_B1
    assert p.N * np.pi * p.d_o * p.L == pytest.approx(1123.0, rel=1e-3)  # A_pht
    assert p.N * np.pi * p.d_i * p.L == pytest.approx(1004.5, rel=1e-3)  # A_sht
    assert p.C_L * 3.1e6 == pytest.approx(71.25, rel=1e-3)  # valve at nominal
    assert valve_flow(3.1e6, p.C_L) == pytest.approx(71.25, rel=1e-3)


def test_void_fraction_reproduces_2016_constant():
    p = 450.0 * 6894.757
    rhof = 1 / props.sat_liquid(p)[0]
    rhog = 1 / props.sat_vapor(p)[0]
    assert mean_void_fraction(rhof, rhog) == pytest.approx(0.8586, abs=2e-3)
    assert 0.9 < mean_void_fraction(rhof, rhog, slip_exponent=0.0) < 0.96  # no slip


def test_ua_effective_limits():
    # no wall resistance -> N pi d H; huge H -> 2/R_wall
    d_o, d_i, N, k = 1.6e-2, 1.42e-2, 1012, 16.9
    assert ua_effective(1e3, d_i, 1e12, d_o, d_i, N) == pytest.approx(
        N * np.pi * d_i * 1e3, rel=1e-6
    )
    R = np.log(d_o / d_i) / (2 * np.pi * k * N)
    assert ua_effective(1e15, d_o, k, d_o, d_i, N) == pytest.approx(2 / R, rel=1e-6)


def test_steady_state_has_zero_rhs(sg_b1, ss_b1):
    x0, u0 = ss_b1
    f = sg_b1.forcing(x0, u0)
    Q = u0[0] * 2e6
    assert np.max(np.abs(f) / Q) < 1e-9
    dx = sg_b1.rhs(0.0, x0, u0)
    assert (
        abs(dx[0]) < 1e-9
        and abs(dx[1]) < 1e-9
        and abs(dx[2]) < 1e-3
        and np.all(np.abs(dx[4:]) < 1e-8)
    )


def test_nominal_steady_state_close_to_table_4_3(sg_b1, ss_b1):
    """Physical agreement with the dissertation (Table 4.3 / Fig. 4.13) at Table 4.3 inputs
    with the 2016 constant conductances. Deliberately LOOSE windows: this is the claim that
    the model reproduces the documented operating point, not a change detector (see below)."""
    x0, u0 = ss_b1
    out = sg_b1.outputs(x0, u0)
    assert x0[0] == pytest.approx(2.90, abs=0.15)
    assert x0[1] == pytest.approx(17.60, abs=0.6)
    assert out["L3"] == pytest.approx(1.75, abs=0.5)
    assert out["T_So"] == pytest.approx(264.0, abs=5.0)
    assert out["T_Po"] == pytest.approx(246.0, abs=1.0)
    assert out["Q_total"] == pytest.approx(160e6, rel=0.02)


# Nominal steady state of the live-D SG_DISSERTATION_B1 model as produced on 2026-08-25
# (commit 2dc24d3, steady_state() root tolerance 1e-10). Self-generated CHANGE DETECTORS, not
# validation data. Windows 0.3 % / 0.05 K: a +9.6 % error in the superheated-region
# conductance UA_i[2] moves L3 by 2.1 % and T_So by 1.4 K, which the Table 4.3 windows above
# (+-29 % on L3) let through (review 2026-08-25, R6).
NOMINAL_B1 = dict(
    L1=2.919683,
    L2=17.618387,
    L3=1.711931,
    h_o=2896541.4,
    T_So=265.0227,
    T_Po=246.0371,
    Q=161.5521e6,
)


def test_nominal_steady_state_change_detector(sg_b1, ss_b1):
    x0, u0 = ss_b1
    out = sg_b1.outputs(x0, u0)
    assert x0[0] == pytest.approx(NOMINAL_B1["L1"], rel=3e-3)
    assert x0[1] == pytest.approx(NOMINAL_B1["L2"], rel=3e-3)
    assert out["L3"] == pytest.approx(NOMINAL_B1["L3"], rel=3e-3)
    assert x0[3] == pytest.approx(NOMINAL_B1["h_o"], rel=3e-4)
    assert out["T_So"] == pytest.approx(NOMINAL_B1["T_So"], abs=0.05)
    assert out["T_Po"] == pytest.approx(NOMINAL_B1["T_Po"], abs=0.05)
    assert out["Q_total"] == pytest.approx(NOMINAL_B1["Q"], rel=3e-4)


def test_superheat_conductance_sensitivity(sg_b1, ss_b1):
    """+10 % on the superheated-region conductance shortens L3 by 1-5 % and raises T_So:
    the live model responds to its calibration by more than the change detector's window."""
    x0, u0 = ss_b1
    p = sg_b1.p
    sg = SteamGenerator(p.with_(UA_i=(p.UA_i[0], p.UA_i[1], 1.1 * p.UA_i[2])))
    x1, u1 = sg.steady_state(x_guess=x0)
    L3_0, L3_1 = p.L - x0[0] - x0[1], p.L - x1[0] - x1[1]
    assert 0.01 < (L3_0 - L3_1) / L3_0 < 0.05
    assert sg.outputs(x1, u1)["T_So"] > sg_b1.outputs(x0, u0)["T_So"] + 0.5


def test_mass_matrix_structure(sg_b1, ss_b1):
    x0, u0 = ss_b1
    D = sg_b1.mass_matrix(x0, u0)
    # block lower-triangular: secondary rows do not depend on metal/primary derivatives
    assert np.all(D[:4, 4:] == 0.0)
    # metal/primary rows: diagonal plus dL1, dL2 couplings only
    for r in range(4, 10):
        cols = np.nonzero(D[r])[0]
        assert set(cols) <= {0, 1, r}
    assert D[0, 1] == 0.0 and D[0, 3] == 0.0  # subcooled row: no L2, h_o terms
    assert D[5, 0] == 0.0 and D[8, 0] == 0.0  # table32: two-phase rows have no L-dot terms
    Dn = D / np.abs(D).max(axis=1, keepdims=True)
    assert np.linalg.cond(Dn / np.abs(Dn).max(axis=0, keepdims=True)) < 1e4
    # positive lump capacities
    assert np.all(np.diag(D)[4:] > 0)


def test_mass_matrix_reproduces_2016_inverse_block():
    """D(x0) built from Table 3.2 with the 2016 closures, inverted, vs the literal `ind`
    4x4 block (printed to 2-5 significant figures in the code). Same order of magnitude
    and sign for every entry; the diagonal-dominant ones agree to a few percent."""
    from smrsim import units as U

    sg = SteamGenerator(SG_MATLAB_2016.with_(D_mode="live", gamma_const=0.8586))
    x0, u0 = sg.steady_state()
    D = sg.mass_matrix(x0, u0)
    Dinv = np.linalg.inv(D)[:4, :4]
    # convert to the code's units: rows ft, ft, psia, Btu/lb ; cols Btu/s x3, lb/s
    cx = np.array([1 / U.FT_TO_M, 1 / U.FT_TO_M, 1 / U.PSI_TO_PA, 1 / U.BTU_LB_TO_J_KG])
    cr = np.array([U.BTU_TO_J, U.BTU_TO_J, U.BTU_TO_J, U.LB_TO_KG])
    Dinv_us = Dinv * cx[:, None] * cr[None, :]
    ref = _IND_2016[:4, :4]
    ratio = Dinv_us / ref
    assert np.all(np.sign(Dinv_us) == np.sign(ref))
    assert np.all((ratio > 0.5) & (ratio < 2.0)), ratio
    # the well-resolved entries (4+ significant figures in the code)
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0)):
        assert ratio[i, j] == pytest.approx(1.0, abs=0.2), (i, j, ratio[i, j])


def test_secondary_inventory_bookkeeping(ss_b1):
    """d/dt(secondary mass) computed from the states equals m_Si - m_So (row 4 of D f) when
    d(gamma)/dp is kept; Table 3.2 neglects it, which costs ~3 % of the mass balance here."""
    x0, u0 = ss_b1
    for dm in (1.0, -0.7):
        u = u0.copy()
        u[0] += dm
        for vdp, tol in ((True, 1e-3), (False, 0.05)):
            sg = SteamGenerator(SG_DISSERTATION_B1.with_(void_dp_term=vdp))
            dx = sg.rhs(0.0, x0, u)
            eps = 1e-6
            inv = sg.outputs(x0, u)["m_S_inventory"]
            inv2 = sg.outputs(x0 + eps * dx, u)["m_S_inventory"]
            assert (inv2 - inv) / eps == pytest.approx(dm, rel=tol)


def test_physical_directions(sg_b1, ss_b1):
    """Immediate response directions (dissertation Sec. 4.2): hotter primary or more primary
    flow -> more steam, pressure rises; more steam drawn -> pressure falls."""
    x0, u0 = ss_b1
    dx_Tpi = sg_b1.rhs(0.0, x0, u0 + np.array([0, 0, 0, 2.9, 0]))
    dx_mP = sg_b1.rhs(0.0, x0, u0 + np.array([0, 0, 0, 0, 7.0]))
    dx_valve = sg_b1.rhs(0.0, x0, u0 * np.array([1.01, 1.01, 1, 1, 1]))
    assert dx_Tpi[9] > 0  # T_P3 heats first (counterflow)
    assert dx_mP[9] > 0
    assert dx_valve[2] < 0  # pressure drops when more steam is drawn


def test_frozen_and_live_agree_at_freeze_point(ss_b1):
    x0, u0 = ss_b1
    live = SteamGenerator(SG_DISSERTATION_B1)
    frozen = SteamGenerator(SG_DISSERTATION_B1.with_(D_mode="frozen"))
    x = x0.copy()
    x[9] += 1.0
    x[2] += 2e4
    frozen.freeze_D(x, u0)
    a, b = live.rhs(0.0, x, u0), frozen.rhs(0.0, x, u0)
    assert np.allclose(a, b, rtol=1e-10, atol=0.0)
    assert np.max(np.abs(a[4:])) > 1e-3  # a genuinely perturbed point, not the steady state


def test_interface_weighted_option_runs(ss_b1):
    x0, u0 = ss_b1
    sg = SteamGenerator(SG_DISSERTATION_B1.with_(interface_T="weighted"))
    D = sg.mass_matrix(x0, u0)
    assert D[5, 0] != 0.0 and np.isfinite(np.linalg.solve(D, sg.forcing(x0, u0))).all()


def test_matlab_preset_state_and_inputs():
    sg = SteamGenerator(SG_MATLAB_2016)
    x0, u0 = sg.steady_state()
    assert x0[0] == pytest.approx(9.4989 * 0.3048)
    assert x0[2] == pytest.approx(450.1275 * 6894.757)
    assert u0[0] == pytest.approx(157.143 * 0.45359237)
    dx = sg.rhs(0.0, x0, u0)
    assert dx[3] == 0.0  # dho frozen
    assert np.all(np.isfinite(dx))


def test_domain_guard_names_the_degenerate_region(sg_b1, ss_b1):
    """L3 = 0 made D(x,u) exactly singular (LinAlgError) and L3 < 0 returned a finite, wrong
    dx (review R3). rhs, mass_matrix, forcing and outputs now raise SGDomainError naming the
    region below L_min; the nominal point is untouched; the 2016 code path is guarded too."""
    x0, u0 = ss_b1
    dx0 = sg_b1.rhs(0.0, x0, u0)
    for L3 in (0.0, -0.1, 0.5 * sg_b1.p.L_min):
        x = x0.copy()
        x[1] = sg_b1.p.L - x0[0] - L3
        for call in (sg_b1.rhs, sg_b1.mass_matrix, sg_b1.forcing, sg_b1.outputs):
            args = (0.0, x, u0) if call.__name__ == "rhs" else (x, u0)
            with pytest.raises(SGDomainError, match="L3"):
                call(*args)
    x = x0.copy()
    x[0] = -0.1
    with pytest.raises(SGDomainError, match="L1"):
        sg_b1.rhs(0.0, x, u0)
    x = x0.copy()
    x[1] = 0.0
    with pytest.raises(SGDomainError, match="L2"):
        sg_b1.rhs(0.0, x, u0)
    x = x0.copy()
    x[0] = np.nan
    with pytest.raises(SGDomainError):
        sg_b1.rhs(0.0, x, u0)
    assert np.array_equal(sg_b1.rhs(0.0, x0, u0), dx0)
    assert issubclass(SGDomainError, ValueError)
    sg16 = SteamGenerator(SG_MATLAB_2016)
    x16, u16 = sg16.steady_state()
    x = x16.copy()
    x[1] = sg16.p.L - x16[0]
    with pytest.raises(SGDomainError, match="L3"):
        sg16.rhs(0.0, x, u16)


def test_steady_state_root_iteration_may_cross_the_domain_boundary(sg_b1, ss_b1):
    """105 % steam demand has a three-region solution (L3 = 0.64 m) that hybr reaches by
    stepping through L3 < 0 from the nominal guess; the domain check applies to the converged
    state only, not to the iterates (C6 follow-up)."""
    x0, u0 = ss_b1
    x, u = sg_b1.steady_state(m_S=1.05 * sg_b1.p.m_S0, x_guess=x0)
    assert sg_b1.p.L - x[0] - x[1] == pytest.approx(0.641, abs=0.01)
    with pytest.raises((SGDomainError, ValueError)):
        sg_b1.steady_state(m_S=1.5 * sg_b1.p.m_S0, x_guess=x0)  # no solution: raises, no NaN


def test_short_transient_full_model(sg_b1, ss_b1):
    """+2.9 degC primary inlet step, 30 s BDF: finite, L3 grows, pressure rises (Sec. 4.2.1)."""
    x0, u0 = ss_b1
    u1 = u0 + np.array([0, 0, 0, 2.9, 0])
    t, X = sg_b1.simulate(x0, lambda t: u1, 30.0, dt_out=0.5)
    assert np.all(np.isfinite(X))
    L3 = sg_b1.p.L - X[:, 0] - X[:, 1]
    assert L3[-1] > L3[0]
    assert X[-1, 2] > x0[2]


def test_energy_balance_at_steady_state(sg_b1, ss_b1):
    """Primary heat = secondary enthalpy rise = sum of the three UA heat flows."""
    x0, u0 = ss_b1
    o = sg_b1.outputs(x0, u0)
    Q_sec = u0[1] * x0[3] - u0[0] * o["h_i"]
    q = sg_b1.evaluate(x0, u0)
    dT = (q.T_P12 - q.T_Po, q.T_P23 - q.T_P12, u0[3] - q.T_P23)
    Q_pri = sum(u0[4] * q.cp_P[k] * dT[k] for k in range(3))
    assert Q_sec == pytest.approx(o["Q_total"], rel=1e-9)
    assert Q_pri == pytest.approx(o["Q_total"], rel=1e-9)
    assert o["Q_total"] == pytest.approx(160.1e6, rel=0.02)  # Table 4.3: 160.1 MW


def test_jacobian_spectrum(sg_b1, ss_b1):
    """Isolated SG with fixed inputs: h_o integrated -> exactly one (near-)zero eigenvalue
    from the conserved secondary inventory (m_Si = m_So), all others stable."""
    x0, u0 = ss_b1
    J = sg_b1.jacobian(x0, u0)
    assert J.shape == (10, 10)
    ev = np.sort(np.linalg.eigvals(J).real)[::-1]
    assert abs(ev[0]) < 1e-6
    assert np.all(ev[1:] < -0.05)
    frozen = SteamGenerator(SG_DISSERTATION_B1.with_(freeze_ho=True))
    Jf = frozen.jacobian(x0, u0)
    keep = [k for k in range(10) if k != 3]
    assert np.all(np.linalg.eigvals(Jf[np.ix_(keep, keep)]).real < -0.05)


def test_inventory_conserved_in_transient(sg_b1, ss_b1):
    """Valve closed in with m_Si = m_So: the secondary inventory computed from the states
    stays constant through a +2.9 degC primary step (default void_dp_term=True)."""
    from smrsim.steam_generator import valve_feedback

    x0, u0 = ss_b1
    fb = valve_feedback(u0[1] / x0[2], u0[2], u0[3], u0[4], step_at=5.0, dT_Pi=2.9)
    t, X = sg_b1.simulate(x0, t_end=60.0, dt_out=5.0, feedback=fb)
    inv = [sg_b1.outputs(X[i], fb(t[i], X[i]))["m_S_inventory"] for i in range(len(t))]
    assert max(inv) - min(inv) < 0.02  # kg, of ~780 kg
