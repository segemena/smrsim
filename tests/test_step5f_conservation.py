"""Step 5f (2026-11-05; docs/proposals/step5f-codex-review-response.md, the Codex audit's
F01-F04, F06, F10, F11): conservation and consistency checks that the audit showed the suite
did not have. Each is falsifiable on the pre-5f code, as stated in its docstring.

T1  the surge coefficient vector is the gradient of the declared primary inventory (D42)
T2  along a transient the pressurizer's mass change equals the primary inventory's (D42)
T3  the non-equilibrium pressurizer's first law has no pressure-dependent residual (D43)
T4  the tau_c -> 0 heater-step gap to the equilibrium form is 0.8 % (D43; a labelled pin)
T5  the SG sees the plant's pressurizer pressure, and the steady state closes off-nominal (D44)
T6  the SG mass-matrix row 4 is the gradient of the secondary inventory on p_S (D45)
T7  the turbine's exit quality belongs to the exit state (D46)
T8  ReactorCore.simulate / Pressurizer.simulate raise on a failed solve (F11)
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from smrsim import (
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_US460,
    Plant,
    Pressurizer,
    ReactorCore,
    props,
)
from smrsim import core as core_module
from smrsim import pressurizer as pressurizer_module

PLANTS = [
    pytest.param(PLANT_DISSERTATION, id="2016"),
    pytest.param(PLANT_DCA2020, id="DCA2020"),
    pytest.param(PLANT_US460, id="US460"),
]
LATER = [pytest.param(PLANT_DCA2020, id="DCA2020"), pytest.param(PLANT_US460, id="US460")]
T_LUMPS = (3, 4, 5, 6, 14, 15, 16)  # T_C1, T_C2, T_HL, T_DR, T_P1, T_P2, T_P3


def primary_inventory(pl, x, p_fixed):
    """sum rho(p, T_i) V_i(L1, L2) of the seven primary lumps at a FIXED pressure (the surge
    law neglects the compressibility part, surge_dp_term=False, as the paper states)."""
    P = pl.p
    L1, L2 = x[7], x[8]
    L3 = P.sg.L - L1 - L2
    lumps = (
        (3, 0.5 * P.V_C),
        (4, 0.5 * P.V_C),
        (5, P.V_HL),
        (14, P.V_SG * L1 / P.sg.L),
        (15, P.V_SG * L2 / P.sg.L),
        (16, P.V_SG * L3 / P.sg.L),
        (6, P.V_DR),
    )
    return sum(props.rho_pT(p_fixed, x[i]) * V for i, V in lumps)


def _grad(fun, x, idx, h):
    g = np.zeros(len(idx))
    for k, i in enumerate(idx):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[k] = (fun(xp) - fun(xm)) / (2 * h)
    return g


# ------------------------------------------------------------------------------ T1 (D42)
@pytest.mark.parametrize("pp", PLANTS)
def test_surge_vector_is_minus_the_inventory_gradient(pp):
    """c = -grad_x M_P on the seven temperatures AND the two SG lengths, at rest and at a
    perturbed state (T_HL + 1 K). Pre-5f: c[7] = c[8] = 0 against -dM_P/dL of order
    -60 .. -80 kg/m (the audit's F03)."""
    x0, u0, pl = Plant(pp).steady_state()
    p0 = x0[17]
    for x in (x0, x0 + np.eye(pl.nx)[5]):
        c = pl.surge_coefficients(x)
        gT = _grad(lambda y: primary_inventory(pl, y, p0), x, T_LUMPS, 1e-3)
        gL = _grad(lambda y: primary_inventory(pl, y, p0), x, (7, 8), 1e-4)
        assert c[list(T_LUMPS)] == pytest.approx(-gT, rel=1e-3)
        assert c[[7, 8]] == pytest.approx(-gL, rel=1e-8)
        assert np.all(c[[7, 8]] < -10.0)  # kg/m: the term is not a rounding correction
        others = np.delete(np.arange(pl.nx), [*T_LUMPS, 7, 8])
        assert np.all(c[others] == 0.0)


def test_boundary_term_switch_off_reproduces_the_thermal_sum():
    """The switch: False leaves exactly the pre-5f vector (the thermal sum alone)."""
    x0, u0, pl = Plant(PLANT_DCA2020).steady_state()
    c_on = pl.surge_coefficients(x0)
    c_off = Plant(pl.p.with_(surge_boundary_term=False)).surge_coefficients(x0)
    assert c_off[7] == c_off[8] == 0.0
    assert np.array_equal(np.delete(c_on, [7, 8]), np.delete(c_off, [7, 8]))


# ------------------------------------------------------------------------------ T2 (D42)
@pytest.mark.parametrize("pp", LATER)
def test_pressurizer_mass_change_equals_the_primary_inventory_change(pp):
    """Over the first 30 s of the paper's valve step (C_L +5 %: fast boundary motion AND a
    large net outsurge) the pressurizer loses what the primary lumps gain, at the surge
    law's own fixed pressure: |Delta(m_l + m_v) + Delta M_P| below 0.05 kg against the
    tens of kg exchanged. Pre-5f the two differ by kilograms (the relabelled surge)."""
    x0, u0, pl = Plant(pp).steady_state()
    u = np.array(u0, float)
    u[2] *= 1.05
    # the plant's own helper: a run that STARTS at the input step takes first_step = 1e-3 s
    # (BDF's default first-step guess can land the SG solve in the two-phase corner)
    _, X = pl.simulate(
        x0,
        lambda t: u,
        t_end=30.0,
        dt_out=30.0,
        rtol=1e-9,
        atol=pl.default_atol() * 1e-2,
        first_step=1e-3,
    )
    x1 = X[-1]
    d_pzr = (x1[18] + x1[19]) - (x0[18] + x0[19])
    d_prim = primary_inventory(pl, x1, x0[17]) - primary_inventory(pl, x0, x0[17])
    assert abs(d_pzr) > 5.0  # kg: a real exchange took place
    assert d_pzr + d_prim == pytest.approx(0.0, abs=0.05)


# ------------------------------------------------------------------------------ T3 (D43)
def _closed_vessel_dE(pz, dp):
    """dE/dt of the closed adiabatic vessel (liquid 10 kJ/kg subcooled, vapour at the gas-law
    mass) by central differences along the rhs, E = m_l h_l - p V_l + m_v u_v with the
    IAPWS-anchored vapour energy u_v = u_g(p0) + c_v (T_v - T_sat0)."""
    x, u = pz.steady_state(p_P=pz.p.p0 + dp)
    x[4] -= 1e4
    v = pz.liquid_volume_closure(x[0], x[4])[0]
    x[2] = x[0] * (pz.p.V_T - x[1] * v) / (pz.R * (x[3] + 273.15))
    d = pz.rhs(0.0, x, u)
    u_g0 = pz.h_g0 - pz.R * pz.T_sat0

    def energy(y):
        vv = pz.liquid_volume_closure(y[0], y[4])[0]
        return y[1] * y[4] - y[0] * y[1] * vv + y[2] * (u_g0 + pz.c_v * (y[3] + 273.15 - pz.T_sat0))

    eps = 1e-4
    return (energy(x + eps * d) - energy(x - eps * d)) / (2 * eps)


@pytest.mark.parametrize("pp", LATER)
def test_first_law_residual_has_no_pressure_dependence(pp):
    """The common datum (h_g(p) transferred in both balances): dE/dt at p0 +- 0.2 MPa equals
    dE/dt at p0 to 0.3 kW. What remains at every pressure (1.7 / 2.3 kW) is the volume
    closure's linearisation term. Pre-5f: -10 kW at +0.2 MPa, +13 kW at -0.2 MPa (F01)."""
    pz = Pressurizer(pp.pressurizer)
    e0 = _closed_vessel_dE(pz, 0.0)
    assert abs(e0) < 3e3  # W: the closure's own term, stated in the paper
    for dp in (2e5, -2e5):
        assert _closed_vessel_dE(pz, dp) == pytest.approx(e0, abs=300.0)


# ------------------------------------------------------------------------------ T4 (D43)
@pytest.mark.parametrize(
    ("pp", "gap_pct"),
    [pytest.param(PLANT_DCA2020, 0.80, id="DCA2020"), pytest.param(PLANT_US460, 0.83, id="US460")],
)
def test_tau_to_zero_heater_gap_to_the_equilibrium_form(pp, gap_pct):
    """Change detector (labelled): the 100-kW heater for 60 s raises the pressure 0.80 /
    0.83 % more at tau_c = 1e-3 s than in the equilibrium form, because the limit keeps the
    vapour's energy balance (the heat that warms the vapour along the saturation line) and
    the equilibrium form does not. The paper states the limit as approximate (D43)."""
    out = {}
    for vapor, tau in (("equilibrium", 30.0), ("nonequilibrium", 1e-3)):
        m = Pressurizer(pp.pressurizer.with_(vapor=vapor, tau_c=tau))
        x0, u0 = m.steady_state()
        u0[0] = 1e5
        sol = solve_ivp(
            lambda t, y, m=m, u0=u0: m.rhs(t, y, u0),
            (0.0, 60.0),
            x0,
            method="Radau",
            rtol=1e-9,
            atol=1e-7,
            t_eval=[60.0],
        )
        assert sol.success
        out[vapor] = sol.y[0, -1] - x0[0]
    gap = 100.0 * (out["nonequilibrium"] / out["equilibrium"] - 1.0)
    assert gap == pytest.approx(gap_pct, abs=0.02)


# ------------------------------------------------------------------------------ T5 (D44)
@pytest.mark.parametrize("pp", LATER)
def test_sg_sees_the_pressurizer_pressure(pp):
    """The plant forwards x[17] to the SG, whose primary properties move with it; a steady
    state requested 0.3 MPa off the nominal pressure is an equilibrium of the plant that
    evaluates it (rhs = 0) and closes its energy balance. Pre-5f the SG read its preset's
    p_P and `evaluate` had no pressure argument (F04)."""
    p_hi = pp.pressurizer.p0 + 3e5
    x0, u0, pl = Plant(pp).steady_state(p_P=p_hi)
    assert x0[17] == pytest.approx(p_hi)
    e = pl.evaluate(x0, u0)
    assert e.q_sg.p_P == pytest.approx(p_hi)
    q_nom = pl.sg.evaluate(x0[pl.I_SG], e.u_sg)  # the preset's nominal pressure
    assert q_nom.p_P == pytest.approx(pp.sg.p_P) and q_nom.p_P != pytest.approx(p_hi)
    assert np.any(np.abs(np.asarray(e.q_sg.rhocp_P) - np.asarray(q_nom.rhocp_P)) > 1.0)
    r = pl.rhs(0.0, x0, u0)
    assert np.all(np.abs(r) <= 1e-8 * np.maximum(np.abs(x0), 1.0))
    out = pl.outputs(x0, u0)
    assert out["Q_SG"] == pytest.approx(x0[0], rel=1e-9)
    # a fresh SG rhs at the shifted pressure differs from the nominal one (the dependence
    # the audit measured: +11 / +1.6 Pa/s on dp_S/dt per +0.2 MPa)
    xs, us = x0[pl.I_SG], e.u_sg
    d_hi = pl.sg.rhs(0.0, xs, us, p_P=p_hi)
    d_nom = pl.sg.rhs(0.0, xs, us)
    assert abs(d_hi[2] - d_nom[2]) > 0.5  # Pa/s on dp_S/dt


# ------------------------------------------------------------------------------ T6 (D45)
@pytest.mark.parametrize("pp", PLANTS)
def test_sg_mass_row_is_the_inventory_gradient_on_pressure(pp):
    """d_{4,3} = dM_S/dp_S (the secondary inventory's gradient at fixed inputs) to 1e-10
    kg/Pa: the h_f, h_g AND h_i(p_S) chains are in it. Pre-5f the h_i chain was missing
    (4.5e-8 / 6.4e-8 kg/Pa, the audit's F06 remark)."""
    x0, u0, pl = Plant(pp).steady_state()
    sg, xs, us = pl.sg, x0[pl.I_SG], pl.evaluate(x0, u0).u_sg
    if sg.p.D_mode == "matlab_ind":
        pytest.skip("the 2016 code path has no live D")
    q = sg.evaluate(xs, us)
    D = sg.mass_matrix(xs, us, q)

    def M_S(x):
        qq = sg.evaluate(x, us, check=False)
        mix = qq.gamma * qq.sat.rhog + (1 - qq.gamma) * qq.sat.rhof
        return sg.p.A_S * (qq.rho1 * qq.L1 + mix * qq.L2 + qq.rho3 * qq.L3)

    g = _grad(M_S, xs, (0, 1, 2, 3), 1e-4)  # L1, L2 at 1e-4 m ...
    g[2:] = _grad(M_S, xs, (2, 3), 10.0)  # ... p_S, h_o at 10 Pa / 10 J/kg
    assert D[3, :2] == pytest.approx(g[:2], rel=1e-9)
    assert D[3, 2] == pytest.approx(g[2], abs=1e-10)
    assert D[3, 3] == pytest.approx(g[3], rel=1e-6)


# ------------------------------------------------------------------------------ T7 (D46)
@pytest.mark.parametrize("pp", LATER)
def test_turbine_exit_quality_belongs_to_the_exit_state(pp):
    """h_f(p_c) + x_c h_fg(p_c) = h_c, and x_cs is the isentropic state's quality. Pre-5f the
    returned quality was the isentropic one beside the efficiency-adjusted enthalpy (F10)."""
    x0, u0, pl = Plant(pp).steady_state()
    out = pl.outputs(x0, u0)
    h_f, h_g = props.sat_liquid(pl.p.p_c)[1], props.sat_vapor(pl.p.p_c)[1]
    assert h_f + out["x_c"] * (h_g - h_f) == pytest.approx(out["h_c"], rel=1e-12)
    s_o = props.s_ph(x0[9], x0[10])
    assert out["x_cs"] == pytest.approx(props.h_ps(pl.p.p_c, s_o)[1], rel=1e-12)
    assert out["x_c"] > out["x_cs"]


# ------------------------------------------------------------------------------ T8 (F11)
class _Failed:
    success = False
    message = "injected failure"
    t = np.array([0.0, 0.5])
    y = np.zeros((29, 2))


@pytest.mark.parametrize(
    ("module", "make"),
    [
        pytest.param(core_module, lambda: ReactorCore(PLANT_DCA2020.core), id="ReactorCore"),
        pytest.param(
            pressurizer_module, lambda: Pressurizer(PLANT_DCA2020.pressurizer), id="Pressurizer"
        ),
    ],
)
def test_simulate_raises_on_a_failed_solve(monkeypatch, module, make):
    """The two component helpers that returned a truncated trajectory on `sol.success ==
    False` now raise with the component, the solver message and the time reached, as the
    SG, xenon and plant paths do."""
    monkeypatch.setattr(module, "solve_ivp", lambda *a, **k: _Failed())
    m = make()
    x0, u0 = m.steady_state()
    with pytest.raises(RuntimeError, match="injected failure") as exc:
        m.simulate(x0, lambda t: u0, t_end=1.0)
    assert type(m).__name__ in str(exc.value) and "0.5" in str(exc.value)
