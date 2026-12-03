"""Step 6.1c (gate Q8, 2026-09-03; D36): the non-equilibrium pressurizer behind
`PressurizerParams.vapor`. Two extra states (T_v, h_l); the steam space is an ideal gas
compressed by the surge, the liquid carries its own energy, both relax to saturation with
one time constant tau_c [A, 30 s until the DCA Ch. 15.2 trace is digitised]. Tier 1: the
equilibrium path is untouched (a separate code path); at rest both forms agree; the
reference insurge of the pressurizer note (1 % of V_v0 over 1 s at the hot-leg enthalpy)
lands on the EQUILIBRIUM bound as tau_c -> 0 (the note's pin, +0.8 / +0.9 psi) and on the
ISENTROPIC bound gamma p dV / V_v as tau_c -> inf (the note's +23 / +25 psi, less the
liquid's own contraction), and between them with the [A] value, relaxing back; mass is
conserved; the plant appends the two states last and its M(x,u) x_dot = F(x,u) form still
holds. Tier 2: pins (labelled). Gate acceptance test 10 of docs/proposals/step6-controls.md."""

import numpy as np
import pytest

from smrsim import (
    PLANT_DCA2020,
    PLANT_US460,
    PRESSURIZER_DCA2020,
    PRESSURIZER_DISSERTATION_C1,
    PRESSURIZER_MATLAB_2016,
    PRESSURIZER_US460,
    Plant,
    Pressurizer,
    props,
)
from smrsim import units as U
from smrsim.design_points import DCA2020, US460

PSI = U.PSI_TO_PA
CASES = [
    pytest.param(PRESSURIZER_DCA2020, DCA2020, 0.78, id="DCA2020"),
    pytest.param(PRESSURIZER_US460, US460, 0.87, id="US460"),
]


def _insurge(pz, dp, tau_c, t_end=300.0):
    """The note's reference case on the preset at tau_c: (t, X, dm)."""
    model = Pressurizer(pz.with_(tau_c=tau_c))
    x0, _ = model.steady_state()
    dm = 0.01 * pz.V_v0 * props.rho_pT(pz.p0, dp.T_hot)

    def u(t):
        return np.array([0.0, dm if t < 1.0 else 0.0, 0.0, dp.T_hot, dp.T_cold])

    t, X = model.simulate(x0, u, t_end=t_end, dt_out=0.1)
    return t, X, dm, x0


# ------------------------------------------------------------------- tier 1: the switch
@pytest.mark.parametrize(
    "pz", [PRESSURIZER_DISSERTATION_C1, PRESSURIZER_MATLAB_2016], ids=["C1", "MATLAB"]
)
def test_equilibrium_path_is_the_legacy_three_state_model(pz):
    m = Pressurizer(pz)
    assert pz.vapor == "equilibrium" and not m.nonequilibrium
    assert m.nx == 3 and m.state_names == ("p_P", "m_l", "m_v")


def test_unknown_vapor_raises():
    with pytest.raises(ValueError, match="vapor"):
        Pressurizer(PRESSURIZER_DCA2020.with_(vapor="wet"))


@pytest.mark.parametrize(("pz", "dp", "pin_eq"), CASES)
def test_rest_state_is_saturated_and_shared_with_the_equilibrium_form(pz, dp, pin_eq):
    m = Pressurizer(pz)
    assert m.nonequilibrium and m.nx == 5 and m.state_names[3:] == ("T_v", "h_l")
    assert m.gamma == pytest.approx(1.232, abs=0.005)  # IAPWS w^2 rho / p at saturation
    x0, u0 = m.steady_state()
    eq = Pressurizer(pz.with_(vapor="equilibrium"))
    x_eq, _ = eq.steady_state()
    assert x0[:3] == pytest.approx(x_eq, rel=1e-12)
    assert x0[3] == pytest.approx(props.T_sat(pz.p0) - 273.15, abs=1e-9)
    assert x0[4] == pytest.approx(props.sat_liquid(pz.p0)[1], rel=1e-12)
    assert np.all(m.rhs(0.0, x0, u0) == 0.0)
    assert m.exchange(x0) == (0.0, 0.0)


@pytest.mark.parametrize(("pz", "dp", "pin_eq"), CASES)
def test_tau_to_zero_converges_and_approaches_the_equilibrium_bound(pz, dp, pin_eq):
    """tau_c -> 0 (D43 / step 5f Q3): the response CONVERGES -- tau_c = 1e-3 and 1e-4 s agree
    to 5e-4 psi once relaxed (60 s) and to 0.01 psi at the 1-s peak, where the lag of the
    condensation behind the compression is first order in tau_c (0.003 psi between the two)
    -- and APPROACHES the equilibrium form's +0.8 / +0.9 psi pin to 0.03 psi, not exactly:
    the limit keeps the vapour's energy balance, which the equilibrium form does not carry
    (the 0.8 % heater-step gap is pinned in test_step5f_conservation.py)."""
    t, X, dm, x0 = _insurge(pz, dp, 1e-3, t_end=60.0)
    _, X4, _, _ = _insurge(pz, dp, 1e-4, t_end=60.0)
    d = (X[:, 0] - pz.p0) / PSI
    d4 = (X4[:, 0] - pz.p0) / PSI
    assert d[10] == pytest.approx(d4[10], abs=0.01)
    assert d[-1] == pytest.approx(d4[-1], abs=5e-4)
    assert d[10] == pytest.approx(pin_eq, abs=0.03)
    assert d[-1] == pytest.approx(d[10], abs=0.03)
    assert abs(X[10, 3] + 273.15 - props.T_sat(X[10, 0])) < 1e-3  # vapour at saturation
    assert X[-1, 1] + X[-1, 2] == pytest.approx(x0[1] + x0[2] + dm, rel=1e-6)


@pytest.mark.parametrize(("pz", "dp", "pin_eq"), CASES)
def test_tau_to_infinity_is_the_isentropic_bound(pz, dp, pin_eq):
    """tau_c = 1e9 s: nothing condenses; the rise is gamma p dV / V_v (the note's 23 / 25
    psi) less the contraction of the liquid cooled by the subcooled insurge (~7 %), and it
    holds (no relaxation); the vapour stays superheated, the liquid subcooled."""
    t, X, dm, x0 = _insurge(pz, dp, 1e9, t_end=60.0)
    m = Pressurizer(pz)
    d = (X[:, 0] - pz.p0) / PSI
    dV = dm / props.rho_pT(pz.p0, dp.T_hot)
    bound = m.gamma * pz.p0 * dV / pz.V_v0 / PSI
    assert 0.88 * bound < d[10] < bound
    assert d[-1] == pytest.approx(d[10], abs=0.05)
    assert X[10, 3] + 273.15 - props.T_sat(X[10, 0]) > 0.3  # K of superheat
    assert X[10, 4] < props.sat_liquid(X[10, 0])[1]  # subcooled liquid
    assert abs(X[-1, 2] - x0[2]) < 1e-4  # no phase change to speak of (tau_c = 1e9 s)


@pytest.mark.parametrize(("pz", "dp", "pin_eq"), CASES)
def test_default_tau_sits_between_the_bounds_and_relaxes(pz, dp, pin_eq):
    """The shipped tau_c = 30 s [A]: the 1-s peak is 80-92 % of gamma p dV / V_v, the
    pressure relaxes to within 0.1 psi of the equilibrium value by 60 s (the condensation
    onto the subcooled liquid, m_l (h_f - h_l) / (h_fg tau_c), is fast for a large liquid
    mass), and the vapour superheat decays with tau_c."""
    assert pz.tau_c == 30.0
    t, X, dm, x0 = _insurge(pz, dp, pz.tau_c)
    m = Pressurizer(pz)
    d = (X[:, 0] - pz.p0) / PSI
    dV = dm / props.rho_pT(pz.p0, dp.T_hot)
    bound = m.gamma * pz.p0 * dV / pz.V_v0 / PSI
    assert pin_eq < d[10] < bound
    assert 0.80 * bound < d[10] < 0.92 * bound
    assert d[600] == pytest.approx(pin_eq, abs=0.1)
    assert d[-1] == pytest.approx(pin_eq, abs=0.1)
    assert np.all(np.diff(d[10:]) <= 1e-6)  # monotone relaxation after the insurge
    assert X[-1, 1] + X[-1, 2] == pytest.approx(x0[1] + x0[2] + dm, rel=1e-6)


# ----------------------------------------------------------------- tier 1: the plant
@pytest.mark.parametrize("pp", [PLANT_DCA2020, PLANT_US460], ids=["DCA2020", "US460"])
def test_plant_appends_the_two_states_and_keeps_its_descriptor_form(pp):
    plant = Plant(pp)
    assert pp.pressurizer.vapor == "nonequilibrium"
    assert plant.nx == 29 and plant.I_PZX == slice(27, 29) and plant.I_PZ == slice(17, 20)
    assert plant.state_names[27:] == ("T_v", "h_l")
    x0, u0, pl = plant.steady_state()
    r = pl.rhs(0.0, x0, u0)
    assert np.all(np.abs(r) <= 1e-9 * np.maximum(np.abs(x0), 1.0))
    M, F = pl.mass_matrix_and_forcing(x0, u0)
    assert np.allclose(np.linalg.solve(M, F), r, atol=1e-9)
    # the surge coupling reaches the two new rows through the same affine structure
    x1 = x0.copy()
    x1[5] += 1.0  # hot-leg temperature up: expansion, an insurge
    M1, F1 = pl.mass_matrix_and_forcing(x1, u0)
    assert np.allclose(np.linalg.solve(M1, F1), pl.rhs(0.0, x1, u0), rtol=1e-8, atol=1e-9)
    assert np.any(M1[27:, :17] != 0.0)  # T_v / h_l rows carry the surge coefficients


# ---------------------------------------------------------------------- tier 2: pins
@pytest.mark.parametrize(
    ("pz", "dp", "peak", "at60"),
    [
        pytest.param(PRESSURIZER_DCA2020, DCA2020, 19.47, 0.77, id="DCA2020"),
        pytest.param(PRESSURIZER_US460, US460, 20.75, 0.86, id="US460"),
    ],
)
def test_insurge_pins(pz, dp, peak, at60):
    """Change detectors on the shipped tau_c: 1-s peak and the 60-s value (equilibrium
    limit 0.78 / 0.87, isentropic limit 21.4 / 22.7 psi)."""
    t, X, dm, x0 = _insurge(pz, dp, pz.tau_c, t_end=60.0)
    d = (X[:, 0] - pz.p0) / PSI
    assert d[10] == pytest.approx(peak, abs=0.1)
    assert d[-1] == pytest.approx(at60, abs=0.05)


@pytest.mark.parametrize(
    ("pp", "dp60"),
    [pytest.param(PLANT_DCA2020, 26.5, id="DCA2020"), pytest.param(PLANT_US460, 27.9, id="US460")],
)
def test_heater_authority_pin(pp, dp60):
    """Change detector: +800 kW of heaters for 60 s on the coupled plant raises p_P by
    ~27 psi (the pzr note's 'heaters +70 psi in ~160 s at 800 kW' on the equilibrium
    model; the non-equilibrium form agrees, the heaters act on the liquid)."""
    x0, u0, pl = Plant(pp).steady_state()
    uh = np.array(u0, float)
    uh[1] += 8e5
    t, X = pl.simulate(x0, lambda t: uh if t < 60.0 else u0, t_end=60.0, dt_out=1.0)
    assert (X[-1, 17] - x0[17]) / PSI == pytest.approx(dp60, abs=0.3)
