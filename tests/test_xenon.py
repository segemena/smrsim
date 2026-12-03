"""smrsim.xenon (step 5c, docs/proposals/step5-presets.md Sec. 5.6, Q11-Q12): interface,
equilibria, the analytic post-shutdown transient (falsifiable closed form), sign behaviour
on a power reduction, and the plant switch (off = legacy state vector untouched, on = two
appended states with the equilibrium worth absorbed into the reference rod position).

The closed-form reference below is derived independently from the PHYSICAL (un-normalised)
balance and textbook constants -- it never uses the module's normalised (a, b, c) algebra
(review R5: a validation reference must not import from the module under test; the constants
themselves are shared inputs, the algebra is not)."""

import numpy as np
import pytest

from smrsim import (
    M_S_DCA2020,
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_MATLAB_2016,
    XENON_DCA2020,
    Plant,
    Xenon,
)

XE = Xenon(XENON_DCA2020)


# ---------------------------------------------------------------- component
def test_interface():
    assert XE.nx == 2 and XE.nu == 1
    assert XE.state_names == ("I_Xe", "X_Xe")
    x0, u0 = XE.steady_state()
    assert x0.shape == (2,) and u0.shape == (1,)
    assert XE.rhs(0.0, x0, u0).shape == (2,)


@pytest.mark.parametrize("frac", [1.0, 0.75, 0.5, 0.15])
def test_equilibrium_has_zero_rhs(frac):
    P = frac * XENON_DCA2020.P0
    x_eq = XE.equilibrium(P)
    assert np.all(np.abs(XE.rhs(0.0, x_eq, (P,))) < 1e-18)
    # equilibrium xenon falls with power (burn-off share c > 0)
    if frac < 1.0:
        assert frac < x_eq[1] < 1.0


def test_rated_equilibrium_is_normalised():
    assert XE.equilibrium() == pytest.approx([1.0, 1.0], abs=1e-15)
    assert XE.reactivity([1.0, 1.0]) == pytest.approx(XENON_DCA2020.rho_Xe_eq0, rel=1e-15)


def test_post_shutdown_transient_matches_the_closed_form():
    """From rated equilibrium to P = 0: the physical balance is linear with constant
    coefficients and solves in closed form. In units of S = Sigma_f phi0 = 1:
        I0 = gamma_I / lam_I,   X0 = (gamma_I + gamma_Xe) / (lam_Xe + sigma_Xe phi0)
        I(t) = I0 exp(-lam_I t)
        X(t) = (X0 + D) exp(-lam_Xe t) - D exp(-lam_I t),  D = lam_I I0 / (lam_I - lam_Xe)
    with the peak where dX/dt = 0:
        t* = ln(lam_I D / (lam_Xe (X0 + D))) / (lam_I - lam_Xe).
    The normalised module must reproduce X(t)/X0 -- in particular the peak time and
    magnitude to 1e-6 (proposal Sec. 5.6 acceptance (ii)). This falsifies the lam_Xe_eff
    prefactor: with the proposal's literal lam_Xe prefactor the shutdown decay rate would
    be lam_Xe (1 - c), 33 % slow at this flux."""
    p = XENON_DCA2020
    I0 = p.gamma_I / p.lam_I
    X0 = (p.gamma_I + p.gamma_Xe) / (p.lam_Xe + p.sigma_Xe * p.phi0)
    D = p.lam_I * I0 / (p.lam_I - p.lam_Xe)

    def X_analytic(t):
        return ((X0 + D) * np.exp(-p.lam_Xe * t) - D * np.exp(-p.lam_I * t)) / X0

    t_peak = np.log(p.lam_I * D / (p.lam_Xe * (X0 + D))) / (p.lam_I - p.lam_Xe)
    # ~6.9 h and +40 % at this low flux (phi0 = 1.6e13)
    assert 6.0 * 3600 < t_peak < 8.0 * 3600
    t, x = XE.simulate([1.0, 1.0], lambda t: (0.0,), t_end=20 * 3600, dt_out=600.0)
    assert np.max(np.abs(x[:, 1] - X_analytic(t))) < 1e-6 * X_analytic(t_peak)
    # peak magnitude at the analytic peak time, and dX/dt = 0 there
    _, xp = XE.simulate([1.0, 1.0], lambda t: (0.0,), t_end=t_peak, dt_out=t_peak)
    assert xp[-1, 1] == pytest.approx(X_analytic(t_peak), rel=1e-6)
    assert abs(XE.rhs(0.0, xp[-1], (0.0,))[1]) < 1e-6 * p.lam_Xe * X_analytic(t_peak)
    assert np.argmax(x[:, 1]) == np.argmin(np.abs(t - t_peak))


def test_power_reduction_sign_sequence():
    """100 % -> 50 % step (proposal acceptance (iii)): rho_Xe first MORE negative (burn-off
    drops immediately, the iodine reservoir keeps decaying in), then recovers to the lower
    50 % equilibrium ABOVE the rated worth."""
    P_half = 0.5 * XENON_DCA2020.P0
    # 120 h: the slowest mode is lam_I (tau 9.5 h); 72 h left a 1.2e-3 residual vs equilibrium
    t, x = XE.simulate([1.0, 1.0], lambda t: (P_half,), t_end=120 * 3600, dt_out=600.0)
    X = x[:, 1]
    i_pk = int(np.argmax(X))
    assert X[i_pk] > 1.005 and 0 < i_pk < len(X) - 1  # transient xenon build-up
    assert X[-1] < 1.0  # recovery beyond the starting worth
    assert X[-1] == pytest.approx(XE.equilibrium(P_half)[1], abs=1e-3)
    rho = XENON_DCA2020.rho_Xe_eq0 * X
    assert rho[i_pk] < XENON_DCA2020.rho_Xe_eq0 < rho[-1] < 0.0


# ---------------------------------------------------------------- plant switch
def test_legacy_presets_have_no_xenon():
    for preset in (PLANT_MATLAB_2016, PLANT_DISSERTATION):
        assert preset.xenon is None
        assert Plant(preset).nx == 20


def test_switch_off_path_is_bitwise_inert():
    """With xenon at its reference (X = xenon_X0), the first 20 RHS rows of the augmented
    plant equal the unaugmented plant's RHS bitwise: the coupling adds exactly zero
    perturbation at the reference (Sec. 5.6 'off = bitwise identical' guarantee, checked
    through the on-path at zero deviation)."""
    x0, u0, plant = Plant(PLANT_DISSERTATION).steady_state()
    aug = Plant(plant.p.with_(xenon=XENON_DCA2020.with_(P0=plant.p.core.P0)))
    dx_ref = plant.rhs(0.0, x0, u0)
    dx_aug = aug.rhs(0.0, np.concatenate([x0, [1.0, 1.0]]), u0)
    assert np.array_equal(dx_aug[:20], dx_ref)


def test_dca_preset_has_xenon_on_by_default():
    assert PLANT_DCA2020.xenon is XENON_DCA2020
    assert XENON_DCA2020.phi0 == 1.6e13  # Q11 assumption (change detector)
    assert XENON_DCA2020.rho_Xe_eq0 == -2500e-5  # Q11 assumption (change detector)
    plant = Plant(PLANT_DCA2020)
    assert plant.nx == 29  # xenon + five precursors (6.1b) + T_v, h_l (6.1c)
    assert plant.state_names[20:22] == ("I_Xe", "X_Xe") and plant.I_XE == slice(20, 22)


def test_steady_state_absorbs_the_equilibrium_worth():
    """At part load the configured plant's xenon_X0 is the operating-point equilibrium, so
    rho_ext = 0 is an equilibrium (the worth sits in the reference rod position) and the
    ABSOLUTE worth is still reported."""
    plant = Plant(PLANT_DCA2020)
    P = 0.75 * 160e6
    x0, u0, conf = plant.steady_state(P=P, p_S=3.2e6, C_L=0.75 * plant.p.m_Si0 / 3.2e6)
    x_eq = Xenon(XENON_DCA2020).equilibrium(P)
    assert conf.p.xenon_X0 == pytest.approx(x_eq[1], rel=1e-12)
    assert x0[conf.I_XE] == pytest.approx(x_eq, rel=1e-12)  # xenon at 20:22, precursors after
    dx = conf.rhs(0.0, x0, u0)
    assert np.all(np.abs(dx) <= 1e-7 * np.maximum(np.abs(x0), 1.0))
    out = conf.outputs(x0, u0)
    assert out["rho"] == pytest.approx(0.0, abs=1e-12)
    assert out["rho_Xe"] == pytest.approx(XENON_DCA2020.rho_Xe_eq0 * x_eq[1], rel=1e-12)
    assert out["rho_Xe"] > XENON_DCA2020.rho_Xe_eq0  # less xenon at part load


@pytest.mark.slow
def test_shipped_presets_share_the_rated_power():
    """Review 2026-09-02 R5: xenon.P0 (the flux normalisation = rated power) must equal
    core.P0 (the reactivity reference) in every exported PlantParams preset, or the flux is
    silently mis-scaled. Not asserted in Plant.__init__: steady_state re-bases core.P0 to
    the operating point and keeps xenon.P0 at rated by design -- the second half checks
    that documented exception on a 75 % equilibrium."""
    import smrsim
    from smrsim.plant import PlantParams

    presets = {k: v for k, v in vars(smrsim).items() if isinstance(v, PlantParams)}
    assert {"PLANT_DCA2020", "PLANT_US460"} <= presets.keys()
    with_xenon = [k for k, v in presets.items() if v.xenon is not None]
    assert with_xenon  # the check is not vacuous
    for name in with_xenon:
        assert presets[name].xenon.P0 == presets[name].core.P0, name
    _, _, plant = Plant(PLANT_DCA2020).steady_state_at_tavg(120e6, 0.75 * M_S_DCA2020, 284.1)
    assert plant.p.core.P0 == 120e6 and plant.p.xenon.P0 == 160e6


def test_xenon_rejects_the_2016_literal_state():
    with pytest.raises(ValueError, match="x0_override"):
        Plant(PLANT_MATLAB_2016.with_(xenon=XENON_DCA2020))
