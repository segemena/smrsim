"""smrsim.calibrate: the two step-5 fits recover synthetic targets, reproduce the DCA-2020
preset literals, and refuse unreachable targets; htc_scale is a no-op for htc="constant"."""

import numpy as np
import pytest

from smrsim import (
    CORE_DCA2020,
    CORE_US460,
    M_S_DCA2020,
    M_S_US460,
    SG_DCA2020,
    SG_DCA2020_FROZEN,
    SG_DCA2020_UNFITTED,
    SG_DISSERTATION_B1,
    SG_US460,
    SG_US460_FROZEN,
    SG_US460_UNFITTED,
    SteamGenerator,
)
from smrsim import units as U
from smrsim.calibrate import SGOperatingPoint, fit_conductances, fit_loop_resistance
from smrsim.design_points import DCA2020, US460

# the cited fit points from the design-point records (audit C3, 2026-09-03)
DCA_POINT = SGOperatingPoint(
    m_S=M_S_DCA2020,
    T_Si=DCA2020.T_fw,
    T_Pi=DCA2020.T_hot,
    m_P=DCA2020.m_P,
    p_S=DCA2020.p_S,
    T_So=DCA2020.T_So,
    T_Po=DCA2020.T_cold,
)


@pytest.fixture(scope="module")
def dca_fit():
    return fit_conductances(SG_DCA2020_UNFITTED, DCA_POINT)


def test_conductance_fit_reproduces_the_preset_literals(dca_fit):
    """The frozen SG_DCA2020_FROZEN conductances are exactly what the fit gives from
    SG_DCA2020_UNFITTED at the design point (the literals are not hand-edited), and the
    shipping SG_DCA2020 (correlation branch at the fitted f, step-6 gate Q7) evaluates to
    the same conductances there."""
    assert dca_fit.UA_i == pytest.approx(SG_DCA2020_FROZEN.UA_i, rel=1e-6)
    assert dca_fit.UA_o == pytest.approx(SG_DCA2020_FROZEN.UA_o, rel=1e-6)
    # rel 1e-12, not ==: the root lands 3e-15 away on numpy 2.4 (review 2026-09-18 R4 / W3)
    assert SG_DCA2020.htc == "correlation"
    assert SG_DCA2020.htc_scale == pytest.approx((dca_fit.f,) * 2, rel=1e-12)
    live = SteamGenerator(SG_DCA2020)
    x, u = live.steady_state()
    q = live.evaluate(x, u)
    assert q.UA_i == pytest.approx(SG_DCA2020_FROZEN.UA_i, rel=1e-9)
    assert q.UA_o == pytest.approx(SG_DCA2020_FROZEN.UA_o, rel=1e-9)
    assert dca_fit.T_So == pytest.approx(306.7, abs=1e-8)
    assert dca_fit.Q == pytest.approx(160e6, rel=1e-5)
    assert dca_fit.params.htc == "constant" and dca_fit.params.htc_scale == (1.0, 1.0)
    # the T_Po residual is the FSAR's own heat-balance rounding, reported not fitted
    assert abs(dca_fit.T_Po_residual) < 0.5


def test_conductance_fit_recovers_a_synthetic_multiplier():
    """Make a target with a known f, fit it back: f to 1e-8, and the frozen preset has
    the same steady state as the correlation model that produced the target."""
    f_true = 0.85
    truth = SteamGenerator(SG_DCA2020_UNFITTED.with_(htc_scale=(f_true, f_true)))
    x_t, u_t = truth.steady_state()
    T_So = truth.outputs(x_t, u_t)["T_So"]
    point = SGOperatingPoint(
        m_S=u_t[0], T_Si=u_t[2], T_Pi=u_t[3], m_P=u_t[4], p_S=x_t[2], T_So=T_So
    )
    fit = fit_conductances(SG_DCA2020_UNFITTED, point, f_range=(0.5, 1.5))
    assert fit.f == pytest.approx(f_true, rel=1e-8)
    assert fit.T_Po_residual is None
    x_f, _ = SteamGenerator(fit.params).steady_state()
    assert np.max(np.abs(x_f - x_t) / np.maximum(np.abs(x_t), 1.0)) < 1e-8


def test_conductance_fit_refuses_an_unreachable_target():
    """A steam temperature below saturation cannot be produced by any f: the scan finds
    no sign change and the fit says so instead of returning a number."""
    bad = SGOperatingPoint(
        m_S=M_S_DCA2020, T_Si=148.9, T_Pi=310.1, m_P=587.0, p_S=3.4474e6, T_So=200.0
    )
    with pytest.raises(RuntimeError, match="no f in"):
        fit_conductances(SG_DCA2020_UNFITTED, bad, f_range=(0.6, 1.2), n_scan=6)


def test_loop_resistance_fit_reproduces_the_preset_and_a_synthetic_target():
    fit = fit_loop_resistance(CORE_DCA2020, 160e6, 258.1, 587.0, 12.755e6)
    assert fit.R_p == pytest.approx(CORE_DCA2020.R_p, rel=1e-8)
    assert fit.m_C == pytest.approx(587.0, abs=1e-6)
    # synthetic: whatever R_p the preset has, a 10 % different flow needs a different R_p
    fit2 = fit_loop_resistance(CORE_DCA2020, 160e6, 258.1, 0.9 * 587.0, 12.755e6)
    assert fit2.m_C == pytest.approx(0.9 * 587.0, abs=1e-6)
    assert fit2.R_p > fit.R_p
    with pytest.raises(RuntimeError, match="no R_p in"):
        fit_loop_resistance(CORE_DCA2020, 160e6, 258.1, 587.0, 12.755e6, R_range=(1e-6, 1e-5))


def test_htc_scale_is_a_no_op_for_constant_conductances():
    """The legacy presets use htc='constant'; htc_scale must not touch them (v0.4.0 pins)."""
    sg = SteamGenerator(SG_DISSERTATION_B1)
    x0, u0 = sg.steady_state()
    scaled = SteamGenerator(SG_DISSERTATION_B1.with_(htc_scale=(2.0, 0.5)))
    assert np.array_equal(sg.rhs(0.0, x0, u0), scaled.rhs(0.0, x0, u0))
    x1 = x0.copy()
    x1[0] += 0.3
    x1[3] += 2e4
    assert np.array_equal(sg.rhs(0.0, x1, u0), scaled.rhs(0.0, x1, u0))
    # and it does act on the correlation branch
    corr = SteamGenerator(SG_DISSERTATION_B1.with_(htc="correlation"))
    corr2 = SteamGenerator(SG_DISSERTATION_B1.with_(htc="correlation", htc_scale=(2.0, 2.0)))
    q1, q2 = corr.evaluate(x0, u0), corr2.evaluate(x0, u0)
    assert q2.UA_i == pytest.approx(tuple(2.0 * v for v in q1.UA_i), rel=1e-12)
    assert q2.UA_o == pytest.approx(tuple(2.0 * v for v in q1.UA_o), rel=1e-12)


# ---- step 5a2: SG driving-force closure (docs/proposals/step5a2-sg-driving-force.md) ----


def test_driving_force_defaults_acts_and_validates():
    """Every legacy preset stays on "arith" (the pinned MATLAB regressions enforce
    bit-identity); "lmtd" changes the RHS (it acts); an unknown value raises."""
    assert SG_DISSERTATION_B1.driving_force == "arith"
    sg = SteamGenerator(SG_DISSERTATION_B1)
    x0, u0 = sg.steady_state()
    lm = SteamGenerator(SG_DISSERTATION_B1.with_(driving_force="lmtd"))
    assert not np.array_equal(sg.rhs(0.0, x0, u0), lm.rhs(0.0, x0, u0))
    bad = SteamGenerator(SG_DISSERTATION_B1.with_(driving_force="counterflow"))
    with pytest.raises(ValueError, match="driving_force"):
        bad.rhs(0.0, x0, u0)


def test_lmtd_fit_lands_in_the_agreed_band(dca_fit):
    """Gate acceptance 2 (proposal Sec. 5a2.5): the re-derived multiplier must land in
    [0.85, 1.05] around the review's counterflow estimate 0.95 -- outside it, the
    correlations or the carried pitch are the next suspect. Landed: f = 0.8788 (5a2, legacy
    interfaces); step 5d (interface_interp="cascade", acceptance 4 / Q4): f = 0.9081, the
    pre-stated value of the proposal's consistent-cp emulation, +-0.001."""
    assert 0.85 <= dca_fit.f <= 1.05
    assert dca_fit.f == pytest.approx(0.9081, abs=1e-3)  # step 5d Q4, pre-stated
    assert dca_fit.f == pytest.approx(0.9080862348054397, rel=1e-6)  # change detector


def test_lmtd_second_law_f_sweep():
    """Gate acceptance 1: with driving_force="lmtd" the steam outlet stays below the
    primary inlet (310.1 C) at every f that has a three-region solution. Under "arith"
    every f >= 0.75 violated this (review 2026-08-30 App. B, D32)."""
    base = SG_DCA2020_UNFITTED
    assert base.driving_force == "lmtd"
    xg = None
    for f in (0.75, 1.0, 1.2):
        m = SteamGenerator(base.with_(htc_scale=(f, f)))
        x, u = m.steady_state(x_guess=xg)
        xg = x
        assert m.outputs(x, u)["T_So"] < 310.1


def test_lmtd_metal_anchor_conserves_at_steady_state(dca_fit):
    """Gate acceptance 5: at steady state the anchor split closes exactly --
    Q_i = Q_o = the counterflow duty per region (the closure reduces to eps-NTU)."""
    m = SteamGenerator(dca_fit.params)
    x, u = m.steady_state()
    q_i, q_o = m._heat_flows(m.evaluate(x, u))
    for k in range(3):
        assert q_i[k] == pytest.approx(q_o[k], rel=1e-8)
    assert sum(q_o) == pytest.approx(160e6, rel=1e-4)


def test_2016_conductances_are_entangled_with_the_arith_closure():
    """Deviation from gate acceptance 4 (STATUS_LOG 2026-08-30, step 5a2): switching a
    2016 preset to "lmtd" WITHOUT re-fitting moves T_So by -20 K, not the <= 2 K the
    proposal expected -- the 2016 fitted conductances compensate the arithmetic form's
    ~20 % over-delivery in region 1, so they are only meaningful with "arith" (D18).
    Change detector on the entanglement measure; the legacy presets keep "arith"."""
    sg = SteamGenerator(SG_DISSERTATION_B1)
    x0, u0 = sg.steady_state()
    lm = SteamGenerator(SG_DISSERTATION_B1.with_(driving_force="lmtd"))
    xl, ul = lm.steady_state(x_guess=x0)
    move = lm.outputs(xl, ul)["T_So"] - sg.outputs(x0, u0)["T_So"]
    assert move == pytest.approx(-19.96, abs=0.5)


def test_terminal_profile_mode_is_physical_and_plot_only():
    """Step 5a2 plot-only option (D31): mode="terminal" reconstructs the profile from the
    enthalpy-consistent terminal temperatures -- the metal lies strictly between the two
    streams at every plotted point and the primary stays at or below T_Pi, unlike the
    default "lump" profile whose region-3 lump / extrapolated-metal segments exceed T_Pi
    at long L3 (the D31 artifact). The default mode is unchanged; unknown modes raise.
    Step 5d: the shipping preset carries the cascade, under which the artifact is gone
    (tests/test_interface_interp.py), so the contrast is kept on the legacy interpolation."""
    m = SteamGenerator(SG_DCA2020.with_(interface_interp="length_weighted"))
    x, u = m.steady_state()
    z, T_p, T_m, T_s = m.temperature_profile(x, u, mode="terminal")
    assert np.all(T_p <= u[3] + 1e-9)  # primary never above its own inlet
    assert np.all((T_m < T_p) & (T_m > T_s))  # metal between the streams
    _, T_pl, T_ml, _ = m.temperature_profile(x, u)  # default "lump" (unchanged)
    assert T_pl.max() > u[3] and T_ml.max() > u[3]  # the D31 artifact terminal removes
    with pytest.raises(ValueError, match="profile mode"):
        m.temperature_profile(x, u, mode="spline")


def test_flow_law_exponent_fit_reproduces_the_preset():
    """Step 5a2 gate Q6 (D30): b re-derived at the 50 % ladder point matches the frozen
    CORE_DCA2020.R_p_b; R_p is invariant (R_p_m0 = the 100 % flow); the closed form
    reduces to Eq. 3.19 at b = 0."""
    from smrsim.calibrate import fit_flow_law_exponent

    fit = fit_flow_law_exponent(CORE_DCA2020, 160e6, 258.1, 587.0, 80e6, 443.7, 284.1, 12.755e6)
    assert fit.b == pytest.approx(CORE_DCA2020.R_p_b, rel=1e-6)
    assert fit.R_p == pytest.approx(CORE_DCA2020.R_p, rel=1e-10)  # 100 % invariant in b
    assert fit.m_50 == pytest.approx(443.7, abs=1e-6)
    from smrsim import ReactorCore

    b0 = ReactorCore(CORE_DCA2020.with_(R_p_b=0.0))
    bb = ReactorCore(CORE_DCA2020)
    # at the reference flow the two laws coincide; below it the Re term lowers the flow
    x, _ = bb.steady_state(P=160e6, T_Ci=258.1, p_P=12.755e6)
    assert bb.flow(x[3], x[4], 258.1, 12.755e6) == pytest.approx(
        b0.flow(x[3], x[4], 258.1, 12.755e6), rel=2e-3
    )


# ---------------------------------------------------------------- US460 (step 5b)
US460_POINT = SGOperatingPoint(
    m_S=M_S_US460,
    T_Si=US460.T_fw,
    T_Pi=US460.T_hot,
    m_P=US460.m_P,
    p_S=US460.p_S,
    T_So=US460.T_So,
    T_Po=US460.T_cold,
)


@pytest.fixture(scope="module")
def us460_fit():
    return fit_conductances(SG_US460_UNFITTED, US460_POINT)


def test_us460_conductance_fit_reproduces_the_preset_literals(us460_fit):
    assert us460_fit.UA_i == pytest.approx(SG_US460_FROZEN.UA_i, rel=1e-6)
    assert us460_fit.UA_o == pytest.approx(SG_US460_FROZEN.UA_o, rel=1e-6)
    assert SG_US460.htc == "correlation"
    assert SG_US460.htc_scale == pytest.approx((us460_fit.f,) * 2, rel=1e-12)  # W3, as the DCA
    assert us460_fit.T_So == pytest.approx(U.F_to_C(542.2), abs=1e-8)
    assert us460_fit.Q == pytest.approx(250e6, rel=1e-5)
    # T_Po residual -0.62 K: the Rev. 2 pair's own 0.8 % imbalance, reported not fitted
    assert us460_fit.T_Po_residual == pytest.approx(-0.62, abs=0.05)


def test_us460_f_is_consistent_with_the_dca_f(us460_fit, dca_fit):
    """THE 5b falsifiable consistency check (proposal Sec. 5.4): the same correlation
    shape, fitted independently at two designs' cited points, must land close if the
    shape is right. Step 5b (legacy interfaces): f_US460 / f_DCA = 0.990 (0.8696 vs
    0.8788). Step 5d (interface_interp="cascade", the RELAP5-tested closure; proposal
    Sec. 5d.6 (i), Q6): 1.061 (0.9639 vs 0.9081) -- the legacy region-2 lump bias was
    larger at the US460 point and had cancelled between the two fits. Statement for
    paper 1: the carried-pitch correlations transfer across the 160 -> 250 MWt re-basing
    within 6 %, and need only 4 % (US460) / 9 % (DCA) of scaling. Tier 1: within 10 %;
    tier 2: pinned ratio and f (change detectors); f_US460 = 0.9639 is the pre-stated Q4
    value."""
    ratio = us460_fit.f / dca_fit.f
    assert 0.9 < ratio < 1.1
    assert ratio == pytest.approx(1.0615, abs=2e-3)
    assert us460_fit.f == pytest.approx(0.9639, abs=1e-3)  # step 5d Q4, pre-stated
    assert us460_fit.f == pytest.approx(0.963919, abs=1e-5)


def test_us460_loop_and_flow_law_fits_reproduce_the_preset():
    """R_p and the Reynolds exponent b frozen in CORE_US460 are exactly what the fits give
    at the Rev. 2 points (the literals are not hand-edited)."""
    from smrsim.calibrate import fit_flow_law_exponent

    P_P = 2000.0 * U.PSI_TO_PA
    lf = fit_loop_resistance(CORE_US460, 250e6, U.F_to_C(481.2), 726.8, P_P)
    assert lf.R_p == pytest.approx(CORE_US460.R_p, rel=1e-9)
    ff = fit_flow_law_exponent(
        CORE_US460, 250e6, U.F_to_C(481.2), 726.8, 125e6, 564.8, U.F_to_C(540.0), P_P
    )
    assert ff.b == pytest.approx(CORE_US460.R_p_b, rel=1e-6)
    assert CORE_US460.R_p_m0 == 726.8
