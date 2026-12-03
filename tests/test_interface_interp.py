"""Step 5d (docs/proposals/step5d-interface-interpolation.md, D31): the primary interface
interpolation switch `SteamGeneratorParams.interface_interp` ("length_weighted", the 2016
form | "cascade", inlet-anchored and lump-consistent).

Acceptance tests 2, 3, 5, 6 of the proposal live here (7 and 8 are appended below them);
test 1 is tests/test_wu2023_closure.py, test 4 is the re-pinned fits in
tests/test_calibrate.py. Pinned values are labelled change detectors."""

import numpy as np
import pytest

from smrsim import (
    M_S_US460,
    PLANT_DCA2020,
    PLANT_US460,
    SG_DCA2020,
    SG_DCA2020_UNFITTED,
    SG_DISSERTATION_B1,
    SG_MATLAB_2016,
    SG_US460,
    SG_US460_UNFITTED,
    Plant,
    SteamGenerator,
    props,
)


def _interfaces(sg, x, u):
    q = sg.evaluate(x, u)
    return q, (q.T_Po, q.T_P12, q.T_P23, q.T_Pi)


def test_switch_defaults_acts_and_validates():
    """Acceptance 3: every legacy preset stays on "length_weighted" (the MATLAB regressions
    enforce bit-identity); the explicit default is bit-identical to the implicit one, off
    the steady state too; "cascade" changes the RHS; an unknown value raises."""
    for p in (SG_MATLAB_2016, SG_DISSERTATION_B1):
        assert p.interface_interp == "length_weighted"
    sg = SteamGenerator(SG_DISSERTATION_B1)
    x0, u0 = sg.steady_state()
    same = SteamGenerator(SG_DISSERTATION_B1.with_(interface_interp="length_weighted"))
    assert np.array_equal(sg.rhs(0.0, x0, u0), same.rhs(0.0, x0, u0))
    x1 = x0.copy()
    x1[0] += 0.3
    x1[9] += 2.0
    assert np.array_equal(sg.rhs(0.0, x1, u0), same.rhs(0.0, x1, u0))
    casc = SteamGenerator(SG_DISSERTATION_B1.with_(interface_interp="cascade"))
    assert not np.array_equal(sg.rhs(0.0, x0, u0), casc.rhs(0.0, x0, u0))
    with pytest.raises(ValueError, match="interface_interp"):
        SteamGenerator(SG_DISSERTATION_B1.with_(interface_interp="spline")).rhs(0.0, x0, u0)


def test_shipping_presets_carry_the_cascade():
    for p in (SG_DCA2020, SG_DCA2020_UNFITTED, SG_US460, SG_US460_UNFITTED):
        assert p.interface_interp == "cascade" and p.driving_force == "lmtd"


@pytest.mark.parametrize("preset", [SG_DCA2020, SG_US460], ids=["DCA2020", "US460"])
def test_lumps_are_the_mean_of_their_interfaces_and_monotone(preset):
    """Acceptance 2 (D31 closed): at both design points each primary lump equals the mean of
    its two interfaces and T_Po < T_P12 < T_P23 < T_Pi; the region-3 lump sits below the
    primary inlet (the D31 symptom itself: 316.1 vs 310.1 C at the DCA point until 5d)."""
    sg = SteamGenerator(preset)
    x, u = sg.steady_state()
    q, T = _interfaces(sg, x, u)
    for k in range(3):
        assert q.T_P[k] == pytest.approx(0.5 * (T[k] + T[k + 1]), abs=1e-9)
    assert T[0] < T[1] < T[2] < T[3]
    assert q.T_P[2] < q.T_Pi


@pytest.mark.slow
def test_monotone_interfaces_on_the_f_sweep_and_at_part_load():
    """Acceptance 2, off the fit point: the 5a2 f-sweep on the DCA parent and the US460
    50 % constant-T_avg plant equilibrium keep the interfaces ordered."""
    xg = None
    for f in (0.75, 1.0, 1.2):
        sg = SteamGenerator(SG_DCA2020_UNFITTED.with_(htc_scale=(f, f)))
        x, u = sg.steady_state(x_guess=xg)
        xg = x
        _, T = _interfaces(sg, x, u)
        assert T[0] < T[1] < T[2] < T[3]
    x0, u0, pl = Plant(PLANT_US460).steady_state_at_tavg(125e6, 0.5 * M_S_US460, 282.222)
    _, T = _interfaces(pl.sg, x0[pl.I_SG], pl.evaluate(x0, u0).u_sg)
    assert T[0] < T[1] < T[2] < T[3]


@pytest.mark.parametrize("preset", [SG_DCA2020, SG_US460], ids=["DCA2020", "US460"])
def test_primary_rows_sum_to_the_enthalpy_drop_and_the_anchor_conserves(preset):
    """Acceptance 5: with cp_P_mode="enthalpy" the three convective terms on the cascade
    interfaces still sum to m_P (h(T_Pi) - h(T_Po)) exactly (the step-4 plant closure), and
    the "lmtd" metal anchor still conserves at steady state (Q_i = Q_o per region)."""
    sg = SteamGenerator(preset)
    x, u = sg.steady_state()
    q = sg.evaluate(x, u)
    drops = ((q.T_P12 - q.T_Po), (q.T_P23 - q.T_P12), (q.T_Pi - q.T_P23))
    conv = sum(q.m_P * q.cp_P[k] * d for k, d in enumerate(drops))
    dh = q.m_P * (props.h_pT(preset.p_P, q.T_Pi) - props.h_pT(preset.p_P, q.T_Po))
    assert conv == pytest.approx(dh, rel=1e-10)
    q_i, q_o = sg._heat_flows(q)
    for k in range(3):
        assert q_i[k] == pytest.approx(q_o[k], rel=1e-8)


@pytest.mark.parametrize("preset", [SG_DCA2020, SG_US460], ids=["DCA2020", "US460"])
def test_profile_modes_coincide_under_the_cascade(preset):
    """Acceptance 6: the lump-mode and terminal-mode primary polylines of
    temperature_profile coincide at steady state under the cascade."""
    sg = SteamGenerator(preset)
    x, u = sg.steady_state()
    _, T_lump, _, _ = sg.temperature_profile(x, u, mode="lump")
    _, T_term, _, _ = sg.temperature_profile(x, u, mode="terminal")
    assert np.max(np.abs(T_lump - T_term)) < 1e-9


def test_legacy_interpolation_keeps_the_artifact_the_terminal_mode_hides():
    """Guard on the contrast: with the same conductances and the legacy interpolation the
    lump-mode primary polyline leaves the terminal one by several K at the DCA point (the
    D31 artifact the step-5a2 terminal mode was introduced to hide)."""
    leg = SteamGenerator(SG_DCA2020.with_(interface_interp="length_weighted"))
    x, u = leg.steady_state()
    _, T_lump, _, _ = leg.temperature_profile(x, u, mode="lump")
    _, T_term, _, _ = leg.temperature_profile(x, u, mode="terminal")
    assert np.max(np.abs(T_lump - T_term)) > 2.0
    assert T_lump.max() > u[3]  # the region-3 lump above the primary inlet


def test_inverse_response_of_the_cascade_sg_alone():
    """Acceptance 7, SG alone (proposal Sec. 5d.6 (iii), Q5 = accept and pin): under the
    cascade T_Po is an algebraic function of T_Pi, so a +2 K step in T_Pi at the DCA point
    makes T_Po jump by -2 K at t = 0+, cross back within 1 s, dip once more around 10 s and
    settle at +2.40 K (App. B of the proposal; the legacy interpolation is monotone). The
    wrong-signed part is over by 20 s. Pins are change detectors."""
    from scipy.integrate import solve_ivp

    sg = SteamGenerator(SG_DCA2020)
    x0, u0 = sg.steady_state()
    u1 = np.array(u0, float)
    u1[3] += 2.0  # T_Pi
    T0 = sg.outputs(x0, u0)["T_Po"]
    sol = solve_ivp(
        lambda t, x: sg.rhs(t, x, u1),
        (0.0, 120.0),
        x0,
        method="BDF",
        rtol=1e-8,
        atol=1e-8 * np.maximum(np.abs(x0), 1.0),
        dense_output=True,
    )
    dT = {t: sg.outputs(sol.sol(t), u1)["T_Po"] - T0 for t in (0.0, 2.0, 10.0, 20.0, 120.0)}
    assert dT[0.0] == pytest.approx(-2.0, abs=0.02)  # the algebraic jump = -step
    assert dT[2.0] == pytest.approx(0.70, abs=0.1)
    assert dT[10.0] == pytest.approx(-0.39, abs=0.1)
    assert dT[20.0] > 0.5 and dT[120.0] == pytest.approx(2.40, abs=0.05)
    late = np.array([sg.outputs(sol.sol(t), u1)["T_Po"] - T0 for t in np.linspace(20, 120, 501)])
    assert np.all(late > 0.0)  # no wrong-signed excursion after 20 s


def test_inverse_response_is_filtered_at_plant_level():
    """Acceptance 7, coupled plant (bound 2 % of the final change, Q5): the hot leg is a
    state that never steps, and T_Po feeds the 22 s downcomer lag, so the +5 % steam-flow
    step of step 4c shows a wrong-signed core-inlet (T_DR) excursion below 2 % of the final
    change (proposal App. B part 2: 0.7 % at the 5b literals)."""
    x0, u0, pl = Plant(PLANT_DCA2020).steady_state()
    u1 = np.array(u0, float)
    u1[2] *= 1.05
    t, X = pl.simulate(x0, lambda tt: u1, t_end=300.0, dt_out=0.1)
    dT_DR = X[:, 6] - x0[6]
    final = dT_DR[-1]
    assert final < -0.8  # the steam-flow step cools the loop by about 1 K
    wrong = dT_DR[np.sign(dT_DR) != np.sign(final)]
    assert (np.max(np.abs(wrong)) if wrong.size else 0.0) < 0.02 * abs(final)


def test_2016_conductances_are_entangled_with_the_legacy_interpolation():
    """Deviation from acceptance 8 (STATUS_LOG 2026-09-02, step 5d): the proposal expected
    the cascade to move the dissertation point by <= 1.5 K; instead, with the 2016
    conductances (fitted to the arithmetic driving force AND the length-weighted
    interfaces, D18) the un-refitted cascade collapses the 1.7 m superheater to 0.15 m and
    T_So by -29 K (a 900 s transient from the legacy state; the steady-state polish then
    fails on a wet outlet). Same class as the -20 K of the un-refitted "lmtd" switch: the
    2016 conductances are only meaningful with their own closures, and the legacy presets
    keep "length_weighted" (bit-identical). Change detector on the transient end state."""
    from scipy.integrate import solve_ivp

    sg = SteamGenerator(SG_DISSERTATION_B1)
    x0, u0 = sg.steady_state()
    T_So0, L3_0 = sg.outputs(x0, u0)["T_So"], sg.outputs(x0, u0)["L3"]
    casc = SteamGenerator(SG_DISSERTATION_B1.with_(interface_interp="cascade"))
    sol = solve_ivp(
        lambda t, x: casc.rhs(t, x, u0),
        (0.0, 900.0),
        x0,
        method="BDF",
        rtol=1e-8,
        atol=1e-8 * np.maximum(np.abs(x0), 1.0),
    )
    xe = sol.y[:, -1]
    assert np.max(np.abs(casc.rhs(0.0, xe, u0))) < 1e-4  # settled
    o = casc.outputs(xe, u0)
    assert L3_0 == pytest.approx(1.7, abs=0.1) and o["L3"] == pytest.approx(0.15, abs=0.05)
    assert o["T_So"] - T_So0 == pytest.approx(-28.6, abs=2.0)
