"""PLANT_DCA2020 (step 5a): interface, coupled steady state against the FSAR Rev. 5 design
point, the Table 5.1-2 flow ladder, eigenstructure, and the untouched legacy presets.

Tolerances are the proposal's (docs/proposals/step5-presets.md Sec. 5.3), set before the
numbers were known. Pinned values are labelled change detectors."""

import math

import numpy as np
import pytest

from smrsim import (
    CORE_DCA2020,
    M_S_DCA2020,
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    SG_DCA2020_FROZEN,
    Plant,
    ReactorCore,
    props,
)
from smrsim.design_points import DCA2020

# the FSAR Rev. 5 point and the Table 5.1-2 ladder from the design-point record (audit C3)
FSAR = dict(
    T_hot=DCA2020.T_hot,
    T_cold=DCA2020.T_cold,
    T_avg=DCA2020.T_avg,
    m_P=DCA2020.m_P,
    T_So=DCA2020.T_So,
    superheat=65.0,
)
LADDER = tuple((row.frac, row.m_P) for row in DCA2020.ladder)  # 15 / 50 / 75 / 100 %


@pytest.fixture(scope="module")
def dca():
    x0, u0, plant = Plant(PLANT_DCA2020).steady_state()
    return plant, x0, u0


def test_interface_and_equilibrium(dca):
    plant, x0, u0 = dca
    # 22 states since step 5c: xenon on by default for DCA-2020 (I_Xe, X_Xe appended)
    assert (
        plant.nx == 29 and x0.shape == (29,) and u0.shape == (7,)
    )  # xenon + 5 precursors + T_v, h_l
    assert x0[20:22] == pytest.approx([1.0, 1.0], abs=1e-12)  # xenon; precursors follow
    dx = plant.rhs(0.0, x0, u0)
    assert np.all(np.abs(dx) <= 1e-8 * np.maximum(np.abs(x0), 1.0))
    out = plant.outputs(x0, u0)
    assert abs(out["rho"]) < 1e-12
    assert out["Q_SG"] == pytest.approx(x0[0], rel=1e-6)  # enthalpy-form closure (D24)
    assert out["m_So"] == pytest.approx(M_S_DCA2020, rel=1e-12)
    M, F = plant.mass_matrix_and_forcing(x0, u0)
    assert np.allclose(np.linalg.solve(M, F), dx, atol=1e-9)


def test_design_point_matches_the_fsar(dca):
    """Three fitted numbers (R_p, f, the 160 MW steam flow) against six checked ones."""
    plant, x0, u0 = dca
    out = plant.outputs(x0, u0)
    assert x0[5] == pytest.approx(FSAR["T_hot"], abs=0.5)
    assert x0[6] == pytest.approx(FSAR["T_cold"], abs=0.5)
    assert 0.5 * (x0[5] + x0[6]) == pytest.approx(FSAR["T_avg"], abs=0.5)
    assert out["m_C"] == pytest.approx(FSAR["m_P"], rel=0.005)
    assert out["T_So"] == pytest.approx(FSAR["T_So"], abs=0.5)
    assert out["superheat"] == pytest.approx(FSAR["superheat"], abs=2.0)
    assert x0[17] == pytest.approx(12.755e6)
    # geometry-derived lags: 21.4 s / 22.2 s at 587 kg/s (2016: 10.1 / 30.8)
    assert out["tau_HL"] == pytest.approx(21.4, abs=0.2)
    assert out["tau_DR"] == pytest.approx(22.2, abs=0.2)


def test_turbine_point_returns_the_printed_gross_output(dca):
    """H-P2 (pzr note Sec. 3.4, Q16 answered): eta_turb = 0.7779, the single-expansion
    efficiency from the SG-outlet state to 8.07 kPa that returns the printed 50.462 MWe with
    the printed 532.3 klb/hr. The preset gives 50.86 MW (+0.78 %): +0.73 % is its steam flow
    (the 160 MW balance, M_S_DCA2020 over the cited flow), the rest the 500 vs 492.8 psia SG
    outlet (pzr note S-1). Tier 2: P_m within 1 % raw, within 0.5 % per unit of cited steam
    flow (the efficiency itself); change detector on the value. 0.83 gave 54.3 MW."""
    plant, x0, u0 = dca
    out = plant.outputs(x0, u0)
    assert plant.p.eta_turb == DCA2020.eta_turb_eff == 0.7779
    assert out["P_m"] == pytest.approx(DCA2020.P_gross, rel=0.01)
    per_cited_flow = out["P_m"] * DCA2020.m_S_cited / out["m_So"]
    assert per_cited_flow == pytest.approx(DCA2020.P_gross, rel=0.005)
    assert out["P_m"] / 1e6 == pytest.approx(50.86, abs=0.02)  # change detector


def test_flow_ladder_core_only():
    """Table 5.1-2 ladder on the flow law alone (constant T_avg 284.1 C, T_Ci solved so the
    core average sits on the program). Step 5a2 (gate Q6, D30 -> resolved (switch)): R_p
    fitted at 100 %, the Reynolds exponent b at 50 %; 75 % and 15 % are checks. Step 5e
    (2026-09-18, the live-density head): b = 0.498, the checks land at +0.17 % / -2.30 %
    (b = 0.543 and +0.21 / -2.86 % under the constant-beta_t head; constant R_p gave
    +2.3 / +5.2 / +11.6 %). Tier 1: both fit points and both checks within the proposal's
    5 %. Tier 2: pinned deviations (change detectors)."""
    core = ReactorCore(CORE_DCA2020)
    from scipy.optimize import brentq

    dev = []
    for f, m_fsar in LADDER:
        P = f * 160e6

        def t_avg_err(T_Ci, P=P):
            x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=12.755e6)
            return 0.5 * (T_Ci + x[4]) - FSAR["T_avg"]

        T_Ci = brentq(t_avg_err, 220.0, FSAR["T_avg"] - 0.05)
        x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=12.755e6)
        dev.append(core.flow(x[3], x[4], T_Ci, 12.755e6) / m_fsar - 1.0)
    dev = np.array(dev)
    assert abs(dev[3]) < 1e-3  # 100 %: the R_p fit point
    assert abs(dev[1]) < 1e-3  # 50 %: the b fit point
    assert abs(dev[2]) < 0.05  # 75 %: check, proposal tolerance
    assert abs(dev[0]) < 0.05  # 15 %: check, below the paper-1 envelope
    assert dev[:3] == pytest.approx([-0.023, 0.000, 0.002], abs=0.003)  # change detector (5e)
    assert dev[0] > -0.026  # 5e falsifiable: better than the constant form's -2.86 %


@pytest.mark.slow
def test_flow_ladder_coupled_constant_tavg():
    """Coupled plant on the constant-T_avg program at 50 / 75 / 100 % with steam flow
    proportional to power (feedwater-following); p_S is the solved variable. Step 5a2
    (driving_force="lmtd" D32, R_p_b D30): the flow deviations now match the core-only
    ladder fits/checks; the steam pressure FALLS at part load (3.44 / 3.38 / 3.01 MPa at
    100 / 75 / 50 %: sliding pressure) where the arith closure had it rising on
    second-law-violating rows (T_So 325 C above T_hot 297 C at 50 %); the SG pins T_So
    toward T_hot at low load (50 %: T_So = T_hot = 301.4 C, an effectiveness pinch,
    superheat 67.3 K); and 15 % has no three-region solution on this program (STATUS_LOG
    2026-08-30, step 5a2). Step 5d (interface_interp="cascade", STATUS_LOG 2026-09-02)
    reported the 50 % row LOST; audit C1 (STATUS_LOG 2026-09-02, C1) showed that was a
    cold-start artefact of the p_S scan -- the SG's cold start fails at the grid point
    below the root and the scan found no bracket -- and the warm-chained walk recovers the
    pinched row exactly (p_S 3.011 MPa, superheat 67.3 K, L3 17.0 m, T_So = T_hot 301.4 C,
    m_C 443.7 kg/s = the FSAR row; D31 (ii) corrected). 75 % / 100 % rows: p_S 3.381 / 3.443
    MPa, superheat 65.3 / 65.0 K, L3 12.06 / 7.70 m. Step-6 gate Q7 (2026-09-03, the
    correlation branch in the shipping preset): the 50 % row stays at the pinch (T_So 0.03 K
    below T_hot, p_S 3.009 MPa, L3 16.3 m), 75 % p_S 3.353 MPa / L3 11.7 m, superheat 67.3 /
    65.5 / 65.0 K. Tier 1: three-region solutions at 50 / 75 / 100 %, T_So <= T_hot (second
    law), the 50 % row AT the pinch, sliding pressure, superheat band; tier 2: pins. This
    is the 2016-STYLE program (m_S ~ P at the rated T_fw, p_S free), kept as the "2016
    program" row next to the plant's program below (H1)."""
    plant = Plant(PLANT_DCA2020)
    rows = []
    for f, m_fsar in LADDER[1:]:
        x0, u0, pl = plant.steady_state_at_tavg(f * 160e6, f * M_S_DCA2020, FSAR["T_avg"])
        out = pl.outputs(x0, u0)
        assert 0.5 * (x0[5] + x0[6]) == pytest.approx(FSAR["T_avg"], abs=1e-6)
        assert out["L3"] > 1.0
        assert out["T_So"] <= x0[5] + 1e-6  # second law: steam below the primary hot leg
        rows.append(
            (out["m_C"] / m_fsar - 1.0, out["superheat"], x0[9], out["T_So"], x0[5], out["L3"])
        )
    dev = np.array([r[0] for r in rows])
    assert dev == pytest.approx([0.000, 0.002, 0.0], abs=0.003)
    assert rows[2][2] == pytest.approx(3.4474e6, rel=2e-3)  # 100 %: the design pressure
    assert rows[0][2] < rows[1][2] < rows[2][2]  # p_S falls as power falls (sliding)
    assert rows[0][3] == pytest.approx(rows[0][4], abs=0.05)  # 50 %: T_So pinned to T_hot
    assert all(55.0 < r[1] < 70.0 for r in rows)
    assert [r[1] for r in rows] == pytest.approx([67.3, 65.3, 65.0], abs=0.3)  # detector
    # the superheated region GROWS as the power falls (tier 1; paper 1 Sec. 3.3, the user's
    # read N11 of 2026-11-19: the region that takes over the tube is this one, not L3 -> 0)
    assert rows[0][5] > rows[1][5] > rows[2][5]
    # change detectors for the digits that paper 1 Sec. 3.3 prints: 16.3 / 11.7 / 7.7 m of
    # the 24.2 m tube at 50 / 75 / 100 %, and the steam within 0.03 K of the hot leg at 50 %
    # (16.265 / 11.697 / 7.698 m and 0.026 K when written)
    assert [round(r[5], 1) for r in rows] == [16.3, 11.7, 7.7]
    assert 0.0 < rows[0][4] - rows[0][3] <= 0.03
    assert rows[0][2] == pytest.approx(3.011e6, rel=2e-3)  # 50 %: the recovered row (C1)
    # the 15 % absence (no three-region solution on this program) is reported by
    # validation/validate_plant_dca.py, not asserted here (user decision 2026-09-03: the two
    # no-solution scans cost 7.5 of the slow job's 12 min)


PROGRAM_ROWS = (0.50, 0.75, 1.00)  # user decision 2026-09-02: no rows below 50 %


def _program_ladder(plant, dp):
    rows = []
    for f in PROGRAM_ROWS:
        x0, u0, pl = plant.steady_state_on_program(
            f * dp.P, dp.p_S_program(f), dp.T_avg, dp.T_fw_program(f)
        )
        o = pl.outputs(x0, u0)
        rows.append(dict(f=f, x0=x0, u0=u0, pl=pl, o=o, approach=x0[5] - o["T_So"]))
    return rows


def test_part_load_on_the_plants_program():
    """H1 (FSAR SG note Sec. 5.3; user decisions 2026-09-03): the part-load rows on the
    PLANT's program -- p_S(P) given (DCA: the US460 line x 500/475 [A]), T_fw(P) the
    Stodola form on Fig. 10.1-2 [F], T_avg 284.1 C, the steam flow SOLVED -- at 50 / 75 /
    100 %. The 2016-style ladder above (m_S ~ P, rated T_fw, p_S free) stays as the "2016
    program" row. Tier 1: a three-region solution at every row; T_avg exact; p_S the
    program's; the PRIMARY side equals the flow-law ladder's (fixed by (P, T_avg) alone:
    m_C within 1e-6 of steady_state_at_tavg's, T_hot within 0.3 K of Table 5.1-2); second
    law; superheat and p_S inside the trip bands; the DCA carries no approach rule. Since
    the step-6 gate (Q7, 2026-09-03) the shipping preset runs the CORRELATION branch, so
    the conductances fall with the flows: approach T_hot - T_So 1.43 / 2.66 / 3.43 K,
    superheat 34.2 / 48.7 / 64.9 K, m_S 33.42 / 50.50 / 67.56 kg/s at 50 / 75 / 100 %
    (the FROZEN branch, SG_DCA2020_FROZEN, had the DCA at the effectiveness pinch on every
    row: 0.11 / 1.22 / 3.43 K, STATUS_LOG 2026-09-03); the 100 % row is identical in both
    by construction. The DCA point is 3.4 K from the pinch by design (note Sec. 5.1).
    Tier 2: pins."""
    plant = Plant(PLANT_DCA2020)
    dp = PLANT_DCA2020.design_point
    env = dp.envelope
    rows = _program_ladder(plant, dp)
    for r in rows:
        x0, o, f = r["x0"], r["o"], r["f"]
        assert 0.5 * (x0[5] + x0[6]) == pytest.approx(dp.T_avg, abs=1e-6)
        assert x0[9] == pytest.approx(dp.p_S_program(f), rel=1e-12)
        assert o["L3"] > 1.0 and o["T_So"] < x0[5]
        assert env.superheat_trip_low < o["superheat"] < env.superheat_trip_high
        assert env.p_S_trip_low < x0[9] < env.p_S_trip_high
        assert x0[5] == pytest.approx(dp.ladder_row(f).T_hot, abs=0.3)
        assert np.all(np.abs(r["pl"].rhs(0.0, x0, r["u0"])) <= 1e-8 * np.maximum(np.abs(x0), 1.0))
        assert math.isnan(env.min_approach(o["m_Si"], r["u0"][3]))
    # primary invariance: the same flow deviations from Table 5.1-2 as the 2016-program
    # ladder pins (its rows share (P, T_avg); the slow test above holds the 1e-3 pins)
    dev = [r["o"]["m_C"] / dp.ladder_row(r["f"]).m_P - 1.0 for r in rows]
    assert dev == pytest.approx([0.000, 0.002, 0.0], abs=0.003)
    assert [r["o"]["m_So"] for r in rows] == pytest.approx([33.42, 50.50, 67.56], abs=0.02)
    assert [r["o"]["superheat"] for r in rows] == pytest.approx([34.2, 48.7, 64.9], abs=0.1)
    assert [r["approach"] for r in rows] == pytest.approx([1.43, 2.66, 3.43], abs=0.05)
    assert [r["o"]["L3"] for r in rows] == pytest.approx([7.28, 7.23, 7.67], abs=0.03)
    # the frozen branch (the legacy switch value) at 50 %: at the pinch
    frozen = Plant(PLANT_DCA2020.with_(sg=SG_DCA2020_FROZEN))
    x0, u0, pl = frozen.steady_state_on_program(
        0.5 * dp.P, dp.p_S_program(0.5), dp.T_avg, dp.T_fw_program(0.5)
    )
    o = pl.outputs(x0, u0)
    assert x0[5] - o["T_So"] == pytest.approx(0.11, abs=0.05)
    assert o["superheat"] == pytest.approx(35.5, abs=0.1)


def test_eigenstructure(dca):
    """Same structure as the dissertation preset (STATUS_LOG 2026-08-26, cut 1e-10): the
    two exact pressurizer-mass zeros and the SG inventory zero under feedwater='follow';
    one further very slow stable mode at ~ -1.6e-9 1/s (the dissertation preset has it at
    -6.6e-9); the slowest thermal mode is -0.033 1/s; prompt kinetics the fastest."""
    plant, x0, u0 = dca
    ev = np.linalg.eigvals(plant.jacobian(x0, u0))
    zeros = np.abs(ev) < 1e-10
    assert zeros.sum() == 3
    rest = ev.real[~zeros]
    assert np.all(rest < 0.0)
    assert np.sum(rest > -1e-6) == 1  # the ~1e-9 mode
    # step 5c: the xenon pair (~ -lam_I, -lam_Xe_eff = -2.9e-5 / -6.3e-5 1/s) is the only
    # occupant of the hour-scale band; before 5c this band was empty
    assert np.sum((rest <= -1e-6) & (rest > -1e-3)) == 2
    assert ev.real.min() < -100.0  # prompt kinetics


def test_static_power_coefficient_reported_against_fsar_fig_4_3_16():
    """alpha_C = -3.4e-4 /K read off Fig. 4.3-13 at HFP (Q2) gives a 100 % static power
    coefficient of -15.0 pcm/% (fixed T_Ci, core steady states 1 % apart; -15.9 until step
    5e: the live-density head answers a power rise with more flow, so the coolant share
    fell -7.5 -> -6.7), ON the least-negative reading of FSAR Rev. 5 Fig. 4.3-16 (-15.1 ..
    -24.1) -- REPORTED, not asserted, as the US460 one is against Fig. 4.3-17 (review
    2026-09-18 W1 (a); the split in `test_fsar_core_cited_numbers`). The pin is a change
    detector."""
    core = ReactorCore(CORE_DCA2020)
    u = (0.0, CORE_DCA2020.T_Ci0, CORE_DCA2020.p_P0)
    xa, _ = core.steady_state(P=160e6, T_Ci=u[1], p_P=u[2])
    xb, _ = core.steady_state(P=158.4e6, T_Ci=u[1], p_P=u[2])
    pc = (core.reactivity(xa, u) - core.reactivity(xb, u)) * 1e5
    print(f"\nDCA fixed-inlet PC(100 %) = {pc:.2f} pcm/%; FSAR Fig. 4.3-16 band -15.1 .. -24.1")
    # -15.0 until step 5g (2026-11-06, D47: UA_FC 662 -> 707 kW/K from the FSAR's own Ch. 15
    # fuel temperature; the fuel share -8.29 -> -7.78, the total 0.6 pcm/% outside the band's
    # least-negative reading on the weak side -- reported, core note Sec. 5.3 addendum)
    assert pc == pytest.approx(-14.5, abs=0.2)


def test_legacy_presets_untouched():
    """v0.4.0 guardrail: the dissertation preset's coupled steady state does not move."""
    x0, u0, _ = Plant(PLANT_DISSERTATION).steady_state()
    assert x0[5] == pytest.approx(290.3, abs=0.1)
    assert x0[6] == pytest.approx(244.9, abs=0.1)
    assert PLANT_DISSERTATION.sg.htc_scale == (1.0, 1.0)
    assert PLANT_DISSERTATION.sg.driving_force == "arith"  # step 5a2 guardrail
    assert PLANT_DISSERTATION.core.R_p == pytest.approx(1.0212e-2)
    assert PLANT_DISSERTATION.core.R_p_b == 0.0  # step 5a2 guardrail (constant R_p)
    assert PLANT_DISSERTATION.xenon is None  # step 5c guardrail (exact 2016 state vector)


def test_dca_point_energy_balance_numbers():
    """The 160 MW steam flow is +0.73 % over the cited 532,300 lbm/hr (67.07 kg/s): the
    FSAR's own SG duty is 159.1 MW. Change detector on the derived constant."""
    assert M_S_DCA2020 == pytest.approx(67.5565, abs=1e-3)
    assert M_S_DCA2020 / 67.07 - 1.0 == pytest.approx(0.00725, abs=1e-4)
    # and the cited primary pair closes to 160 MW at 587 kg/s
    dh = props.h_pT(12.755e6, 310.1) - props.h_pT(12.755e6, 258.1)
    assert 587.0 * dh / 160e6 == pytest.approx(1.0, abs=0.005)
