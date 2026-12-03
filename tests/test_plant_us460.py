"""PLANT_US460 (step 5b): interface, coupled steady state against the FSAR Rev. 2 design
point, the Table 5.1-2 flow ladder, eigenstructure, and the +12 % steam-flow step
(App. D.4 15.1.3, a labelled qualitative number).

Tolerances are the proposal's (docs/proposals/step5-presets.md Sec. 5.3 via Sec. 5.5),
set before the numbers were known, except T_cold: the Rev. 2 pair itself carries only
247.9 of 250 MW (survey App. C, 99.2 %), a 0.65 K equivalent, so the +-0.5 K premise
under-counts the FSAR's own rounding -- widened to +-0.7 K and recorded (STATUS_LOG
2026-09-01). Pinned values are labelled change detectors."""

import numpy as np
import pytest

from smrsim import (
    CORE_DCA2020,
    CORE_US460,
    M_S_US460,
    PLANT_US460,
    SG_US460_FROZEN,
    XENON_US460,
    Plant,
    ReactorCore,
    props,
)
from smrsim.core import ALPHA_C_US460_BAND, ALPHA_C_US460_CH15
from smrsim.design_points import US460

# the FSAR Rev. 2 point and the Table 5.1-2 ladder from the design-point record (audit C3):
# T_hot 598.8 F = 314.889 C, T_cold 481.2 F, T_avg 540.0 F, T_So 542.2 F (Ch. 10, Q8 (a))
FSAR = dict(
    T_hot=US460.T_hot,
    T_cold=US460.T_cold,
    T_avg=US460.T_avg,
    m_P=US460.m_P,
    T_So=US460.T_So,
    superheat=44.8,
)
LADDER = tuple((row.frac, row.m_P) for row in US460.ladder)  # 20 / 50 / 75 / 100 %
P_P = US460.p_P


@pytest.fixture(scope="module")
def us460():
    x0, u0, plant = Plant(PLANT_US460).steady_state()
    return plant, x0, u0


def test_interface_and_equilibrium(us460):
    plant, x0, u0 = us460
    # 29 states: 20 + xenon (5c) + five precursors (6.1b) + T_v, h_l (6.1c)
    assert plant.nx == 29 and x0.shape == (29,) and u0.shape == (7,)
    assert x0[20:22] == pytest.approx([1.0, 1.0], abs=1e-12)  # xenon; precursors follow
    dx = plant.rhs(0.0, x0, u0)
    assert np.all(np.abs(dx) <= 1e-8 * np.maximum(np.abs(x0), 1.0))
    out = plant.outputs(x0, u0)
    assert abs(out["rho"]) < 1e-12
    assert out["Q_SG"] == pytest.approx(x0[0], rel=1e-6)  # enthalpy-form closure (D24)
    assert out["m_So"] == pytest.approx(M_S_US460, rel=1e-12)
    M, F = plant.mass_matrix_and_forcing(x0, u0)
    assert np.allclose(np.linalg.solve(M, F), dx, atol=1e-9)


def test_design_point_matches_the_fsar(us460):
    """Three fitted numbers (R_p, f, the 250 MW steam flow) against the checked ones."""
    plant, x0, u0 = us460
    out = plant.outputs(x0, u0)
    assert x0[5] == pytest.approx(FSAR["T_hot"], abs=0.5)
    # T_cold: +-0.7 K, not the Sec. 5.3 +-0.5 (module docstring; model lands at -0.58 K,
    # the FSAR pair's own 0.8 % energy imbalance)
    assert x0[6] == pytest.approx(FSAR["T_cold"], abs=0.7)
    assert 0.5 * (x0[5] + x0[6]) == pytest.approx(FSAR["T_avg"], abs=0.5)
    assert out["m_C"] == pytest.approx(FSAR["m_P"], rel=0.005)
    assert out["T_So"] == pytest.approx(FSAR["T_So"], abs=0.5)
    assert out["superheat"] == pytest.approx(FSAR["superheat"], abs=2.0)  # the Q5-4 margin
    assert x0[17] == pytest.approx(P_P)
    # geometry-derived lags at 726.8 kg/s (DCA: 21.4 / 22.2 at 587)
    assert out["tau_HL"] == pytest.approx(17.0, abs=0.2)
    assert out["tau_DR"] == pytest.approx(19.9, abs=0.2)


def test_turbine_point_returns_the_printed_gross_output(us460):
    """H-P2 (pzr note Sec. 3.5, Q16 answered): eta_turb = 0.8135 from the SG-outlet state
    (stream 1) to the Table 10.1-2 condenser (0.950 psia) returns the printed 79.993 MWe with
    the printed 814,046 lb/h. The preset gives 80.21 MW (+0.27 % = its steam flow, the 250 MW
    balance over the cited flow). Tier 2: within 0.5 % raw and per unit of cited steam flow;
    change detector on the value. 0.83 gave 81.8 MW."""
    plant, x0, u0 = us460
    out = plant.outputs(x0, u0)
    assert plant.p.eta_turb == US460.eta_turb_eff == 0.8135
    assert out["P_m"] == pytest.approx(US460.P_gross, rel=0.005)
    per_cited_flow = out["P_m"] * US460.m_S_cited / out["m_So"]
    assert per_cited_flow == pytest.approx(US460.P_gross, rel=0.005)
    assert out["P_m"] / 1e6 == pytest.approx(80.21, abs=0.02)  # change detector


def test_flow_ladder_core_only():
    """Table 5.1-2 ladder on the flow law alone (constant T_avg 282.22 C). R_p fitted at
    100 %, b at 50 %; 75 % and 20 % are checks: -0.06 % / -0.31 % with b = 0.201 under the
    live-density head (step 5e, 2026-09-18; +0.08 / -1.07 % with b = 0.293 under the
    constant-beta_t head). Tier 1: all within the proposal's 5 %; tier 2: pinned deviations
    (change detectors)."""
    core = ReactorCore(CORE_US460)
    from scipy.optimize import brentq

    dev = []
    for f, m_fsar in LADDER:
        P = f * 250e6

        def t_avg_err(T_Ci, P=P):
            x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
            return 0.5 * (T_Ci + x[4]) - FSAR["T_avg"]

        T_Ci = brentq(t_avg_err, 200.0, FSAR["T_avg"] - 0.05)
        x, _ = core.steady_state(P=P, T_Ci=T_Ci, p_P=P_P)
        dev.append(core.flow(x[3], x[4], T_Ci, P_P) / m_fsar - 1.0)
    dev = np.array(dev)
    assert abs(dev[3]) < 1e-3  # 100 %: the R_p fit point (on the T_avg program)
    assert abs(dev[1]) < 1e-3  # 50 %: the b fit point
    assert abs(dev[2]) < 0.05  # 75 %: check
    assert abs(dev[0]) < 0.05  # 20 %: check, the envelope floor
    assert dev[:3] == pytest.approx([-0.003, 0.000, -0.001], abs=0.003)  # change detector (5e)
    assert dev[0] > -0.008  # 5e falsifiable: better than the constant form's -1.07 %


@pytest.mark.slow
def test_flow_ladder_coupled_constant_tavg():
    """Coupled plant on the constant-T_avg program at 50 / 75 / 100 %. Findings (STATUS_LOG
    2026-09-01): on THIS design p_S RISES at part load (4.74 / 4.09 / 3.30 MPa at 50 / 75 /
    100 % since step 5d; 4.81 / 4.25 / 3.30 at 5b) -- the opposite of the DCA's sliding
    pressure -- because the US460 design point has less superheat headroom (44.8 K vs 65 K)
    and the SG pins T_So toward T_hot at low load (50 %: T_So 302.3 C vs T_hot 303.6 C, an
    effectiveness pinch, physical); and 20 % has NO three-region constant-T_avg solution
    (like the DCA's 15 %). The 100 % program pressure is 3.296 MPa, +0.6 % over the 3.275
    design value (the model's T_avg residual). Step 5d moved the part-load superheater
    lengths (L3 5.61 / 2.97 / 2.45 m; 5b: 7.88 / 3.59 / 2.72) and superheats by <= 0.2 K.
    Tier 1: three-region solutions, second law, superheat band; tier 2: pins. This is the
    2016-STYLE program (m_S ~ P at the rated T_fw, p_S free), kept as the "2016 program"
    row next to the plant's program below (H1)."""
    plant = Plant(PLANT_US460)
    rows = []
    for f, m_fsar in LADDER[1:]:
        x0, u0, pl = plant.steady_state_at_tavg(f * 250e6, f * M_S_US460, FSAR["T_avg"])
        out = pl.outputs(x0, u0)
        assert 0.5 * (x0[5] + x0[6]) == pytest.approx(FSAR["T_avg"], abs=1e-6)
        assert out["L3"] > 1.0
        assert out["T_So"] <= x0[5] + 1e-6  # second law: steam below the primary hot leg
        rows.append((out["m_C"] / m_fsar - 1.0, out["superheat"], x0[9]))
    dev = np.array([r[0] for r in rows])
    assert dev == pytest.approx([0.000, 0.001, 0.001], abs=0.003)
    assert rows[2][2] == pytest.approx(3.296e6, rel=2e-3)  # 100 % program pressure
    assert rows[0][2] > rows[1][2] > rows[2][2]  # p_S RISES as power falls (this design)
    assert all(40.0 < r[1] < 46.0 for r in rows)
    assert [r[1] for r in rows] == pytest.approx([41.7, 42.5, 44.6], abs=0.3)  # detector
    # the 20 % absence (no three-region solution on this program) is reported by
    # validation/validate_plant_us460.py, not asserted here (user decision 2026-09-03)


PROGRAM_ROWS = (0.50, 0.75, 1.00)  # user decision 2026-09-02: no rows below 50 %


def _program_ladder(plant, dp):
    rows = []
    for f in PROGRAM_ROWS:
        x0, u0, pl = plant.steady_state_on_program(
            f * dp.P, dp.p_S_program(f), dp.T_avg, dp.T_fw_program(f)
        )
        o = pl.outputs(x0, u0)
        rows.append(
            dict(
                f=f,
                x0=x0,
                u0=u0,
                pl=pl,
                o=o,
                approach=x0[5] - o["T_So"],
                approach_min=dp.envelope.min_approach(o["m_Si"], u0[3]),
            )
        )
    return rows


def test_part_load_on_the_plants_program():
    """H1 (FSAR SG note Sec. 5.2-5.3; user decisions 2026-09-03): the part-load rows on the
    PLANT's program -- p_S(P) the printed Ch. 15 line (709 / 592 / 475 psia), T_fw(P) the
    Stodola form with the load exponent through the printed 20 % point [F] (102.6 / 113.2 /
    121.1 C; step-6 gate Q10), T_avg 540 F, the steam flow SOLVED -- at 50 / 75 / 100 %;
    the 2016-style ladder above stays as the "2016 program" row. Tier 1: a three-region
    solution at every row; T_avg exact; p_S the program's; the primary side equals the
    flow-law ladder's (m_C within 1e-6 of steady_state_at_tavg's, T_hot within 0.3 K of
    Table 5.1-2); second law; superheat and p_S inside the trip bands; EVERY row in Region
    2 of the Fig. 5.4-16 DWO rule (approach 9.2 / 20.6 / 29.8 K vs 3.8 / 7.4 / 11.1 K
    required) since the step-6 gate (Q7): the shipping preset runs the correlation branch
    at the fitted f, so the conductances fall with the flows. The FROZEN branch
    (SG_US460_FROZEN, the legacy switch value) keeps the H1 finding (STATUS_LOG
    2026-09-03): its 50 % row sits inside the boundary (approach 1.4 K vs 3.7 required,
    Region 1) because conductances frozen at 100 % do not fall with the flows. Tier 2:
    pins (m_S 50.44 / 76.55 / 102.63 kg/s, superheat 31.9 / 37.5 / 46.6 K)."""
    plant = Plant(PLANT_US460)
    dp = PLANT_US460.design_point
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
        assert r["approach"] >= r["approach_min"]  # Region 2 on every row
    # primary invariance: the same flow deviations from Table 5.1-2 as the 2016-program
    # ladder pins (its rows share (P, T_avg); the slow test above holds the 1e-3 pins)
    dev = [r["o"]["m_C"] / dp.ladder_row(r["f"]).m_P - 1.0 for r in rows]
    assert dev == pytest.approx([0.000, 0.001, 0.001], abs=0.003)
    assert [r["approach_min"] for r in rows] == pytest.approx([3.78, 7.40, 11.06], abs=0.05)
    assert [r["approach"] for r in rows] == pytest.approx([9.16, 20.64, 29.80], abs=0.05)
    assert [r["o"]["m_So"] for r in rows] == pytest.approx([50.44, 76.55, 102.63], abs=0.02)
    assert [r["o"]["superheat"] for r in rows] == pytest.approx([31.9, 37.5, 46.6], abs=0.1)
    assert [r["o"]["L3"] for r in rows] == pytest.approx([3.55, 2.70, 2.60], abs=0.03)
    # the frozen branch (the legacy switch value) at 50 %: inside the boundary (Region 1)
    frozen = Plant(PLANT_US460.with_(sg=SG_US460_FROZEN))
    x0, u0, pl = frozen.steady_state_on_program(
        0.5 * dp.P, dp.p_S_program(0.5), dp.T_avg, dp.T_fw_program(0.5)
    )
    o = pl.outputs(x0, u0)
    approach = x0[5] - o["T_So"]
    assert approach < env.min_approach(o["m_Si"], u0[3])
    assert approach == pytest.approx(1.41, abs=0.05)
    assert o["superheat"] == pytest.approx(39.6, abs=0.1)


def test_eigenstructure(us460):
    """Same structure as the DCA preset: 3 zeros (pressurizer mass pair + SG inventory
    under feedwater='follow'), one ~1e-9 mode, the xenon pair alone in the hour band,
    prompt kinetics fastest (-213 1/s at Lambda = 30 us; DCA -321 at 18.35 us)."""
    plant, x0, u0 = us460
    ev = np.linalg.eigvals(plant.jacobian(x0, u0))
    zeros = np.abs(ev) < 1e-10
    assert zeros.sum() == 3
    rest = ev.real[~zeros]
    assert np.all(rest < 0.0)
    assert np.sum(rest > -1e-6) == 1
    assert np.sum((rest <= -1e-6) & (rest > -1e-3)) == 2  # xenon (step 5c)
    assert ev.real.min() < -100.0


def test_us460_point_energy_balance_numbers():
    """Change detectors on the derived constants and the FSAR pair's own closure."""
    assert M_S_US460 == pytest.approx(102.8518, abs=1e-3)  # 250 MW balance
    assert M_S_US460 / 102.568 - 1.0 == pytest.approx(0.00277, abs=2e-4)  # vs 814,046 lb/h
    # the cited primary pair carries 99.2 % of rated (survey App. C verification)
    dh = props.h_pT(P_P, FSAR["T_hot"]) - props.h_pT(P_P, FSAR["T_cold"])
    assert 726.8 * dh / 250e6 == pytest.approx(0.992, abs=0.005)
    assert PLANT_US460.xenon is XENON_US460
    assert XENON_US460.P0 == 250e6 and XENON_US460.phi0 == 2.5e13  # Q11 assumptions


def test_loop_law_cross_design_check():
    """W2 (review 2026-09-02 R2): the loop-law analog of the f_US460 / f_DCA check. The DCA
    law (R_p, b, m0) at the US460 point and the US460 law at the DCA point each miss the
    other's FSAR flow by a few per cent -- two fits, not one law with two operating points
    (b 0.50 vs 0.20 for the same carried riser geometry and dL; 0.54 vs 0.29 until step
    5e). Tier 1: both within 6 % (what paper 1 will claim; 5 % until 5e: the US460 law at
    the DCA point now misses by +5.6 %, was +4.9 %); tier 2: pins (change detectors)."""

    def flow_with(cp_point, cp_law, P0):
        cp = cp_point.with_(R_p=cp_law.R_p, R_p_b=cp_law.R_p_b, R_p_m0=cp_law.R_p_m0)
        core = ReactorCore(cp)
        x, _ = core.steady_state(P=P0, T_Ci=cp.T_Ci0, p_P=cp.p_P0)
        return core.flow(x[3], x[4], cp.T_Ci0, cp.p_P0)

    # each law reproduces its own fit point (guards the construction of the check)
    assert flow_with(CORE_US460, CORE_US460, 250e6) == pytest.approx(726.8, abs=0.1)
    assert flow_with(CORE_DCA2020, CORE_DCA2020, 160e6) == pytest.approx(587.0, abs=0.1)
    dev_us = flow_with(CORE_US460, CORE_DCA2020, 250e6) / 726.8 - 1.0
    dev_dca = flow_with(CORE_DCA2020, CORE_US460, 160e6) / 587.0 - 1.0
    assert abs(dev_us) < 0.06 and abs(dev_dca) < 0.06
    assert dev_us == pytest.approx(-0.035, abs=0.003)  # -0.030 until 5e
    assert dev_dca == pytest.approx(0.056, abs=0.003)  # +0.049 until 5e
    assert CORE_US460.R_p / CORE_DCA2020.R_p == pytest.approx(0.816, abs=0.005)  # 0.832 (5e)


def _power_coeff(cp, P0):
    """Static power coefficient d rho_fb / dP [pcm/%]: core steady states 1 % apart at the
    preset's reference inlet temperature and pressure (fixed T_Ci)."""
    core = ReactorCore(cp)
    u = (0.0, cp.T_Ci0, cp.p_P0)
    xa, _ = core.steady_state(P=P0, T_Ci=cp.T_Ci0, p_P=cp.p_P0)
    xb, _ = core.steady_state(P=0.99 * P0, T_Ci=cp.T_Ci0, p_P=cp.p_P0)
    return (core.reactivity(xa, u) - core.reactivity(xb, u)) * 1e5


def test_static_power_coefficient_reported_against_fsar_fig_4_3_17():
    """REPORT, not a pin to the band (H2-alpha, 2026-09-02; D33 second amendment). alpha_C
    is now Fig. 4.3-15's MTC envelope midpoint at 100 % (beta_BOC), the DCA route; the
    fixed-inlet static power coefficient then sits at -37.4 pcm/% (step 5e, 2026-09-18:
    inside Fig. 4.3-17's -25 .. -40 band; -40.4 at its most-negative edge until 5e), because
    the band constrains the sum of the model's too-weak Doppler share (-15.1 vs the
    FSAR-implied -23.5) and its too-strong fixed-inlet moderator weight (0.26 vs 0.14 K/%,
    0.29 until 5e; docs/notes/fsar_core/ Sec. 3.4) -- the UA_FC question of the step-6
    gate. What IS pinned: the alpha_C-independent fuel part and the linearity in alpha_C
    (the split), and the values at the sensitivity pair and the Ch. 15 coefficient as
    change detectors. W1's band-midpoint pin (-32.5 at -5.94e-4 /K) is history (D33)."""
    # re-pinned 2026-11-06 (step 5g, D47: UA_FC 662 -> 829 kW/K from the FSAR's own Ch. 15
    # fuel temperature; the fuel share -15.10 -> -12.19, the total -37.4 -> -34.5, the pair
    # -18.1 / -56.7 -> -15.2 / -53.8, the Ch. 15 value -46.3 -> -43.4, the 5b value -44.8 ->
    # -41.9; core note Sec. 5.3 addendum)
    pc = _power_coeff(CORE_US460, 250e6)
    fuel = _power_coeff(CORE_US460.with_(alpha_C=0.0), 250e6)
    assert fuel == pytest.approx(-12.19, abs=0.05)  # Doppler share, independent of alpha_C
    assert (pc - fuel) / CORE_US460.alpha_C == pytest.approx(0.2577e5, rel=2e-3)  # K/% x 1e5
    assert pc == pytest.approx(-34.5, abs=0.1)  # change detector: the number, not the band
    print(f"\nUS460 static power coefficient {pc:.1f} pcm/% vs Fig. 4.3-17 -25 .. -40 (report)")
    lo, hi = (_power_coeff(CORE_US460.with_(alpha_C=a), 250e6) for a in ALPHA_C_US460_BAND)
    assert (lo, hi) == pytest.approx((-15.2, -53.8), abs=0.2)  # sensitivity pair (5e; 5g)
    assert _power_coeff(CORE_US460.with_(alpha_C=ALPHA_C_US460_CH15), 250e6) == pytest.approx(
        -43.4, abs=0.2
    )
    assert _power_coeff(CORE_US460.with_(alpha_C=-1.152e-3), 250e6) == pytest.approx(
        -41.9, abs=0.2
    )  # the 5b value (-48.8 at 5b, < -45 until 5e, -44.8 until 5g)


def test_steam_flow_step_is_qualitatively_right(us460):
    """+12 % steam-flow step from 100 % (App. D.4, 15.1.3), uncontrolled: the power rises
    monotonically to a new plateau; there is NO overshoot to time (review 2026-09-02 R3 /
    W3). The FSAR's 49 s is the time of an overshoot maximum in a biased NRELAP5 run from
    95 % power, quoted next to the model's 90 % rise time as a labelled qualitative
    number, no pass band. With the H2-alpha alpha_C (-8.64e-4 /K, 2026-09-02) the model
    reaches 90 % of its settled +4.8 % at ~33 s (W1's -5.94e-4: +4.6 % at 44 s; the 5b
    alpha_C gave +4.7 % with a 0.05 % overshoot at 58 s, the "peak" of STATUS_LOG
    2026-09-01) -- the settled rise is set by the SG and the valve law, the speed by the
    MTC (review 2026-09-02 A6). Step 5d: the
    cascade's fast interface transient (D31 known price) puts a -0.23 % power DIP at
    ~1.2 s, recovered by 3 s (-0.32 % with the H2-alpha alpha_C) -- the primary outlet
    swings +2.8 K for under a second when
    the region boundaries jump (absent under the legacy interpolation); pinned as a change
    detector. Step-6 gate Q7 (correlation branch, conductances falling with the flows):
    the plateau moves +4.8 -> +5.3 %, the dip -0.32 -> -0.40 %, t90 33 -> 34 s; the six
    delayed groups (6.1b, Q4) move the dip to -0.44 % and t90 to 35 s; the live-density
    head (step 5e) moves t90 to 38 s (the flow answers the rise, the MTC lever is
    slower). Tier 1: no
    overshoot above the plateau, settled by 300 s, tens-of-seconds class, dip below 0.5 %
    and over by 5 s; tier 2: pins."""
    plant, x0, u0 = us460
    u_step = np.array(u0, float)
    u_step[2] *= 1.12
    t, X = plant.simulate(x0, lambda t: u_step, t_end=300.0, dt_out=0.1)
    dP = X[:, 0] / X[0, 0] - 1.0
    assert abs(dP[-1] - dP[int(np.argmin(np.abs(t - 240.0)))]) < 1e-3  # settled
    assert dP.max() <= dP[-1] * 1.001  # no overshoot: the plateau is the maximum
    assert dP.min() > -0.005 and np.all(dP[t >= 5.0] > 0.0)  # the early dip: small, over by 5 s
    # change detector (5d; H2-alpha; Q7; Q4; step 5f D42: the surge's moving-boundary term
    # removes the pressure spike at the step, the dip -0.44 -> -0.36 %; until then -0.0044)
    assert dP.min() == pytest.approx(-0.0036, abs=0.0005)
    assert t[int(np.argmin(dP))] == pytest.approx(1.2, abs=0.5)
    t90 = t[int(np.argmax(dP >= 0.9 * dP[-1]))]
    assert 20.0 < t90 < 90.0  # the qualitative class (FSAR: 49 s to its peak)
    assert dP[-1] == pytest.approx(0.053, abs=0.005)  # change detector (H2-alpha; Q7: was 0.048)
    assert t90 == pytest.approx(38.2, abs=2.0)  # change detector (5e; Q4 34.9; Q7 34.0)
