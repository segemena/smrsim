"""Fakhraei et al. 2024 (PNE 170:105128, "DYSN") study note (docs/notes/dysn2024/, Sec. 10
cited-numbers block; hand-off H-D1, STATUS_LOG 2026-09-10 (Cowork, the DYSN note)):
their Table 5 point [P] closed with IAPWS-IF97 (the DYSN column is open by 2.1 %, the RELAP5
column closes -- F-1); their Table 6 kinetics / feedback set = the FSAR Table 4.3-2 bounding
sets the presets carry, their transients run at MTC = 0 (F-2); their Fig. 5 SG geometry = the
Table 5.4-2 set of `SG_DCA2020`; the SG row and the two plant rows of the validation table
(F-4 rule); UA_FC by their lumped-rod route at the DCA rod geometry, bracketing the carried
2016 value (F-4); the fixed-inlet power coefficients of the two sets; and -- `slow` -- their
three RELAP5-compared ramps on PLANT_DCA2020 with the shipped and the BOC set, with the
buoyancy check that files `D40` (F-3).

Falsifiable pins (the note says so): the Table 5 closures 1.0096 / 0.9889 (DYSN) and
0.9971 / 0.9976 (RELAP5) and the energy-balance readings; the Table 6 identities with
`ALPHA_F_DCA2020_CH15` / `ALPHA_C_DCA2020_CH15` / `CORE_DCA2020` (to 4 digits); the
geometry identity (N, d_o, d_i, L to the print's rounding, the area to 0.2 %); every port
closure lands the steam 5-7 K ABOVE their 302.88 C at a fixed primary inlet (F-5); the
program row's primary within 0.2 K of theirs; the UA_FC bracket 605 < 662 < 1,043 kW/K and
that the route never reaches the core note's 300-450; the BOC-set reactivity ramp within
1.5 MW of DYSN's -7.4 MW at 500 s while the shipped set moves the power < 1.5 MW; the
buoyancy signs (the IAPWS head falls, the model's rises, the flow rises) and -- H-D4,
2026-09-17, validation/validate_plant_dca_dysn.py -- the head gap on all six ramps: every
ramp cools the loop and the model's head gains 0.9-1.3 %-points per kelvin of it over the
IAPWS head (D40's spurious buoyancy is linear in the level shift). CHANGE DETECTORS
(labelled): the three SG closure rows, the two plant rows, the power coefficients, the six
ramps' headline numbers at commit 10a61dc (the tracked `dysn2024_closure_output.txt`)."""

import math
import warnings

import numpy as np
import pytest

from smrsim import ReactorCore, props
from smrsim import units as U
from smrsim.core import ALPHA_C_DCA2020_CH15, ALPHA_F_DCA2020_CH15, CORE_DCA2020, CoreParams
from smrsim.design_points import DCA2020, R_FOUL_INNER
from smrsim.plant import PLANT_DCA2020, Plant
from smrsim.steam_generator import (
    M_S_DCA2020,
    SG_DCA2020,
    SG_DCA2020_UNFITTED,
    SteamGenerator,
)

K0 = 273.15

# ---------------------------------------------------------------- the note's block (Sec. 10)
DYSN2024 = dict(
    # Table 5 [P]: (design data, RELAP5, DYSN)
    P=(160e6, 158.1e6, 160e6),
    T_out_K=(585.93, 586.13, 583.91),
    T_in_K=(533.71, 535.79, 531.69),
    T_fw_K=421.87,
    p_P=(12.76e6, 12.75e6, 12.76e6),
    T_So_K=((574.82, 580.37), 573.20, 576.03),
    p_S=(3.447e6, 3.447e6, 3.448e6),
    m_S=67.07,
    m_P=(587.0, 587.5, 587.41),
    # Table 6 [P] (BOC, EOC)
    DTC=(-2.934e-5, -3.726e-5),
    MTC=(0.0, -5.85e-4),
    beta=(0.0059, 0.0052),
    Lambda=(1.835e-5, 2.191e-5),
    # Fig. 5 table [P]
    n_SG=2,
    N_per_SG=690,
    d_o=1.59e-2,
    t_wall=0.127e-2,
    L=24.2,
    A_HT=1665.57,
    R_foul=1.763e-5,
    f_d=0.9587,
    n_ODE=56,
    L1_100=3.15,
    L1_fw_minus10K=3.44,  # [P] text
    run_s_relap5=(1911.9, 2219.1, 2297.6),
    run_s_dysn=(14.9, 18.4, 15.4),  # [P]
    rho_ramp=-3.5e-4,
    fw_ramp=(67.07, 70.4),
    T_fw_ramp_K=(421.87, 411.87),  # [P] Figs. 10 / 12 / 14
    # [D] script Sec. 1: closures (primary / secondary duty over the printed power)
    closure_dysn=(1.0096, 0.9889),
    closure_relap5=(0.9971, 0.9976),
    closure_design_primary=1.0171,
    T_out_eb_K=583.49,
    T_So_eb_K=586.18,  # the 160-MW energy-balance values
    superheat=(61.18, 58.36),
    T_sat_C=241.70,
    # [D] script Secs. 2-3 (smrsim at 10a61dc)
    sg_row=(2.81, 13.27, 8.12, 307.88, 259.39, 159.10),  # SG_DCA2020 in their assignment
    sg_f1_clean=(2.56, 12.08, 9.56, 309.63, 259.29, 159.41),
    sg_f1_eoc=(2.70, 12.85, 8.66, 308.92, 259.33, 159.29),
    # the two plant rows and the power coefficients re-pinned 2026-09-18 (step 5e, the
    # live-density loop law); until then (10a61dc): assignment T_HL 314.91, T_DR 263.39,
    # m_C 578.99, T_So 313.06, L (2.61, 12.23, 9.37); program m_S 67.48, T_HL 310.57, T_DR
    # 258.73, m_C 586.08, T_So 307.39, L (2.85, 13.47, 7.88); shipped (-8.3, -7.5)
    # re-pinned 2026-11-05 (step 5f, D44: the SG sees the imposed p_P), until then T_HL
    # 314.76, T_DR 264.64, m_C 594.06, T_So 313.06, L (2.56, 12.09, 9.56); the program
    # row (nominal p_P) does not move
    plant_row_assignment=dict(
        T_HL=314.74, T_DR=264.60, m_C=594.02, T_So=313.03, L=(2.56, 12.10, 9.55)
    ),
    plant_row_program=dict(
        m_S=67.49, T_HL=310.50, T_DR=258.80, m_C=587.73, T_So=307.33, L=(2.85, 13.47, 7.88)
    ),
    # [D] script Secs. 4-5
    # re-pinned 2026-11-06 (step 5g, D47: UA_FC 662 -> 707 kW/K); (-8.3, -6.7) / (-7.3, 0.0)
    # until then
    power_coeff_pcm_per_pct=dict(shipped=(-7.8, -6.7), dysn_boc=(-6.9, 0.0)),
    UA_FC_route_kW_K=dict(h_g_2000=605, h_g_He_3634=854, h_g_5678=1043),
    UA_FC_carried=661.7,  # the 2016 value, carried by CORE_DCA2020 until step 5g
    UA_FC_shipped=707.2,  # step 5g (2026-11-06): DCA2020.ua_fc, the FSAR Fig. 15.2-12 read
    h_s_W_m2K=11703,
    Re=7.497e4,
    Pr=0.844,
    # [F] Figs. 11 / 13 / 15 (deviations; DYSN, RELAP5)
    fig=dict(
        rho=dict(
            dP_500=(-7.4, -7.0),
            dP_1500=(-5.8, -5.0),
            dP_peak=(1.5, 1.5),
            dTso=(-27.0, -22.5),
            dmC_1500=(-2.0, -2.2),
            dpP=(-0.38, -0.46),
        ),
        fw5=dict(dP_1500=(3.1, 2.7), dTso=(-24.2, -23.8), dmC_1500=(4.2, 8.3), dpP=(-0.24, -0.36)),
        tfw=dict(dP_1500=(1.7, 1.9), dTso=(-5.2, -11.5), dmC_1500=(2.4, 4.4), dpP=(-0.14, -0.26)),
    ),
    # [D] script Sec. 6 (smrsim shipped, smrsim BOC set), deviations at 500 / 1500 s;
    # re-pinned 2026-09-18 (step 5e, the live-density loop law); until then (10a61dc):
    # rho dP_500 (-0.98, -6.38), dP_1500 (-0.13, -2.80), dP_peak (0.87, 3.56), dTso (-1.1,
    # -16.5), dmC_1500 (+1.2, +11.1), dpP (-0.065, -0.735); fw5 dP_1500 (7.23, 5.05), dTso
    # (-2.4, -15.7), dmC_1500 (+12.2, +19.1), dpP (-0.064, -0.531); tfw dP_1500 (2.86, 2.30),
    # dTso (-0.3, -4.3), dmC_1500 (+4.8, +8.8), dpP (-0.021, -0.243), L1 (2.61, 2.75, 2.92)
    # re-pinned 2026-11-05 (step 5f, D42: the surge's moving-boundary term changes the
    # primary-pressure path of the ramps and, through alpha_P, their power); until then:
    # rho dP_500 (-1.00, -6.35), dP_1500 (-0.12, -2.62), dP_peak (0.91, 3.77), dTso (.., -15.42),
    # dpP (-0.067, -0.727); fw5 dP_1500 (7.27, 5.23), dTso (.., -14.76), dmC_1500 (.., -1.72),
    # dpP (-0.066, -0.530); tfw dP_1500 (2.87, 2.36), dTso (.., -3.95), dpP (-0.022, -0.240).
    # The entries inside their tolerance (dmC_1500 of rho / tfw, L1, the first dTso of each
    # case, fw5's first dmC_1500) keep their values.
    # re-pinned 2026-11-06 (step 5g, D47: UA_FC 662 -> 707 kW/K, the fuel time constant
    # 7.54 -> 7.06 s); until then: rho dP_500 (-1.05, -6.44), dP_1500 (-0.18, -3.03), dP_peak
    # (0.87, 3.35), dTso (.., -14.75), dmC_1500 (.., -16.09), dpP (.., -0.790); fw5 dP_1500
    # (7.20, 4.87), dTso (-2.20, -14.34), dmC_1500 (.., -1.84), dpP (.., -0.624); tfw dP_1500
    # (2.84, 2.19), dTso (.., -3.75), dmC_1500 (.., -0.84), dpP (.., -0.255), L1 (.., .., 2.89).
    # The entries inside their tolerance keep their values.
    run=dict(
        rho=dict(
            dP_500=(-1.06, -6.76),
            dP_1500=(-0.18, -3.11),
            dP_peak=(0.87, 3.58),
            dTso=(-1.06, -15.31),
            dmC_1500=(-1.34, -16.57),
            dpP=(-0.073, -0.810),
        ),
        fw5=dict(
            dP_1500=(7.22, 5.05), dTso=(-2.13, -13.60), dmC_1500=(9.36, -1.24), dpP=(-0.103, -0.600)
        ),
        tfw=dict(
            dP_1500=(2.85, 2.25),
            dTso=(-0.25, -3.55),
            dmC_1500=(3.72, -0.55),
            dpP=(-0.027, -0.242),
            L1=(2.55, 2.70, 2.87),
        ),
    ),
    buoyancy=dict(  # F-3 / D40: the pre-5e law's record (CORE_DCA2020_CONST_BETA), and 5e
        # re-pinned 2026-11-05 (step 5f, D42; until then 93.82, 73.17, +1.9 -- the record's
        # reading, the two heads' opposite signs, is unchanged)
        # re-pinned 2026-11-06 (step 5g, D47; until then 93.96, -16.09)
        head_iapws=(102.42, 93.75),
        head_model=(71.18, 72.96),
        flow_pct=+1.7,
        dmC_1500_live_boc_rho=-16.57,
    ),
)
D = DYSN2024

# their DYSN column as the SG / plant assignment (the script's Sec. 2-3 boundary values)
T_PI_DY = D["T_out_K"][2] - K0
M_P_DY = D["m_P"][2]
T_FW_DY = D["T_fw_K"] - K0
P_S_DY = D["p_S"][2]
M_S_DY = D["m_S"]
P_P_DY = D["p_P"][2]
BOC_CORE = CORE_DCA2020.with_(alpha_F=D["DTC"][0], alpha_C=D["MTC"][0])
# The pre-5e loop law (constant-beta_t head with the half rise, its own fits): D40's record.
# The four literals are the preset's until 2026-09-18 (the comment block of CORE_DCA2020).
CORE_DCA2020_CONST_BETA = CORE_DCA2020.with_(
    buoyancy_head="const_beta",
    buoyancy_dT="TC1",
    R_p=1.634944536635246e-2,
    R_p_b=0.5427429349907987,
)


def _duties(k):
    """Primary and secondary duty of Table 5's column k over its printed power."""
    p_P, p_S = D["p_P"][k], D["p_S"][k]
    Q_p = D["m_P"][k] * (
        props.h_pT(p_P, D["T_out_K"][k] - K0) - props.h_pT(p_P, D["T_in_K"][k] - K0)
    )
    T_so = D["T_So_K"][k]
    if isinstance(T_so, tuple):
        T_so = T_so[1]  # the top of the design range
    Q_s = D["m_S"] * (props.h_pT(p_S, T_so - K0) - props.h_pT(p_S, D["T_fw_K"] - K0))
    return Q_p / D["P"][k], Q_s / D["P"][k]


# ---------------------------------------------------------------- [D] Table 5 closed (F-1)
def test_table_5_dysn_column_is_open_and_relap5_closes():
    """F-1, the falsifiable pin: the DYSN column's primary carries 1.0096 x its printed
    160 MW and its secondary 0.9889 x -- the two sides of their steam generator disagree by
    2.1 % at what the paper calls the steady state; the RELAP5 column closes (0.9971 /
    0.9976 of its own 158.1 MW, ratio 1.0006) as a system code's must; the design column's
    primary pair carries 1.7 % more than 160 MW (S-1: it cites no table)."""
    dy = _duties(2)
    assert dy == pytest.approx(D["closure_dysn"], abs=2e-4)
    assert dy[1] / dy[0] < 0.985  # open by more than 1.5 %
    r5 = _duties(1)
    assert r5 == pytest.approx(D["closure_relap5"], abs=2e-4)
    assert abs(r5[1] / r5[0] - 1.0) < 2e-3  # closes
    assert _duties(0)[0] == pytest.approx(D["closure_design_primary"], abs=2e-4)


def test_table_5_energy_balance_readings():
    """The 160-MW values the DYSN column's own inlet and feedwater imply: the core outlet
    583.49 K (printed 583.91, +0.42 K) and the steam 586.18 K (printed 576.03, -10.15 K) --
    the steam temperature is the number that fails the balance; superheats 61.2 / 58.4 K
    at T_sat 241.70 C; their DYSN pair within 0.7 K of the Rev. 5 pair the presets carry."""
    p_P, p_S = D["p_P"][2], D["p_S"][2]
    h_out = props.h_pT(p_P, D["T_in_K"][2] - K0) + D["P"][2] / D["m_P"][2]
    assert props.T_ph(p_P, h_out) == pytest.approx(D["T_out_eb_K"], abs=0.02)
    h_so = props.h_pT(p_S, D["T_fw_K"] - K0) + D["P"][2] / D["m_S"]
    assert props.T_ph(p_S, h_so) == pytest.approx(D["T_So_eb_K"], abs=0.02)
    assert D["T_So_K"][2] - D["T_So_eb_K"] < -10.0  # 10 K below the closing value
    T_sat = props.T_sat(p_S) - K0
    assert T_sat == pytest.approx(D["T_sat_C"], abs=0.01)
    sh = (D["T_So_K"][2] - K0 - T_sat, D["T_So_K"][1] - props.T_sat(D["p_S"][1]))
    assert sh == pytest.approx(D["superheat"], abs=0.02)
    assert abs(D["T_out_K"][2] - K0 - DCA2020.T_hot) < 0.7
    assert abs(D["T_in_K"][2] - K0 - DCA2020.T_cold) < 0.7
    assert D["T_out_K"][0] - K0 - DCA2020.T_hot > 2.0  # S-1: the "design" pair is not Rev. 5's


# ---------------------------------------------------------------- [P] Table 6 = the FSAR sets (F-2)
def test_table_6_is_the_fsar_table_4_3_2_bounding_set():
    """F-2: beta_eff / Lambda BOC = `CORE_DCA2020` (exact); DTC BOC = -1.63 pcm/F =
    `ALPHA_F_DCA2020_CH15` and MTC EOC = -32.5 pcm/F = `ALPHA_C_DCA2020_CH15` (to 4 digits);
    the preset's alpha_F is the midpoint of their DTC pair and its alpha_C lies strictly
    inside their MTC pair -- so their transients (BOC: DTC -2.934e-5, MTC 0) run with the
    weakest feedback the DCA prints."""
    assert (D["beta"][0], D["Lambda"][0]) == (CORE_DCA2020.beta, CORE_DCA2020.Lambda)
    assert D["DTC"][0] == pytest.approx(ALPHA_F_DCA2020_CH15, rel=1e-4)
    assert D["MTC"][1] == pytest.approx(ALPHA_C_DCA2020_CH15, rel=1e-4)
    assert D["DTC"][0] / 1.8 * 1e5 == pytest.approx(-1.63, abs=0.005)
    assert D["DTC"][1] / 1.8 * 1e5 == pytest.approx(-2.07, abs=0.005)
    assert D["MTC"][1] / 1.8 * 1e5 == pytest.approx(-32.5, abs=0.005)
    assert CORE_DCA2020.alpha_F == pytest.approx(0.5 * sum(D["DTC"]), rel=1e-3)
    assert D["MTC"][1] < CORE_DCA2020.alpha_C < D["MTC"][0]
    assert BOC_CORE.alpha_C == 0.0


def _power_coeff(core_params):
    """The fixed-inlet static power coefficient: two core steady states 1 % apart at the
    DCA point, the fuel and the moderator part in pcm per % (script Sec. 4)."""
    core = ReactorCore(core_params)
    x1, _ = core.steady_state(P=DCA2020.P, T_Ci=DCA2020.T_cold, p_P=DCA2020.p_P)
    x2, _ = core.steady_state(P=1.01 * DCA2020.P, T_Ci=DCA2020.T_cold, p_P=DCA2020.p_P)
    dT_F = x2[2] - x1[2]
    dT_C = 0.5 * ((x2[3] - x1[3]) + (x2[4] - x1[4]))
    return core_params.alpha_F * dT_F * 1e5, core_params.alpha_C * dT_C * 1e5


def test_fixed_inlet_power_coefficients_of_the_two_sets():
    """Shipped: fuel -8.3 + moderator -6.7 = -15.0 pcm/% (step 5e, 2026-09-18: the live head
    answers a rise more strongly, so the coolant rise per % power fell 0.221 -> 0.197 K/%;
    -8.3 - 7.5 = -15.8 until 5e), ON the least-negative reading of FSAR Fig. 4.3-16 (-15.1
    .. -24.1) -- reported, not asserted (review 2026-09-18 W1 (a); the split in
    `test_fsar_core_cited_numbers`); their BOC set: -7.3 + 0 = -7.3, below the band's weak
    end (F-2) -- the falsifiable part. Change detectors of the note's numbers."""
    sh = _power_coeff(CORE_DCA2020)
    assert sh == pytest.approx(D["power_coeff_pcm_per_pct"]["shipped"], abs=0.1)
    print(f"\nDCA shipped fixed-inlet PC = {sum(sh):.2f} pcm/%; Fig. 4.3-16 band -15.1 .. -24.1")
    boc = _power_coeff(BOC_CORE)
    assert boc == pytest.approx(D["power_coeff_pcm_per_pct"]["dysn_boc"], abs=0.1)
    assert boc[1] == 0.0 and sum(boc) > -15.1  # outside Fig. 4.3-16 on the weak side


# ---------------------------------------------------------------- [P] the SG geometry
def test_fig_5_geometry_is_the_sg_dca2020_set():
    """Fig. 5's table is the FSAR Table 5.4-2 set the port carries: 2 x 690 = 1,380 tubes,
    OD 15.9 mm, wall 1.27 mm (d_i 13.36), L 24.2 m; N pi d_o L = 1,668.2 m2 against the
    printed 1,665.57 (+0.16 %, so the "total heat transfer area" is both SGs); the fouling
    factor is Table 5.4-2's 1e-4 hr ft2 F/Btu = `R_FOUL_INNER`."""
    N = D["n_SG"] * D["N_per_SG"]
    d_i = D["d_o"] - 2 * D["t_wall"]
    assert N == SG_DCA2020.N
    assert D["d_o"] == pytest.approx(SG_DCA2020.d_o, rel=2e-3)  # 15.90 vs 15.875 mm
    assert d_i == pytest.approx(SG_DCA2020.d_i, rel=2e-3)  # 13.36 vs 13.335 mm
    assert D["L"] == SG_DCA2020.L
    assert N * math.pi * D["d_o"] * D["L"] == pytest.approx(D["A_HT"], rel=2e-3)
    assert D["R_foul"] == pytest.approx(R_FOUL_INNER, rel=2e-3)
    assert D["R_foul"] == pytest.approx(1e-4 * 3600 * U.FT_TO_M**2 / 1.8 / 1055.056, rel=2e-3)


# ---------------------------------------------------------------- [D] their SG in the port (F-5)
def _sg_row(prm):
    sg = SteamGenerator(prm)
    x, u = sg.steady_state(m_S=M_S_DY, T_Si=T_FW_DY, T_Pi=T_PI_DY, m_P=M_P_DY, p_S=P_S_DY)
    o = sg.outputs(x, u)
    return (x[0], x[1], o["L3"], o["T_So"], o["T_Po"], o["Q_total"] / 1e6)


def test_every_port_closure_lands_the_steam_above_theirs_at_a_fixed_inlet():
    """F-5, falsifiable: at their boundary values (p_S, m_S, T_fw, T_Pi, m_P) the port's SG
    under the unfitted correlation branch (clean and with their fouling factor) and under the
    shipped fit delivers 159.1-159.4 MW and a steam temperature 5-7 K ABOVE their 302.88 C
    -- the number of Table 5 that fails the energy balance sits below every closure. The
    three rows themselves are change detectors at 10a61dc; the shipped row is the SG row of
    the validation table (F-4 rule)."""
    T_so_dy = D["T_So_K"][2] - K0
    rows = (
        (_sg_row(SG_DCA2020_UNFITTED), D["sg_f1_clean"]),
        (_sg_row(SG_DCA2020_UNFITTED.with_(fouling="eoc")), D["sg_f1_eoc"]),
        (_sg_row(SG_DCA2020), D["sg_row"]),
    )
    for got, ref in rows:
        assert got == pytest.approx(ref, abs=0.02)  # change detector
        assert (
            4.9 < got[3] - T_so_dy < 7.1
        )  # the steam 5-7 K above theirs (5.00 at the shipped row)
        assert 159.0 < got[5] < 159.5
        assert got[4] == pytest.approx(D["T_in_K"][2] - K0, abs=1.0)  # T_Po = their inlet
    assert rows[2][0][0] < D["L1_100"]  # the port's subcooled region is shorter (Sec. 4 (ii))
    assert sum(rows[2][0][:3]) == pytest.approx(D["L"], abs=1e-6)


# ---------------------------------------------------------------- [D] the two plant rows (F-4 rule)
def test_plant_row_in_their_assignment_and_on_the_program():
    """The two validation-table rows. Assignment row (P, p_S, m_S, T_fw; T_avg free): the port
    carries 160 MW on 67.07 kg/s only with the steam 10 K and the primary 4-6 K hotter than
    theirs (4-5 K until step 5e: the live head carries 594 kg/s there, 579 before, so the
    rise is narrower and the inlet hotter) -- the assignment is short of closing (F-1).
    Program row (P, p_S, T_avg = their 284.65 C; m_S solved): the primary agrees to 0.3 K
    (0.2 K until 5e) and the flow to 0.1 %, the port asks 0.42 kg/s more steam
    (falsifiable); the steam-temperature difference is their non-closure. Both rows are
    change detectors (re-pinned 2026-09-18, step 5e)."""
    a = D["plant_row_assignment"]
    pl = Plant(PLANT_DCA2020.with_(feedwater="input", m_Si0=M_S_DY))
    x, u, pl = pl.steady_state(
        P=D["P"][2], p_S=P_S_DY, C_L=M_S_DY / P_S_DY, T_Si=T_FW_DY, p_P=P_P_DY
    )
    o = pl.outputs(x, u)
    got = (x[5], x[6], o["m_C"], o["T_So"], x[7], x[8], o["L3"])
    assert got == pytest.approx((a["T_HL"], a["T_DR"], a["m_C"], a["T_So"], *a["L"]), abs=0.02)
    # +3.98 K after step 5f (D44: the SG at the imposed p_P; +4.00 K at 5e, +4.15 before)
    assert 3.5 < x[5] + K0 - D["T_out_K"][2] < 5.0
    assert 5.5 < x[6] + K0 - D["T_in_K"][2] < 6.5  # +6.10 K (5e; +4.85 before)
    assert o["T_So"] + K0 - D["T_So_K"][2] == pytest.approx(10.2, abs=0.1)
    assert o["m_So"] == pytest.approx(M_S_DY, abs=1e-6)

    b = D["plant_row_program"]
    T_avg_dy = 0.5 * (D["T_out_K"][2] + D["T_in_K"][2]) - K0
    pb = Plant(PLANT_DCA2020)
    xb, ub, pb = pb.steady_state_on_program(D["P"][2], P_S_DY, T_avg_dy, T_FW_DY)
    ob = pb.outputs(xb, ub)
    got = (ob["m_So"], xb[5], xb[6], ob["m_C"], ob["T_So"], xb[7], xb[8], ob["L3"])
    assert got == pytest.approx(
        (b["m_S"], b["T_HL"], b["T_DR"], b["m_C"], b["T_So"], *b["L"]), abs=0.02
    )
    assert abs(xb[5] + K0 - D["T_out_K"][2]) < 0.3 and abs(xb[6] + K0 - D["T_in_K"][2]) < 0.3
    assert abs(ob["m_C"] / D["m_P"][2] - 1.0) < 2.5e-3
    assert 0.3 < ob["m_So"] - M_S_DY < 0.5  # +0.41 kg/s
    assert ob["m_So"] < M_S_DCA2020  # below the port's own design point (67.56)
    assert ob["T_So"] + K0 - D["T_So_K"][2] == pytest.approx(4.5, abs=0.1)


# ---------------------------------------------------------------- [D] UA_FC by their route (F-4)
def _k_fink(T):
    t = T / 1000.0
    return 115.8 / (7.5408 + 17.692 * t + 3.6142 * t**2) + 7410.5 * t ** (-2.5) * math.exp(
        -16.35 / t
    )


def _ua_fc_route():
    """DYSN Eqs. 10-16 at the DCA rod geometry (core note): Fink k_f at the self-consistent
    mean fuel temperature, the gap at three conductances, M5 clad 15 W/m/K [A], the film by
    Eq. 16 (Dittus-Boelter with the pitch factor) at 12.755 MPa / 284.1 C."""
    IN = 0.0254
    r_f = 0.3195 / 2 * IN
    gap = 0.0065 / 2 * IN
    r_ci = (0.374 / 2 - 0.024) * IN
    r_co = 0.374 / 2 * IN
    H = 78.74 * IN
    n_rods = 37 * 264
    pitch = 0.496 * IN
    A_flow = 9.79 * U.FT_TO_M**2
    p, T = DCA2020.p_P, DCA2020.T_avg
    mu, k, cp = props.mu_pT(p, T), props.k_pT(p, T), props.cp_pT(p, T)
    D_e = 4 * (pitch**2 - math.pi * r_co**2) / (2 * math.pi * r_co)
    G = DCA2020.m_P * (1 - 0.073) / A_flow
    Re, Pr = G * D_e / mu, cp * mu / k
    h_s = (0.042 * pitch / (2 * r_co) - 0.024) * Re**0.8 * Pr ** (1 / 3) * k / D_e
    T_C = DCA2020.T_avg + K0
    Q_rod = CORE_DCA2020.f_d * DCA2020.P / n_rods
    out = {}
    for h_g in (2000.0, 0.30 / gap, 5678.0):
        T_F = 800.0
        for _ in range(50):
            R = (
                1.0 / (8 * math.pi * _k_fink(T_F) * H)
                + 1.0 / (2 * math.pi * r_f * h_g * H)
                + math.log(r_co / r_ci) / (2 * math.pi * 15.0 * H)
                + 1.0 / (2 * math.pi * r_co * h_s * H)
            )
            T_F_new = T_C + Q_rod * R
            if abs(T_F_new - T_F) < 1e-6:
                break
            T_F = T_F_new
        out[h_g] = n_rods / R / 1e3
    return out, h_s, Re, Pr


def test_ua_fc_by_their_route_brackets_the_carried_value():
    """F-4, falsifiable: the lumped-rod route gives 605 / 854 / 1,043 kW/K at h_g 2,000 /
    3,634 (He across the fresh gap) / 5,678 W/m2/K; the carried 2016 value 661.7 kW/K lies
    inside that range (a fresh, open gap) and the core note's Doppler-share requirement of
    300-450 kW/K (Sec. 5.3) lies BELOW everything the route gives -- the missing Doppler share
    is an effective-fuel-temperature question, not a conductance one. Step 5g (2026-11-06,
    F-4 addendum): the shipped value is the FSAR Fig. 15.2-12 read, 707.2 kW/K (h_g ~2,700 by
    this route, T_F - T_C1 220.6 K at the DCA point); the 2016 value stays on the dissertation
    preset. Both inside the bracket."""
    ua, h_s, Re, Pr = _ua_fc_route()
    lo, he, hi = ua.values()
    ref = D["UA_FC_route_kW_K"]
    assert (lo, he, hi) == pytest.approx(
        (ref["h_g_2000"], ref["h_g_He_3634"], ref["h_g_5678"]), abs=1.0
    )
    assert CoreParams().UA_FC / 1e3 == pytest.approx(D["UA_FC_carried"], abs=0.1)
    assert CORE_DCA2020.UA_FC / 1e3 == pytest.approx(D["UA_FC_shipped"], abs=0.1)
    assert lo < D["UA_FC_carried"] < hi and lo < CORE_DCA2020.UA_FC / 1e3 < hi  # bracketed
    assert lo > 450.0  # the route never reaches the Doppler-share requirement
    assert h_s == pytest.approx(D["h_s_W_m2K"], rel=1e-3)
    assert (Re, Pr) == pytest.approx((D["Re"], D["Pr"]), rel=1e-3)
    assert CORE_DCA2020.f_d * DCA2020.P / CORE_DCA2020.UA_FC == pytest.approx(220.6, abs=0.2)


# ---------------------------------------------------------------- [D] the ramps (slow; F-3 / D40)
def _ramp(t, t1, t2, a, b):
    if t <= t1:
        return a
    if t >= t2:
        return b
    return a + (b - a) * (t - t1) / (t2 - t1)


def _trapezoid(t, v0, v1):
    """v0 -> v1 over 200-500 s, hold, back over 1500-1800 s (Figs. 10 / 12 / 14)."""
    if t < 1500.0:
        return _ramp(t, 200.0, 500.0, v0, v1)
    return _ramp(t, 1500.0, 1800.0, v1, v0)


CASES = {
    "rho": lambda t, u0: np.array(
        [_trapezoid(t, 0.0, D["rho_ramp"]), 0.0, u0[2], u0[3], u0[4], 0.0, u0[6]]
    ),
    "fw5": lambda t, u0: np.array(
        [0.0, 0.0, u0[2], u0[3], _trapezoid(t, *D["fw_ramp"]), 0.0, u0[6]]
    ),
    "tfw": lambda t, u0: np.array(
        [0.0, 0.0, u0[2], _trapezoid(t, *(T - K0 for T in D["T_fw_ramp_K"])), u0[4], 0.0, u0[6]]
    ),
}
SETS = {
    "shipped": PLANT_DCA2020.with_(feedwater="input", m_Si0=M_S_DY),
    "boc": PLANT_DCA2020.with_(feedwater="input", m_Si0=M_S_DY, core=BOC_CORE),
}
SETS_CONST_BETA = {
    s: prm.with_(
        core=CORE_DCA2020_CONST_BETA.with_(alpha_F=prm.core.alpha_F, alpha_C=prm.core.alpha_C)
    )
    for s, prm in SETS.items()
}


def _run(prm, uf):
    """One 2500-s ramp in their assignment (fixed valve and feedwater, no control), breaks
    at the ramp corners, as the script's Sec. 6; the headline deviations from rest."""
    pl = Plant(prm)
    x0, u0, pl = pl.steady_state(
        P=D["P"][2], p_S=P_S_DY, C_L=M_S_DY / P_S_DY, T_Si=T_FW_DY, p_P=P_P_DY
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # BDF trial states outside the SG domain
        t, X = pl.simulate(
            x0,
            lambda tt: uf(tt, u0),
            t_end=2500.0,
            dt_out=2.0,
            t_breaks=(200.0, 500.0, 1500.0, 1800.0),
        )
    i500, i1500 = int(np.argmin(np.abs(t - 500.0))), int(np.argmin(np.abs(t - 1500.0)))
    o0, o1500 = pl.outputs(x0, u0), pl.outputs(X[i1500], uf(t[i1500], u0))
    dP = (X[:, 0] - X[0, 0]) / 1e6
    return dict(
        dP_500=dP[i500],
        dP_1500=dP[i1500],
        dP_peak=dP[t >= 1500.0].max(),
        dTso=o1500["T_So"] - o0["T_So"],
        dmC_1500=o1500["m_C"] - o0["m_C"],
        dpP=(X[i1500, 17] - X[0, 17]) / 1e6,
        L1=(X[0, 7], X[i1500, 7]),
        x_rest=X[0],
        x_1500=X[i1500],
        m_C=(o0["m_C"], o1500["m_C"]),
        core=pl.core.p,
    )


@pytest.fixture(scope="module")
def ramps():
    return {(s, c): _run(SETS[s], CASES[c]) for s in SETS for c in CASES}


@pytest.fixture(scope="module")
def ramps_const_beta():
    """The six runs on the pre-5e loop law (D40's record)."""
    return {(s, c): _run(SETS_CONST_BETA[s], CASES[c]) for s in SETS_CONST_BETA for c in CASES}


def _head_const_beta(r, x):
    """The pre-5e check's model head rho(T_C1) beta_t (T_C2 - T_Ci) [kg/m3] (H-D4)."""
    T_C1, T_C2, T_DR, p_P = x[3], x[4], x[6], x[17]
    return props.rho_pT(p_P, T_C1) * r["core"].beta_t * (T_C2 - T_DR)


def _head_iapws(x):
    T_HL, T_DR, p_P = x[5], x[6], x[17]
    return props.rho_pT(p_P, T_DR) - props.rho_pT(p_P, T_HL)


def _gap_per_kelvin(r, head_model):
    """(the model's head change minus the IAPWS head change [%-points], per kelvin of the
    loop's T_avg drop rest -> 1500 s; the T_avg drop)."""
    x0, x1 = r["x_rest"], r["x_1500"]
    i0, i1 = _head_iapws(x0), _head_iapws(x1)
    m0, m1 = head_model(r, x0), head_model(r, x1)
    gap = (m1 / m0 - i1 / i0) * 100.0
    dT_avg = 0.5 * (x1[5] - x0[5] + x1[6] - x0[6])
    return gap / -dT_avg, dT_avg


@pytest.mark.slow
@pytest.mark.parametrize("case", ["rho", "fw5", "tfw"])
def test_ramp_headline_numbers(ramps, case):
    """The six runs' headline numbers (change detectors, re-pinned 2026-09-18 at step 5e: dP
    at 500 / 1500 s and the peak after 1500 s, dT_So / dm_C / dp_P at 1500 s), and the
    falsifiable reading F-2: the BOC set reproduces the SIZE of their reactivity response
    (-6.35 vs DYSN -7.4 / RELAP5 -7.0 MW at 500 s: within 1.5 MW) where the shipped MTC
    absorbs the insertion with the power within 1.5 MW of rest; on the -10 K ramp the
    subcooled length moves as theirs (+0.33 m with their set vs their printed +0.29; +0.31
    under the pre-5e law)."""
    ref = D["run"][case]
    for k in ("dP_1500", "dTso", "dmC_1500", "dpP"):
        got = (ramps[("shipped", case)][k], ramps[("boc", case)][k])
        tol = dict(dP_1500=0.02, dTso=0.1, dmC_1500=0.1, dpP=0.002)[k]
        assert got == pytest.approx(ref[k], abs=tol), k  # change detector
    if case == "rho":
        sh, boc = ramps[("shipped", "rho")], ramps[("boc", "rho")]
        assert (sh["dP_500"], boc["dP_500"]) == pytest.approx(ref["dP_500"], abs=0.02)
        assert (sh["dP_peak"], boc["dP_peak"]) == pytest.approx(ref["dP_peak"], abs=0.02)
        assert abs(boc["dP_500"] - D["fig"]["rho"]["dP_500"][0]) < 1.5  # F-2, falsifiable
        assert abs(sh["dP_500"]) < 1.5  # the shipped MTC absorbs it
        assert boc["dP_500"] < 0.0 < boc["dP_peak"]
    if case == "tfw":
        sh, boc = ramps[("shipped", "tfw")], ramps[("boc", "tfw")]
        assert (sh["L1"][0], sh["L1"][1], boc["L1"][1]) == pytest.approx(ref["L1"], abs=0.02)
        assert boc["L1"][1] - boc["L1"][0] == pytest.approx(
            D["L1_fw_minus10K"] - D["L1_100"],
            abs=0.06,  # +-0.05 until 5e
        )


@pytest.mark.slow
def test_buoyancy_check_the_loop_law_sign_d40_record(ramps_const_beta):
    """F-3 / D40, the RECORD of the defect on the pre-5e loop law (CORE_DCA2020_CONST_BETA),
    falsifiable: at 1500 s of the BOC reactivity run the loop sits 11 K colder at nearly the
    same power; the IAPWS head rho(T_DR) - rho(T_HL) FALLS (102.4 -> 94.0 kg/m3, -8.3 %:
    water expands less per kelvin when colder) while the constant-beta_t form's
    rho(T_C1) beta_t (T_C2 - T_Ci) RISES (71.2 -> 73.0, +2.5 %), and through the D30
    exponent that law's flow rises 1.7 % where DYSN / RELAP5 read -0.3 / -0.4 % [F]
    (93.8 / 73.2 / +2.8 % / 1.9 % until step 5f, D42). The shipped preset drives with the
    live head since step 5e (the test below)."""
    r = ramps_const_beta[("boc", "rho")]
    assert r["core"].buoyancy_head == "const_beta"
    (i0, i1), (m0, m1) = (
        [_head_iapws(x) for x in (r["x_rest"], r["x_1500"])],
        [_head_const_beta(r, x) for x in (r["x_rest"], r["x_1500"])],
    )
    b = D["buoyancy"]
    assert (i0, i1) == pytest.approx(b["head_iapws"], abs=0.05)
    assert (m0, m1) == pytest.approx(b["head_model"], abs=0.05)
    assert (i1 / i0 - 1) * 100 == pytest.approx(-8.4, abs=0.15)
    assert (m1 / m0 - 1) * 100 == pytest.approx(+2.5, abs=0.15)  # +2.8 until step 5f
    assert i1 < i0 and m1 > m0  # the sign
    flow_pct = (r["m_C"][1] / r["m_C"][0] - 1) * 100
    assert flow_pct == pytest.approx(b["flow_pct"], abs=0.1)
    assert flow_pct > 0 > D["fig"]["rho"]["dmC_1500"][1]  # that law up, RELAP5 down
    assert r["x_1500"][5] - r["x_rest"][5] < -10.0  # the loop 11 K colder
    assert abs(r["dP_1500"] / 160.0) < 0.025  # at nearly the same power (-3.2 MW; -2.8 until 5f)


@pytest.mark.slow
@pytest.mark.parametrize("s", list(SETS))
@pytest.mark.parametrize("c", list(CASES))
def test_buoyancy_head_gap_scales_with_the_loop_cooling_d40_record(ramps_const_beta, s, c):
    """D40 on all six ramps of the pre-5e loop law (H-D4, 2026-09-17; the record),
    falsifiable: every ramp cools the loop by 1500 s (T_avg -0.5 .. -1.2 K with the shipped
    set, -3.7 .. -10.9 K with the BOC set), and the constant-beta_t head change exceeds the
    IAPWS head change by 0.9-1.3 %-points per kelvin of that cooling (1.03-1.13 at
    2026-09-17) whatever drives it -- the spurious buoyancy is linear in the loop-level
    shift."""
    r = ramps_const_beta[(s, c)]
    gap_per_K, dT_avg = _gap_per_kelvin(r, _head_const_beta)
    assert dT_avg < -0.3, (s, c, dT_avg)  # every ramp cools the loop
    assert 0.9 < gap_per_K < 1.3, (s, c, gap_per_K, dT_avg)


@pytest.mark.slow
@pytest.mark.parametrize("s", list(SETS))
@pytest.mark.parametrize("c", list(CASES))
def test_live_density_head_closes_the_gap_d40(ramps, s, c):
    """D40 resolved (step 5e, 2026-09-18): on the shipped preset (buoyancy_head "live_rho",
    the full core rise) the flow law's own driving term (ReactorCore.head at the core lumps
    and the downcomer inlet) changes with the IAPWS head rho(T_DR) - rho(T_HL) to within
    +-0.05 %-points per kelvin of the loop cooling on all six ramps (pre-study -0.01 ..
    +0.00; the constant form +1.03 .. +1.13, the test above). Falsifiable against any head
    with a level dependence of its own; the residual is the T_C2 -> T_HL riser lag."""
    r = ramps[(s, c)]
    assert r["core"].buoyancy_head == "live_rho" and r["core"].buoyancy_dT == "TC2"
    core = ReactorCore(r["core"])

    def head_live(r, x):
        return core.head(x[3], x[4], x[6], x[17])

    gap_per_K, dT_avg = _gap_per_kelvin(r, head_live)
    assert dT_avg < -0.3, (s, c, dT_avg)
    assert abs(gap_per_K) < 0.05, (s, c, gap_per_K, dT_avg)


@pytest.mark.slow
def test_live_density_head_gives_the_codes_flow_sign_d40_d41(ramps):
    """D40 resolved, D41 stated (step 5e): on the BOC-set reactivity ramp the flow change at
    1500 s is NEGATIVE as RELAP5's -2.2 and DYSN's -2.0 kg/s (the pre-5e law gave +11.1),
    and on the three BOC-set ramps the flow now sits BELOW the codes' by 5-14 kg/s (-13.9 /
    -10.0 / -5.2 against RELAP5; the shipped-MTC rows are not comparable, the codes ran at
    MTC = 0) -- the residual of a fixed-height density law against a heat sink whose thermal
    centre moves up the SG as its boiling region grows (D41, a stated limitation)."""
    r = ramps[("boc", "rho")]
    assert r["dmC_1500"] < 0 and D["fig"]["rho"]["dmC_1500"][1] < 0
    assert r["dmC_1500"] == pytest.approx(D["buoyancy"]["dmC_1500_live_boc_rho"], abs=0.1)
    for c in CASES:
        got = ramps[("boc", c)]["dmC_1500"]
        assert got < D["fig"][c]["dmC_1500"][1]  # below RELAP5 (D41)
        assert got < D["fig"][c]["dmC_1500"][0]  # below DYSN
        assert -15.0 < got - D["fig"][c]["dmC_1500"][1] < -4.0  # the residual's size
