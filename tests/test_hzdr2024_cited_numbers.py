"""Diaz-Pescador et al. 2024 (HZDR, NED 418:112909) study note (docs/notes/hzdr2024_athlet/,
Sec. 7 cited-numbers block; hand-off H-Z1, STATUS_LOG 2026-09-04 (Cowork, 2)): the two printed
static states [P] (Table 2 BOC boron dilution, Table 4 EOC steam line break) with their "FSAR"
columns, Table 1 and the text numbers; the identification of the FSAR column as Chapter-15
initial conditions [D] against `smrsim.design_points` and the Table 15.0-6 literals; the
IAPWS-IF97 closures [D]; the zero approach; the loop bounds; the core data against the preset
(the H-Z3 decision: `rho_Xe_eq0` stays -2,500 pcm [A], HZDR's 2,279 pcm cited beside it); the
trips against `envelope`; the paper-1 validation-table rows; and `PLANT_DCA2020` run in the
paper's assignment (slow).

Re-derived from the note's [P] inputs independently of its script (same method, re-typed here:
adiabatic bypass returning at the core-inlet enthalpy, two SGs closed separately, the 160 MW
closure at the mean SG pressure); tolerances are the note's own rounding. The smrsim rows are
change detectors of the note's Sec. 3.7 numbers at commit f0029b5 (step 6.2), not a validation
against the paper: it prints no equations, parameters or SG internals, and its core is the
McSAFER benchmark core, not NuScale's."""

import pytest

from smrsim import M_S_DCA2020, PLANT_DCA2020, Plant, props
from smrsim import units as U
from smrsim.core import CORE_DCA2020
from smrsim.design_points import DCA2020

PSI = U.PSI_TO_PA
LBS = U.LB_TO_KG  # lbm -> kg
LBH = LBS / 3600.0  # lbm/hr -> kg/s
G = 9.80665

# ---------------------------------------------------------------- [P] the paper's numbers
# (FSAR column, HZDR column); None = not printed.
TABLE2 = dict(  # p. 9, BOC boron dilution, "minimum RCS flow" hypothesis
    P=(160.0e6, 160.0e6),
    p_P=(127.55e5, 127.65e5),
    T_in=(531.48, 528.43),  # K
    T_out=(None, 588.96),  # K, heated-channel outlet
    m_RCS=(535.24, 539.84),  # kg/s
    m_core=(496.17, 495.59),
    m_fw=((33.53, 33.53), (35.22, 31.85)),  # SG1, SG2 (+-5.02 % asymmetry by hypothesis)
    T_fw=(421.87, 421.87),
    T_So=((580.04, 580.04), (584.23, 584.27)),
    p_S=((34.47e5, 34.47e5), (34.52e5, 34.40e5)),
)
TABLE4 = dict(  # pp. 14-15, EOC steam line break, "high RCS temperature and SG pressure"
    P=(160.0e6, 160.0e6),
    p_P=(127.55e5, 127.65e5),
    T_in=(None, 535.50),
    T_out=(None, 595.12),
    m_RCS=(544.29, 544.73),
    m_core=(496.17, 499.24),
    m_fw=((33.53, 33.53), (33.53, 33.53)),
    T_fw=(421.87, 421.87),
    T_So=((None, None), (590.6, 590.6)),
    p_S=((36.89e5, 36.89e5), (36.49e5, 36.47e5)),
)
TABLE1 = dict(  # p. 5, McSAFER core: BOC fresh (0 MWd/kgU) / EOC (11.64 MWd/kgU)
    boron_ppm=(1276.95, 11.98),
    MTC_pcm_K=(0.00, -67.80),
    DTC_pcm_K=(-2.47, -2.68),
    boron_pcm_ppm=(-10.92, -11.34),
)
TEXT = dict(
    dp_core=23.57e3,  # Pa, p. 9 "friction and form losses within the core region"
    dp_riser=68.55e3,  # Pa, p. 9 "hydrostatic pressure decrease along the riser section"
    z_bot=-6.096,  # m, Fig. 3 core-region bottom
    z_top=11.327,  # m, Fig. 3 pressurizer top
    dT_core=(60.0, 59.6),  # K, pp. 9 / 16
    power_density=17.081e3,  # W/kgU, p. 3
    n_assemblies=37,
    heaters=(2, 400e3),  # W, p. 2
    n_tubes=1380,
    T_fuel_cl=(1005.0, 1069.0),  # K, p. 12 normal / before scram
    mdnbr=(5.84, 5.03),
    Re_inlet=5.82e4,
    v_max=(0.78, 0.99),  # m/s inlet / outlet
    m_assembly=(15.51, 3.35, 16.44, 10.46),  # kg/s central inlet, radial decrease, B01, C02
    xe_pcm=2279.0,  # p. 14
    boron_eq_boc=1076.0,  # ppm, p. 14 (equilibrium cycle with xenon)
    cycle=(617.0, 11.64),  # d, MWd/kgU
    trip_pzr_high=137.89e5,  # Pa, p. 10
    trip_ms_low=20.6e5,  # Pa, p. 15
    esfas_ms_high=55.1e5,  # Pa, p. 15
    trip_delay=2.0,  # s
    rod_insertion=2.27,  # s
    msiv_closure=5.0,  # s
    fw_law=(0.181, 0.00689e6),  # kg/s per Pa, p. 14
    fw_max=108.86,  # kg/s
    makeup=(3.15, 278.15),  # kg/s, K, p. 8
    post_trip_flow=175.0,  # kg/s, p. 16
    dhrs=(2.9, 4.9e6),  # kg/s, W, p. 17
)
# FSAR literals the note identifies the FSAR column against (not in design_points)
FSAR_FLOW_RANGE_LBS = (1180.0, 1480.0)  # [P] Table 15.0-6
FSAR_BYPASS = 0.073  # [P] Table 4.1-1 best estimate
FSAR_T_IN_F = 497.0  # [P] Table 4.1-1 at best-estimate flow
FSAR_TABLE_5_4_1 = dict(T_fw_F=299.7, T_So_F=584.4, p_S_psia=500.1, m_S_lbh=532_300.0)
FSAR_PS_BIAS_PSI = 35.0  # [P] Table 15.0-6 main-steam pressure
FSAR_T_AVG_NOMINAL_F, FSAR_T_AVG_BIAS_F = 545.0, 10.0  # [P] Table 15.0-6
FSAR_RISER_HEIGHT = 43.3 * U.FT_TO_M  # [P] Table 4.4-1
FSAR_CORE_FLOW_AREA = 9.79 * 0.09290304  # m2 [P] Table 4.4-1
FSAR_DTC_BE_PCM_F = (-1.63, -2.07)  # [P] Table 4.3-2 best estimate
FSAR_MTC_BE_PCM_F = (0.0, -32.5)
FSAR_MTC_DESIGN_PCM_F = (6.0, -43.0)
FSAR_BORON_PCM_PPM = (-7.6, -13.7)
FSAR_UO2_GEOMETRIC_KG = 10697.0  # core note Sec. 3.2 (F9)
FSAR_MSIV_CLOSURE = 7.0  # s
FSAR_FW_LAW_15_1_3 = 0.5  # lbm/s per psi

# ---------------------------------------------------------------- [D] note Sec. 7
DERIVED = dict(
    Q_core=(159.18e6, 162.69e6),
    T_hot=(584.63, 590.87),
    T_avg=(556.53, 563.19),
    dT_loop=(56.20, 55.37),
    bypass=(0.082, 0.084),
    Q_SG=(159.67e6, 160.34e6),
    superheat_boc=(69.3, 69.6),
    superheat_eoc=72.5,
    Q_fsar_column=158.91e6,
    approach=(0.38, 0.27),
    K_per_MW=5.77,
    T_So_160=(586.16, 588.63),
    g_drho=1042.0,  # Pa/m
    head_max=18.2e3,  # Pa
    riser_column=10.06,  # m
    v_core=0.68,  # m/s
    m_UO2=10626.0,  # kg
    xe_pcm=(2279.0, 2194.0),  # EOC / BOC coefficient
    p_header=33.86e5,  # Pa (S-6)
)
ROW_BOC = dict(  # deviations HZDR - DCA-2020 design point (K / bar) or relative
    m_P=-8.03e-2, T_hot=+1.38, T_cold=-2.82, T_avg=-0.72, p_P=+0.10, p_S=-0.01, T_So=+4.40,
    superheat=+4.42, m_S=0.0, T_fw=-0.18, Q_SG=+0.34e-2,
)  # fmt: skip
ROW_EOC = dict(
    m_P=-7.20e-2, T_hot=+7.62, T_cold=+4.25, T_avg=+5.94, p_P=+0.10, p_S=+2.01, T_So=+10.75,
    superheat=+7.49, m_S=-0.01e-2, T_fw=-0.18, Q_SG=+0.76e-2,
)  # fmt: skip
# re-pinned 2026-09-18 (step 5e, the live-density loop law: the rows with T_avg free sit
# above the program, where the live head carries more). The note's Sec. 3.7 / script Sec. 7
# numbers (commit f0029b5), until then: a T_avg 289.15, m_P 579.0, approach 1.84; a_inl
# 285.03, 586.0, 3.14; b 29.96e5; b_scan 23.80 / 29.96 / 34.32 / 37.58e5; b_plus_half_K
# 30.34e5; c 291.79; d unchanged.
# re-pinned 2026-11-05 (step 5f, D44: the SG now sees the imposed primary pressure, so
# the rows run at HZDR's / INL's p_P move by 0.04-0.06 K; the on-program rows do not),
# until then: a T_avg 289.70, m_P 594.05, T_So 586.22, approach 1.70; a_inl 285.11,
# 588.7, 3.10.
SMRSIM = dict(
    a=dict(T_avg=289.64, m_P=593.97, T_So=586.16, approach=1.71, p_S=34.46e5),
    a_inl=dict(T_avg=285.07, m_P=588.68, approach=3.11),
    # (a') with the note's rounded inputs (T_fw 148.8 C, p_P 127.6 bar) sits 0.02 K above
    # Table 3b's row a_inl, which runs at the INL closure's T_fw 148.79 C -- the same row
    # until step 5f, when the SG began to see the imposed p_P (D44); both pinned
    a_inl_row_T_avg=285.09,
    # b / b_scan / b_plus_half_K re-pinned 2026-11-05 (step 5f, D44), until then 30.01e5;
    # 23.86 / 30.01 / 34.36 / 37.60e5; 30.36e5; c T_avg 292.63, T_So 588.69
    b=dict(p_S=30.04e5),
    b_scan={66.5: 23.90e5, 67.07: 30.04e5, 67.6: 34.38e5, 68.2: 37.62e5},
    b_plus_half_K=30.39e5,
    c=dict(T_avg=292.57, T_So=588.63),
    d=dict(p_S=34.43e5, approach=3.40, L3=7.70, T_F=777.8),  # T_F 793.0 until step 5g (D47)
)


def _h(p, T_K):
    return props.h_pT(p, T_K - 273.15)


def _rho(p, T_K):
    return props.rho_pT(p, T_K - 273.15)


def _K2F(T_K):
    return U.C_to_F(T_K - 273.15)


def _primary(T):
    """Core-channel balance, adiabatic-bypass mixing, loop averages (HZDR column)."""
    p, m_core, m_rcs = T["p_P"][1], T["m_core"][1], T["m_RCS"][1]
    h_in, h_out = _h(p, T["T_in"][1]), _h(p, T["T_out"][1])
    h_mix = (m_core * h_out + (m_rcs - m_core) * h_in) / m_rcs
    T_hot = props.T_ph(p, h_mix)
    T_in = T["T_in"][1]
    return dict(
        Q_core=m_core * (h_out - h_in),
        bypass=1.0 - m_core / m_rcs,
        h_in=h_in,
        h_out=h_out,
        T_hot=T_hot,
        T_avg=0.5 * (T_hot + T_in),
        dT_loop=T_hot - T_in,
    )


def _secondary(T):
    """Both SGs closed separately; the 160 MW closure temperature at the mean pressure."""
    Tfw = T["T_fw"][1]
    Q, sh = 0.0, []
    for p, m, Ts in zip(T["p_S"][1], T["m_fw"][1], T["T_So"][1]):
        Q += m * (_h(p, Ts) - _h(p, Tfw))
        sh.append(Ts - props.T_sat(p))
    m_tot = sum(T["m_fw"][1])
    p_m = 0.5 * sum(T["p_S"][1])
    T160 = props.T_ph(p_m, _h(p_m, Tfw) + T["P"][1] / m_tot)
    return dict(Q=Q, superheat=sh, m=m_tot, p_m=p_m, T160=T160, T_So=0.5 * sum(T["T_So"][1]))


@pytest.fixture(scope="module")
def boc():
    return _primary(TABLE2), _secondary(TABLE2)


@pytest.fixture(scope="module")
def eoc():
    return _primary(TABLE4), _secondary(TABLE4)


# ---------------------------------------------------------------- [P] unit checks
def test_printed_trips_are_the_table_7_1_3_setpoints_in_psia():
    """137.89 / 20.6 / 55.1 bar are 2,000 / 300 / 800 psia to the bar's rounding, i.e. the
    DCA Table 7.1-3 values `DCA2020.envelope` carries."""
    env = DCA2020.envelope
    assert TEXT["trip_pzr_high"] / PSI == pytest.approx(1999.9, abs=0.05)
    assert TEXT["trip_ms_low"] / PSI == pytest.approx(298.8, abs=0.05)
    assert TEXT["esfas_ms_high"] / PSI == pytest.approx(799.2, abs=0.05)
    assert TEXT["trip_pzr_high"] == pytest.approx(env.p_P_al_high, abs=0.5 * PSI)
    assert TEXT["trip_ms_low"] == pytest.approx(env.p_S_trip_low, abs=1.5 * PSI)
    assert TEXT["esfas_ms_high"] == pytest.approx(env.p_S_trip_high, abs=1.0 * PSI)


def test_feedwater_law_and_cap_in_us_units():
    """+0.181 kg/s per 0.00689 MPa = 0.40 lbm/s per psi (Sec. 15.1.3 prints 0.5); the cap
    108.86 kg/s = 240 lbm/s = 1.62 x the nominal 2 x 33.53 kg/s."""
    k, dp = TEXT["fw_law"]
    assert k / LBS / (dp / PSI) == pytest.approx(0.399, abs=0.002)
    assert k / LBS / (dp / PSI) < FSAR_FW_LAW_15_1_3
    assert TEXT["fw_max"] / LBS == pytest.approx(240.0, abs=0.5)
    assert TEXT["fw_max"] / sum(TABLE2["m_fw"][0]) == pytest.approx(1.62, abs=0.01)
    assert TEXT["msiv_closure"] < FSAR_MSIV_CLOSURE


def test_printed_asymmetry_and_timings_are_self_consistent():
    m1, m2 = TABLE2["m_fw"][1]
    m0 = TABLE2["m_fw"][0][0]
    assert m1 / m0 - 1 == pytest.approx(+0.05, abs=5e-4)  # +-5 % by hypothesis (p. 8)
    assert m2 / m0 - 1 == pytest.approx(-0.05, abs=5e-4)
    assert TABLE4["T_out"][1] - TABLE4["T_in"][1] == pytest.approx(TEXT["dT_core"][1], abs=0.05)
    assert TABLE2["T_out"][1] - TABLE2["T_in"][1] == pytest.approx(TEXT["dT_core"][0], abs=0.6)
    assert TEXT["heaters"][0] * TEXT["heaters"][1] == pytest.approx(800e3)


# ---------------------------------------------------------------- [D] the FSAR column identified
def test_fsar_column_flows_are_the_table_15_0_6_range_bottom():
    """535.24 / 544.29 kg/s = 1,180.0 / 1,200.0 lbm/s exactly, neither the best estimate nor
    the minimum design flow; core flow = the 1,180 lbm/s flow x (1 - 0.073), and the same
    496.17 stands beside the 1,200 lbm/s flow in Table 4 (S-1)."""
    dp = DCA2020
    assert TABLE2["m_RCS"][0] / LBS == pytest.approx(FSAR_FLOW_RANGE_LBS[0], abs=0.05)
    assert TABLE4["m_RCS"][0] / LBS == pytest.approx(1200.0, abs=0.05)
    assert TABLE2["m_RCS"][0] / dp.m_P - 1 == pytest.approx(-0.088, abs=1e-3)
    assert TABLE4["m_RCS"][0] / dp.m_P - 1 == pytest.approx(-0.073, abs=1e-3)
    assert abs(TABLE2["m_RCS"][0] - dp.ladder_min.m_P) > 2.0
    assert TABLE2["m_core"][0] == pytest.approx(TABLE2["m_RCS"][0] * (1 - FSAR_BYPASS), abs=0.05)
    assert TABLE4["m_core"][0] == TABLE2["m_core"][0]
    assert TABLE4["m_core"][0] != pytest.approx(TABLE4["m_RCS"][0] * (1 - FSAR_BYPASS), abs=1.0)


def test_fsar_column_temperatures_and_secondary_are_tables_4_1_1_and_5_4_1():
    dp = DCA2020
    assert _K2F(TABLE2["T_in"][0]) == pytest.approx(FSAR_T_IN_F, abs=0.05)
    # Table 4.1-1's 497 F is 0.2 K above the design point's T_cold (Table 4.4-1), a best-estimate
    # temperature beside a biased flow
    assert TABLE2["T_in"][0] - 273.15 - dp.T_cold == pytest.approx(0.23, abs=0.05)
    assert _K2F(TABLE2["T_fw"][0]) == pytest.approx(FSAR_TABLE_5_4_1["T_fw_F"], abs=0.05)
    assert TABLE2["T_fw"][0] - 273.15 == pytest.approx(dp.T_fw, abs=0.2)
    assert _K2F(TABLE2["T_So"][0][0]) == pytest.approx(FSAR_TABLE_5_4_1["T_So_F"], abs=0.05)
    assert TABLE2["p_S"][0][0] / PSI == pytest.approx(499.9, abs=0.05)
    assert TABLE2["p_S"][0][0] == pytest.approx(dp.p_S, abs=0.3 * PSI)
    m_S = sum(TABLE2["m_fw"][0])
    assert m_S / LBH == pytest.approx(532_231.0, abs=1.0)
    assert m_S == pytest.approx(FSAR_TABLE_5_4_1["m_S_lbh"] * LBH, rel=2e-4)
    assert m_S == pytest.approx(dp.m_S_cited, rel=2e-4)
    assert TABLE2["p_P"][0] / PSI == pytest.approx(1850.0, abs=0.5)
    assert TABLE2["p_P"][0] == pytest.approx(dp.p_P, abs=0.5 * PSI)


def test_table_4_sg_pressure_is_the_35_psia_bias():
    assert TABLE4["p_S"][0][0] / PSI == pytest.approx(535.0, abs=0.05)
    assert TABLE4["p_S"][0][0] / PSI == pytest.approx(500.0 + FSAR_PS_BIAS_PSI, abs=0.1)


# ---------------------------------------------------------------- [D] the closures
def test_primary_closure_boc(boc):
    pr, _ = boc
    assert pr["Q_core"] == pytest.approx(DERIVED["Q_core"][0], abs=0.01e6)
    assert pr["Q_core"] / TABLE2["P"][1] - 1 == pytest.approx(-0.0051, abs=1e-4)
    assert pr["bypass"] == pytest.approx(DERIVED["bypass"][0], abs=5e-4)
    assert pr["T_hot"] == pytest.approx(DERIVED["T_hot"][0], abs=0.01)
    assert pr["T_avg"] == pytest.approx(DERIVED["T_avg"][0], abs=0.01)
    assert pr["dT_loop"] == pytest.approx(DERIVED["dT_loop"][0], abs=0.01)
    # 588.96 K is the heated-channel outlet: as a mixed temperature the loop would carry 173 MW
    Q_alt = TABLE2["m_RCS"][1] * (pr["h_out"] - pr["h_in"])
    assert Q_alt / TABLE2["P"][1] - 1 == pytest.approx(+0.084, abs=2e-3)


def test_primary_closure_eoc(eoc):
    pr, _ = eoc
    assert pr["Q_core"] == pytest.approx(DERIVED["Q_core"][1], abs=0.01e6)
    assert pr["Q_core"] / TABLE4["P"][1] - 1 == pytest.approx(+0.0168, abs=1e-4)
    assert pr["bypass"] == pytest.approx(DERIVED["bypass"][1], abs=5e-4)
    assert pr["T_hot"] == pytest.approx(DERIVED["T_hot"][1], abs=0.01)
    assert pr["T_avg"] == pytest.approx(DERIVED["T_avg"][1], abs=0.01)
    assert pr["dT_loop"] == pytest.approx(DERIVED["dT_loop"][1], abs=0.01)
    # the EOC T_avg is Table 15.0-6's nominal 545 F + 10 F bias to within 0.9 F
    assert abs(_K2F(pr["T_avg"]) - (FSAR_T_AVG_NOMINAL_F + FSAR_T_AVG_BIAS_F)) < 1.0


def test_secondary_closure(boc, eoc):
    _, s2 = boc
    _, s4 = eoc
    assert s2["Q"] == pytest.approx(DERIVED["Q_SG"][0], abs=0.01e6)
    assert s4["Q"] == pytest.approx(DERIVED["Q_SG"][1], abs=0.01e6)
    assert s2["superheat"][0] == pytest.approx(DERIVED["superheat_boc"][0], abs=0.05)
    assert s2["superheat"][1] == pytest.approx(DERIVED["superheat_boc"][1], abs=0.05)
    assert s4["superheat"][0] == pytest.approx(DERIVED["superheat_eoc"], abs=0.05)
    assert s2["m"] == pytest.approx(67.07, abs=0.005)
    assert s4["m"] == pytest.approx(67.06, abs=0.005)
    # the 160 MW closure temperatures at the printed pressures and flows
    assert s2["T160"] == pytest.approx(DERIVED["T_So_160"][0], abs=0.01)
    assert s4["T160"] == pytest.approx(DERIVED["T_So_160"][1], abs=0.01)


def test_fsar_column_is_a_159_mw_duty_and_one_mw_is_5p8_k_of_steam(boc):
    """Table 5.4-1's terminals close to 158.9 MW (it prints 159.13); HZDR's +4.2 K of steam over
    584.4 F is the 160 MW closure at the cited flow -- the same closure INL and M_S_DCA2020
    pay as +0.8 % of steam flow."""
    _, s2 = boc
    p, Tfw, Tso = TABLE2["p_S"][0][0], TABLE2["T_fw"][0], TABLE2["T_So"][0][0]
    Q_f = sum(TABLE2["m_fw"][0]) * (_h(p, Tso) - _h(p, Tfw))
    assert Q_f == pytest.approx(DERIVED["Q_fsar_column"], abs=0.01e6)
    assert Q_f == pytest.approx(DCA2020.Q_SG_cited, rel=2e-3)
    cp = props.cp_pT(s2["p_m"], s2["T_So"] - 273.15)
    assert 1e6 / (s2["m"] * cp) == pytest.approx(DERIVED["K_per_MW"], abs=0.01)
    assert s2["T_So"] - Tso == pytest.approx(4.2, abs=0.05)
    assert (s2["T160"] - Tso) / ((TABLE2["P"][1] - Q_f) / 1e6) == pytest.approx(5.6, abs=0.15)
    assert M_S_DCA2020 / DCA2020.m_S_cited - 1 == pytest.approx(+0.0073, abs=5e-4)


def test_hzdr_sg_has_no_approach(boc, eoc):
    """T_hot [D] - T_So = +0.38 / +0.27 K against the design point's 3.4 K; a 3 K approach
    would need the bypass stream to carry ~13 MW (S-3 / note Sec. 3.4)."""
    pr2, s2 = boc
    pr4, s4 = eoc
    assert pr2["T_hot"] - s2["T_So"] == pytest.approx(DERIVED["approach"][0], abs=0.01)
    assert pr4["T_hot"] - s4["T_So"] == pytest.approx(DERIVED["approach"][1], abs=0.01)
    assert DCA2020.T_hot - DCA2020.T_So == pytest.approx(3.40, abs=0.01)
    p, m_rcs, m_core = TABLE2["p_P"][1], TABLE2["m_RCS"][1], TABLE2["m_core"][1]
    h_byp_needed = (m_rcs * _h(p, s2["T_So"]) - m_core * pr2["h_out"]) / (m_rcs - m_core)
    Q_byp = (m_rcs - m_core) * (_h(p, s2["T_So"]) - pr2["h_in"])
    assert props.T_ph(p, h_byp_needed) == pytest.approx(523.0, abs=0.1)
    assert Q_byp == pytest.approx(12.95e6, abs=0.02e6)


def test_two_sg_pressures_give_a_quadratic_line_loss_and_a_header_at_33p86_bar():
    """S-6: 34.52 bar at 35.22 kg/s and 34.40 at 31.85 -> k = 5.3e-4 bar/(kg/s)^2, header
    0.66 bar below the SG outlets."""
    (p1, p2), (m1, m2) = TABLE2["p_S"][1], TABLE2["m_fw"][1]
    k = (p1 - p2) / (m1**2 - m2**2)
    assert k / 1e5 == pytest.approx(5.3e-4, abs=0.05e-4)
    p_header = p1 - k * m1**2
    assert p_header == pytest.approx(DERIVED["p_header"], abs=0.01e5)
    assert p2 - k * m2**2 == pytest.approx(p_header, abs=1.0)


# ---------------------------------------------------------------- [D] the loop
def test_printed_losses_are_total_pressure_decreases(boc):
    """The 17.4-m vessel model can drive at most g drho H = 18.2 kPa, less than the printed
    core-region 'loss' 23.57 kPa; the riser figure is 10.06 m of hot column [D] beside the
    FSAR's 13.2 m and the model's dL 7.9 m."""
    pr, _ = boc
    p = TABLE2["p_P"][1]
    rho_c, rho_h = _rho(p, TABLE2["T_in"][1]), _rho(p, pr["T_hot"])
    H = TEXT["z_top"] - TEXT["z_bot"]
    assert H == pytest.approx(17.42, abs=0.005)
    assert G * (rho_c - rho_h) == pytest.approx(DERIVED["g_drho"], abs=1.0)
    assert G * (rho_c - rho_h) * H == pytest.approx(DERIVED["head_max"], abs=0.05e3)
    assert G * (rho_c - rho_h) * H < TEXT["dp_core"]
    assert TEXT["dp_riser"] / (rho_h * G) == pytest.approx(DERIVED["riser_column"], abs=0.01)
    assert TEXT["dp_riser"] / (rho_h * G) < FSAR_RISER_HEIGHT
    assert CORE_DCA2020.dL < TEXT["dp_riser"] / (rho_h * G)
    # smrsim's driving head at HZDR's temperatures
    assert G * CORE_DCA2020.dL * (rho_c - rho_h) == pytest.approx(8.24e3, abs=0.01e3)


def test_core_velocity_and_assembly_flow():
    rho_c = _rho(TABLE2["p_P"][1], TABLE2["T_in"][1])
    v = TABLE2["m_core"][1] / (rho_c * FSAR_CORE_FLOW_AREA)
    assert v == pytest.approx(DERIVED["v_core"], abs=0.005)
    assert v < TEXT["v_max"][0] < TEXT["v_max"][1]
    m_avg = TABLE2["m_core"][1] / TEXT["n_assemblies"]
    assert m_avg == pytest.approx(13.39, abs=0.01)
    assert TEXT["m_assembly"][0] - TEXT["m_assembly"][1] < m_avg < TEXT["m_assembly"][0]


# ---------------------------------------------------------------- [D] core data vs the preset
def test_uo2_mass_from_the_power_density_is_the_geometric_mass():
    m_U = TABLE2["P"][1] / TEXT["power_density"]
    m_UO2 = m_U * (238.03 + 2 * 15.999) / 238.03
    assert m_U == pytest.approx(9367.0, abs=1.0)
    assert m_UO2 == pytest.approx(DERIVED["m_UO2"], abs=1.0)
    assert m_UO2 / FSAR_UO2_GEOMETRIC_KG - 1 == pytest.approx(-0.007, abs=1e-3)


def test_xenon_worth_2279_pcm_cited_beside_rho_xe_eq0(boc):
    """H-Z3 (user, 2026-09-04): `rho_Xe_eq0` stays -2,500 pcm [A]; HZDR's printed 2,279 pcm
    (= 201 ppm x the EOC boron coefficient; 2,194 with the BOC one) is cited beside it."""
    d_ppm = TABLE1["boron_ppm"][0] - TEXT["boron_eq_boc"]
    assert d_ppm == pytest.approx(201.0, abs=0.05)
    assert d_ppm * abs(TABLE1["boron_pcm_ppm"][1]) == pytest.approx(DERIVED["xe_pcm"][0], abs=1.0)
    assert d_ppm * abs(TABLE1["boron_pcm_ppm"][0]) == pytest.approx(DERIVED["xe_pcm"][1], abs=1.0)
    assert TEXT["xe_pcm"] == DERIVED["xe_pcm"][0]
    rho_eq0 = PLANT_DCA2020.xenon.rho_Xe_eq0 * 1e5
    assert rho_eq0 == pytest.approx(-2500.0)
    assert rho_eq0 / -TEXT["xe_pcm"] == pytest.approx(1.10, abs=0.005)


def test_core_coefficients_against_the_fsar_bands_and_the_preset():
    """Doppler 0.74-0.80 x the preset and outside the FSAR best-estimate band; EOC MTC 16 %
    beyond the most-negative best estimate but inside the design band; boron in band."""
    dtc = [v / 1.8 for v in TABLE1["DTC_pcm_K"]]  # pcm/F
    mtc = [v / 1.8 for v in TABLE1["MTC_pcm_K"]]
    a_F = CORE_DCA2020.alpha_F * 1e5
    assert TABLE1["DTC_pcm_K"][0] / a_F == pytest.approx(0.74, abs=0.005)
    assert TABLE1["DTC_pcm_K"][1] / a_F == pytest.approx(0.80, abs=0.005)
    assert all(v > max(FSAR_DTC_BE_PCM_F) for v in dtc)  # less negative than the BE band
    assert mtc[0] == 0.0
    assert abs(mtc[1]) / abs(FSAR_MTC_BE_PCM_F[1]) - 1 == pytest.approx(0.16, abs=0.005)
    assert FSAR_MTC_DESIGN_PCM_F[1] < mtc[1] < FSAR_MTC_BE_PCM_F[1]
    for v in TABLE1["boron_pcm_ppm"]:
        assert FSAR_BORON_PCM_PPM[1] < v < FSAR_BORON_PCM_PPM[0]
    assert abs(CORE_DCA2020.alpha_C * 1e5 - (-34.0)) < 0.5


# ---------------------------------------------------------------- validation-table rows
def _row(T, pr, se):
    dp = DCA2020
    Tsat_dca = props.T_sat(dp.p_S)
    return dict(
        m_P=T["m_RCS"][1] / dp.m_P - 1,
        T_hot=pr["T_hot"] - 273.15 - dp.T_hot,
        T_cold=T["T_in"][1] - 273.15 - dp.T_cold,
        T_avg=pr["T_avg"] - 273.15 - dp.T_avg,
        p_P=(T["p_P"][1] - dp.p_P) / 1e5,
        p_S=(se["p_m"] - dp.p_S) / 1e5,
        T_So=se["T_So"] - 273.15 - dp.T_So,
        superheat=(se["T_So"] - props.T_sat(se["p_m"])) - (dp.T_So + 273.15 - Tsat_dca),
        m_S=se["m"] / dp.m_S_cited - 1,
        T_fw=T["T_fw"][1] - 273.15 - dp.T_fw,
        Q_SG=se["Q"] / dp.Q_SG_cited - 1,
    )


@pytest.mark.parametrize("which", ["boc", "eoc"])
def test_validation_table_row(which, request):
    """Deviations HZDR - DCA-2020 design point as printed in the note's Sec. 7 (script Sec. 8);
    m_P is a targeted number (Ch. 15 bias), not a prediction."""
    pr, se = request.getfixturevalue(which)
    want = ROW_BOC if which == "boc" else ROW_EOC
    got = _row(TABLE2 if which == "boc" else TABLE4, pr, se)
    for k, v in want.items():
        tol = 5e-4 if k in ("m_P", "m_S", "Q_SG") else 0.01
        assert got[k] == pytest.approx(v, abs=tol), k


# ---------------------------------------------------------------- [D] smrsim, paper assignment
def _report(sol):
    x, u, pl = sol
    o = pl.outputs(x, u)
    sg = pl.sg.outputs(x[pl.I_SG], pl.evaluate(x, u).u_sg)
    return dict(
        m_P=o["m_C"],
        T_avg=0.5 * (x[pl.I_HL] + x[pl.I_DR]),
        p_S=x[9],
        T_So=o["T_So"] + 273.15,
        approach=o["approach"],
        L3=sg["L3"],
        T_F=x[2] + 273.15,
        Q_SG=o["Q_SG"],
    )


@pytest.mark.slow
def test_plant_dca2020_in_hzdr_assignment_boc_and_eoc(boc, eoc):
    """(a) / (c): (P, p_S, m_S, T_fw, p_P) imposed, T_avg free (`Plant.steady_state`): the
    preset needs T_avg +6.3 K (BOC) / +2.6 K (EOC) over the paper's, most of it the loop
    flow (594 vs 540 kg/s; +5.8 / +1.75 K and 579 kg/s until step 5e: the live head carries
    +0.4 %/K more at a hotter loop level). Change detector (re-pinned 2026-09-18)."""
    plant = Plant(PLANT_DCA2020)
    T_fw_C = TABLE2["T_fw"][1] - 273.15
    pr2, s2 = boc
    r = _report(
        plant.steady_state(
            P=TABLE2["P"][1],
            p_S=s2["p_m"],
            C_L=s2["m"] / s2["p_m"],
            T_Si=T_fw_C,
            p_P=TABLE2["p_P"][1],
        )
    )
    want = SMRSIM["a"]
    assert r["T_avg"] == pytest.approx(want["T_avg"], abs=0.01)
    assert r["m_P"] == pytest.approx(want["m_P"], abs=0.1)
    assert r["T_So"] == pytest.approx(want["T_So"], abs=0.01)
    assert r["approach"] == pytest.approx(want["approach"], abs=0.01)
    assert r["p_S"] == pytest.approx(want["p_S"], abs=0.01e5)
    assert r["Q_SG"] == pytest.approx(TABLE2["P"][1], rel=1e-3)
    assert r["T_avg"] + 273.15 - pr2["T_avg"] == pytest.approx(
        +6.26, abs=0.02
    )  # 5.77 (5e), 6.32 (5f)
    assert r["m_P"] / TABLE2["m_RCS"][1] - 1 == pytest.approx(+0.100, abs=1e-3)  # 0.073
    pr4, s4 = eoc
    r = _report(
        plant.steady_state(
            P=TABLE4["P"][1],
            p_S=s4["p_m"],
            C_L=s4["m"] / s4["p_m"],
            T_Si=T_fw_C,
            p_P=TABLE4["p_P"][1],
        )
    )
    want = SMRSIM["c"]
    assert r["T_avg"] == pytest.approx(want["T_avg"], abs=0.01)
    assert r["T_So"] == pytest.approx(want["T_So"], abs=0.01)
    assert r["T_avg"] + 273.15 - pr4["T_avg"] == pytest.approx(
        +2.54, abs=0.02
    )  # 1.75 (5e), 2.60 (5f)


@pytest.mark.slow
def test_plant_dca2020_in_hzdr_assignment_inl_row():
    """(a'): the INL 2019 row re-read with (p_S, m_S) imposed and T_avg free is +2.09 K of
    T_avg (+2.03 until step 5e, +2.11 until 5f), not the INL note's "-4.4 % p_S" (F-4; INL
    note Sec. 3.4 addendum)."""
    plant = Plant(PLANT_DCA2020)
    r = _report(
        plant.steady_state(P=160.3e6, p_S=34.6e5, C_L=67.6 / 34.6e5, T_Si=148.8, p_P=127.6e5)
    )
    want = SMRSIM["a_inl"]
    assert r["T_avg"] == pytest.approx(SMRSIM["a_inl_row_T_avg"], abs=0.01)
    assert r["m_P"] == pytest.approx(want["m_P"], abs=0.1)
    assert r["approach"] == pytest.approx(want["approach"], abs=0.01)
    # 2.03 until 5e, 2.11 until step 5f (D44)
    assert r["T_avg"] + 273.15 - 556.15 == pytest.approx(+2.09, abs=0.02)


@pytest.mark.slow
def test_plant_dca2020_pinch_map_slopes(boc):
    """(b) / (b') / (b''): at fixed (T_avg, m_S) the pinch-limited SG's p_S moves 5-7 bar per %
    of steam flow and ~0.7 bar/K of T_avg (0.76 until step 5e) -- the amplification behind
    F-4. Never a validation-table comparison (H-Z4)."""
    plant = Plant(PLANT_DCA2020)
    pr2, s2 = boc
    T_avg_C = pr2["T_avg"] - 273.15
    T_fw_C = TABLE2["T_fw"][1] - 273.15
    p_S = {}
    for m_s, want in SMRSIM["b_scan"].items():
        x, u, pl = plant.steady_state_at_tavg(
            TABLE2["P"][1], m_s, T_avg_C, T_Si=T_fw_C, p_P=TABLE2["p_P"][1]
        )
        p_S[m_s] = x[9]
        assert x[9] == pytest.approx(want, abs=0.01e5), m_s
    assert p_S[67.07] == pytest.approx(SMRSIM["b"]["p_S"], abs=0.01e5)
    m0 = s2["m"]
    # the note's three secants: 66.5-67.07, 67.07-67.6 and 67.07-68.2 kg/s
    slopes = [
        (p_S[b] - p_S[a]) / 1e5 / ((b - a) / m0 * 100)
        for a, b in ((66.5, 67.07), (67.07, 67.6), (67.07, 68.2))
    ]
    assert slopes[0] == pytest.approx(7.2, abs=0.1)
    assert slopes[1] == pytest.approx(5.5, abs=0.1)
    assert slopes[2] == pytest.approx(4.5, abs=0.1)
    x, u, pl = plant.steady_state_at_tavg(
        TABLE2["P"][1], m0, T_avg_C + 0.5, T_Si=T_fw_C, p_P=TABLE2["p_P"][1]
    )
    assert x[9] == pytest.approx(SMRSIM["b_plus_half_K"], abs=0.01e5)
    assert (x[9] - p_S[67.07]) / 1e5 / 0.5 == pytest.approx(0.69, abs=0.03)  # 0.76 until 5e


@pytest.mark.slow
def test_plant_dca2020_design_point_restates_the_6_1a_pins():
    dp = DCA2020
    plant = Plant(PLANT_DCA2020)
    r = _report(plant.steady_state_at_tavg(dp.P, M_S_DCA2020, dp.T_avg, T_Si=dp.T_fw, p_P=dp.p_P))
    want = SMRSIM["d"]
    assert r["p_S"] == pytest.approx(want["p_S"], abs=0.01e5)
    assert r["approach"] == pytest.approx(want["approach"], abs=0.01)
    assert r["L3"] == pytest.approx(want["L3"], abs=0.01)
    assert r["T_F"] == pytest.approx(want["T_F"], abs=0.5)
    # the lumped fuel temperature sits below the paper's peak centreline (a bound only)
    assert r["T_F"] < TEXT["T_fuel_cl"][0]
