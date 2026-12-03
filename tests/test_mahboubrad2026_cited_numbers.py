"""Mahboub Rad et al. 2026 (arXiv:2606.19296v2) study note (docs/notes/mahboubrad2026/, Sec. 9
cited-numbers block; hand-off H-M1, STATUS_LOG 2026-09-09 (Cowork, the Mahboub Rad v2 note)):
their Table 8 rated point [P] closed with IAPWS-IF97 (their eta_SG = 0.9946 is the FSAR's own
160 MW / 67.07 kg/s gap); their SG closure re-run in the smrsim steam generator under three
closures -- the arithmetic driving force + cascade interface reproduces their Table 8 lengths
and T_So, the 2016 length-weighted interface and the counterflow LMTD closure do not (the
third witness for D31 / D32 after Wu 2023 and the FSAR point); the F-4 row (smrsim in their
assignment); their phi^(1/3) flow law against the FSAR ladder; their gains in smrsim units;
their mean void fraction against the Jensen-Tummescheit readings.

Falsifiable pins (the note says so): the Table 8 primary / secondary closure and its 0.7 %
gap; the arith + cascade row within 0.15 m / 1 K of Table 8 (THE pin); the phi^(1/3) ladder
deviations [D] against the FSAR Table 5.1-2 flows [P]; the gain conversions [D]; the Zivi /
no-slip void fractions [D] and that no standard reading gives their 0.2519. CHANGE DETECTORS
(labelled): the other two closure rows, the F-4 row, smrsim's own ladder deviations and its
design-point conductances at commit 499c689."""

import math

import numpy as np
import pytest

from smrsim import props
from smrsim import units as U
from smrsim.design_points import DCA2020
from smrsim.plant import PLANT_DCA2020, Plant
from smrsim.steam_generator import (
    M_S_DCA2020,
    SG_DCA2020,
    SG_DCA2020_UNFITTED,
    SteamGenerator,
    mean_void_fraction,
)

PSI = U.PSI_TO_PA

# ---------------------------------------------------------------- the note's block (Sec. 9)
MR = dict(
    # Table 8 [P] (simulation column) and Tables 1-3 [P]
    P=160e6,
    T_hot=310.0,
    T_cold=258.11,
    p_P=12.76e6,
    p_S=3.448e6,
    T_So=306.86,
    T_fw=148.72,
    m_P=587.0,
    m_S=67.07,
    L=24.2,
    L1=2.95,
    L2=18.49,
    L3=2.76,
    N=1380,
    D_o=0.0159,
    D_i=0.01336,
    A_p=0.7266,
    A_s=0.1935,
    alpha_o=19093.0,
    alpha_i=2697.0,
    eta_SG=0.9946,
    rho_w=8192.0,
    c_w=463.0,
    gamma_bar=0.251913,
    V_core=2.5202,
    V_HL=17.9812,
    V_CL=16.3671,  # = FSAR Table 5.1-1 89 / 635 / 578 ft3
    beta=0.007,
    Lambda=2.0e-5,
    lam=0.1,  # = 2016 Table A.1
    alpha_f=-2.16e-5,
    alpha_c=-1.8e-4,  # = 2016 Table A.1
    tau_f=0.97,
    m_f=11252.0,
    c_pf=467.0,  # m_f, c_pf = 2016 Table A.1
    h_fc=1135.0,
    A_fc=583.0,  # h_fc A_fc = 661.7 kW/K (2016)
    K_P_rod=3.5e-4,
    K_I_rod=0.017,  # series form K_P [e + K_I int e]
    K_P_fw=4.354e-5,
    K_I_fw=1e-4,
    K_P_V=0.0015,
    K_I_V=2.5,
    tau_V=0.1,
    P_mech=50e6,
    eta_isen=0.8828,
    eta_mech=0.8828,
    # [D] script Sec. 1
    Q_primary=160.01e6,
    Q_secondary=158.93e6,
    ratio=0.9933,
    superheat=65.16,
    T_avg=284.06,
    Q_regions=(27.97e6, 117.86e6, 13.10e6),
    # [D] script Secs. 2-4 (smrsim at 499c689)
    UA_i_mr=156.2e3,
    UA_o_mr_eff=1309.0e3,  # W/m/K per metre of bundle
    # L1, L2, L3 [m], T_So, T_Po [C]
    closure_arith_casc=(3.00, 18.58, 2.62, 307.67, 258.44),  # the pin
    closure_arith_lw=(3.06, 16.45, 4.69, 330.89, 257.05),
    closure_lmtd_casc=(3.38, 18.33, 2.49, 296.75, 259.12),
    smrsim_in_their_assignment=(2.86, 13.51, 7.83, 306.80, 258.49),  # the F-4 row
    UA_required_fsar_67kg=(476.8e3, 2754.8e3, 643.6e3),  # W/K; FSAR SG note Sec. 3.3
    UA_theirs=(412e3, 2580e3, 385e3),  # W/K; 139.5 kW/m/K x L_k
    # [D] script Sec. 5: phi^(1/3) vs the FSAR ladder, % at 75 / 50 / 15 %
    ladder_dev_phi13=(+2.2, +5.0, +11.3),
    ladder_dev_smrsim=(+0.2, 0.0, -2.3),  # (+0.2, 0.0, -2.9) in the note, until step 5e
    # [D] script Secs. 6-7
    rod_gain_pcm_per_K=35.0,
    rod_reset_s=58.8,
    fw_gain_kg_s_per_psi=0.300,
    dh_T_from_50MW=844.5e3,  # [D] P_mech = eta_mech m_s dh_T
    dh_T_fig7d=854.5e3,  # [F] Fig. 7d
    gamma_zivi=0.8519,
    gamma_noslip=0.9362,
)
FSAR_LADDER = {1.0: 587.0, 0.75: 521.6, 0.50: 443.7, 0.15: 280.2}  # [P] FSAR Rev. 5 Table 5.1-2


# ---------------------------------------------------------------- [P] the printed set
def test_their_parameter_set_is_the_2016_table_a1_at_the_dca_point():
    """Finding (1) / S-9: the kinetics, coefficients, fuel mass and fuel-to-coolant
    conductance are the 2016 Table A.1 numbers; the volumes the FSAR Table 5.1-1 ft3."""
    from smrsim.core import CORE_DISSERTATION_A1 as A1

    assert (MR["beta"], MR["Lambda"], MR["lam"]) == (A1.beta, A1.Lambda, A1.lam)
    assert (MR["alpha_f"], MR["alpha_c"]) == pytest.approx((A1.alpha_F, A1.alpha_C))
    assert (MR["m_f"], MR["c_pf"]) == pytest.approx((A1.m_F, A1.cp_F))
    assert MR["h_fc"] * MR["A_fc"] == pytest.approx(A1.UA_FC, rel=2e-3)  # 661.7 kW/K
    ft3 = 0.3048**3
    assert (MR["V_core"], MR["V_HL"], MR["V_CL"]) == pytest.approx(
        (89 * ft3, 635 * ft3, 578 * ft3), rel=1e-3
    )
    assert MR["L1"] + MR["L2"] + MR["L3"] == pytest.approx(MR["L"], abs=0.01)
    assert (MR["p_S"], MR["m_P"], MR["T_fw"]) == pytest.approx(
        (DCA2020.p_S, DCA2020.m_P, DCA2020.T_fw), rel=2e-3
    )


# ---------------------------------------------------------------- [D] Table 8 closed
def test_table_8_point_closes_with_the_fsar_gap():
    """Finding (2): the primary side closes on 160 MW; the secondary at 67.07 kg/s carries
    158.93 MW, the FSAR's own 160 / 159.1 gap -- their eta_SG = 0.9946 is that closure
    (0.7 % here, since their 310.00 C hot leg is not the FSAR's 310.06); smrsim closes the
    same pair with M_S_DCA2020 = 67.56 kg/s and no loss."""
    h_hot = props.h_pT(MR["p_P"], MR["T_hot"])
    h_cold = props.h_pT(MR["p_P"], MR["T_cold"])
    h_so = props.h_pT(MR["p_S"], MR["T_So"])
    h_fw = props.h_pT(MR["p_S"], MR["T_fw"])
    Q_p = MR["m_P"] * (h_hot - h_cold)
    Q_s = MR["m_S"] * (h_so - h_fw)
    assert Q_p == pytest.approx(MR["Q_primary"], rel=1e-4)
    assert Q_s == pytest.approx(MR["Q_secondary"], rel=1e-4)
    assert Q_s / Q_p == pytest.approx(MR["ratio"], abs=1e-4)
    assert Q_s / Q_p == pytest.approx(MR["eta_SG"], abs=2e-3)  # the same gap, to 0.2 %
    assert M_S_DCA2020 * (h_so - h_fw) == pytest.approx(160e6, rel=3e-3)  # smrsim's route
    Tsat = props.T_sat(MR["p_S"]) - 273.15
    assert MR["T_So"] - Tsat == pytest.approx(MR["superheat"], abs=0.02)
    assert 0.5 * (MR["T_hot"] + MR["T_cold"]) == pytest.approx(MR["T_avg"], abs=0.01)
    h_g = props.sat_vapor(MR["p_S"])[1]
    h_f = props.sat_liquid(MR["p_S"])[1]
    Q = (MR["m_S"] * (h_f - h_fw), MR["m_S"] * (h_g - h_f), MR["m_S"] * (h_so - h_g))
    assert Q == pytest.approx(MR["Q_regions"], rel=1e-3)


def test_their_conductances_per_metre_of_bundle():
    """UA_i = N pi D_i alpha_i (uniform), UA_o = N pi D_o alpha_o x eta_SG on the wall."""
    UA_i = MR["N"] * math.pi * MR["D_i"] * MR["alpha_i"]
    UA_o = MR["N"] * math.pi * MR["D_o"] * MR["alpha_o"] * MR["eta_SG"]
    assert UA_i == pytest.approx(MR["UA_i_mr"], rel=1e-3)
    assert UA_o == pytest.approx(MR["UA_o_mr_eff"], rel=1e-3)
    # their per-region UA = 1 / (1/UA_i + 1/UA_o) x L_k, the counterflow requirement of the
    # FSAR SG note at the same 67.07-kg/s point is 14 / 6 / 40 % above it (finding (3))
    UA_k = 1.0 / (1.0 / UA_i + 1.0 / UA_o)
    theirs = tuple(UA_k * L for L in (MR["L1"], MR["L2"], MR["L3"]))
    assert theirs == pytest.approx(MR["UA_theirs"], rel=2e-2)
    for t, req in zip(theirs, MR["UA_required_fsar_67kg"]):
        assert t < req


# ---------------------------------------------------------------- [D] their closure in smrsim's SG
def _their_sg(**kw):
    UA_i = MR["N"] * math.pi * MR["D_i"] * MR["alpha_i"]
    UA_o = MR["N"] * math.pi * MR["D_o"] * MR["alpha_o"] * MR["eta_SG"]
    base = SG_DCA2020_UNFITTED.with_(
        htc="constant",
        UA_i=(UA_i,) * 3,
        UA_o=(UA_o,) * 3,
        d_i=MR["D_i"],
        d_o=MR["D_o"],
        d_wall_o=MR["D_o"],
        p_P=MR["p_P"],
        cp_P_mode="enthalpy",
        m_S0=MR["m_S"],
        T_Si0=MR["T_fw"],
        T_Pi0=MR["T_hot"],
        m_P0=MR["m_P"],
        p_S0=MR["p_S"],
        T_So0=MR["T_So"],
        L1_0=MR["L1"],
        L2_0=MR["L2"],
        **kw,
    )
    sg = SteamGenerator(base)
    x, u = sg.steady_state(
        m_S=MR["m_S"], T_Si=MR["T_fw"], T_Pi=MR["T_hot"], m_P=MR["m_P"], p_S=MR["p_S"]
    )
    o = sg.outputs(x, u)
    return (x[0], x[1], o["L3"], o["T_So"], o["T_Po"])


def test_table_8_lengths_come_out_under_arith_plus_cascade_only():
    """Finding (3), THE pin: with their conductances at their boundary conditions the smrsim
    SG reproduces Table 8 (2.95 / 18.49 / 2.76 m, 306.86 C) within 0.15 m and 1 K ONLY under
    the arithmetic driving force + the cascade interface (their Eq. 22 IS the cascade). The
    2016 length-weighted interface lands 2 m of superheater and 24 K away (the D31 bias),
    the counterflow LMTD closure 10 K short (their UA are below the counterflow requirement,
    D32). The two failing rows are change detectors of the note's numbers."""
    casc = _their_sg(driving_force="arith", interface_interp="cascade")
    for got, ref in zip(casc[:3], (MR["L1"], MR["L2"], MR["L3"])):
        assert abs(got - ref) <= 0.15
    assert abs(casc[3] - MR["T_So"]) <= 1.0
    assert casc == pytest.approx(MR["closure_arith_casc"], abs=0.02)  # change detector
    lw = _their_sg(driving_force="arith", interface_interp="length_weighted")
    assert lw[3] - MR["T_So"] > 20.0 and lw[2] - MR["L3"] > 1.5  # the D31 bias, falsifiable
    assert lw == pytest.approx(MR["closure_arith_lw"], abs=0.02)  # change detector
    lm = _their_sg(driving_force="lmtd", interface_interp="cascade")
    assert MR["T_So"] - lm[3] > 5.0  # the counterflow closure falls short (D32)
    assert lm == pytest.approx(MR["closure_lmtd_casc"], abs=0.02)  # change detector


def test_smrsim_sg_in_their_assignment_the_f4_row():
    """The validation-table row per the HZDR note's F-4 rule: SG_DCA2020 at their (p_S, m_S,
    T_fw, T_Pi, m_P). T_So and Q agree by construction (the duty is fixed by the
    assignment); the partition (L1, L2, L3) and T_Po are the row's content -- change
    detectors of the note's numbers at 499c689."""
    sg = SteamGenerator(SG_DCA2020)
    x, u = sg.steady_state(
        m_S=MR["m_S"], T_Si=MR["T_fw"], T_Pi=MR["T_hot"], m_P=MR["m_P"], p_S=MR["p_S"]
    )
    o = sg.outputs(x, u)
    row = (x[0], x[1], o["L3"], o["T_So"], o["T_Po"])
    assert row == pytest.approx(MR["smrsim_in_their_assignment"], abs=0.02)  # change detector
    assert o["T_So"] == pytest.approx(MR["T_So"], abs=0.1)  # by construction
    assert o["T_Po"] == pytest.approx(MR["T_cold"], abs=0.5)
    assert o["Q_total"] == pytest.approx(MR["Q_secondary"], rel=1e-3)


# ---------------------------------------------------------------- [D] the flow law (D30)
def test_phi_one_third_law_against_the_fsar_ladder():
    """Finding (5): m = 587 phi^(1/3) is the constant-R_p law with the temperature dependence
    removed: +2.2 / +5.0 / +11.3 % against the FSAR ladder at 75 / 50 / 15 %."""
    dev = tuple(
        (587.0 * f ** (1.0 / 3.0) / m - 1.0) * 100 for f, m in FSAR_LADDER.items() if f < 1.0
    )
    assert dev == pytest.approx(MR["ladder_dev_phi13"], abs=0.06)


def test_smrsim_flow_law_on_the_constant_tavg_program():
    """smrsim's fitted law (D30) on the constant-T_avg program: +0.2 / 0.0 / -2.3 % at the
    same points (change detector; the note's numbers were +0.2 / 0.0 / -2.9 under the
    pre-5e law, re-pinned 2026-09-18; the 50 % row is the fit point)."""
    from scipy.optimize import brentq

    core = Plant(PLANT_DCA2020).core
    dev = []
    for frac, m_fsar in FSAR_LADDER.items():
        if frac >= 1.0:
            continue

        def resid(T_ci, frac=frac):
            xc, _ = core.steady_state(P=frac * 160e6, T_Ci=T_ci, p_P=DCA2020.p_P)
            return 0.5 * (xc[4] + T_ci) - DCA2020.T_avg

        T_ci = brentq(resid, 200.0, 284.0)
        xc, _ = core.steady_state(P=frac * 160e6, T_Ci=T_ci, p_P=DCA2020.p_P)
        dev.append((core.flow(xc[3], xc[4], T_ci, DCA2020.p_P) / m_fsar - 1.0) * 100)
    assert tuple(dev) == pytest.approx(MR["ladder_dev_smrsim"], abs=0.06)
    assert abs(dev[1]) < 0.05  # the 50 % fit point


# ---------------------------------------------------------------- [D] gains, turbine, void
def test_their_gains_in_smrsim_units():
    """Finding (6): rods 35 pcm/K with a 58.8-s reset (series form); feedwater 0.300 kg/s
    per psi. The gain of the control module that the note sets beside them (K_v T_d = 100
    pcm/K) is asserted with that module, tests/test_control_mcs.py, which is not part of the
    benchmark release."""
    assert MR["K_P_rod"] * 1e5 == pytest.approx(MR["rod_gain_pcm_per_K"])
    assert 1.0 / MR["K_I_rod"] == pytest.approx(MR["rod_reset_s"], abs=0.05)
    assert MR["K_P_fw"] * PSI == pytest.approx(MR["fw_gain_kg_s_per_psi"], abs=5e-4)


def test_turbine_specific_work_from_50_mw():
    """Finding (9) / P-2: P_mech = eta_mech m_S dh_T gives dh_T = 844.5 kJ/kg at 50 MW /
    67.07 kg/s (Fig. 7d reads 854.5, +1.2 %); smrsim's isentropic chain at their inlet state
    to 0.2 bar with eta 0.83 gives 715.3 kJ/kg and 47.97 MW (the note's Sec. 6 line) -- the
    two turbine levels differ by 15 % (their Simscape Rankine cycle with two HP / LP stages
    against the port's single isentropic drop to the condenser, D28), which paper 1 states
    as the missing back-pressure / condenser dynamics."""
    dh = MR["P_mech"] / MR["eta_mech"] / MR["m_S"]
    assert dh == pytest.approx(MR["dh_T_from_50MW"], rel=1e-3)
    assert abs(MR["dh_T_fig7d"] / dh - 1.0) < 0.02
    h_so = props.h_pT(MR["p_S"], MR["T_So"])
    s_o = props.s_ph(MR["p_S"], h_so)
    h_cs, _ = props.h_ps(0.2e5, s_o)
    dh_port = 0.83 * (h_so - h_cs)
    assert (h_so, h_cs) == pytest.approx((2998.1e3, 2136.4e3), abs=100.0)
    assert dh_port == pytest.approx(715.3e3, abs=100.0)  # the note's number
    assert MR["m_S"] * dh_port == pytest.approx(47.97e6, rel=1e-3)
    assert 0.10 < 1.0 - dh_port / dh < 0.20  # the level difference is real, not a rounding


def test_void_fraction_0p2519_is_no_standard_reading():
    """Finding (7): at 3.448 MPa the Jensen-Tummescheit mean void fraction is 0.852 with the
    Zivi slip and 0.936 without; their gamma_bar = 0.2519 is 3.4x below Zivi and matches
    neither, nor the liquid fractions or the inverted exponent."""
    vf, _ = props.sat_liquid(MR["p_S"])
    vg, _ = props.sat_vapor(MR["p_S"])
    rf, rg = 1 / vf, 1 / vg
    zivi = mean_void_fraction(rf, rg, 1.0 / 3.0)
    noslip = mean_void_fraction(rf, rg, 0.0)
    assert zivi == pytest.approx(MR["gamma_zivi"], abs=5e-4)
    assert noslip == pytest.approx(MR["gamma_noslip"], abs=5e-4)
    assert zivi / MR["gamma_bar"] == pytest.approx(3.4, abs=0.05)
    cands = (zivi, noslip, 1 - zivi, 1 - noslip, mean_void_fraction(rf, rg, 2.0 / 3.0))
    assert all(abs(c - MR["gamma_bar"]) > 0.05 for c in cands)
    assert np.isfinite(cands).all()
