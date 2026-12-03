"""INL/EXT-19-55520 (Frick 2019) study note (docs/notes/inl2019_modelica/, Sec. 7 cited-numbers
block; hand-off H-I1, STATUS_LOG 2026-09-04): the one printed steady state [P], its T_avg
setpoint [F], the IAPWS-IF97 closure [D], the recovered DCA anchors, the paper-1 validation-
table row against the DCA-2020 design point, and `PLANT_DCA2020` run at the report's boundary
(slow).

Re-derived from the note's [P] / [F] inputs independently of its script (same method, re-typed
here); tolerances are the note's own rounding. The smrsim rows are change detectors of the
note's Sec. 3.4 numbers at commit 86a9b0b (step 6.1), not a validation against the report:
the report prints no equations, parameters or SG internals."""

import pytest
from scipy.optimize import brentq

from smrsim import M_S_DCA2020, PLANT_DCA2020, Plant, props
from smrsim import units as U
from smrsim.design_points import DCA2020

LBH = U.LB_TO_KG / 3600.0  # lbm/hr -> kg/s

INL = dict(  # Case 1, Sec. 2.3.1 pp. 14-16 [P]; Fig. 7d [F]
    P=160.3e6,  # W
    P_e=50.0e6,
    p_S=34.6e5,  # Pa; 501.8 psia
    p_S_psia=501.8,
    T_So=580.9,  # K; 585.95 F
    T_So_F=585.95,
    superheat_F=118.0,  # "approximately"
    m_S=67.6,  # kg/s; 536,500 lbm/hr, "+0.8 %" on the best estimate
    m_S_lbh=536_500.0,
    dev_m_S=+0.008,
    p_P=127.6e5,  # Pa; 1851 psia
    p_P_psia=1851.0,
    m_P=561.7,  # kg/s; 4.458e6 lbm/hr, "-4.6 %" on nominal
    m_P_lbh=4.458e6,
    dev_m_P=-0.046,
    T_avg=556.15,  # K [F] Fig. 7d (+-0.05)
    p_S_band_lf=(33.5e5, 35.2e5),  # 100 -> 60 % ramp in 2 h
    T_So_lf=581.0,
)
DCA_TABLE_5_4_1_SG_FLOW_LBH = 532_298.0  # [P] (the anchor the report's "+0.8 %" recovers)
DCA_TABLE_4_4_1_RCS_FLOW_LBH = 4.66e6  # [P]

DERIVED = dict(  # note Sec. 7 [D], IAPWS-IF97
    superheat_K=65.8,
    superheat_F=118.5,
    h_So=3000.1e3,
    h_fw=628.8e3,
    T_fw_C=148.8,
    T_hot_C=310.24,
    T_cold_C=255.76,
    dT=54.49,
    approach=2.49,
    anchors_lbh=(532_259.0, 4.673e6),
)
ROW = dict(  # validation-table row: deviation INL - DCA-2020 (K / bar) or relative (%)
    P=+0.19e-2,
    m_P=-4.31e-2,
    T_hot=+0.14,
    T_cold=-2.34,
    T_avg=-1.10,
    p_P=+0.05,
    p_S=+0.13,
    T_So=+1.05,
    superheat=+0.84,
    m_S=+0.79e-2,
    T_fw=-0.11,
)
# re-pinned 2026-09-18 (step 5e, the live-density loop law; the INL T_avg sits 1.1 K below
# the program, where the live head carries less): until then m_P 589.0, p_S 33.07e5, T_So
# 305.97, superheat 66.6, L3 7.99
# re-pinned 2026-11-05 (step 5f, D44: the SG sees the report's p_P): p_S 33.13e5 -> 33.15e5,
# L3 7.96 -> 7.95; m_P, T_So and superheat stay inside their tolerances
SMRSIM_AT_INL_BOUNDARY = dict(m_P=586.2, p_S=33.15e5, T_So=306.04, superheat=66.6, L3=7.95)
SMRSIM_AT_DCA_POINT = dict(p_S=34.43e5, L3=7.70)  # the 6.1a pins, restated by the note


def _h(p, T_K):
    return props.h_pT(p, T_K - 273.15)


@pytest.fixture(scope="module")
def closure():
    """The note's Sec. 3 closure: secondary side from (p_S, T_So, m_S, P), primary side from
    (p_P, T_avg, m_P, P) with (T_hot + T_cold) / 2 = T_avg."""
    T_sat = props.T_sat(INL["p_S"])
    h_So = _h(INL["p_S"], INL["T_So"])
    h_fw = h_So - INL["P"] / INL["m_S"]
    T_fw = props.T_ph(INL["p_S"], h_fw)

    def resid(dT):
        h_hot = _h(INL["p_P"], INL["T_avg"] + dT / 2)
        h_cold = _h(INL["p_P"], INL["T_avg"] - dT / 2)
        return INL["m_P"] * (h_hot - h_cold) - INL["P"]

    dT = brentq(resid, 20.0, 90.0)
    return dict(
        superheat=INL["T_So"] - T_sat,
        h_So=h_So,
        h_fw=h_fw,
        T_fw=T_fw,
        dT=dT,
        T_hot=INL["T_avg"] + dT / 2,
        T_cold=INL["T_avg"] - dT / 2,
    )


# ---------------------------------------------------------------- [P] unit checks
def test_printed_pairs_agree_in_both_unit_systems():
    assert INL["m_S_lbh"] * LBH == pytest.approx(INL["m_S"], abs=0.05)
    assert INL["m_P_lbh"] * LBH == pytest.approx(INL["m_P"], abs=0.05)
    assert INL["p_S"] / U.PSI_TO_PA == pytest.approx(INL["p_S_psia"], abs=0.1)
    assert INL["p_P"] / U.PSI_TO_PA == pytest.approx(INL["p_P_psia"], abs=0.5)
    assert U.C_to_F(INL["T_So"] - 273.15) == pytest.approx(INL["T_So_F"], abs=0.01)


def test_recovered_anchors_are_the_dca_tables():
    """The report's "best estimate" steam flow is Table 5.4-1's and its "nominal" RCS flow is
    Table 4.4-1's (the values smrsim.design_points carries)."""
    m_S_ref = INL["m_S"] / (1 + INL["dev_m_S"])
    m_P_ref = INL["m_P"] / (1 + INL["dev_m_P"])
    assert m_S_ref / LBH == pytest.approx(DERIVED["anchors_lbh"][0], abs=1.0)
    assert m_P_ref / LBH == pytest.approx(DERIVED["anchors_lbh"][1], rel=1e-3)
    assert m_S_ref == pytest.approx(DCA_TABLE_5_4_1_SG_FLOW_LBH * LBH, rel=1e-3)
    assert m_S_ref == pytest.approx(DCA2020.m_S_cited, rel=1e-3)
    assert m_P_ref == pytest.approx(DCA_TABLE_4_4_1_RCS_FLOW_LBH * LBH, rel=3e-3)
    assert m_P_ref == pytest.approx(DCA2020.m_P, rel=4e-3)  # note: +0.28 % on 587.2


def test_preset_steam_flow_carries_the_same_plus_0p8_percent():
    """M_S_DCA2020 = the cited flow x 1.0073: both models run the SG at the full 160 MW."""
    assert M_S_DCA2020 / DCA2020.m_S_cited - 1 == pytest.approx(INL["dev_m_S"], abs=1e-3)


# ---------------------------------------------------------------- [D] the closure
def test_secondary_closure(closure):
    assert closure["superheat"] == pytest.approx(DERIVED["superheat_K"], abs=0.05)
    assert closure["superheat"] * 1.8 == pytest.approx(DERIVED["superheat_F"], abs=0.1)
    assert abs(closure["superheat"] * 1.8 - INL["superheat_F"]) < 1.0  # "approximately 118 F"
    assert closure["h_So"] == pytest.approx(DERIVED["h_So"], abs=50.0)
    assert closure["h_fw"] == pytest.approx(DERIVED["h_fw"], abs=50.0)
    assert closure["T_fw"] - 273.15 == pytest.approx(DERIVED["T_fw_C"], abs=0.05)
    # the implied feedwater is the DCA's 300 F within 0.1 K
    assert abs(closure["T_fw"] - 273.15 - DCA2020.T_fw) < 0.15


def test_primary_closure(closure):
    assert closure["dT"] == pytest.approx(DERIVED["dT"], abs=0.01)
    assert closure["T_hot"] - 273.15 == pytest.approx(DERIVED["T_hot_C"], abs=0.01)
    assert closure["T_cold"] - 273.15 == pytest.approx(DERIVED["T_cold_C"], abs=0.01)
    assert closure["T_hot"] - INL["T_So"] == pytest.approx(DERIVED["approach"], abs=0.01)
    # the report's SG sits closer to the pinch than the DCA design point
    assert closure["T_hot"] - INL["T_So"] < DCA2020.T_hot - DCA2020.T_So


def test_validation_table_row(closure):
    """Deviations INL 2019 - DCA-2020 design point, as printed in the note's Sec. 7."""
    dp = DCA2020
    sh_dca = dp.T_So + 273.15 - props.T_sat(dp.p_S)
    assert INL["P"] / dp.P - 1 == pytest.approx(ROW["P"], abs=5e-4)
    assert INL["m_P"] / dp.m_P - 1 == pytest.approx(ROW["m_P"], abs=5e-4)
    assert closure["T_hot"] - 273.15 - dp.T_hot == pytest.approx(ROW["T_hot"], abs=0.01)
    assert closure["T_cold"] - 273.15 - dp.T_cold == pytest.approx(ROW["T_cold"], abs=0.01)
    assert INL["T_avg"] - 273.15 - dp.T_avg == pytest.approx(ROW["T_avg"], abs=0.01)
    assert (INL["p_P"] - dp.p_P) / 1e5 == pytest.approx(ROW["p_P"], abs=0.01)
    assert (INL["p_S"] - dp.p_S) / 1e5 == pytest.approx(ROW["p_S"], abs=0.01)
    assert INL["T_So"] - 273.15 - dp.T_So == pytest.approx(ROW["T_So"], abs=0.01)
    assert closure["superheat"] - sh_dca == pytest.approx(ROW["superheat"], abs=0.01)
    assert INL["m_S"] / dp.m_S_cited - 1 == pytest.approx(ROW["m_S"], abs=5e-4)
    assert closure["T_fw"] - 273.15 - dp.T_fw == pytest.approx(ROW["T_fw"], abs=0.01)


def test_load_follow_band_brackets_the_steady_point():
    lo, hi = INL["p_S_band_lf"]
    assert lo < INL["p_S"] < hi
    assert abs(INL["T_So_lf"] - INL["T_So"]) < 0.5


# ---------------------------------------------------------------- [D] smrsim at the boundary
@pytest.mark.slow
def test_plant_dca2020_at_the_report_boundary(closure):
    """Note Sec. 3.4: at the report's (P, m_S, T_avg, T_fw, p_P) the preset returns the FSAR-
    ladder flow (+4.4 % on the report; +4.9 % until step 5e) and loses 1.5 bar of steam
    pressure (the DCA SG at the pinch, D31 / D32). Change detector (re-pinned 2026-09-18;
    the 2026-09-04 numbers of commit 86a9b0b in the comment above the dict)."""
    plant = Plant(PLANT_DCA2020)
    x, u, pl = plant.steady_state_at_tavg(
        INL["P"], INL["m_S"], INL["T_avg"] - 273.15, T_Si=closure["T_fw"] - 273.15, p_P=INL["p_P"]
    )
    o = pl.outputs(x, u)
    sg = pl.sg.outputs(x[pl.I_SG], pl.evaluate(x, u).u_sg)
    want = SMRSIM_AT_INL_BOUNDARY
    assert o["m_C"] == pytest.approx(want["m_P"], abs=0.1)
    assert x[9] == pytest.approx(want["p_S"], abs=0.01e5)
    assert o["T_So"] == pytest.approx(want["T_So"], abs=0.01)
    assert o["superheat"] == pytest.approx(want["superheat"], abs=0.05)
    assert sg["L3"] == pytest.approx(want["L3"], abs=0.01)
    assert o["Q_SG"] == pytest.approx(INL["P"], rel=1e-3)
    # the reading: +4.4 % flow, -4.3 % steam pressure, the approach opened from 2.49 to ~3.1 K
    assert o["m_C"] / INL["m_P"] - 1 == pytest.approx(+0.044, abs=0.002)  # +0.049 until 5e
    assert x[9] / INL["p_S"] - 1 == pytest.approx(-0.042, abs=0.002)  # -0.044 until 5e
    assert o["approach"] > closure["T_hot"] - INL["T_So"]


@pytest.mark.slow
def test_plant_dca2020_at_its_own_point_restates_the_6_1a_pins():
    dp = DCA2020
    plant = Plant(PLANT_DCA2020)
    x, u, pl = plant.steady_state_at_tavg(dp.P, M_S_DCA2020, dp.T_avg, T_Si=dp.T_fw, p_P=dp.p_P)
    sg = pl.sg.outputs(x[pl.I_SG], pl.evaluate(x, u).u_sg)
    assert x[9] == pytest.approx(SMRSIM_AT_DCA_POINT["p_S"], abs=0.01e5)
    assert sg["L3"] == pytest.approx(SMRSIM_AT_DCA_POINT["L3"], abs=0.01)
