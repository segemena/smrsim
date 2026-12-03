"""Step 5g (2026-11-06, docs/proposals/step5g-ua-fc.md, Q1 (a) / Q2 (b) / Q3 (a); D47): the
fuel-to-coolant conductance of the DCA-2020 and US460 variants from the volume-average fuel
temperature the FSAR Ch. 15 analyses start from.

T1  the presets' UA_FC are the design points' derivation (identity) and their printed values
    (707.2 / 828.8 kW/K); the derivation is the fuel balance at rest, f_d P / (T_F - T_avg).
T2  the second US460 read (Fig. 15.1-41, the 15.1.5 case; review H-2) agrees with the adopted
    15.2.4 value within 4 % -- falsifiable: two different events, opposite T_avg biases.
T3  both values lie inside DYSN's lumped-rod bracket at the DCA rod geometry (605-1,043 kW/K,
    DYSN note F-4) and above the retired 300-450 kW/K Doppler-share candidate.
T4  the fuel time constants m_F c_F / UA_FC (7.06 / 6.02 s) and the fuel-coolant differences at
    the design points (220.6 / 294.1 K): change detectors.
T5  the 2016 presets keep the 2016 code's 661.7 kW/K; the preset T_F0 is the fuel balance.
"""

import pytest

from smrsim.core import (
    CORE_DCA2020,
    CORE_DISSERTATION_A1,
    CORE_MATLAB_2016,
    CORE_PLANT_2016,
    CORE_US460,
    CoreParams,
)
from smrsim.design_points import DCA2020, US460, US460_CH15_FUEL_CHECK


def test_t1_presets_carry_the_design_point_derivation():
    for core, dp, kW in ((CORE_DCA2020, DCA2020, 707.2), (CORE_US460, US460, 828.8)):
        assert core.UA_FC == dp.ua_fc(CoreParams.f_d)
        assert core.UA_FC / 1e3 == pytest.approx(kW, abs=0.06)  # 707.20 / 828.75
        dT = dp.T_F_avg_ch15 - dp.T_avg_ch15
        assert core.f_d * dp.P_ch15 == pytest.approx(core.UA_FC * dT, rel=1e-12)
        assert dp.P_ch15 == pytest.approx(1.02 * dp.P)
    # the reads, as printed: 940 / 535 F and 1085 / 545 F
    assert (DCA2020.T_F_avg_ch15 - DCA2020.T_avg_ch15) * 1.8 == pytest.approx(405.0)
    assert (US460.T_F_avg_ch15 - US460.T_avg_ch15) * 1.8 == pytest.approx(540.0)


def test_t2_second_us460_read_agrees_within_4_pct():
    T_F, P, T_avg = US460_CH15_FUEL_CHECK
    ua_check = CoreParams.f_d * P / (T_F - T_avg)
    assert ua_check / 1e3 == pytest.approx(800.6, abs=0.1)
    assert abs(ua_check / CORE_US460.UA_FC - 1.0) < 0.04
    # at the nominal and the high-bias T_avg instead of the assumed low one: 812-820 kW/K
    for T_avg_F, kW in ((540.0, 812.2), (545.0, 819.6)):
        ua = CoreParams.f_d * P / (T_F - (T_avg_F - 32.0) / 1.8)
        assert ua / 1e3 == pytest.approx(kW, abs=1.0)


def test_t3_inside_the_lumped_rod_bracket_and_above_the_retired_candidate():
    lo, hi = 605e3, 1043e3  # DYSN note Sec. 5 at h_g 2,000 / 5,678 W/m2/K
    for core in (CORE_DCA2020, CORE_US460):
        assert lo < core.UA_FC < hi
        assert core.UA_FC > 450e3


def test_t4_fuel_time_constants_and_design_point_differences():
    cases = ((CORE_DCA2020, DCA2020, 7.06, 220.6), (CORE_US460, US460, 6.02, 294.1))
    for core, dp, tau, dT in cases:
        assert core.m_F * core.cp_F / core.UA_FC == pytest.approx(tau, abs=0.01)
        assert core.f_d * dp.P / core.UA_FC == pytest.approx(dT, abs=0.1)


def test_t5_2016_presets_untouched_and_t_f0_is_the_fuel_balance():
    assert CORE_DISSERTATION_A1.UA_FC == pytest.approx(661705.0, rel=1e-6)
    for core in (CORE_MATLAB_2016, CORE_PLANT_2016):  # their own US-unit conversion, 661,337
        assert core.UA_FC == pytest.approx(661705.0, rel=1e-3)
    for core in (CORE_DCA2020, CORE_US460):
        assert core.T_F0 == pytest.approx(core.T_C10 + core.f_d * core.P0 / core.UA_FC, abs=1e-9)
    assert CORE_DCA2020.T_F0 == pytest.approx(504.63, abs=0.01)
    assert CORE_US460.T_F0 == pytest.approx(576.58, abs=0.01)
