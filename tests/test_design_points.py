"""smrsim.design_points (repo audit C3, 2026-09-03): every design-point literal a preset
carries equals its record, the records close on their own numbers, and the part-load
programs reproduce the FSAR SG note's pinned values (docs/notes/fsar_sg/ Sec. 5.2)."""

import math

import pytest

from smrsim import (
    CORE_DCA2020,
    CORE_US460,
    M_S_DCA2020,
    M_S_US460,
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_MATLAB_2016,
    PLANT_US460,
    PRESSURIZER_DCA2020,
    PRESSURIZER_US460,
    SG_DCA2020,
    SG_DCA2020_UNFITTED,
    SG_US460,
    SG_US460_UNFITTED,
    props,
)
from smrsim import units as U
from smrsim.design_points import DCA2020, DESIGN_POINTS, PSI, US460, K

PRESETS = {
    "DCA2020": (DCA2020, CORE_DCA2020, SG_DCA2020, PRESSURIZER_DCA2020, PLANT_DCA2020, M_S_DCA2020),
    "US460": (US460, CORE_US460, SG_US460, PRESSURIZER_US460, PLANT_US460, M_S_US460),
}


@pytest.mark.parametrize("key", list(PRESETS))
def test_every_preset_literal_equals_its_record(key):
    """The audit's finding: 310.1 / 587.0 / 306.7 / 3.4474e6 / 148.9 (DCA) and 598.8 / 726.8 /
    542.2 / 475 psia (US460) were typed in six files. Now each preset field that is a
    design-point number IS the record's number (exact equality, not approx)."""
    dp, core, sg, pz, plant, m_S = PRESETS[key]
    assert DESIGN_POINTS[key] is dp and plant.design_point is dp
    # core: rated power, the flow-law anchor, the reference inlet temperature and pressure
    assert core.P0 == dp.P and core.R_p_m0 == dp.m_P
    assert core.T_Ci0 == dp.T_cold and core.p_P0 == dp.p_P
    assert core.m_C == props.rho_pT(dp.p_P, dp.T_avg) * dp.V_core / 2.0
    # steam generator: the fit point (unfitted and fitted carry the same point)
    for s in (sg, SG_DCA2020_UNFITTED if key == "DCA2020" else SG_US460_UNFITTED):
        assert (s.T_Pi0, s.m_P0, s.p_S0, s.T_So0, s.T_Si0, s.p_P) == (
            dp.T_hot,
            dp.m_P,
            dp.p_S,
            dp.T_So,
            dp.T_fw,
            dp.p_P,
        )
        assert s.m_S0 == m_S and s.C_L == m_S / dp.p_S
    assert m_S == dp.P / (props.h_pT(dp.p_S, dp.T_So) - props.h_pT(dp.p_S, dp.T_fw))
    # pressurizer: the full PZR region (D34), 60 % level, the design pressure and references
    assert pz.V_T == dp.V_pzr and pz.V_v0 == pytest.approx(0.4 * dp.V_pzr, rel=1e-15)
    assert (pz.p0, pz.T_HL0, pz.T_DR0) == (dp.p_P, dp.T_hot, dp.T_cold)
    # plant: region volumes and the lag masses at the design temperatures
    assert (plant.V_C, plant.V_HL, plant.V_SG, plant.V_DR) == (
        dp.V_core,
        dp.V_riser,
        dp.V_sg,
        dp.V_downcomer,
    )
    assert plant.m_HL == props.rho_pT(dp.p_P, dp.T_hot) * dp.V_riser
    assert plant.m_DR == props.rho_pT(dp.p_P, dp.T_cold) * dp.V_downcomer
    assert (plant.p_S0, plant.T_Si0, plant.m_Si0) == (dp.p_S, dp.T_fw, m_S)
    # turbine: the single-expansion efficiency that returns the printed gross output (H-P2)
    assert plant.eta_turb == dp.eta_turb_eff
    assert dp.eta_turb_eff == {"DCA2020": 0.7779, "US460": 0.8135}[key]
    assert "eta_turb_eff" in dp.sources


def test_legacy_presets_carry_no_design_point():
    assert PLANT_DISSERTATION.design_point is None and PLANT_MATLAB_2016.design_point is None
    assert PLANT_DISSERTATION.eta_turb == 0.83 == PLANT_MATLAB_2016.eta_turb  # Table C.1


@pytest.mark.parametrize("key", list(PRESETS))
def test_record_closes_on_its_own_numbers(key):
    """The printed primary pair carries the rated power within 1 % (DCA +0.1 %, US460
    -0.8 %: the Rev. 2 pair's own imbalance), the 100 % ladder row IS the design point,
    T_avg is the mean of the pair (to the FSAR's 0.1 F rounding), and the presets' steam
    flow sits within 1 % of the printed one (S-3 / S-4 of the SG note)."""
    dp = PRESETS[key][0]
    m_S = PRESETS[key][5]
    dh = props.h_pT(dp.p_P, dp.T_hot) - props.h_pT(dp.p_P, dp.T_cold)
    assert abs(dp.m_P * dh / dp.P - 1.0) < 0.01
    row = dp.ladder_row(1.0)
    assert dp.ladder_min.m_P < dp.m_P < dp.ladder_max.m_P  # Table 5.1-2 design flows
    assert dp.ladder_min.T_hot > dp.ladder_max.T_hot and dp.ladder_min.T_cold < dp.ladder_max.T_cold
    assert (row.m_P, row.T_hot, row.T_cold) == pytest.approx(
        (dp.m_P, dp.T_hot, dp.T_cold), abs=0.06
    )
    assert 0.5 * (dp.T_hot + dp.T_cold) == pytest.approx(dp.T_avg, abs=0.06)
    assert abs(m_S / dp.m_S_cited - 1.0) < 0.01
    assert dp.superheat == pytest.approx({"DCA2020": 65.0, "US460": 44.7}[key], abs=0.05)
    with pytest.raises(KeyError):
        dp.ladder_row(0.33)


def test_us460_programs_reproduce_the_note():
    """FSAR SG note Sec. 5.2 / tests/test_fsar_sg_cited_numbers.py: the printed line gives
    709 / 592 psia at 50 / 75 %, held at its 20 % value below 20 % (step-6 gate Q9, D38);
    the feedwater program [F] since the step-6 gate (Q10): the Stodola form with the load
    exponent n = 0.867 through the printed 20 % point, 80.9 / 102.6 / 113.2 / 121.1 C at
    20 / 50 / 75 / 100 % (the n = 1 [A] estimate gave 75.6 / 99.9 / 112.0 / 121.1); the
    approach boundary 1.67 K flat to 288 gpm/SG, 11.11 K at 865 gpm/SG and held beyond."""
    assert US460.p_S_program.code == "P" and US460.T_fw_program.code == "F"
    assert US460.p_S_program(0.20) / PSI == pytest.approx(850.0)
    assert US460.p_S_program(0.05) == US460.p_S_program(0.20)  # held below 20 %
    assert US460.p_S_program(0.50) / PSI == pytest.approx(709.4, abs=0.1)
    assert US460.p_S_program(0.75) / PSI == pytest.approx(592.2, abs=0.1)
    assert US460.p_S_program(1.00) == US460.p_S
    assert US460.T_fw_program(0.20) == pytest.approx(U.F_to_C(177.7), abs=1e-6)  # fitted
    assert U.C_to_F(US460.T_fw_program(0.05)) == pytest.approx(127.5, abs=0.05)  # check: 120 F
    for frac, T_fw in ((0.20, 80.9), (0.50, 102.6), (0.75, 113.2), (1.00, 121.1)):
        assert US460.T_fw_program(frac) == pytest.approx(T_fw, abs=0.05)
    assert US460.T_fw_program(1.0) == pytest.approx(US460.T_fw, abs=0.05)
    b = US460.envelope.approach_boundary
    assert (b.min_approach(100.0), b.min_approach(288.0)) == pytest.approx((K(3.0), K(3.0)))
    assert b.min_approach(865.0) == pytest.approx(K(20.0)) == b.min_approach(1000.0)
    assert b.min_approach(576.5) == pytest.approx(K(11.5), abs=0.01)
    # 100 % feedwater: 861 gpm per SG at 250 F with the Ch. 10 flow (the note's 863 used
    # Table 5.4-1's 815,900 lb/h), minimum approach 11.0 K
    q = US460.envelope.feedwater_gpm_per_sg(US460.m_S_cited, US460.T_fw)
    assert q == pytest.approx(861, abs=1)
    assert US460.envelope.min_approach(US460.m_S_cited, US460.T_fw) == pytest.approx(
        11.05, abs=0.05
    )


def test_dca_programs_are_the_stated_assumptions():
    """User decisions 2026-09-03 (H1): p_S(P) = the US460 line x 500/475, capped at 765 psia
    (35 psia below the 800 psia trip; the cap binds only below 46 %), so 746 / 623 / 500
    psia at 50 / 75 / 100 % [A]; T_fw(P) = the Stodola form on the DCA's own Fig. 10.1-2
    values (H-P3: p_ex3 72.21 psia at the HP heater, TTD 5.0 F, pump upstream) [F]: 96.7 /
    124.5 / 138.4 / 148.9 C at 20 / 50 / 75 / 100 % (the H1 anchor at 300 F gave 124.3 /
    138.3). The DCA carries no approach rule."""
    assert DCA2020.p_S_program.code == "A" and DCA2020.T_fw_program.code == "F"
    assert DCA2020.p_S_program(1.00) == DCA2020.p_S
    assert DCA2020.p_S_program(0.75) / PSI == pytest.approx(623.4, abs=0.1)
    assert DCA2020.p_S_program(0.50) / PSI == pytest.approx(746.7, abs=0.1)
    assert DCA2020.p_S_program(0.20) / PSI == pytest.approx(765.0)  # capped
    assert DCA2020.p_S_program(0.47) < DCA2020.p_S_program.p_cap == DCA2020.p_S_program(0.46)
    assert DCA2020.p_S_program.p_cap < DCA2020.envelope.p_S_trip_high
    assert DCA2020.T_fw_program.p_ex3 == 72.21 * PSI and DCA2020.T_fw_program.dT_pump == 0.0
    assert DCA2020.T_fw_program.TTD == pytest.approx(K(5.0))
    assert DCA2020.T_fw_program(1.00) == pytest.approx(DCA2020.T_fw, abs=0.05)  # 148.90 C
    assert DCA2020.T_fw_program(0.75) == pytest.approx(138.4, abs=0.05)
    assert DCA2020.T_fw_program(0.50) == pytest.approx(124.5, abs=0.05)
    assert DCA2020.T_fw_program(0.20) == pytest.approx(96.7, abs=0.05)
    assert DCA2020.envelope.approach_boundary is None
    assert math.isnan(DCA2020.envelope.min_approach(M_S_DCA2020, DCA2020.T_fw))
    assert DCA2020.envelope.feedwater_gpm_per_sg(DCA2020.m_S_cited, DCA2020.T_fw) == pytest.approx(
        578, abs=1
    )


def test_envelopes_and_sources():
    """Trips as the SG note Sec. 2.4 prints them; every record field group has a source."""
    for dp, hi in ((DCA2020, 800), (US460, 1200)):
        e = dp.envelope
        assert e.p_S_trip_high / PSI == hi and e.p_S_trip_low / PSI == 300
        assert e.p_S_trip_lowlow / PSI == 20 and e.n_sg == 2
        assert e.superheat_trip_high == pytest.approx(83.33, abs=0.01)
        assert e.superheat_trip_low == 0.0
        assert e.p_S_trip_low < dp.p_S < e.p_S_trip_high
        assert e.superheat_trip_low < dp.superheat < e.superheat_trip_high
        assert dp.T_hot > dp.T_So > props.T_sat(dp.p_S) - 273.15
        assert any(k.startswith("p_S, T_So") for k in dp.sources)
        assert {"p_P", "Q_SG_cited", "V_*", "envelope", "p_S_program", "T_fw_program"} <= set(
            dp.sources
        )
    assert DCA2020.envelope.T_avg_const_above == 0.15
    assert US460.envelope.T_avg_const_above == 0.20
    assert US460.T_hot == U.F_to_C(598.8) and DCA2020.T_hot == 310.1
