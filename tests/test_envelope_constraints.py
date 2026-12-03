"""H5 (FSAR SG note Sec. 5.1 / 5.3, STATUS_LOG 2026-09-03): the plant's SG constraint set as
Plant outputs and signed margins -- the trip bands on main-steam superheat and pressure, the
US460 Fig. 5.4-16 approach rule and its T_avg floor -- in the plant's own terms instead of
the model's L3 / superheat-margin proxies; and H-R2 (FSAR RCS note Sec. 2.3 / 3.7): the
RCS-side operating map -- the pressurizer-pressure operating band, the T_avg band, the
T_hot analytical ceiling and the subcooled margin. Margins >= 0 are feasible; nan means the
preset carries no such rule (the DCA has no DWO boundary and no high normal T_avg; the 2016
presets no design point)."""

import math

import numpy as np
import pytest

from smrsim import PLANT_DCA2020, PLANT_DISSERTATION, PLANT_US460, SG_US460_FROZEN, Plant, props
from smrsim import units as U
from smrsim.design_points import DCA2020, PSI, US460

NAMES = (
    "superheat_low",
    "superheat_high",
    "p_S_low",
    "p_S_high",
    "approach",
    "T_avg_dwo",
    "p_P_low",
    "p_P_high",
    "T_avg_low",
    "T_avg_high",
    "T_hot_high",
    "subcooling",
)
RCS_NAMES = NAMES[6:]


@pytest.fixture(scope="module")
def points():
    out = {}
    for key, pp in (("DCA", PLANT_DCA2020), ("US", PLANT_US460)):
        x0, u0, plant = Plant(pp).steady_state()
        out[key] = (plant, x0, u0, plant.outputs(x0, u0), plant.constraints(x0, u0))
    return out


def test_constraint_names_and_vector(points):
    plant, x0, u0, o, c = points["US"]
    assert Plant.constraint_names == NAMES and tuple(c) == NAMES
    v = plant.constraint_vector(x0, u0)
    assert v.shape == (12,) and v.tolist() == [c[k] for k in NAMES]
    for k in NAMES:
        assert o["margin_" + k] == c[k]


def test_margins_at_the_dca_design_point_match_the_note(points):
    """Note Sec. 5.1 table: p_S margins 300 / 200 psia to the high / low trip, superheat
    18.1 / 65.2 K (model: 65.0 K superheat); approach 3.2 K but NO rule (nan); no T_avg
    floor (nan). 578 gpm per SG at 300 F."""
    _, x0, u0, o, c = points["DCA"]
    assert c["p_S_high"] / PSI == pytest.approx(300, abs=0.5)
    assert c["p_S_low"] / PSI == pytest.approx(200, abs=0.5)
    assert c["superheat_high"] == pytest.approx(18.3, abs=0.1)
    assert c["superheat_low"] == pytest.approx(o["superheat"])
    assert o["superheat"] == pytest.approx(65.0, abs=0.1)
    assert o["approach"] == pytest.approx(3.4, abs=0.1)
    assert math.isnan(c["approach"]) and math.isnan(o["approach_min"])
    assert math.isnan(c["T_avg_dwo"])
    assert o["m_fw_gpm_per_sg"] == pytest.approx(583, abs=1)  # 67.56 kg/s (160 MW balance)
    assert o["T_avg"] == pytest.approx(0.5 * (x0[5] + x0[6]))


def test_margins_at_the_us460_design_point_match_the_note(points):
    """Note Sec. 5.1: 725 / 175 psia, superheat 42.1 / 41.2 K (model 44.7 K -> 38.6 / 44.7),
    approach 34.9 K against 11.1 K required at 863 gpm/SG -> Region 2 with ~24 K of margin;
    T_avg 540 F is 20 F above the 520 F floor (11.1 K)."""
    _, x0, u0, o, c = points["US"]
    assert c["p_S_high"] / PSI == pytest.approx(725, abs=0.5)
    assert c["p_S_low"] / PSI == pytest.approx(175, abs=0.5)
    assert c["superheat_high"] == pytest.approx(150.0 / 1.8 - o["superheat"], abs=1e-9)
    assert o["superheat"] == pytest.approx(44.7, abs=0.1)
    assert o["approach"] == pytest.approx(31.4, abs=0.1)  # model T_hot 314.86 - T_So 283.44
    assert o["m_fw_gpm_per_sg"] == pytest.approx(863, abs=1)  # 102.85 kg/s at 250 F
    assert o["approach_min"] == pytest.approx(11.09, abs=0.05)
    assert c["approach"] == pytest.approx(o["approach"] - o["approach_min"])
    assert c["approach"] == pytest.approx(20.3, abs=0.2)
    assert c["T_avg_dwo"] == pytest.approx(U.F_to_C(540.0) - U.F_to_C(520.0) - 0.305, abs=0.05)
    assert all(v >= 0.0 for v in c.values())  # the design point is feasible on every rule


def test_us460_program_rows_satisfy_the_dwo_rule_and_the_frozen_branch_did_not():
    """H1's finding in the constraint's own terms, after the step-6 gate (Q7, 2026-09-03):
    on the plant's program the shipping preset (correlation branch, conductances falling
    with the flows) keeps every margin positive on the 50 / 75 / 100 % rows, approach
    margin 5.4 / 13.2 / 18.7 K; the FROZEN branch (SG_US460_FROZEN, the legacy switch
    value) violated the approach rule at 50 % by 2.3 K and satisfied it at 75 / 100 % --
    the H1 finding, kept as the record of what the frozen fit did at part load."""
    dp = US460
    for sg, exp in (
        (PLANT_US460.sg, [5.38, 13.24, 18.74]),
        (SG_US460_FROZEN, [-2.31, 4.53, 18.60]),
    ):
        plant = Plant(PLANT_US460.with_(sg=sg))
        margins = []
        for f in (0.50, 0.75, 1.00):
            x0, u0, pl = plant.steady_state_on_program(
                f * dp.P, dp.p_S_program(f), dp.T_avg, dp.T_fw_program(f)
            )
            c = pl.constraints(x0, u0)
            margins.append(c["approach"])
            others = [v for k, v in c.items() if k != "approach"]
            assert all(v > 0.0 for v in others)
        assert margins == pytest.approx(exp, abs=0.1)
    assert PLANT_US460.sg.htc == "correlation"


# ---------------------------------------------------------------------- H-R2: RCS side
def test_rcs_envelope_fields_are_the_map_labels():
    """RCS note Sec. 2.3: the Fig. 4.4-9 / 4.4-2 labels in the records -- operating band
    1,780..1,920 / 1,930..2,070 psia, analytical limits 1,600 / 1,720 / 2,000 and 1,200 /
    1,850 / 2,100 psia (= the MPS trip analytical limits), T_hot ceiling 610 / 620 F, low
    normal T_avg 535 F both, high normal 545 F (US460 only: the DCA map labels a 555 F
    initial condition, not a band edge, S-9), low-pressure switch at T_hot 600 / 500 F,
    5 F subcooled margin, Ch. 15 +-70 psia; the band = p_P +- the bias in both designs."""
    for dp, band, al, T_hot, sw, hi in (
        (DCA2020, (1780, 1920), (1600, 1720, 2000), 610.0, 600.0, None),
        (US460, (1930, 2070), (1200, 1850, 2100), 620.0, 500.0, 545.0),
    ):
        e = dp.envelope
        assert (e.p_P_op_low / PSI, e.p_P_op_high / PSI) == pytest.approx(band)
        assert (e.p_P_al_lowlow / PSI, e.p_P_al_low / PSI, e.p_P_al_high / PSI) == pytest.approx(al)
        assert e.p_P_al_lowlow < e.p_P_al_low < e.p_P_op_low < dp.p_P < e.p_P_op_high
        assert e.p_P_op_high < e.p_P_al_high
        assert e.p_P_bias / PSI == pytest.approx(70.0)
        assert (dp.p_P - e.p_P_bias, dp.p_P + e.p_P_bias) == pytest.approx(
            (e.p_P_op_low, e.p_P_op_high), rel=1e-4
        )
        assert e.T_hot_al_high == U.F_to_C(T_hot) and e.T_hot_lp_switch == U.F_to_C(sw)
        assert e.T_avg_op_low == U.F_to_C(535.0)
        assert e.T_avg_op_high == (None if hi is None else U.F_to_C(hi))
        assert e.subcool_margin == pytest.approx(5.0 / 1.8)
        assert e.T_avg_op_low < dp.T_avg < dp.T_hot < e.T_hot_al_high
        assert "envelope (RCS side)" in dp.sources


def test_rcs_margins_at_the_design_points_match_the_note(points):
    """RCS note Sec. 3.7: 70 psi to each edge of the pressure band (both); T_avg 4.6 K above
    the low normal (DCA; no high edge -> nan), 2.8 / 2.8 K inside the band (US460; the
    model's T_avg sits 0.3 K below the FSAR's, as the T_avg_dwo pin records); T_hot 11.1 /
    11.8 K below the analytical ceiling (11.75 since step 5e, the model's T_hot 314.92 C);
    subcooling 19.33 - 2.78 = 16.55 K (DCA) and 20.59 - 2.78 = 17.81 K (US460) at the
    model's T_hot (310.10 / 314.86 C; within 0.1 K since 5e). At nominal
    pressure the T_hot ceiling binds before the subcooling floor (8.3 / 8.8 K of subcooling
    are left at the ceiling, note Sec. 3.7)."""
    _, x0, u0, o, c = points["DCA"]
    assert (c["p_P_low"] / PSI, c["p_P_high"] / PSI) == pytest.approx((70.0, 70.0), abs=0.05)
    assert c["T_avg_low"] == pytest.approx(4.6, abs=0.15)
    assert math.isnan(c["T_avg_high"])
    assert c["T_hot_high"] == pytest.approx(11.1, abs=0.1)  # 11.01: the record rounds T_hot
    assert c["subcooling"] == pytest.approx(16.55, abs=0.1)
    assert c["subcooling"] == pytest.approx(props.T_sat(x0[17]) - 273.15 - x0[5] - 5.0 / 1.8)
    _, x0, u0, o, c = points["US"]
    assert (c["p_P_low"] / PSI, c["p_P_high"] / PSI) == pytest.approx((70.0, 70.0), abs=0.05)
    assert c["T_avg_low"] == pytest.approx(2.8 - 0.305, abs=0.05)
    assert c["T_avg_high"] == pytest.approx(2.8 + 0.305, abs=0.05)
    assert c["T_avg_low"] + c["T_avg_high"] == pytest.approx(10.0 / 1.8, abs=1e-9)
    assert c["T_hot_high"] == pytest.approx(11.75, abs=0.05)  # 11.8 until step 5e
    assert c["subcooling"] == pytest.approx(17.81, abs=0.1)
    for key in ("DCA", "US"):
        cc = points[key][4]
        assert all(v >= 0.0 for k, v in cc.items() if k in RCS_NAMES and not math.isnan(v))
        for k in RCS_NAMES:  # the outputs carry the same margins (nan == nan for the DCA)
            o_k = points[key][3]["margin_" + k]
            assert o_k == cc[k] or (math.isnan(o_k) and math.isnan(cc[k]))


@pytest.mark.parametrize(
    ("pp", "dp"), [(PLANT_DCA2020, DCA2020), (PLANT_US460, US460)], ids=["DCA2020", "US460"]
)
def test_rcs_margins_positive_on_the_program_rows(pp, dp):
    """H-R2: the H1 part-load rows on the plant's program (50 / 75 / 100 %) keep every
    RCS-side margin positive in both designs (T_avg held on the program, p_P at nominal,
    T_hot falling with the load); the DCA's T_avg_high is nan; the T_hot ceiling stays the
    tighter of the two hot-leg limits on every row."""
    plant = Plant(pp)
    for f in (0.50, 0.75, 1.00):
        x0, u0, pl = plant.steady_state_on_program(
            f * dp.P, dp.p_S_program(f), dp.T_avg, dp.T_fw_program(f)
        )
        c = pl.constraints(x0, u0)
        for k in RCS_NAMES:
            if k == "T_avg_high" and dp is DCA2020:
                assert math.isnan(c[k])
            else:
                assert c[k] > 0.0, (f, k, c[k])
        assert c["subcooling"] > c["T_hot_high"] > 0.0  # the T_hot ceiling binds first


def test_legacy_presets_carry_no_constraint_set():
    x0, u0, plant = Plant(PLANT_DISSERTATION).steady_state()
    o = plant.outputs(x0, u0)
    assert all(math.isnan(v) for v in plant.constraints(x0, u0).values())
    assert np.all(np.isnan(plant.constraint_vector(x0, u0)))
    assert math.isnan(o["approach_min"]) and math.isnan(o["m_fw_gpm_per_sg"])
    assert o["approach"] == pytest.approx(x0[5] - o["T_So"])  # T_hot - T_So is always defined
