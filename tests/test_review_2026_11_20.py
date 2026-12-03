"""Falsifiable regressions for the review of 2026-11-20, findings F01 to F03, and for A1,
which Code's check of that review found beside them.

F01  the plant descriptor M(x,u) x_dot = F(x,u) is the live steam generator's; the two SG
     modes in which `rhs` does not solve that pair (D_mode="frozen", freeze_ho=True) must be
     refused. The check is made AWAY from rest: at an equilibrium both sides are zero and the
     defect does not show.
F02  `steady_state_on_program` must return a state at rest of the plant it returns, judged
     with that plant's own `rhs`, or refuse the receiver's boundary switches.
F03  `Xenon.simulate` uses the shared bounded output grid.
A1   `steady_state_at_tavg` returns the requested steam flow or refuses the steam sink.
F09  the element d4,3 of the SG matrix is the derivative of the secondary inventory in the
     steam pressure, and the sign statement of the paper on the term without d gamma/dp
     holds where the paper says that it holds.

No number of the model is pinned here, with one labelled exception (the printed digits of
the F09 sentence, a change detector): every other assertion compares two evaluations of the
same model or checks an exception."""

import numpy as np
import pytest

from smrsim import PLANT_DCA2020, PLANT_DISSERTATION, PLANT_US460, XENON_DCA2020, Plant, Xenon

VARIANTS = {"2016": PLANT_DISSERTATION, "DCA2020": PLANT_DCA2020, "US460": PLANT_US460}


@pytest.fixture(scope="module", params=list(VARIANTS))
def nominal(request):
    return Plant(VARIANTS[request.param]).steady_state()


def _perturbed(x0):
    """A state away from rest inside the three-region domain: L1 +5 %, T_P1 +1 K."""
    x = x0.copy()
    x[7] *= 1.05
    x[14] += 1.0
    return x


# ------------------------------------------------------------------------------- F01
def test_descriptor_equals_rhs_away_from_rest_for_the_live_sg(nominal):
    x0, u0, plant = nominal
    x = _perturbed(x0)
    direct = plant.rhs(0.0, x, u0)
    assert np.max(np.abs(direct)) > 1.0  # the state is not at rest: the test can fail
    M, F = plant.mass_matrix_and_forcing(x, u0)
    assert np.linalg.solve(M, F) == pytest.approx(direct, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "modes",
    [dict(D_mode="frozen"), dict(freeze_ho=True), dict(D_mode="frozen", freeze_ho=True)],
    ids=["frozen", "freeze_ho", "frozen+freeze_ho"],
)
def test_descriptor_refuses_the_sg_modes_that_rhs_does_not_solve(nominal, modes):
    x0, u0, base = nominal
    plant = Plant(base.p.with_(sg=base.p.sg.with_(**modes)))
    if modes.get("D_mode") == "frozen":
        plant.sg.freeze_D(x0[plant.I_SG], base.evaluate(x0, u0).u_sg)
    x = _perturbed(x0)
    # the mode is real: its derivative differs from the live one, so a live pair would be wrong
    assert np.max(np.abs(plant.rhs(0.0, x, u0) - base.rhs(0.0, x, u0))) > 1.0
    for call in (plant.mass_matrix_and_forcing, plant.mass_matrix, plant.forcing):
        with pytest.raises(NotImplementedError, match="not the live D"):
            call(x, u0)


# ------------------------------------------------------------------------------- F02
def _program_row(preset, frac):
    dp = preset.design_point
    return frac * dp.P, dp.p_S_program(frac), dp.T_avg, dp.T_fw_program(frac)


def _rest(plant, x, u):
    """Largest state derivative relative to the state's size [1/s]."""
    return float(np.max(np.abs(plant.rhs(0.0, x, u)) / np.maximum(np.abs(x), 1.0)))


@pytest.mark.parametrize("design", ["DCA2020", "US460"])
@pytest.mark.parametrize("feedwater", ["follow", "input"])
def test_program_row_is_at_rest_of_the_returned_plant(design, feedwater):
    preset = VARIANTS[design]
    x, u, plant = Plant(preset.with_(feedwater=feedwater)).steady_state_on_program(
        *_program_row(preset, 0.9)
    )
    e = plant.evaluate(x, u)
    assert e.m_Si == pytest.approx(e.m_So, rel=1e-12)
    assert _rest(plant, x, u) < 1e-9


@pytest.mark.parametrize("design", ["DCA2020", "US460"])
@pytest.mark.parametrize(
    "switches",
    [
        dict(feedwater="fixed"),
        dict(steam_sink="fixed"),
        dict(feedwater="input", steam_sink="fixed"),
        dict(feedwater="fixed", steam_sink="fixed"),
    ],
    ids=["fixed/valve_law", "follow/fixed", "input/fixed", "fixed/fixed"],
)
def test_program_row_refuses_switches_that_do_not_rest_on_it(design, switches):
    preset = VARIANTS[design]
    with pytest.raises(ValueError, match="rests at m_Si = m_So"):
        Plant(preset.with_(**switches)).steady_state_on_program(*_program_row(preset, 0.9))


def test_held_feedwater_rests_on_a_program_row_once_m_Si0_is_the_row_flow():
    """The route to a held-feedwater plant on a program row: solve the row, then hold its
    flow. The refusal above is of the mismatch and not of the switch."""
    preset = PLANT_DCA2020
    row = _program_row(preset, 0.9)
    x, u, plant = Plant(preset).steady_state_on_program(*row)
    m_S = plant.evaluate(x, u).m_So
    assert abs(m_S - preset.m_Si0) > 1.0  # the preset's own held flow is the full-power one
    held = Plant(preset.with_(feedwater="fixed", m_Si0=m_S))
    xh, uh, ph = held.steady_state_on_program(*row)
    assert ph.p.feedwater == "fixed"
    assert ph.evaluate(xh, uh).m_Si == pytest.approx(m_S, rel=1e-12)
    assert _rest(ph, xh, uh) < 1e-9


# ------------------------------------------------------------------- A1 (Q1 (a), 2026-11-20)
@pytest.mark.parametrize("design", ["DCA2020", "US460"])
def test_constant_tavg_state_has_the_requested_flow_or_is_refused(design):
    """`steady_state_at_tavg` returns the requested steam flow under the valve law and refuses
    a fixed steam sink, which draws C_L p_S0 = m_S p_S0 / p_S (60.795 for the requested
    60.801 kg/s at the DCA-2020 90 % row before the refusal)."""
    preset = VARIANTS[design]
    dp = preset.design_point
    P, m_S = 0.9 * dp.P, 0.9 * preset.m_Si0
    x, u, plant = Plant(preset).steady_state_at_tavg(P, m_S, dp.T_avg)
    e = plant.evaluate(x, u)
    assert e.m_So == pytest.approx(m_S, rel=1e-12) and e.m_Si == pytest.approx(m_S, rel=1e-12)
    assert abs(x[plant.I_SG][2] / preset.p_S0 - 1.0) > 1e-4  # p_S is not p_S0: a fixed sink differs
    assert _rest(plant, x, u) < 1e-9
    for feedwater in ("follow", "fixed", "input"):
        with pytest.raises(ValueError, match="rests at m_Si = m_So"):
            Plant(preset.with_(steam_sink="fixed", feedwater=feedwater)).steady_state_at_tavg(
                P, m_S, dp.T_avg
            )


# ------------------------------------------------------------------- F09 (W25 (a), 2026-11-20)
def test_storage_element_is_the_inventory_derivative_and_its_sign_without_the_void_term():
    """The generated source of the six numbers of Sec. 2.4.8 of the paper
    (`validation/validate_d16_void_dp.py`, storage block)."""
    from validation.validate_d16_void_dp import compute_storage

    res = compute_storage()
    assert list(res) == ["2016", "DCA-2020", "US460"]
    for r in res.values():
        # two routes: the element of D and a difference of the inventory output in p_S
        assert r["with_term"] == pytest.approx(r["inventory_fd"], rel=1e-5)
        assert r["with_term"] > 10.0 * abs(r["without_term"])
    # the sign change is not general: it holds at the 2016 and US460 points, not at the DCA's
    assert res["2016"]["without_term"] < 0 and res["US460"]["without_term"] < 0
    assert res["DCA-2020"]["without_term"] > 0
    # change detector: the digits that Sec. 2.4.8 prints [kg/MPa]
    assert [round(r["with_term"], 1) for r in res.values()] == [45.9, 43.9, 52.8]
    assert [round(r["without_term"], 1) for r in res.values()] == [-1.6, 3.6, -1.9]


# ------------------------------------------------------------------------------- F03
@pytest.mark.parametrize(
    "t_end,dt_out,n", [(0.3, 0.1, 4), (0.7, 0.1, 8), (1.0, 0.1, 11), (100.0, 30.0, 4)]
)
def test_xenon_output_grid_stays_inside_the_interval(t_end, dt_out, n):
    xe = Xenon(XENON_DCA2020)
    x0, u0 = xe.steady_state()
    t, X = xe.simulate(x0, lambda t: u0, t_end, dt_out=dt_out)
    assert len(t) == n and t[0] == 0.0
    assert t[-1] <= t_end and np.all(np.diff(t) > 0)
    if np.isclose((n - 1) * dt_out, t_end):  # the end time is on the grid: the last sample
        assert t[-1] == t_end
    else:  # an end time off the grid is not added (the rule of `output_grid`)
        assert t[-1] == (n - 1) * dt_out
    assert X == pytest.approx(np.tile(x0, (n, 1)), rel=1e-9)  # the equilibrium stays put
