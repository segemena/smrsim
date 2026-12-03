"""Falsifiable regressions for third-review C01/C02/C04-C07 (step 5h)."""

import numpy as np
import pytest

from smrsim import CORE_DCA2020, PLANT_DCA2020, PLANT_DISSERTATION, PLANT_US460, Plant
from smrsim.calibrate import fit_flow_law_exponent
from smrsim.core import ReactorCore
from smrsim.integration import output_grid
from smrsim.plant import solve_segments
from tests.test_step5f_conservation import primary_inventory


@pytest.fixture(scope="module", params=[PLANT_DISSERTATION, PLANT_DCA2020, PLANT_US460])
def nominal(request):
    return Plant(request.param).steady_state()


def test_no_uninitialized_derivative_enters_surge(nominal, monkeypatch):
    x, u, plant = nominal
    original = np.empty

    def poisoned(shape, *args, **kwargs):
        result = original(shape, *args, **kwargs)
        if isinstance(shape, int) and shape == plant.nx:
            result.fill(np.nan)
        return result

    monkeypatch.setattr(np, "empty", poisoned)
    assert np.all(np.isfinite(plant.rhs(0.0, x, u)))


@pytest.mark.parametrize("heating", [False, True])
@pytest.mark.parametrize("compressibility", [False, True])
def test_internal_spray_closes_combined_inventory(nominal, heating, compressibility):
    x, u, plant = nominal
    plant = Plant(plant.p.with_(surge_dp_term=compressibility))
    x, u = x.copy(), u.copy()
    if heating:
        x[0] *= 1.01
    u[5] = 1.0
    e = plant.evaluate(x, u)
    eps = 1e-3
    ahead, behind = x + eps * e.dx, x - eps * e.dx
    d_primary = (
        primary_inventory(plant, ahead, ahead[17] if compressibility else x[17])
        - primary_inventory(plant, behind, behind[17] if compressibility else x[17])
    ) / (2 * eps)
    assert d_primary + sum(e.dx[18:20]) == pytest.approx(0.0, abs=2e-4)
    M, F = plant.mass_matrix_and_forcing(x, u)
    assert M @ e.dx == pytest.approx(F, rel=1e-8, abs=1e-8)
    if not compressibility:
        external = Plant(plant.p.with_(spray_from_primary=False)).evaluate(x, u)
        assert external.m_su - e.m_su == pytest.approx(1.0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_pressure_coupling_uses_the_solved_surge_branch(nominal, sign):
    x, u, base = nominal
    x, u = x.copy(), u.copy()
    plant = Plant(base.p.with_(surge_dp_term=True))
    x[0] *= 1 + sign * 1e-6
    u[1] = sign * 100e3
    e = plant.evaluate(x, u)
    assert sign * e.m_su < 0  # the thermal-only estimate selected the other branch
    pz_state, pz_dx = x[plant.I_PZ], e.dx[plant.I_PZ]
    if plant.I_PZX is not None:
        pz_state = np.r_[pz_state, x[plant.I_PZX]]
        pz_dx = np.r_[pz_dx, e.dx[plant.I_PZX]]
    actual = plant.pressurizer.rhs(0.0, pz_state, plant._pressurizer_inputs(x, u, e.m_su))
    assert pz_dx == pytest.approx(actual, rel=1e-10, abs=1e-9)
    M, F = plant.mass_matrix_and_forcing(x, u)
    assert M @ e.dx == pytest.approx(F, rel=1e-9, abs=1e-8)


def test_smooth_rhs_available_but_unsupported_implicit_forms_fail_explicitly():
    x, u, base = Plant(PLANT_DISSERTATION).steady_state()
    plant = Plant(base.p.with_(pressurizer=base.p.pressurizer.with_(surge_switch="smooth")))
    x[0] *= 1.01
    assert np.all(np.isfinite(plant.rhs(0.0, x, u)))
    with pytest.raises(NotImplementedError, match="nonlinear implicit"):
        plant.mass_matrix_and_forcing(x, u)
    with pytest.raises(NotImplementedError, match="nonlinear implicit"):
        Plant(plant.p.with_(surge_dp_term=True)).rhs(0.0, x, u)


@pytest.mark.parametrize("end,breaks", [(0.3, None), (1.0, [0.3]), (1.0, [0.5, 0.5001])])
def test_fractional_grid_and_short_restarts_match_analytic_solution(end, breaks):
    t, X = solve_segments(
        lambda t, y: np.ones_like(y),
        np.array([0.0]),
        end,
        0.1,
        t_breaks=breaks,
        atol=1e-10,
    )
    assert X[:, 0] == pytest.approx(t, abs=1e-9)
    assert np.all(np.diff(t) > 0)
    assert t[-1] == end


@pytest.mark.parametrize("kind", ["core", "pressurizer", "sg"])
def test_component_decimal_endpoint(nominal, kind):
    x, u, plant = nominal
    e = plant.evaluate(x, u)
    if kind == "core":
        component, initial, inputs = plant.core, x[plant.I_CORE], e.u_core
        if plant.I_CX is not None:
            initial = np.r_[initial, x[plant.I_CX]]
    elif kind == "pressurizer":
        component, initial = plant.pressurizer, x[plant.I_PZ]
        if plant.I_PZX is not None:
            initial = np.r_[initial, x[plant.I_PZX]]
        inputs = plant._pressurizer_inputs(x, u, 0.0)
    else:
        component, initial, inputs = plant.sg, x[plant.I_SG], e.u_sg
    t, X = component.simulate(initial, lambda t: inputs, t_end=0.3, dt_out=0.1)
    assert t[-1] == 0.3 and len(t) == 4
    assert np.all(np.isfinite(X))


@pytest.mark.parametrize("end,dt", [(0, 0.1), (1, 0), (np.inf, 1), (1, np.nan)])
def test_invalid_output_grid_is_rejected(end, dt):
    with pytest.raises(ValueError, match="finite and positive"):
        output_grid(end, dt)


def test_recalibration_normalizes_before_fitting_and_reports_achieved_flows():
    fit = fit_flow_law_exponent(
        CORE_DCA2020.with_(R_p_m0=550.0),
        160e6,
        258.1,
        587.0,
        80e6,
        443.7,
        284.1,
        12.755e6,
    )
    model = ReactorCore(fit.params)
    for power, inlet, target, reported in (
        (160e6, 258.1, 587.0, fit.m_100),
        (80e6, fit.T_Ci_50, 443.7, fit.m_50),
    ):
        x, _ = model.steady_state(P=power, T_Ci=inlet, p_P=12.755e6)
        actual = model.flow(x[3], x[4], inlet, 12.755e6)
        assert actual == pytest.approx(target, rel=1e-8)
        assert reported == pytest.approx(actual, rel=1e-10)
