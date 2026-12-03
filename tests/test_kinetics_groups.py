"""Step 6.1b (gate Q4 (b'), 2026-09-03): six delayed-neutron groups behind `CoreParams.groups`
(Keepin thermal U-235 [A, literature]; ON in CORE_DCA2020 / CORE_US460) and the decay-heat
switch `CoreParams.decay_heat` (built, OFF everywhere; exercised here with a synthetic
group set only -- the ANS-5.1 coefficients are typed in at step 6b). Tier 1: the one-group
path is bit-identical when both switches are None; six groups keep the total beta, the
steady state and the prompt jump, change the delayed response (the inhour relation); the
decay-heat closure conserves the thermal power at steady state and follows its own
closed form after a shutdown; the plant appends the extra states after xenon and every
fixed index holds. Tier 2: pins (labelled)."""

import numpy as np
import pytest

from smrsim import (
    CORE_DCA2020,
    CORE_DISSERTATION_A1,
    CORE_MATLAB_2016,
    CORE_US460,
    KEEPIN_U235_THERMAL,
    PLANT_DCA2020,
    PLANT_DISSERTATION,
    PLANT_MATLAB_2016,
    PLANT_US460,
    Plant,
    ReactorCore,
)

SIX = CORE_DISSERTATION_A1.with_(groups=KEEPIN_U235_THERMAL)
SYNTH_DH = ((0.04, 0.05), (0.03, 5e-4))  # synthetic decay-heat groups: 7 % at t = 0, two lives


# ------------------------------------------------------------------- tier 1: the switches
def test_keepin_table_is_normalised_and_ordered():
    a = [x for x, _ in KEEPIN_U235_THERMAL]
    lam = [x for _, x in KEEPIN_U235_THERMAL]
    assert len(KEEPIN_U235_THERMAL) == 6
    assert sum(a) == pytest.approx(1.0, abs=1e-9)
    assert lam == sorted(lam) and 0.012 < lam[0] < 0.013 and 3.0 < lam[-1] < 3.1
    with pytest.raises(ValueError, match="sum to 1"):
        ReactorCore(CORE_DISSERTATION_A1.with_(groups=((0.5, 0.1), (0.4, 1.0))))


@pytest.mark.parametrize("cp", [CORE_DISSERTATION_A1, CORE_MATLAB_2016], ids=["A1", "MATLAB"])
def test_one_group_path_is_bit_identical(cp):
    """groups=None and decay_heat=None: the 5-state rhs of Eqs. 3.1-3.2 verbatim -- the
    same floats as before the switch existed (the 2016 regressions guard the trajectories;
    this pins the code path: no generalised arithmetic on the legacy presets)."""
    core = ReactorCore(cp)
    assert core.nx == 5 and core.state_names == ("P", "C", "T_F", "T_C1", "T_C2")
    assert not core._generalised and core.groups == ((1.0, cp.lam),)
    x0, u0 = core.steady_state()
    u1 = np.array(u0)
    u1[0] += 1e-4
    r = core.rhs(0.0, x0, u1)
    p = cp
    dP = (1e-4 - p.beta) / p.Lambda * x0[0] + p.lam * x0[1]
    assert r[0] == dP and r[1] == p.beta / p.Lambda * x0[0] - p.lam * x0[1]


def test_six_groups_keep_the_total_beta_the_steady_state_and_the_prompt_jump():
    """Same beta and Lambda: the fuel and coolant steady state is identical, the six
    precursor concentrations sum to beta P / Lambda x sum(a_i / lambda_i) (each at its own
    equilibrium), rhs = 0 there, and the prompt jump for a +1 cent step is the same
    beta / (beta - rho) at t -> 0+ (the delayed source is continuous); the delayed
    response differs afterwards (one-group lam = 0.1 vs the inhour mix)."""
    one, six = ReactorCore(CORE_DISSERTATION_A1), ReactorCore(SIX)
    x1, u1 = one.steady_state()
    x6, u6 = six.steady_state()
    assert six.nx == 10 and six.state_names[5:] == ("C2", "C3", "C4", "C5", "C6")
    assert x6[:5][[0, 2, 3, 4]] == pytest.approx(x1[[0, 2, 3, 4]], rel=1e-12)
    assert u6 == pytest.approx(u1, abs=1e-12)
    C = np.concatenate([[x6[1]], x6[5:]])
    p = SIX
    a, lam = np.array(KEEPIN_U235_THERMAL).T
    assert C == pytest.approx(a * p.beta / (p.Lambda * lam) * x6[0], rel=1e-12)
    assert np.all(np.abs(six.rhs(0.0, x6, u6)) <= 1e-9 * np.maximum(np.abs(x6), 1.0))
    step = np.array(u6)
    step[0] += 0.01 * p.beta
    t, X6 = six.simulate(x6, lambda t: step, 30.0, dt_out=0.01)
    _, X1 = one.simulate(x1, lambda t: step, 30.0, dt_out=0.01)
    jump = p.beta / (p.beta - 0.01 * p.beta)
    assert X6[3, 0] / X6[0, 0] == pytest.approx(jump, rel=2e-4)
    assert X1[3, 0] / X1[0, 0] == pytest.approx(jump, rel=2e-4)
    # the delayed groups with lambda_i > 0.1 /s feed neutrons back sooner than the single
    # 0.1 /s group: at 1 s the six-group power is higher, both are above the prompt jump
    r1, r6 = X1[100, 0] / X1[0, 0], X6[100, 0] / X6[0, 0]
    assert r6 > r1 > 1.0 and abs(r1 - jump) < 2e-4  # the fuel feedback nibbles at the jump
    assert r6 == pytest.approx(1.0117, abs=5e-4) and r1 == pytest.approx(1.0100, abs=5e-4)


def test_decay_heat_switch_conserves_at_steady_state_and_decays_after_shutdown():
    """Synthetic groups (7 % of P at steady state): H_j = f_j P / lambda_j at rest and
    thermal_power == P there; after a -10 $ step the neutronic power collapses in
    milliseconds and the deposited power follows (1 - F) P + sum lambda_j H_j, which at
    t = 0+ is ~ the 7 % decay-heat fraction plus the residual delayed-neutron power, and
    afterwards the closed form sum f_j P0 exp(-lambda_j t) within 7 % of P0 (the
    delayed-neutron tail of the neutronic part is the difference)."""
    cp = CORE_DISSERTATION_A1.with_(groups=KEEPIN_U235_THERMAL, decay_heat=SYNTH_DH)
    core = ReactorCore(cp)
    assert core.nx == 12 and core.state_names[-2:] == ("H1", "H2")
    x0, u0 = core.steady_state()
    f, lam = np.array(SYNTH_DH).T
    assert x0[10:] == pytest.approx(f * x0[0] / lam, rel=1e-12)
    assert core.thermal_power(x0) == pytest.approx(x0[0], rel=1e-12)
    assert np.all(np.abs(core.rhs(0.0, x0, u0)) <= 1e-9 * np.maximum(np.abs(x0), 1.0))
    trip = np.array(u0)
    trip[0] -= 10.0 * cp.beta
    t, X = core.simulate(x0, lambda t: trip, 120.0, dt_out=0.5)
    P0 = x0[0]
    Pth = np.array([core.thermal_power(x) for x in X]) / P0
    closed = (f[None, :] * np.exp(-lam[None, :] * t[:, None])).sum(axis=1)
    assert X[-1, 0] / P0 < 0.06  # neutronic power on the delayed tail after 120 s
    assert Pth[-1] > closed[-1] > 0.0
    assert np.max(np.abs(Pth[t > 1.0] - closed[t > 1.0])) < 0.07  # the delayed-neutron part
    assert np.all(np.diff(Pth[t > 1.0]) < 0.0)  # monotone decay


# ------------------------------------------------------------------ tier 1: the plant
@pytest.mark.parametrize("pp", [PLANT_DCA2020, PLANT_US460], ids=["DCA2020", "US460"])
def test_plant_appends_the_five_extra_precursors_after_xenon(pp):
    plant = Plant(pp)
    assert pp.core.groups == KEEPIN_U235_THERMAL and pp.core.decay_heat is None
    assert plant.nx == 29 and plant.I_CX == slice(22, 27) and plant.I_XE == slice(20, 22)
    assert plant.state_names[20:27] == ("I_Xe", "X_Xe", "C2", "C3", "C4", "C5", "C6")
    x0, u0, pl = plant.steady_state()
    assert x0.shape == (29,)  # + T_v, h_l of the non-equilibrium pressurizer (6.1c) at the end
    assert np.all(np.abs(pl.rhs(0.0, x0, u0)) <= 1e-9 * np.maximum(np.abs(x0), 1.0))
    M, F = pl.mass_matrix_and_forcing(x0, u0)
    assert M.shape == (29, 29) and np.all(M[22:27, 22:27] == np.eye(5))
    assert F[22:] == pytest.approx(pl.rhs(0.0, x0, u0)[22:], abs=1e-9)


@pytest.mark.parametrize("pp", [PLANT_DISSERTATION, PLANT_MATLAB_2016], ids=["DISS", "MATLAB"])
def test_legacy_plants_stay_at_twenty_states(pp):
    plant = Plant(pp)
    assert plant.nx == 20 and plant.I_CX is None and plant.core.nx == 5


def test_groups_and_the_literal_2016_state_cannot_be_combined():
    with pytest.raises(ValueError, match="x0_override"):
        Plant(
            PLANT_MATLAB_2016.with_(core=PLANT_MATLAB_2016.core.with_(groups=KEEPIN_U235_THERMAL))
        )


# ---------------------------------------------------------------------- tier 2: pins
def test_us460_precursor_equilibrium_pin():
    """Change detector: the six US460 precursor concentrations at 250 MW (power units)."""
    x0, _, _ = Plant(PLANT_US460).steady_state()
    C = np.concatenate([[x0[1]], x0[22:27]])  # C2..C6; T_v, h_l follow (6.1c)
    a, lam = np.array(KEEPIN_U235_THERMAL).T
    expected = a * CORE_US460.beta / (CORE_US460.Lambda * lam) * 250e6
    assert C == pytest.approx(expected, rel=1e-9)
    assert CORE_DCA2020.groups is KEEPIN_U235_THERMAL
