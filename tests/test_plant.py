"""smrsim.plant: interface, coupled steady state, M-form structure, lags/offsets, surge law,
steam-side switches, turbine, 2016 preset."""

import numpy as np
import pytest

from smrsim import PLANT_DISSERTATION, PLANT_MATLAB_2016, Plant, SteamGenerator, props
from smrsim import units as U


@pytest.fixture(scope="module")
def plant_ss():
    x0, u0, configured = Plant(PLANT_DISSERTATION).steady_state()
    return configured, x0, u0


@pytest.fixture(scope="module")
def plant(plant_ss):
    # the configured plant returned by steady_state: rho(x0) = 0 with rho_ext = 0
    return plant_ss[0]


@pytest.fixture(scope="module")
def ss(plant_ss):
    return plant_ss[1], plant_ss[2]


def test_interface(plant, ss):
    assert plant.nx == len(plant.state_names) == 20
    assert plant.nu == len(plant.input_names) == 7
    x0, u0 = ss
    assert x0.shape == (20,) and u0.shape == (7,)
    assert plant.rhs(0.0, x0, u0).shape == (20,)
    assert plant.mass_matrix(x0, u0).shape == (20, 20)
    assert plant.forcing(x0, u0).shape == (20,)
    out = plant.outputs(x0, u0)
    for key in ("m_C", "m_So", "m_su", "P_m", "T_Po", "T_So", "L3", "superheat", "Q_SG", "rho"):
        assert key in out


def test_coupled_steady_state_is_an_equilibrium(plant, ss):
    """rhs = 0, rho = 0 (references moved to x0), energy balance P = Q_SG = m_So (h_o - h_i)
    to the root tolerance with the enthalpy-consistent convective terms (step4-plant.md 4.6/4.7)."""
    x0, u0 = ss
    dx = plant.rhs(0.0, x0, u0)
    assert np.all(np.abs(dx) <= 1e-8 * np.maximum(np.abs(x0), 1.0))
    out = plant.outputs(x0, u0)
    assert abs(out["rho"]) < 1e-12
    P = x0[0]
    assert out["Q_SG"] == pytest.approx(P, rel=1e-6)
    h_i = props.h_pT(x0[9], u0[3])
    assert out["m_So"] * (x0[10] - h_i) == pytest.approx(P, rel=1e-6)
    assert out["m_So"] == pytest.approx(u0[2] * x0[9], rel=1e-12)  # valve law
    assert out["m_Si"] == out["m_So"]  # feedwater follows
    # lags carry no offset at the coupled steady state: T_HL = T_C2, T_DR = T_Po
    assert x0[5] == pytest.approx(x0[4], abs=1e-9)
    assert x0[6] == pytest.approx(out["T_Po"], abs=1e-7)


def test_nominal_point_near_table_4_3(plant, ss):
    """Physical agreement (loose): Table 4.3 T_HL 291, T_DR 246 C, p_S 3.1 MPa, m_So 71.25."""
    x0, u0 = ss
    out = plant.outputs(x0, u0)
    assert x0[5] == pytest.approx(291.0, abs=1.5)
    assert x0[6] == pytest.approx(246.0, abs=1.5)
    assert out["m_C"] == pytest.approx(708.0, rel=0.01)
    assert out["m_So"] == pytest.approx(71.25, rel=1e-3)
    assert out["tau_HL"] == pytest.approx(10.13, abs=0.1)  # 7174 kg / 708 kg/s
    assert out["tau_DR"] == pytest.approx(30.81, abs=0.3)  # 21815 kg / 708 kg/s
    assert out["superheat"] > 10.0


def test_mass_matrix_structure_and_consistency(plant, ss):
    """M is block lower-triangular (core/lags identity, SG D block, surge coupling only in
    the pressurizer rows -- on the seven temperature columns and, with surge_boundary_term
    (D42, step 5f), the two SG-length columns) and solve(M, F) equals the block-substitution
    rhs."""
    x0, u0 = ss
    x = x0.copy()
    x[0] *= 1.02
    x[5] += 1.0
    x[9] += 2e4
    x[17] += 5e4
    M = plant.mass_matrix(x, u0)
    F = plant.forcing(x, u0)
    assert np.array_equal(M[:7, :7], np.eye(7))
    assert np.all(M[:7, 7:] == 0.0)
    assert np.all(M[7:17, :7] == 0.0) and np.all(M[7:17, 17:] == 0.0)
    surge_cols = {3, 4, 5, 6, 14, 15, 16} | ({7, 8} if plant.p.surge_boundary_term else set())
    for r in range(17, 20):
        cols = set(np.nonzero(M[r])[0]) - {r}
        assert cols <= surge_cols, cols
        if plant.p.surge_boundary_term:
            assert {7, 8} <= cols  # the moving-boundary term reaches the descriptor form
    assert np.isfinite(np.linalg.cond(M))
    dx = plant.rhs(0.0, x, u0)
    dx_M = np.linalg.solve(M, F)
    scale = np.maximum(np.abs(dx), 1e-9 * np.maximum(np.abs(x), 1.0))
    assert np.all(np.abs(dx_M - dx) <= 1e-9 * scale)


def test_mass_matrix_and_forcing_pair(plant, ss, monkeypatch):
    """C2 (review 2026-08-26): the (M, F) pair comes from exactly ONE evaluate call, and
    reproduces mass_matrix / forcing entry-for-entry (same code path, tolerance 0);
    solve(M, F) still equals the block-substitution rhs to 1e-12."""
    x0, u0 = ss
    x = x0.copy()
    x[0] *= 1.02
    x[17] += 5e4
    calls = []
    orig = Plant.evaluate

    def counting(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(Plant, "evaluate", counting)
    M, F = plant.mass_matrix_and_forcing(x, u0)
    n_pair = len(calls)
    monkeypatch.setattr(Plant, "evaluate", orig)
    assert n_pair == 1
    assert np.array_equal(M, plant.mass_matrix(x, u0))
    assert np.array_equal(F, plant.forcing(x, u0))
    dx = plant.rhs(0.0, x, u0)
    dx_M = np.linalg.solve(M, F)
    # scale floored at 1 ppm of the state per second: rows whose derivative is machine
    # zero (e.g. 5e-15 Pa/s here) would otherwise compare roundoff against roundoff
    scale = np.maximum(np.abs(dx), 1e-6 * np.maximum(np.abs(x), 1.0))
    assert np.all(np.abs(dx_M - dx) <= 1e-12 * scale)


def test_surge_law_signs_and_2016_constants():
    """Physical coefficients -V_i (d rho/dT)_p are positive (heating -> insurge) and, at the
    2016 temperatures, recover the code's four constants: core, riser and downcomer within
    1 %, the SG constant within 15 % (the code took the density slope at the SG mean
    temperature for a single-lump term; step4-plant.md 4.2(b)). With surge_boundary_term
    (D42, step 5f) the two SG-length coefficients are -(V_SG/L)(rho_P1 - rho_P3) and
    -(V_SG/L)(rho_P2 - rho_P3): the primary cools down the tube, so both are negative (a
    growing cold region holds more mass: an outsurge); without the switch they are zero."""
    pl = Plant(PLANT_DISSERTATION)
    x16 = np.array(PLANT_MATLAB_2016.x0_override)
    c = pl.surge_coefficients(x16)
    lumps = [3, 4, 5, 6, 14, 15, 16]
    assert np.all(c[lumps] > 0.0)
    assert np.all(np.delete(c, [*lumps, 7, 8]) == 0.0)
    rho = [props.rho_pT(x16[17], x16[i]) for i in (14, 15, 16)]
    V_over_L = pl.p.V_SG / pl.p.sg.L
    assert c[7] == pytest.approx(-V_over_L * (rho[0] - rho[2]), rel=1e-12) and c[7] < 0.0
    assert c[8] == pytest.approx(-V_over_L * (rho[1] - rho[2]), rel=1e-12) and c[8] < 0.0
    c_off = Plant(PLANT_DISSERTATION.with_(surge_boundary_term=False)).surge_coefficients(x16)
    assert c_off[7] == c_off[8] == 0.0 and np.array_equal(c_off[lumps], c[lumps])
    k = np.array(PLANT_MATLAB_2016.surge_coeff_2016) * U.LB_TO_KG * 1.8  # kg/s per K/s
    # the code uses ONE temperature per region: V_C theta(T_C1) (= 2 c[3] here, V_C/2 per
    # lump), V_HL theta(T_HL), V_DR theta(T_DR); its SG constant is V_SG at the SG mean T
    assert 2 * c[3] == pytest.approx(k[0], rel=1.5e-2)  # core, V_C = 1.879 m3
    assert c[5] == pytest.approx(k[1], rel=1.5e-2)  # riser, V_HL = 9.7 m3
    assert c[6] == pytest.approx(k[3], rel=1.5e-2)  # downcomer, V_DR = 26.8 m3
    assert (c[14] + c[15] + c[16]) == pytest.approx(k[2], rel=0.15)  # SG, V_SG = 11.04 m3
    c16 = Plant(PLANT_MATLAB_2016).surge_coefficients(x16)
    assert np.allclose(c16[[3, 5, 14, 6]], k) and np.count_nonzero(c16) == 4


def test_heating_transient_gives_insurge(plant, ss):
    """+5 cents: power and primary temperatures rise, the surge flow is positive (insurge)
    and the pressurizer liquid mass grows; the closed-in valve raises p_S (Sec. 4.4.2.1)."""
    x0, u0 = ss
    u1 = u0.copy()
    u1[0] += 0.05 * plant.p.core.beta
    t, X = plant.simulate(x0, lambda t: u1, 20.0, dt_out=1.0)
    assert np.all(np.isfinite(X))
    assert X[-1, 0] > x0[0] and X[-1, 4] > x0[4]
    assert plant.outputs(X[-1], u1)["m_su"] > 0.0
    assert X[-1, 18] > x0[18]  # m_l
    assert X[-1, 9] > x0[9]  # p_S


def test_feedwater_and_steam_sink_switches(ss):
    x0, u0 = ss
    p_S = x0[9]
    m_valve = u0[2] * p_S
    follow = Plant(PLANT_DISSERTATION)
    assert follow.steam_flows(p_S, u0) == (m_valve, m_valve)
    fixed = Plant(PLANT_DISSERTATION.with_(feedwater="fixed", m_Si0=70.0))
    assert fixed.steam_flows(p_S, u0) == (70.0, m_valve)
    u = u0.copy()
    u[4] = 65.0
    inp = Plant(PLANT_DISSERTATION.with_(feedwater="input"))
    assert inp.steam_flows(p_S, u) == (65.0, m_valve)
    header = Plant(PLANT_DISSERTATION.with_(steam_sink="header", C_adm=5e-4))
    u_h = u0.copy()
    u_h[6] = p_S - 1e5
    assert header.steam_flows(p_S, u_h)[1] == pytest.approx(50.0)
    u_h[6] = p_S
    assert header.steam_flows(p_S, u_h)[1] == 0.0
    # the 2016 preset: steam flow fixed at C_L p_S0 (no pressure feedback), feedwater fixed
    m16 = Plant(PLANT_MATLAB_2016)
    x16, u16, _ = m16.steady_state()
    assert m16.steam_flows(x16[9] * 1.1, u16) == pytest.approx((157.143 * U.LB_TO_KG,) * 2)


def test_turbine_reproduces_table_c1():
    """Table C.1: h_o(3.1 MPa, 264 C) = 2893 kJ/kg; isentropic to 0.2 bar with eta = 0.83:
    x = 0.78 (the isentropic state's quality, x_cs), h_c = 2226 kJ/kg. The returned x_c is
    the quality of the exit state (p_c, h_c) itself (D46, step 5f): h_f + x_c h_fg = h_c."""
    pl = Plant(PLANT_DISSERTATION)
    h_o = props.h_pT(3.1e6, 264.0)
    assert h_o == pytest.approx(2893e3, abs=3e3)
    P_m, h_c, x_c, x_cs = pl.turbine_power(3.1e6, h_o, 71.25)
    assert h_c == pytest.approx(2226e3, abs=2e3)
    assert x_cs == pytest.approx(0.78, abs=0.01)
    h_f, h_g = props.sat_liquid(pl.p.p_c)[1], props.sat_vapor(pl.p.p_c)[1]
    assert h_f + x_c * (h_g - h_f) == pytest.approx(h_c, rel=1e-12)
    assert x_c > x_cs  # the irreversible expansion ends drier than the isentropic one
    assert P_m == pytest.approx(71.25 * (h_o - h_c), rel=1e-12)
    tab = Plant(PLANT_DISSERTATION.with_(turbine="table_c1"))
    assert tab.turbine_power(3.1e6, h_o, 71.25)[0] == pytest.approx(71.25 * (h_o - 2226e3))
    none = Plant(PLANT_DISSERTATION.with_(turbine=None)).turbine_power(3.1e6, h_o, 71.25)
    assert all(np.isnan(v) for v in none)  # C4: no turbine model must not read as 0 W


def test_2016_offsets_are_the_interface_temperature_gaps():
    """The code's downcomer offset 7.3946 F is T_P1 - T_Po at the 2016 SG state (T_Po =
    2 T_P1 - T_P12, step4-plant.md 4.2(a)); the riser offset 0.8207 F is T_C2 - T_Pi of the 2016
    initial state."""
    pm = Plant(PLANT_MATLAB_2016)
    x16, u16, _ = pm.steady_state()
    sg_live = SteamGenerator(PLANT_MATLAB_2016.sg.with_(D_mode="live"))
    m_C = pm.core.flow(x16[3], x16[4], x16[6], x16[17])
    q = sg_live.evaluate(x16[7:17], np.array([u16[4], u16[4], u16[3], x16[5], m_C]))
    assert (x16[14] - q.T_Po) * 1.8 == pytest.approx(7.3946, abs=0.05)
    assert (x16[4] - x16[5]) * 1.8 == pytest.approx(0.8207, abs=1e-3)


def test_2016_initial_state_is_near_steady_and_euler_runs():
    pm = Plant(PLANT_MATLAB_2016)
    x0, u0, _ = pm.steady_state()
    dx = pm.rhs(0.0, x0, u0)
    assert abs(dx[0]) / x0[0] < 1e-6  # dP/P per second
    assert np.all(np.abs(dx[2:7]) < 1e-3) and np.all(np.abs(dx[11:17]) < 1e-3)  # K/s
    assert abs(dx[9]) < 10.0 and abs(dx[17]) < 10.0  # Pa/s
    t, X = pm.simulate_euler(x0, lambda t: u0, 1.0, dt=0.005, lag_surge=True)
    assert X.shape == (201, 20) and np.all(np.isfinite(X))
    assert np.max(np.abs(X[-1] - x0) / np.maximum(np.abs(x0), 1.0)) < 1e-6
    with pytest.raises(NotImplementedError):
        pm.mass_matrix(x0, u0)


def test_steady_state_rejects_unimplemented_switches():
    """C3 (review 2026-08-26): steam_sink='header' would solve an SG at m_So = 0 and
    fail with divide-by-zero warnings blaming the physics; now it raises
    NotImplementedError naming the switch BEFORE the solve, with no warning emitted.
    feedwater='input'/'fixed' with an m_Si0 that does not match C_L p_S get the
    accurate m_Si = m_So message."""
    import warnings

    header = Plant(PLANT_DISSERTATION.with_(steam_sink="header"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotImplementedError, match="header"):
            header.steady_state()
    # the default m_Si0 = 71.25 differs from C_L0 p_S0 = 71.2473 by 2.7e-3 kg/s
    inp = Plant(PLANT_DISSERTATION.with_(feedwater="input"))
    with pytest.raises(ValueError, match="m_Si = m_So"):
        inp.steady_state()
    fixed = Plant(PLANT_DISSERTATION.with_(feedwater="fixed"))
    with pytest.raises(ValueError, match="m_Si = m_So"):
        fixed.steady_state()
    # with a matched m_Si0 both solve (the 4c eigenvalue analysis relies on 'input')
    ok = Plant(
        PLANT_DISSERTATION.with_(
            feedwater="input", m_Si0=PLANT_DISSERTATION.C_L0 * PLANT_DISSERTATION.p_S0
        )
    )
    x0, u0, pl = ok.steady_state()
    assert np.all(np.abs(pl.rhs(0.0, x0, u0)) <= 1e-8 * np.maximum(np.abs(x0), 1.0))


def test_steady_state_does_not_corrupt_earlier_states():
    """C1 (review 2026-08-26): steady_state returns a configured Plant and leaves the
    receiver untouched, so solving a second operating point cannot invalidate an earlier
    equilibrium. The mutating variant failed this: rho at the nominal x0 was -474 pcm
    (dP/dt = -3.79e10 W/s) after a 70 % solve on the same object."""
    pl = Plant(PLANT_DISSERTATION)
    p_before, core_before = pl.p, pl.core
    x0, u0, nom = pl.steady_state()
    x7, u7, off = pl.steady_state(P=0.7 * pl.p.core.P0, C_L=0.7 * pl.p.C_L0)
    assert pl.p is p_before and pl.core is core_before  # receiver untouched
    assert abs(nom.evaluate(x0, u0).rho) < 1e-9
    assert abs(nom.rhs(0.0, x0, u0)[0]) < 1e-3 * nom.p.core.P0
    # each solve's equilibrium holds on its own configured plant, with references moved
    assert abs(off.evaluate(x7, u7).rho) < 1e-9
    assert off.p.core.P0 == pytest.approx(0.7 * pl.p.core.P0)
    assert nom.p.core.P0 == pytest.approx(pl.p.core.P0)


def test_c4_housekeeping():
    """C4 (review 2026-08-26): the surge-law FD half-steps live in PlantParams (changing
    them changes the result, and the defaults reproduce the old literals); turbine=None
    yields nan through outputs(); the dead matlab_ind + T_Po branch raises; and
    simulate_euler(lag_surge=True) refuses surge_dp_term instead of silently
    disabling it."""
    x16 = np.array(PLANT_MATLAB_2016.x0_override)
    base = Plant(PLANT_DISSERTATION)
    # fd_dT / fd_dp are really used: a different half-step moves the FD result slightly
    c0 = base.surge_coefficients(x16)
    c1 = Plant(PLANT_DISSERTATION.with_(fd_dT=5.0)).surge_coefficients(x16)
    lumps = [3, 4, 5, 6, 14, 15, 16]
    assert np.all(c0[lumps] != c1[lumps]) and np.allclose(c0, c1, rtol=5e-3)
    b0 = base._surge_dp_coefficient(x16)
    b1 = Plant(PLANT_DISSERTATION.with_(fd_dp=1e5))._surge_dp_coefficient(x16)
    assert b0 != b1 and abs(b1 / b0 - 1.0) < 1e-2
    # turbine=None propagates nan (not 0 W) through outputs()
    m16 = Plant(PLANT_MATLAB_2016)
    xm, um, _ = m16.steady_state()
    out = m16.outputs(xm, um)
    assert all(np.isnan(out[k]) for k in ("P_m", "h_c", "x_c", "x_cs"))
    # the frozen-inv(D) path only supports the 2016 downcomer feed
    bad = Plant(PLANT_MATLAB_2016.with_(downcomer_inlet="T_Po"))
    with pytest.raises(NotImplementedError, match="T_P1"):
        bad.rhs(0.0, xm, um)
    # lag_surge + surge_dp_term is refused, not silently ignored
    dp = Plant(PLANT_DISSERTATION.with_(surge_dp_term=True))
    x0 = np.array(PLANT_MATLAB_2016.x0_override)
    with pytest.raises(ValueError, match="surge_dp_term"):
        dp.simulate_euler(x0, lambda t: np.zeros(7), 0.01, lag_surge=True)


def test_surge_dp_term_is_a_correction(ss):
    """The optional (d rho/dp)_T term keeps the sign of the surge flow and changes it by well
    under 20 % at a heating point (its size for the Ch. 4 cases is reported in 4c)."""
    x0, u0 = ss
    u1 = u0.copy()
    u1[0] += 0.05 * 0.007
    a = Plant(PLANT_DISSERTATION)
    b = Plant(PLANT_DISSERTATION.with_(surge_dp_term=True))
    x = x0.copy()
    x[0] *= 1.05  # power above the removal: primary heating
    ma, mb = a.evaluate(x, u1).m_su, b.evaluate(x, u1).m_su
    assert ma > 0 and mb > 0
    assert abs(mb - ma) / ma < 0.2
