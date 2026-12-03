"""Coupled single-module plant: core + riser/downcomer lags + steam generator + pressurizer
(+ steam valve and turbine), dissertation Sec. 3.2, 3.4-3.6; MATLAB Complete_Model_Code_3.m.
Design: docs/proposals/step4-plant.md (agreed 2026-08-25).

States  x (20) = core (5) + lags (2) + steam generator (10) + pressurizer (3)
    P, C, T_F, T_C1, T_C2                       ReactorCore     [W, W, degC x3]
    T_HL, T_DR                                  riser / downcomer lags, Eqs. 3.22-3.23 [degC]
    L1, L2, p_S, h_o, T_M1..3, T_P1..3          SteamGenerator  [m, m, Pa, J/kg, degC x6]
    p_P, m_l, m_v                               Pressurizer     [Pa, kg, kg]
    (+ I_Xe, X_Xe appended at the END when PlantParams.xenon is set -- step 5c, Sec. 5.6 of
    docs/proposals/step5-presets.md: every 2016 index and slice above is untouched;
    + C2..C6 (and H_j) after xenon when the core carries delayed groups / decay heat --
    step 6.1b, gate Q4: I_CX; the core's first five states stay at I_CORE;
    + T_v, h_l after those when the pressurizer is the non-equilibrium form -- step 6.1c,
    gate Q8: I_PZX; the pressurizer's first three stay at I_PZ)

Inputs  u (7) = rho_ext, Q_h, C_L, T_Si, m_Si, m_sp, p_H
    rho_ext  external reactivity                       [-] (absolute)
    Q_h      pressurizer heater power                  [W]
    C_L      steam valve coefficient, Eq. 3.44         [kg/s/Pa]
    T_Si     feedwater temperature                     [degC]
    m_Si     feedwater flow, used only with feedwater="input"      [kg/s]
    m_sp     pressurizer spray flow (0 in the dissertation)         [kg/s]
    p_H      steam-header pressure, used only with steam_sink="header" [Pa]

Coupling (all algebraic, no algebraic loop -- see step4-plant.md 4.4):
    core T_C2 -> riser lag -> T_HL = SG primary inlet;  SG outlet T_Po -> downcomer lag ->
    T_DR = core inlet;  natural-circulation m_C (Eq. 3.20) is the SG primary flow;
    steam valve m_So = C_L p_S (Eq. 3.44) and feedwater m_Si (switch);  surge flow m_su from
    the thermal expansion of the primary lumps (Eq. 3.56) -> pressurizer;  p_P -> alpha_P
    feedback;  turbine P_m = eta m_So (h_o - h_c,s) (Eq. 3.57), an output.

The plant evaluates its components in the order core -> lags -> SG -> pressurizer: the surge
flow needs the temperature derivatives, which are known by then, so `rhs` is a block
substitution.  `mass_matrix` / `forcing` give the equivalent M(x,u) x_dot = F(x,u) form (block
lower-triangular, the surge coupling in the pressurizer rows) for the MPC layer.

Presets: PLANT_MATLAB_2016 reproduces Complete_Model_Code_3.m (2016 component presets, live
core cp/rho at 1850 psia, constant lag time constants with the code's two offsets, downcomer
fed with T_P1, four-constant surge law, frozen surge enthalpies, fixed feedwater and steam
flow, no turbine; the code's one-Euler-step lag on the surge flow is reproduced only by
`simulate_euler(..., lag_surge=True)`).  PLANT_DISSERTATION is the default full model.

Closure bundles (audit C5, 2026-09-03; tests/test_closure_bundles.py asserts this table
against the presets). Every switch exists to keep a legacy preset bit-identical (tag
`v0.4.0-2016-baseline`); the meaningful combinations are the three columns, and a preset
never mixes them except where a row says so.

    switch (component)           MATLAB_2016       DISSERTATION      DCA2020 / US460
    ---------------------------- ----------------- ----------------- ------------------------
    D_mode (sg)                  matlab_ind        live              live
    freeze_ho (sg, D15)          True              False             False
    gamma_const (sg, D17)        0.8586            None (Zivi slip)  None
    void_dp_term (sg, D16)       True*             True              True
    interface_T (sg)             table32           table32           table32
    interface_interp (sg, D31)   length_weighted   length_weighted   cascade
    driving_force (sg, D32)      arith             arith             lmtd
    htc (sg, D18)                constant          constant          correlation (x fitted f)
    fouling (sg, H6)             clean             clean             clean ("eoc" = switch)
    cp_P / cp_P_mode (sg, D24)   None / lump       None / enthalpy   None / enthalpy
    cp_C_mode (core, D24)        live              enthalpy_mean     enthalpy_mean
    rho_C_live / p_props (core)  True / 1850 psia  True / None (p_P) True / None
    cp_F_poly_F (core)           2016 polynomial   None (cp_F)       None
    buoyancy_head (core, D40)    const_beta        const_beta        live_rho (step 5e)
    buoyancy_dT (core, D5)       TC1               TC1               TC2 (step 5e, D35)
    R_p_b (core, D30)            0                 0                 fitted (0.498 / 0.201)
    groups / decay_heat (core, Q4)  None / None    None / None       KEEPIN (6) / None
    integrate_masses (pzr)       False             True              True
    frozen_Tsat / const_derivs / h_at_p0 (pzr)  True x3   False x3   False x3
    vapor (pzr, D36 / Q8)        equilibrium       equilibrium       nonequilibrium (+T_v, h_l)
    tau_mode (plant)             constant          live              live
    downcomer_inlet (plant)      T_P1              T_Po              T_Po
    surge_law / surge_enthalpy   matlab_2016 / frozen_2016   physical / live   physical / live
    surge_dp_term (plant)        False             False             False
    surge_boundary_term (D42)    False (n/a)       True (step 5f)    True (step 5f)
    spray_from_primary          False             True              True
    feedwater / steam_sink       fixed / fixed     follow / valve_law   follow / valve_law
    turbine (plant)              None              isentropic_live   isentropic_live
    xenon (plant, 5c)            None              None              XENON_* (2 states)

    * void_dp_term=True is a documented deviation from Table 3.2 in every preset (D16); the
      False value is the Table 3.2 form, exercised by validate_sg_full.py variant D and the
      C5 smoke test. PLANT_DISSERTATION_LUMP_CP = the DISSERTATION column with the lump
      cp forms (cp_C_mode="live", cp_P_mode="lump"): Q_SG/P = 1.02 at its steady state (D24).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import props
from . import units as U
from .core import (
    CORE_DCA2020,
    CORE_DISSERTATION_A1,
    CORE_PLANT_2016,
    CORE_US460,
    CoreParams,
    ReactorCore,
)
from .design_points import DCA2020, US460, DesignPoint
from .integration import output_grid
from .pressurizer import (
    PRESSURIZER_DCA2020,
    PRESSURIZER_DISSERTATION_C1,
    PRESSURIZER_MATLAB_2016,
    PRESSURIZER_US460,
    Pressurizer,
    PressurizerParams,
)
from .steam_generator import (
    M_S_DCA2020,
    M_S_US460,
    SG_DCA2020,
    SG_DISSERTATION_B1,
    SG_MATLAB_2016,
    SG_US460,
    SGDomainError,
    SteamGenerator,
    SteamGeneratorParams,
)
from .xenon import XENON_DCA2020, XENON_US460, Xenon, XenonParams

_LB_PER_F_TO_KG_PER_K = U.LB_TO_KG * 1.8  # (lb/s per F/s) -> (kg/s per K/s)


# --------------------------------------------------------------------------- integration
def solve_segments(
    rhs: Callable[[float, NDArray[np.float64]], ArrayLike],
    x0: NDArray[np.float64],
    t_end: float,
    dt_out: float,
    *,
    method: str = "BDF",
    rtol: float = 1e-7,
    atol: ArrayLike | None = None,
    first_step: float | None = None,
    max_step: float = np.inf,
    t_breaks: Sequence[float] | None = None,
    restart_first_step: float = 1e-3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """solve_ivp over [0, t_end] on the dt_out output grid, restarted at each of `t_breaks`
    (the input events; review 2026-09-04 R4 / W3). Each piece runs in absolute time from
    the end state of the previous one, and a restarted piece takes `first_step` =
    `restart_first_step` unless `first_step` is given (step 6.3 finding: BDF's default
    initial-step guess at a discontinuity can land the SG solve in the two-phase corner).
    With `t_breaks` None or empty this is the plain single call. Breaks outside (0, t_end)
    are ignored; a break off the output grid is integrated to but not reported. In a piece
    that ends at a break, `rhs` is never called with the break's time but with the last
    instant before it: the solver evaluates the right-hand side at a piece's end (its last
    step; its first-step probe), and an input or setpoint stepped at the break belongs to
    the next piece (review 2026-10-03 R1)."""
    t_eval = output_grid(t_end, dt_out)
    edges = [0.0, *sorted({float(b) for b in (t_breaks or ()) if 0.0 < b < t_end}), t_end]
    for edge in edges[1:-1]:
        near = np.abs(t_eval - edge) <= 8 * np.spacing(max(abs(edge), dt_out))
        t_eval[near] = edge
    t_eval = np.unique(t_eval)
    ts: list[NDArray[np.float64]] = []
    ys: list[NDArray[np.float64]] = []
    x = np.asarray(x0, float)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        lo = (t_eval >= a) if k == 0 else (t_eval > a)
        pts = t_eval[lo & (t_eval <= b)]
        at_b = len(pts) > 0 and pts[-1] == b
        te = pts if at_b else np.append(pts, b)  # the end point seeds the next piece
        t_in = np.nextafter(b, a)  # the last instant of a piece that ends at a break
        step = first_step if (k == 0 or first_step is not None) else restart_first_step
        if step is not None:
            step = min(step, b - a)
        sol = solve_ivp(
            rhs if k == len(edges) - 2 else (lambda t, y, t_in=t_in: rhs(min(t, t_in), y)),
            (a, b),
            x,
            method=method,
            t_eval=te,
            rtol=rtol,
            atol=atol,
            first_step=step,
            max_step=max_step,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        x = sol.y[:, -1]
        n = len(pts)
        ts.append(sol.t[:n])
        ys.append(sol.y[:, :n].T)
    return np.concatenate(ts), np.vstack(ys)


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class PlantParams:
    core: CoreParams = CORE_DISSERTATION_A1
    pressurizer: PressurizerParams = PRESSURIZER_DISSERTATION_C1
    sg: SteamGeneratorParams = SG_DISSERTATION_B1
    # riser / downcomer first-order lags (Eqs. 3.21-3.23), Table C.1 masses
    m_HL: float = 7174.0  # [kg]
    m_DR: float = 21815.0  # [kg]
    tau_mode: str = "live"  # "live": tau = m/m_C  |  "constant": tau_HL0, tau_DR0
    tau_HL0: float = 10.13  # [s] (Complete_Model_Code_3.m)
    tau_DR0: float = 30.8  # [s]
    riser_offset: float = 0.0  # [K] subtracted in the riser lag (2016 code: 0.8207 F)
    downcomer_offset: float = 0.0  # [K] subtracted in the downcomer lag (2016 code: 7.3946 F)
    downcomer_inlet: str = "T_Po"  # SG outlet temperature fed to the downcomer: "T_Po" | "T_P1"
    # surge flow, Eq. 3.56
    surge_law: str = "physical"  # "physical" (7 lumps, live d rho/dT) | "matlab_2016" (4 constants)
    V_C: float = 1.879  # [m3] core coolant volume (Table A.1), split over T_C1 / T_C2
    V_HL: float = 9.7  # [m3] riser (Table C.1)
    V_SG: float = 11.04  # [m3] SG primary side (Table B.1 geometry), split by region length
    V_DR: float = 26.8  # [m3] downcomer (Table C.1)
    surge_coeff_2016: tuple[float, float, float, float] = (3.795, 23.46, 22.02, 47.22)
    # ^ lb/s per F/s on dT_C1, dT_HL, dT_P1, dT_DR (Complete_Model_Code_3.m line 147)
    surge_dp_term: bool = False  # add -sum V_i (d rho/dp)_T dp_P/dt
    spray_from_primary: bool = True  # internal recirculation: subtract m_sp from surge
    # D42 (step 5f, Q1): the three SG lumps have moving volumes V_SG L_k / L, so d/dt of the
    # declared primary inventory sum rho_i V_i carries sum rho_k dV_k/dt besides the thermal
    # sum: c[L1] = -(V_SG/L)(rho_P1 - rho_P3), c[L2] = -(V_SG/L)(rho_P2 - rho_P3). False =
    # the thermal sum alone (the pre-5f form, kept for the legacy tag); True in every
    # shipped physical-law preset.
    surge_boundary_term: bool = False
    surge_enthalpy: str = "live"  # pressurizer h_HL, h_DR from the lag states | "frozen_2016"
    # central-difference half-steps of the surge-law property slopes (review C4: the class
    # of literal the SG already parameterises as fd_dp / fd_dh)
    fd_dT: float = 0.5  # [K] half-step of (d rho/dT)_p
    fd_dp: float = 1e4  # [Pa] half-step of (d rho/dp)_T
    # steam side
    feedwater: str = "follow"  # "follow": m_Si = m_So | "fixed": m_Si0 | "input": u[4]
    steam_sink: str = "valve_law"  # "valve_law": C_L p_S | "fixed": C_L p_S0 | "header"
    C_adm: float = 5e-4  # [kg/s/Pa] header admission valve, m_So = C_adm (p_S - p_H)
    turbine: str | None = "isentropic_live"  # | "table_c1" | None (P_m output only)
    eta_turb: float = 0.83  # Table C.1
    p_c: float = 0.2e5  # [Pa] condenser pressure (Table C.1)
    h_c_table: float = 2226e3  # [J/kg] Table C.1 turbine outlet enthalpy (eta included)
    # Xe-135 / I-135 point dynamics (step 5c, Sec. 5.6): None = the exact pre-5c state
    # vector (every legacy preset); set = two states (I_Xe, X_Xe) appended at the END, the
    # DEVIATION rho_Xe_eq0 (X - xenon_X0) added to the core reactivity through the rho_ext
    # path (the equilibrium worth at the reference point is absorbed into the reference rod
    # position; steady_state moves xenon_X0 to the operating point's equilibrium).
    xenon: XenonParams | None = None
    # invariant (review 2026-09-02 R5): xenon.P0 == core.P0 in every SHIPPED preset -- the
    # flux normalisation is the rated power, and a preset that changes one of the two
    # silently mis-scales the flux. Checked by tests/test_xenon.py over the exported presets,
    # NOT asserted in Plant.__init__: steady_state re-bases core.P0 to the operating point
    # (the reactivity reference) and keeps xenon.P0 at rated by design.
    xenon_X0: float = 1.0  # [-] reference X for the absorbed equilibrium worth
    # nominal point / literal initial state
    C_L0: float = 2.2983 / 1e5  # [kg/s/Pa]
    p_S0: float = 3.1e6  # [Pa]
    T_Si0: float = 148.9  # [degC]
    m_Si0: float = 71.25  # [kg/s] (feedwater="fixed")
    x0_override: tuple[float, ...] | None = None
    # the cited design point the preset is built on (smrsim.design_points; audit C3): its
    # operating envelope feeds the constraint outputs (H5); None for the 2016 presets
    design_point: DesignPoint | None = None

    def with_(self, **kw) -> PlantParams:
        return replace(self, **kw)


# --------------------------------------------------------------------------- 2016 preset
_PSI = U.PSI_TO_PA
_PZ_2016 = PRESSURIZER_MATLAB_2016.with_(
    # the plant loop freezes T_sat at its own initial pressure 1799.88 psia (pressurizer2.m:
    # 1800); hhl/hcl stay at 1800 psia (h_at_p0 with p0 = 1800 psia)
    T_sat_frozen=(props.T_sat(1799.88 * _PSI) * 1.8 - 459.67 + 460.67) / 1.8,
)
_X0_2016_PLANT = (
    159.9365e6,  # power [MW]
    0.007 / (20e-6 * 0.1) * 159.9365e6,  # Pre = 559777.746917036 (in MW units)
    U.F_to_C(939.4165),  # Tf
    U.F_to_C(515.0085),  # T1
    U.F_to_C(555.9913),  # T2
    U.F_to_C(555.1706),  # Tpi (riser lag state)
    U.F_to_C(474.0257),  # Tin (downcomer lag state)
    9.4989 * U.FT_TO_M,  # L1
    58.0033 * U.FT_TO_M,  # L2
    450.1275 * _PSI,  # pS
    1243.8 * U.BTU_LB_TO_J_KG,  # ho
    U.F_to_C(463.9013),
    U.F_to_C(521.3345),
    U.F_to_C(547.2716),
    U.F_to_C(481.4203),
    U.F_to_C(534.0132),
    U.F_to_C(553.8418),
    1799.88 * _PSI,  # pP
    4129.55 * U.LB_TO_KG,  # mw
    458.57 * U.LB_TO_KG,  # ms
)
PLANT_MATLAB_2016 = PlantParams(
    spray_from_primary=False,  # preserve the literal 2016 boundary convention
    core=CORE_PLANT_2016,
    pressurizer=_PZ_2016,
    sg=SG_MATLAB_2016,
    tau_mode="constant",
    tau_HL0=10.13,
    tau_DR0=30.8,
    riser_offset=0.8207 / 1.8,
    downcomer_offset=7.3946 / 1.8,
    downcomer_inlet="T_P1",
    surge_law="matlab_2016",
    surge_enthalpy="frozen_2016",
    feedwater="fixed",
    steam_sink="fixed",
    turbine=None,
    C_L0=157.143 * U.LB_TO_KG / (450.1275 * _PSI),
    p_S0=450.1275 * _PSI,
    T_Si0=U.F_to_C(300.0),
    m_Si0=157.143 * U.LB_TO_KG,
    x0_override=_X0_2016_PLANT,
)

# Default full model. Primary energy bookkeeping in enthalpy form on both sides (core
# cp_C_mode="enthalpy_mean", SG cp_P_mode="enthalpy") so that Q_SG = P at the coupled steady
# state exactly; Table 4.3's 45 K at 160.1 MW and 708 kg/s implies this cp (5025 J/kg/K).
# Core rho for the flow law live at the pressurizer pressure (Q4).
PLANT_DISSERTATION = PlantParams(
    core=CORE_DISSERTATION_A1.with_(cp_C_mode="enthalpy_mean", rho_C_live=True, p_props=None),
    sg=SG_DISSERTATION_B1.with_(cp_P_mode="enthalpy"),
    surge_boundary_term=True,  # step 5f (D42)
)
# The dissertation's lumped-cp form with live properties (Q4), kept for comparison: the SG
# primary rows carry ~1.5 % more heat than the enthalpy drop and the core ~0.5 % less, so
# Q_SG/P = 1.02 at the coupled steady state (validation/validate_plant_steady.py).
PLANT_DISSERTATION_LUMP_CP = PlantParams(
    core=CORE_DISSERTATION_A1.with_(cp_C_mode="live", rho_C_live=True, p_props=None),
    surge_boundary_term=True,  # step 5f (D42)
)

# --------------------------------------------------------------------------- step-6 controllers
# Design basis of the two controller presets step 6 adds on top of these plant presets
# (gate: docs/proposals/step6-controls.md; FSAR MCS note Sec. 4, D37). The controller code is
# the submodule `smrsim.control`; it is kept with the second paper and is not part of the
# benchmark release of the model paper, and the package root does not export it:
#   `dissertation` (DONE 6.3, 2026-09-04: `control.dissertation_controller` / `Gains2016`;
#     legacy plant presets, dissertation Sec. 3.6 / App. C, the Sec. 4.5 validation; kept
#     exactly, never re-based): rods = PI on the DOWNCOMER-temperature error (sliding T_avg;
#     K_P,T = 0.9, K_I,T = 0.023 in cents per F, D39); pressurizer heaters = PID on p_P
#     (K_P = -200, K_I = -0.02, K_D = -3000 kW per psia, D39); steam valve C_L / feedwater as
#     the Ch. 4 cases.
#   `nuscale_mcs` (PLANT_DCA2020 / PLANT_US460; FSAR Ch. 7 Sec. 7.0.4.5, identical
#     architecture in both designs, numbers from design_points): rods = PI on the T_AVG error
#     against the constant program (545 F DCA above 15 %, 540 F US460 above 20 %;
#     envelope.T_avg_const_above), rate-limited 15 in/min max (6 normal), 0.375 in steps,
#     withdrawal inhibited below 15 %; governor = header-pressure control on the power-demand
#     program design_point.p_S_program (moving setpoint: a 10 % load step moves it 33 / 47
#     psia, the +-35 psia band is a deviation band; D38 open on the US460 line); feedwater =
#     pump speed (a flow input, m_Si) above 25 % power, feedwater-following (flow sets power
#     with rods in automatic), FWRV loop below 25 % out of the model's range; pressurizer =
#     one modulating-proportional heater group + on/off backup group(s) (3 groups DCA / 2
#     US460, 800 kW total) + spray <= 2.26 / 2.56 kg/s (D36: the shipped pressurizer is the
#     equilibrium bound, so this is a slow loop); turbine bypass = 0-100 % of rated steam
#     flow, 10 % in 60 s without trip (DCA Table 10.4-7), opens on turbine trip to hold header
#     pressure (the NuFollow fast path; rods-only floor 40 %, Ingersoll 2015); trip model =
#     Ch. 7 Table 7.1-3 analytical limits (envelope fields + the MCS test's literals) with the
#     Table 7.1-6 delays (2.0 s power / pressure, 3.0 s level, 8.0 s T_hot and superheat,
#     6.0 s RCS flow). The FSAR prints no gains (MCS note S-1): `nuscale_mcs` gains are tuned
#     to the Ch. 14 acceptance set (tests 94 ramp 5 %/min, 95 +-10 % step, 97 100 % load
#     rejection; every one names SG superheat as a held variable, F4).

# --------------------------------------------------------------------------- DCA-2020 preset
# Step 5a (docs/proposals/step5-presets.md; survey DESIGN_DATA_SURVEY_2026-08-27.md). Region
# volumes from FSAR Rev. 5 Table 5.1-1 (riser 635, SG region 621, downcomer 578, core 89 ft3;
# Q4: the 2016 "downcomer" 26.8 m3 evidently included the SG region); lag masses = volume x
# rho(12.755 MPa, T) at T_hot / T_cold, so tau_HL = 21.4 s, tau_DR = 22.2 s at 587 kg/s
# (2016: 10.1 / 30.8). Steam side: Table 10.1-1 point with the 160 MW steam flow
# (M_S_DCA2020, see steam_generator.py); condenser p_c = 8.07 kPa = the 1.17 psia turbine
# exhaust of the Fig. 10.1-2 heat balance [F] (pzr note Sec. 2.2); the steam-line + stop-
# valve drop 492.8 -> 459.4 psia (-6.8 %) sits inside the valve law C_L0 = m_S / p_S0 (the
# turbine sees p_S; pzr note Sec. 4); eta_turb = DCA2020.eta_turb_eff = 0.7779, the
# single-expansion efficiency from the
# SG-outlet state to p_c that returns the printed 50.462 MWe gross (H-P2, 2026-09-03; Q16
# answered by the pzr note Sec. 3.4 -- a cycle number, the machine's sections run at
# 0.87-0.88; 0.83 gave 54.3 MW). Coupled steady state (validation/validate_plant_dca.py):
# T_HL 310.10 / T_DR 258.23 C (FSAR 310.1 / 258.1), m_C 586.9 kg/s, T_So 306.70 C, superheat
# 65.0 K, Q_SG = 160.0 MW.
# Design-point literals (12.755 MPa, 310.1 / 258.1 C, the Table 5.1-1 volumes) come from
# smrsim.design_points.DCA2020 (audit C3, 2026-09-03).
PLANT_DCA2020 = PlantParams(
    core=CORE_DCA2020,
    pressurizer=PRESSURIZER_DCA2020,
    sg=SG_DCA2020,
    m_HL=props.rho_pT(DCA2020.p_P, DCA2020.T_hot) * DCA2020.V_riser,
    m_DR=props.rho_pT(DCA2020.p_P, DCA2020.T_cold) * DCA2020.V_downcomer,
    V_C=DCA2020.V_core,
    V_HL=DCA2020.V_riser,
    V_SG=DCA2020.V_sg,
    V_DR=DCA2020.V_downcomer,
    surge_boundary_term=True,  # step 5f (D42)
    p_c=8.07e3,
    eta_turb=DCA2020.eta_turb_eff,
    C_L0=M_S_DCA2020 / SG_DCA2020.p_S0,
    p_S0=SG_DCA2020.p_S0,
    T_Si0=SG_DCA2020.T_Si0,
    m_Si0=M_S_DCA2020,
    xenon=XENON_DCA2020,  # step 5c: on by default for DCA-2020 / US460 (Sec. 5.6)
    design_point=DCA2020,
)

# --------------------------------------------------------------------------- US460 preset
# Step 5b (docs/proposals/step5-presets.md Sec. 5.5; survey App. C, FSAR Rev. 2). The
# headline design: 250 MWt NPM-20, everything = the DCA preset re-based at the US460 point
# with the same fit procedure (component docstrings hold the fit reports; f_US460/f_DCA =
# 1.061 since step 5d, 0.990 under the legacy interfaces -- SG_US460 comment). Region
# volumes Rev. 2 Table 5.1-1 (hot leg 634, SG region 625, cold leg 630,
# core 88 ft3); lag masses = volume x rho(13.79 MPa, T) at T_hot / T_cold, so tau_HL =
# 17.0 s, tau_DR = 19.9 s at 726.8 kg/s. Condenser p_c = 0.950 psia (6.55 kPa) = stream 6
# (turbine exhaust) of the Ch. 10 Table 10.1-2 stream table [P] (better sourced than the
# DCA's diagram); eta_turb = US460.eta_turb_eff = 0.8135 from the SG-outlet state (stream
# 1) to p_c, returning the printed 79.993 MWe gross (H-P2, 2026-09-03; Q16 answered; 0.83
# gave 81.8 MW). The steam-line + stop-valve drop 475 -> 432 psia (stream 1 -> 2, -9.1 %)
# sits inside the valve law C_L0 = m_S / p_S0 (pzr note Sec. 4). Not modelled (Q10): riser
# bypass holes, single-SG operation below 20 % (the envelope floor is 20 %, the ladder's
# first point).
# Design-point literals (2,000 psia, 598.8 / 481.2 F, the Rev. 2 Table 5.1-1 volumes) come
# from smrsim.design_points.US460 (audit C3, 2026-09-03).
PLANT_US460 = PlantParams(
    core=CORE_US460,
    pressurizer=PRESSURIZER_US460,
    sg=SG_US460,
    m_HL=props.rho_pT(US460.p_P, US460.T_hot) * US460.V_riser,
    m_DR=props.rho_pT(US460.p_P, US460.T_cold) * US460.V_downcomer,
    V_C=US460.V_core,
    V_HL=US460.V_riser,
    V_SG=US460.V_sg,
    V_DR=US460.V_downcomer,
    surge_boundary_term=True,  # step 5f (D42)
    p_c=0.950 * U.PSI_TO_PA,
    eta_turb=US460.eta_turb_eff,
    C_L0=M_S_US460 / SG_US460.p_S0,
    p_S0=SG_US460.p_S0,
    T_Si0=SG_US460.T_Si0,
    m_Si0=M_S_US460,
    xenon=XENON_US460,
    design_point=US460,
)


# --------------------------------------------------------------------------- model
class Plant:
    """Single-module plant, 20 states, 7 inputs; components composed, coupling added here."""

    nx, nu = 20, 7
    state_names = (
        ReactorCore.state_names
        + ("T_HL", "T_DR")
        + SteamGenerator.state_names
        + Pressurizer.state_names
    )
    input_names = ("rho_ext", "Q_h", "C_L", "T_Si", "m_Si", "m_sp", "p_H")
    # state slices
    I_CORE, I_HL, I_DR, I_SG, I_PZ = slice(0, 5), 5, 6, slice(7, 17), slice(17, 20)

    def __init__(self, p: PlantParams = PLANT_DISSERTATION):
        self.p = p
        self.core = ReactorCore(p.core)
        self.sg = SteamGenerator(p.sg)
        self.pressurizer = Pressurizer(p.pressurizer)
        if p.xenon is None:
            self.xenon = None
        else:
            if p.x0_override is not None:
                raise ValueError(
                    "xenon and x0_override cannot be combined: the literal 2016 initial "
                    "state is a 20-tuple and cannot represent the augmented state"
                )
            # instance attributes shadow the 20-state class attributes; every fixed index
            # and slice (I_CORE .. I_PZ) stays valid because the states are appended at the END
            self.xenon = Xenon(p.xenon)
            self.nx = Plant.nx + 2
            self.state_names = Plant.state_names + Xenon.state_names
            self.I_XE = slice(Plant.nx, Plant.nx + 2)
        # extra core states (delayed groups beyond the first, decay-heat groups; step-6 gate
        # Q4): appended after xenon, same guard; the core's first five stay at I_CORE
        n_cx = self.core.nx - 5
        if n_cx:
            if p.x0_override is not None:
                raise ValueError(
                    "core groups / decay_heat and x0_override cannot be combined: the literal "
                    "2016 initial state is a 20-tuple and cannot represent the augmented state"
                )
            self.I_CX = slice(self.nx, self.nx + n_cx)
            self.nx = self.nx + n_cx
            self.state_names = self.state_names + self.core.state_names[5:]
        else:
            self.I_CX = None
        # extra pressurizer states (T_v, h_l of the non-equilibrium form; step-6 gate Q8):
        # appended after the core extras; the pressurizer's first three stay at I_PZ
        n_pzx = self.pressurizer.nx - 3
        if n_pzx:
            if p.x0_override is not None:
                raise ValueError(
                    "pressurizer vapor='nonequilibrium' and x0_override cannot be combined: "
                    "the literal 2016 initial state is a 20-tuple"
                )
            self.I_PZX = slice(self.nx, self.nx + n_pzx)
            self.nx = self.nx + n_pzx
            self.state_names = self.state_names + self.pressurizer.state_names[3:]
        else:
            self.I_PZX = None

    # ---- steam-side closures ---------------------------------------------------------------
    def steam_flows(self, p_S: float, u: ArrayLike) -> tuple[float, float]:
        """(m_Si, m_So) [kg/s] from the steam_sink / feedwater switches."""
        P = self.p
        _, _, C_L, _, m_Si_in, _, p_H = u
        if P.steam_sink == "valve_law":
            m_So = C_L * p_S
        elif P.steam_sink == "fixed":
            m_So = C_L * P.p_S0
        elif P.steam_sink == "header":
            m_So = P.C_adm * (p_S - p_H)
        else:
            raise ValueError(f"unknown steam_sink {P.steam_sink!r}")
        if P.feedwater == "follow":
            m_Si = m_So
        elif P.feedwater == "fixed":
            m_Si = P.m_Si0
        elif P.feedwater == "input":
            m_Si = m_Si_in
        else:
            raise ValueError(f"unknown feedwater {P.feedwater!r}")
        return m_Si, m_So

    def turbine_power(
        self, p_S: float, h_o: float, m_So: float
    ) -> tuple[float, float, float, float]:
        """(P_m [W], h_c [J/kg], x_c, x_cs) of Eq. 3.57 for the selected turbine model: x_c is
        the quality of the exit state (p_c, h_c) and x_cs that of the isentropic state (p_c,
        s_o) the efficiency is applied to (D46: the two describe different states)."""
        P = self.p
        nan = float("nan")
        if P.turbine is None:
            # nan, not 0.0: zero watts plots and averages as a real number (review C4)
            return nan, nan, nan, nan
        if P.turbine == "table_c1":
            return m_So * (h_o - P.h_c_table), P.h_c_table, self._exit_quality(P.h_c_table), nan
        if P.turbine == "isentropic_live":
            s = props.s_ph(p_S, h_o)
            h_cs, x_cs = props.h_ps(P.p_c, s)
            h_c = h_o - P.eta_turb * (h_o - h_cs)
            return m_So * (h_o - h_c), h_c, self._exit_quality(h_c), x_cs
        raise ValueError(f"unknown turbine {P.turbine!r}")

    def _exit_quality(self, h: float) -> float:
        """Quality of the condenser-pressure state at enthalpy h [J/kg] (D46)."""
        h_f, h_g = props.sat_liquid(self.p.p_c)[1], props.sat_vapor(self.p.p_c)[1]
        return (h - h_f) / (h_g - h_f)

    # ---- surge flow, Eq. 3.56 ----------------------------------------------------------------
    def surge_coefficients(self, x: ArrayLike) -> NDArray[np.float64]:
        """c (nx,) with m_su = c . dx/dt minus recirculated spray and optional dp term.

        physical: c_i = -V_i (d rho/dT)_p(p_P, T_i) for the seven primary lumps and, with
        surge_boundary_term (D42), c[L1] = -(V_SG/L)(rho_P1 - rho_P3), c[L2] =
        -(V_SG/L)(rho_P2 - rho_P3) -- the moving-volume part of -d/dt sum rho_i V_i, so that c
        is the gradient of the declared primary inventory (at fixed pressure);
        matlab_2016: the four code constants on T_C1, T_HL, T_P1, T_DR."""
        P = self.p
        c = np.zeros(self.nx)
        if P.surge_law == "matlab_2016":
            k = np.array(P.surge_coeff_2016) * _LB_PER_F_TO_KG_PER_K
            c[3], c[self.I_HL], c[14], c[self.I_DR] = k
            return c
        if P.surge_law != "physical":
            raise ValueError(f"unknown surge_law {P.surge_law!r}")
        p_P = x[17]
        L1, L2 = x[7], x[8]
        L3 = P.sg.L - L1 - L2
        lumps = (
            (3, 0.5 * P.V_C),
            (4, 0.5 * P.V_C),
            (self.I_HL, P.V_HL),
            (14, P.V_SG * L1 / P.sg.L),
            (15, P.V_SG * L2 / P.sg.L),
            (16, P.V_SG * L3 / P.sg.L),
            (self.I_DR, P.V_DR),
        )
        dT = P.fd_dT
        for i, V in lumps:
            T = x[i]
            drho_dT = (props.rho_pT(p_P, T + dT) - props.rho_pT(p_P, T - dT)) / (2 * dT)
            c[i] = -V * drho_dT
        if P.surge_boundary_term:
            # D42 (step 5f): the primary energy rows relabel the slab a growing region annexes
            # (the table32 Leibniz terms), which the thermal sum alone turns into surge flow;
            # the inventory's own boundary term, -sum rho_k dV_k/dt, is what cancels it.
            rho = [props.rho_pT(p_P, x[i]) for i in (14, 15, 16)]
            c[7] = -P.V_SG / P.sg.L * (rho[0] - rho[2])
            c[8] = -P.V_SG / P.sg.L * (rho[1] - rho[2])
        return c

    def _surge_dp_coefficient(self, x: ArrayLike) -> float:
        """b with m_su_dp = -b dp_P/dt: b = sum_i V_i (d rho/dp)_T(p_P, T_i)."""
        P = self.p
        p_P = x[17]
        L1, L2 = x[7], x[8]
        L3 = P.sg.L - L1 - L2
        vols = {
            3: 0.5 * P.V_C,
            4: 0.5 * P.V_C,
            self.I_HL: P.V_HL,
            14: P.V_SG * L1 / P.sg.L,
            15: P.V_SG * L2 / P.sg.L,
            16: P.V_SG * L3 / P.sg.L,
            self.I_DR: P.V_DR,
        }
        dp = P.fd_dp
        return sum(
            V * (props.rho_pT(p_P + dp, x[i]) - props.rho_pT(p_P - dp, x[i])) / (2 * dp)
            for i, V in vols.items()
        )

    # ---- evaluation ---------------------------------------------------------------------------
    def _pressurizer_inputs(self, x, u, m_su):
        P = self.p
        Q_h, m_sp = u[1], u[5]
        if P.surge_enthalpy == "frozen_2016":
            T_HL, T_DR = P.pressurizer.T_HL0, P.pressurizer.T_DR0
        else:
            T_HL, T_DR = x[self.I_HL], x[self.I_DR]
        return (Q_h, m_su, m_sp, T_HL, T_DR)

    def evaluate(
        self,
        x: ArrayLike,
        u: ArrayLike,
        m_su: float | None = None,
        with_affine: bool = False,
    ) -> SimpleNamespace:
        """Derivatives by block substitution plus every algebraic quantity at (x, u).

        m_su: override the surge flow (the 2016 Euler loop uses the previous step's value).
        with_affine: also return the pressurizer's affine decomposition (f0_pz, g_pz) used by
        mass_matrix / forcing."""
        P = self.p
        x = np.asarray(x, float)
        u = np.asarray(u, float)
        if P.pressurizer.surge_switch == "smooth" and (P.surge_dp_term or with_affine):
            raise NotImplementedError(
                "smooth surge_switch supports the direct RHS without surge_dp_term; "
                "descriptor/compressibility coupling requires a nonlinear implicit formulation"
            )
        xc, T_HL, T_DR = x[self.I_CORE], x[self.I_HL], x[self.I_DR]
        if self.I_CX is not None:
            xc = np.concatenate([xc, x[self.I_CX]])
        xsg, xpz = x[self.I_SG], x[self.I_PZ]
        if self.I_PZX is not None:
            xpz = np.concatenate([xpz, x[self.I_PZX]])
        rho_ext, _, _, T_Si, _, _, _ = u
        p_P, p_S, h_o = xpz[0], xsg[2], xsg[3]
        # xenon reactivity deviation into the rho_ext path (step 5c, Sec. 5.6); exactly 0.0
        # (no float perturbation of the legacy path) when the switch is off
        if self.xenon is not None:
            rho_Xe = self.xenon.reactivity(x[self.I_XE])
            rho_Xe_dev = rho_Xe - P.xenon.rho_Xe_eq0 * P.xenon_X0
        else:
            rho_Xe, rho_Xe_dev = float("nan"), 0.0
        # core (inlet = downcomer lag state, pressure = pressurizer)
        u_core = (rho_ext + rho_Xe_dev, T_DR, p_P)
        dxc = self.core.rhs(0.0, xc, u_core)
        m_C = self.core.flow(xc[3], xc[4], T_DR, p_P)
        # steam generator
        m_Si, m_So = self.steam_flows(p_S, u)
        u_sg = np.array([m_Si, m_So, T_Si, T_HL, m_C])
        # the SG sees the pressurizer pressure (D44, step 5f); the 2016 matlab_ind path has
        # no evaluate and keeps its frozen inverse
        q = self.sg.evaluate(xsg, u_sg, p_P=p_P) if P.sg.D_mode != "matlab_ind" else None
        dxsg = self.sg.rhs(0.0, xsg, u_sg, q)
        if q is not None:
            T_sg_out = q.T_Po if P.downcomer_inlet == "T_Po" else xsg[7]
        elif P.downcomer_inlet == "T_P1":
            T_sg_out = xsg[7]
        else:
            raise NotImplementedError(
                "D_mode='matlab_ind' supports only downcomer_inlet='T_P1' (the 2016 path); "
                "no shipped preset combines the frozen inv(D) with a live T_Po"
            )
        # lags
        if P.tau_mode == "live":
            tau_HL, tau_DR = P.m_HL / m_C, P.m_DR / m_C
        else:
            tau_HL, tau_DR = P.tau_HL0, P.tau_DR0
        dT_HL = (xc[4] - T_HL - P.riser_offset) / tau_HL
        dT_DR = (T_sg_out - T_DR - P.downcomer_offset) / tau_DR
        dx = np.zeros(self.nx)
        dx[self.I_CORE] = dxc[:5]
        if self.I_CX is not None:
            dx[self.I_CX] = dxc[5:]
        dx[self.I_HL] = dT_HL
        dx[self.I_DR] = dT_DR
        dx[self.I_SG] = dxsg
        if self.xenon is not None:
            dx[self.I_XE] = self.xenon.rhs(0.0, x[self.I_XE], (xc[0],))
        # surge flow from the derivatives known so far
        c = self.surge_coefficients(x)
        surge_offset = -u[5] if P.spray_from_primary else 0.0
        m_su_thermal = float(c @ dx) + surge_offset if m_su is None else m_su
        # pressurizer. Without the dp term the surge flow is already known: one call. With it
        # (or for the M form) the pressurizer rhs is affine in m_su on the active branch of the
        # h_su switch (sharp switch assumed): dp_P/dt = f0_p + g_p (m_su_thermal - b dp_P/dt).
        use_dp = P.surge_dp_term and m_su is None
        if use_dp or with_affine:
            f0 = self.pressurizer.rhs(0.0, xpz, self._pressurizer_inputs(x, u, 0.0))
            b = self._surge_dp_coefficient(x) if use_dp else 0.0
            preferred = float(np.sign(m_su_thermal)) or 1.0
            for sgn in (preferred, -preferred):
                f1 = self.pressurizer.rhs(0.0, xpz, self._pressurizer_inputs(x, u, sgn))
                g = (f1 - f0) / sgn
                denominator = 1.0 + g[0] * b
                if not np.isfinite(denominator) or denominator <= 0.0:
                    continue
                dp_P = (f0[0] + g[0] * m_su_thermal) / denominator
                m_su_val = m_su_thermal - b * dp_P
                if sgn * m_su_val >= 0.0:
                    break
            else:
                raise RuntimeError("no consistent sharp-surge branch for pressure coupling")
            dxpz = f0 + g * m_su_val
        else:
            f0 = g = None
            b = 0.0
            m_su_val = m_su_thermal
            dxpz = self.pressurizer.rhs(0.0, xpz, self._pressurizer_inputs(x, u, m_su_val))
        dx[self.I_PZ] = dxpz[:3]
        if self.I_PZX is not None:
            dx[self.I_PZX] = dxpz[3:]
        P_m, h_c, x_c, x_cs = self.turbine_power(p_S, h_o, m_So)
        return SimpleNamespace(
            dx=dx,
            m_C=m_C,
            m_Si=m_Si,
            m_So=m_So,
            m_su=m_su_val,
            surge_c=c,
            surge_b=b,
            surge_offset=surge_offset,
            g_pz=g,
            f0_pz=f0,
            tau_HL=tau_HL,
            tau_DR=tau_DR,
            T_sg_out=T_sg_out,
            q_sg=q,
            u_sg=u_sg,
            u_core=u_core,
            P_m=P_m,
            h_c=h_c,
            x_c=x_c,
            x_cs=x_cs,
            rho=self.core.reactivity(xc, u_core),
            rho_Xe=rho_Xe,
        )

    def rhs(self, t: float, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        return self.evaluate(x, u).dx

    # ---- M(x,u) x_dot = F(x,u) form -----------------------------------------------------------
    def mass_matrix_and_forcing(
        self, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The (M, F) pair of M(x,u) x_dot = F(x,u) from ONE evaluation (review 2026-08-26
        C2: building the pair through mass_matrix + forcing cost two full evaluations --
        two SG evaluates and four pressurizer calls -- and this is the per-iteration cost
        of the step-7 MPC).

        M is block lower-triangular: identity on core/lags, the SG's D block, and the surge
        coupling -g_r c_i (and +g_r b on the p_P column) in the pressurizer rows. F holds
        the core and lag derivatives, the SG forcing f, and the pressurizer rhs at
        m_su = 0 plus the affine forcing from recirculated spray.

        Defined for the live SG only (D_mode="live", freeze_ho=False): the other SG modes
        raise NotImplementedError, because rhs does not solve this pair there."""
        if self.p.sg.D_mode == "matlab_ind":
            raise NotImplementedError(
                "mass_matrix/forcing: the 2016 SG path has no D(x,u); use rhs"
            )
        if self.p.sg.D_mode != "live" or self.p.sg.freeze_ho:
            # review 2026-11-20 F01: rhs applies the inverse held by freeze_D and zeroes
            # dh_o/dt, the pair assembled below is the live SG's -- equal at rest, not away
            raise NotImplementedError(
                f"mass_matrix/forcing: D_mode={self.p.sg.D_mode!r}, freeze_ho="
                f"{self.p.sg.freeze_ho} is not the live D(x,u) that this pair assembles "
                "(rhs holds the inverse / the outlet enthalpy); use rhs"
            )
        x = np.asarray(x, float)
        e = self.evaluate(x, u, with_affine=True)
        M = np.eye(self.nx)
        M[self.I_SG, self.I_SG] = self.sg.mass_matrix(x[self.I_SG], e.u_sg, e.q_sg)
        pz_rows = list(range(17, 20))
        if self.I_PZX is not None:
            pz_rows += list(range(self.I_PZX.start, self.I_PZX.stop))
        for k, r in enumerate(pz_rows):
            M[r, :] -= e.g_pz[k] * e.surge_c
            M[r, 17] += e.g_pz[k] * e.surge_b
        F = np.empty(self.nx)
        F[self.I_CORE] = e.dx[self.I_CORE]
        F[self.I_HL], F[self.I_DR] = e.dx[self.I_HL], e.dx[self.I_DR]
        F[self.I_SG] = self.sg.forcing(x[self.I_SG], e.u_sg, e.q_sg)
        pz_forcing = e.f0_pz + e.g_pz * e.surge_offset
        F[self.I_PZ] = pz_forcing[:3]
        if self.I_PZX is not None:
            F[self.I_PZX] = pz_forcing[3:]
        if self.xenon is not None:
            F[self.I_XE] = e.dx[self.I_XE]  # identity rows in M
        if self.I_CX is not None:
            F[self.I_CX] = e.dx[self.I_CX]  # identity rows in M
        return M, F

    def mass_matrix(self, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        """M of M(x,u) x_dot = F(x,u); single-sided convenience over mass_matrix_and_forcing."""
        return self.mass_matrix_and_forcing(x, u)[0]

    def forcing(self, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        """F of M(x,u) x_dot = F(x,u); single-sided convenience over mass_matrix_and_forcing."""
        return self.mass_matrix_and_forcing(x, u)[1]

    # ---- outputs -----------------------------------------------------------------------------
    # the plant's SG constraint set (hand-off H5, FSAR SG note Sec. 5.1 / 5.3) and the
    # RCS-side operating map (hand-off H-R2, FSAR RCS note Sec. 2.3 / 3.7): signed margins,
    # >= 0 feasible, from the design point's OperatingEnvelope; nan where the preset carries
    # no design point (2016) or no such rule (DCA: no DWO boundary, no high normal T_avg)
    constraint_names = (
        "superheat_low",  # superheat - low-superheat trip (0 K): dry steam
        "superheat_high",  # high-superheat trip (83.3 K) - superheat
        "p_S_low",  # p_S - low main-steam pressure trip (300 psia)
        "p_S_high",  # high main-steam pressure trip (800 / 1,200 psia) - p_S
        "approach",  # T_hot - T_So - dT_app,min(m_fw) (Fig. 5.4-16 DWO rule, US460)
        "T_avg_dwo",  # T_avg - 520 F (the DWO rule's floor, US460)
        "p_P_low",  # p_P - low edge of the pressurizer-pressure operating band
        "p_P_high",  # high edge of the operating band - p_P
        "T_avg_low",  # T_avg - low normal T_avg (535 F)
        "T_avg_high",  # high normal T_avg (US460 545 F) - T_avg; nan for the DCA
        "T_hot_high",  # high T_hot analytical limit (610 / 620 F) - T_hot
        "subcooling",  # T_sat(p_P) - T_hot - the 5 F subcooled margin
    )

    def constraints(self, x: ArrayLike, u: ArrayLike) -> dict[str, float]:
        """Signed margins of the constraint set (constraint_names), >= 0 feasible, in K and
        Pa. The step-7/8 constraint set in the plant's own terms instead of the model's
        L3 / superheat-margin proxies (H5)."""
        o = self.outputs(x, u)
        return {k: o["margin_" + k] for k in self.constraint_names}

    def constraint_vector(self, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        """The margins of `constraints` as an array in constraint_names order."""
        c = self.constraints(x, u)
        return np.array([c[k] for k in self.constraint_names], float)

    def outputs(self, x: ArrayLike, u: ArrayLike) -> dict[str, Any]:
        e = self.evaluate(x, u)
        x = np.asarray(x, float)
        sg_out = self.sg.outputs(x[self.I_SG], e.u_sg, p_P=x[17])
        nan = float("nan")
        superheat = sg_out["T_So"] - sg_out["Tsat"]
        approach = x[self.I_HL] - sg_out["T_So"]
        T_avg = 0.5 * (x[self.I_HL] + x[self.I_DR])
        dp = self.p.design_point
        env = None if dp is None else dp.envelope
        if env is None:
            margins = dict.fromkeys(self.constraint_names, nan)
            gpm, approach_min = nan, nan
        else:
            T_fw = float(np.asarray(u, float)[3])
            gpm = env.feedwater_gpm_per_sg(e.m_Si, T_fw)
            approach_min = env.min_approach(e.m_Si, T_fw)
            margins = dict(
                superheat_low=superheat - env.superheat_trip_low,
                superheat_high=env.superheat_trip_high - superheat,
                p_S_low=x[9] - env.p_S_trip_low,
                p_S_high=env.p_S_trip_high - x[9],
                approach=approach - approach_min,  # nan when the design has no rule
                T_avg_dwo=nan if env.T_avg_min_dwo is None else T_avg - env.T_avg_min_dwo,
                p_P_low=x[17] - env.p_P_op_low,
                p_P_high=env.p_P_op_high - x[17],
                T_avg_low=T_avg - env.T_avg_op_low,
                T_avg_high=nan if env.T_avg_op_high is None else env.T_avg_op_high - T_avg,
                T_hot_high=env.T_hot_al_high - x[self.I_HL],
                subcooling=props.T_sat(x[17]) - 273.15 - x[self.I_HL] - env.subcool_margin,
            )
        return dict(
            m_C=e.m_C,
            m_Si=e.m_Si,
            m_So=e.m_So,
            m_su=e.m_su,
            P_m=e.P_m,
            h_c=e.h_c,
            x_c=e.x_c,  # quality of the exit state (p_c, h_c)
            x_cs=e.x_cs,  # quality of the isentropic state (D46)
            rho=e.rho,
            tau_HL=e.tau_HL,
            tau_DR=e.tau_DR,
            T_Po=sg_out["T_Po"],
            T_So=sg_out["T_So"],
            L3=sg_out["L3"],
            superheat=superheat,
            approach=approach,  # [K] T_hot - T_So (H5)
            approach_min=approach_min,  # [K] Fig. 5.4-16 at the feedwater flow (nan: no rule)
            m_fw_gpm_per_sg=gpm,  # feedwater flow per SG at feedwater conditions
            T_avg=T_avg,
            Q_SG=sg_out["Q_total"],
            T_DR=x[self.I_DR],
            p_P=x[17],
            m_S_inventory=sg_out["m_S_inventory"],
            rho_Xe=e.rho_Xe,  # absolute xenon worth (nan when the switch is off)
            **{"margin_" + k: v for k, v in margins.items()},
        )

    # ---- steady state -----------------------------------------------------------------------
    def steady_state(
        self,
        P: float | None = None,
        p_S: float | None = None,
        C_L: float | None = None,
        T_Si: float | None = None,
        p_P: float | None = None,
        T_DR_bracket: tuple[float, float] = (200.0, 300.0),
        n_scan: int = 51,
        x_sg_guess: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Plant]:
        """Coupled equilibrium at reactor power P, steam pressure p_S (the free inventory
        parameter, Q6), valve coefficient C_L (m_So = C_L p_S) and feedwater temperature.
        `T_DR_bracket` / `n_scan` set the bracketing scan of the downcomer temperature and
        `x_sg_guess` seeds the SG solve (warm starts from a neighbouring solution: audit C1).

        Returns (x0, u0, plant): `plant` is a NEW Plant whose core reactivity references are
        moved to the solution, so plant.rhs(0, x0, u0) = 0 with rho_ext = 0. The receiver is
        never modified (review 2026-08-26, C1) and its references stay at its own preset
        point, so x0 is in general NOT an equilibrium of the receiver -- use the returned
        plant. For the 2016 preset (x0_override) the literal initial state of
        Complete_Model_Code_3.m and the receiver itself are returned (no references to move;
        not an equilibrium of that code, as in the SG).

        Core, lags and SG are each solved exactly given the downcomer temperature T_DR; the
        single coupling residual T_sg_out(T_DR) - offset - T_DR is bracketed by a scan and
        closed with brentq."""
        Pp = self.p
        if Pp.steam_sink == "header":
            raise NotImplementedError(
                "steady_state does not support steam_sink='header': it would set "
                "p_H = p_S and solve the SG at m_So = 0. The header-coupled steady "
                "state arrives with the multi-module plant (step 6b); pass p_H there."
            )
        P = Pp.core.P0 if P is None else P
        p_S = Pp.p_S0 if p_S is None else p_S
        C_L = Pp.C_L0 if C_L is None else C_L
        T_Si = Pp.T_Si0 if T_Si is None else T_Si
        p_P = Pp.pressurizer.p0 if p_P is None else p_P
        u0 = np.array([0.0, 0.0, C_L, T_Si, Pp.m_Si0, 0.0, p_S])
        if Pp.x0_override is not None:
            return np.array(Pp.x0_override, float), u0, self
        m_Si, m_So = self.steam_flows(p_S, u0)
        if abs(m_Si - m_So) > 1e-12 * max(m_So, 1.0):
            raise ValueError(
                f"steady_state needs m_Si = m_So at the nominal point, got m_Si = "
                f"{m_Si:.6g} vs m_So = {m_So:.6g} kg/s: feedwater='follow' always "
                f"satisfies this; for 'fixed' or 'input' set m_Si0 = C_L p_S"
            )
        cache: dict[str, Any] = {"x_sg": None if x_sg_guess is None else np.array(x_sg_guess)}

        def solve_at(T_DR):
            xc, uc = self.core.steady_state(P=P, T_Ci=T_DR, p_P=p_P)
            m_C = self.core.flow(xc[3], xc[4], T_DR, p_P)
            T_HL = xc[4] - Pp.riser_offset
            x_sg, u_sg = self.sg.steady_state(
                m_S=m_So, T_Si=T_Si, T_Pi=T_HL, m_P=m_C, p_S=p_S, x_guess=cache["x_sg"], p_P=p_P
            )
            cache["x_sg"] = x_sg
            out = self.sg.outputs(x_sg, u_sg, p_P=p_P)
            T_out = out["T_Po"] if Pp.downcomer_inlet == "T_Po" else x_sg[7]
            return xc, T_HL, x_sg, T_out - Pp.downcomer_offset - T_DR

        # scan for a sign change (SG solutions may not exist far from the answer)
        lo, hi = T_DR_bracket
        grid = np.linspace(lo, hi, n_scan)
        prev = None
        bracket = None
        for T in grid:
            try:
                r = solve_at(T)[3]
            except (SGDomainError, ValueError, RuntimeError):
                prev = None
                continue
            if prev is not None and np.sign(r) != np.sign(prev[1]):
                bracket = (prev[0], T)
                break
            prev = (T, r)
        if bracket is None:
            raise RuntimeError(
                f"no coupled steady state found for P = {P / 1e6:.1f} MW, m_So = {m_So:.2f} kg/s, "
                f"p_S = {p_S / 1e6:.2f} MPa in T_DR in [{lo}, {hi}] C"
            )
        T_DR = brentq(lambda T: solve_at(T)[3], *bracket, xtol=1e-9)
        xc, T_HL, x_sg, _ = solve_at(T_DR)
        return self._assemble(P, p_P, xc, T_HL, T_DR, x_sg, u0)

    def _assemble(self, P, p_P, xc, T_HL, T_DR, x_sg, u0):
        """The (x0, u0, plant) triple from solved core, lag and SG states: pressurizer at
        (p_P, T_HL, T_DR), core references moved to the solution, equilibrium xenon."""
        Pp = self.p
        x_pz, _ = self.pressurizer.steady_state(p_P=p_P, T_HL=T_HL, T_DR=T_DR)
        xc = np.asarray(xc, float)
        x0 = np.concatenate([xc[:5], [T_HL, T_DR], x_sg, x_pz[:3]])
        kw: dict[str, Any] = dict(
            core=Pp.core.with_(P0=P, T_F0=xc[2], T_C10=xc[3], T_C20=xc[4], T_Ci0=T_DR, p_P0=p_P)
        )
        if self.xenon is not None:
            # equilibrium xenon at the operating point; its worth is absorbed into the
            # reference rod position by moving xenon_X0 (Sec. 5.6), so rho_ext = 0 holds
            x_xe = self.xenon.equilibrium(P)
            x0 = np.concatenate([x0, x_xe])
            kw["xenon_X0"] = float(x_xe[1])
        if self.I_CX is not None:
            x0 = np.concatenate([x0, xc[5:]])  # the extra core states, after xenon
        if self.I_PZX is not None:
            x0 = np.concatenate([x0, x_pz[3:]])  # T_v, h_l of the non-equilibrium pressurizer
        configured = Plant(Pp.with_(**kw))
        return x0, u0, configured

    def primary_at_tavg(
        self, P: float, T_avg: float, p_P: float | None = None
    ) -> tuple[NDArray[np.float64], float, float, float]:
        """Primary side on the constant-T_avg program with the core and flow law alone:
        (x_core, T_HL, T_DR, m_C) at reactor power P [W] such that (T_HL + T_DR)/2 = T_avg
        [degC]. Independent of the steam side: at a fixed (P, T_avg) the primary state is the
        same on every secondary program (steam flow ~ power or the plant's p_S(P)), which
        is what makes the flow ladder a test of the flow law alone."""
        Pp = self.p
        p_P = Pp.pressurizer.p0 if p_P is None else p_P

        def core_at(T_DR):
            xc, _ = self.core.steady_state(P=P, T_Ci=T_DR, p_P=p_P)
            return xc, xc[4] - Pp.riser_offset

        T_DR = brentq(lambda T: 0.5 * (core_at(T)[1] + T) - T_avg, 150.0, T_avg - 1e-3, xtol=1e-10)
        xc, T_HL = core_at(T_DR)
        return xc, T_HL, T_DR, self.core.flow(xc[3], xc[4], T_DR, p_P)

    def steady_state_on_program(
        self,
        P: float,
        p_S: float,
        T_avg: float,
        T_Si: float,
        p_P: float | None = None,
        n_scan: int = 25,
        dh_dryout: float = 2e3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Plant]:
        """Coupled equilibrium on the PLANT's operating program (hand-off H1, FSAR SG note
        Sec. 5.2-5.3): reactor power P [W], main-steam pressure p_S [Pa] (governed by the
        turbine, Ch. 15 Table 15.0-6), T_avg [degC] (rods) and feedwater temperature T_Si
        [degC] (the turbine cycle) GIVEN; the steam = feedwater flow m_S is the solved
        variable and C_L = m_S / p_S. `steady_state_at_tavg` is the 2016-style program
        (m_S ~ P at the rated T_fw, p_S free). Returns (x0, u0, plant) as steady_state.

        The primary side is fixed by (P, T_avg) alone (`primary_at_tavg`), so the coupling
        reduces to one SG root: the SG at (T_Pi = T_HL, m_P = m_C, p_S, T_Si) must return the
        primary to T_DR, i.e. carry P. m_S is scanned on the energy-balance window between
        the pinch (T_So = T_HL, the least steam) and dry-out (T_So = T_sat + dh_dryout / cp,
        the most), warm-starting each SG solve from the last, bracketing the sign change of
        T_Po - T_DR and closing it with brentq; grid points without a three-region solution
        are skipped. The state is assembled directly (no re-solve), so a row costs about a
        second. Raises RuntimeError when no three-region solution carries P on the window, and
        ValueError when the receiver's steam_sink / feedwater switches do not give the solved
        flow on both sides at (p_S, u0): the returned state would not be at rest."""
        Pp = self.p
        if Pp.steam_sink == "header":
            raise NotImplementedError("steady_state_on_program: steam_sink='header' (step 6b)")
        if Pp.x0_override is not None:
            raise ValueError("steady_state_on_program: not defined for the literal 2016 state")
        p_P = Pp.pressurizer.p0 if p_P is None else p_P
        xc, T_HL, T_DR, m_C = self.primary_at_tavg(P, T_avg, p_P)
        h_fw = props.h_pT(p_S, T_Si)
        m_min = P / (props.h_pT(p_S, T_HL) - h_fw)
        m_max = P / (props.sat_vapor(p_S)[1] + dh_dryout - h_fw)
        cache: dict[str, Any] = {"x": None}

        def resid(m_S):
            x_sg, u_sg = self.sg.steady_state(
                m_S=m_S, T_Si=T_Si, T_Pi=T_HL, m_P=m_C, p_S=p_S, x_guess=cache["x"], p_P=p_P
            )
            cache["x"] = x_sg
            out = self.sg.outputs(x_sg, u_sg, p_P=p_P)
            T_out = out["T_Po"] if Pp.downcomer_inlet == "T_Po" else x_sg[7]
            return T_out - Pp.downcomer_offset - T_DR

        prev = None
        bracket = None
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for m in np.linspace(m_min, m_max, n_scan):
                try:
                    r = resid(m)
                except (SGDomainError, ValueError, RuntimeError):
                    prev = None
                    continue
                if prev is not None and np.sign(r) != np.sign(prev[1]):
                    bracket = (prev[0], m)
                    break
                prev = (m, r)
            if bracket is None:
                raise RuntimeError(
                    f"no steady state on the program for P = {P / 1e6:.1f} MW, p_S = "
                    f"{p_S / 1e6:.3f} MPa, T_avg = {T_avg} C, T_fw = {T_Si:.1f} C: no "
                    f"three-region SG solution carries P for m_S in [{m_min:.2f}, {m_max:.2f}] kg/s"
                )
            m_S = brentq(resid, *bracket, xtol=1e-9)
            resid(m_S)  # leave the SG state at the root in the cache
        # the feedwater slot carries the SOLVED flow (= the steam flow): a feedwater="input"
        # plant then rests on the row (step 6.4; the slot is ignored under "follow" / "fixed")
        u0 = np.array([0.0, 0.0, m_S / p_S, T_Si, m_S, 0.0, p_S])
        # the row is solved at m_Si = m_So = m_S, and the plant's own switches must give that
        # pair at (p_S, u0), or the returned state is not at rest (review 2026-11-20 F02: a
        # "fixed" sink reads C_L p_S0, a "fixed" feedwater reads m_Si0)
        m_Si, m_So = self.steam_flows(p_S, u0)
        if max(abs(m_Si - m_S), abs(m_So - m_S)) > 1e-12 * max(m_S, 1.0):
            raise ValueError(
                f"steady_state_on_program: the row rests at m_Si = m_So = {m_S:.6g} kg/s, but "
                f"steam_sink={Pp.steam_sink!r} / feedwater={Pp.feedwater!r} give m_So = "
                f"{m_So:.6g}, m_Si = {m_Si:.6g} kg/s there: use steam_sink='valve_law' with "
                "feedwater='follow' or 'input', or set p_S0 / m_Si0 to the row"
            )
        return self._assemble(P, p_P, xc, T_HL, T_DR, cache["x"], u0)

    def steady_state_at_tavg(
        self,
        P: float,
        m_S: float,
        T_avg: float,
        T_Si: float | None = None,
        p_P: float | None = None,
        p_S_range: tuple[float, float] = (1.0e6, 8.0e6),
        n_scan: int = 29,
        p_S_guess: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Plant]:
        """Coupled equilibrium on a constant-T_avg program (NuScale's Module Control System,
        survey App. D.3): reactor power P [W] and steam flow m_S [kg/s] given (feedwater-
        following), the steam pressure solved so that (T_HL + T_DR)/2 = T_avg [degC], and
        C_L = m_S / p_S. Returns (x0, u0, plant) as steady_state does.

        Lower p_S lowers T_sat and pulls the primary temperatures down, so the residual is
        monotone in p_S. The log-spaced grid over p_S_range is walked from the grid point
        nearest `p_S_guess` (default: the preset's p_S0) in the direction the residual's sign
        points (down in p_S when T_avg comes out too high), then the other way if that walk
        finds nothing, until two adjacent grid points bracket the root (grid points where the
        SG has no three-region solution are skipped), and brentq closes it. Every coupled
        solve after the first success is warm-started from the last solution (a narrowed
        T_DR bracket and the last SG state, kept across failed grid points; audit C1,
        2026-09-02): a ladder row costs seconds instead of a minute, and the walk converges at
        grid points the SG's cold start misses -- the DCA 50 % constant-T_avg row that step 5d
        reported lost exists at the effectiveness pinch (STATUS_LOG 2026-09-02, C1). Rows with
        no solution anywhere still pay the full cold scan.

        Raises ValueError under steam_sink="fixed": that sink draws C_L p_S0 and not C_L p_S,
        so the state solved here would rest at m_S p_S0 / p_S and not at the requested m_S."""
        if self.p.steam_sink == "fixed":
            # review 2026-11-20 A1, Q1 (a): refused before the scan, as steady_state_on_program
            # refuses its rows (F02); at the DCA-2020 90 % row the solved flow was 60.795 for
            # the requested 60.801 kg/s
            raise ValueError(
                f"steady_state_at_tavg: the state rests at m_Si = m_So = {m_S:.6g} kg/s under "
                f"C_L = m_S / p_S, but steam_sink={self.p.steam_sink!r} gives m_So = C_L p_S0 = "
                "m_S p_S0 / p_S, another flow at every solved pressure but p_S0: use "
                "steam_sink='valve_law'"
            )
        cache: dict[str, Any] = {}
        warm: dict[str, Any] = {}

        def solve(p_S):
            kw = dict(P=P, p_S=p_S, C_L=m_S / p_S, T_Si=T_Si, p_P=p_P)
            sol = None
            if warm:  # warm start from the last solution; fall back to the cold scan
                T = warm["T_DR"]
                try:
                    sol = self.steady_state(
                        T_DR_bracket=(T - 6.0, T + 6.0), n_scan=7, x_sg_guess=warm["x_sg"], **kw
                    )
                except (SGDomainError, ValueError, RuntimeError):
                    pass
            if sol is None:
                sol = self.steady_state(**kw)
            x0 = sol[0]
            warm.update(T_DR=float(x0[self.I_DR]), x_sg=x0[self.I_SG].copy())
            cache["sol"] = sol
            return sol

        def resid(logp):
            x0 = solve(float(np.exp(logp)))[0]
            return 0.5 * (x0[self.I_HL] + x0[self.I_DR]) - T_avg

        grid = np.linspace(np.log(p_S_range[0]), np.log(p_S_range[1]), n_scan)
        g0 = np.log(self.p.p_S0 if p_S_guess is None else p_S_guess)
        i0 = int(np.argmin(np.abs(grid - g0)))
        res: dict[int, float] = {}
        bracket = None

        def probe(i):
            try:
                res[i] = resid(grid[i])
            except (SGDomainError, ValueError, RuntimeError):
                return None
            for jn in (i - 1, i + 1):
                if jn in res and np.sign(res[jn]) != np.sign(res[i]):
                    return (grid[min(i, jn)], grid[max(i, jn)])
            return None

        # the scan knowingly probes pressures where the SG has no three-region solution;
        # iapws raises numpy RuntimeWarnings there before the root reports failure
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            probe(i0)
            down, up = range(i0 - 1, -1, -1), range(i0 + 1, n_scan)
            # T_avg too high at the guess -> the root is at lower p_S: walk down first
            first, second = (down, up) if res.get(i0, -1.0) > 0 else (up, down)
            for walk in (first, second):
                for i in walk:
                    bracket = probe(i)
                    if bracket is not None:
                        break
                if bracket is not None:
                    break
        if bracket is None:
            raise RuntimeError(
                f"no constant-T_avg steady state for P = {P / 1e6:.1f} MW, m_S = {m_S:.2f} kg/s, "
                f"T_avg = {T_avg} C with p_S in [{p_S_range[0]:.3g}, {p_S_range[1]:.3g}] Pa"
            )
        brentq(resid, *bracket, xtol=1e-10)
        return cache["sol"]

    # ---- linearisation / simulation ----------------------------------------------------------
    def jacobian(self, x: ArrayLike, u: ArrayLike, rel: float = 1e-6) -> NDArray[np.float64]:
        x = np.asarray(x, float)
        J = np.zeros((self.nx, self.nx))
        for j in range(self.nx):
            h = rel * max(abs(x[j]), 1.0)
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            J[:, j] = (self.rhs(0.0, xp, u) - self.rhs(0.0, xm, u)) / (2 * h)
        return J

    @staticmethod
    def _input_fn(u_of_t, feedback):
        if feedback is not None:
            return feedback
        return lambda t, x: u_of_t(t)

    def default_atol(self) -> NDArray[np.float64]:
        """Per-state absolute tolerances of `simulate` (a closed-loop wrapper appends its own
        to this vector, step 6.2)."""
        return np.array(
            [1e2, 1e2, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6]
            + [1e-7, 1e-7, 1.0, 1e-2]
            + [1e-6] * 6
            + [1e-2, 1e-6, 1e-6]
            + ([1e-9, 1e-9] if self.xenon is not None else [])
            + ([1e2] * (self.core.nx - 5))  # extra precursor / decay-heat states [W]
            + ([1e-6, 1e-2] if self.I_PZX is not None else [])  # T_v [degC], h_l [J/kg]
        )

    def simulate(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike] | None = None,
        t_end: float = 300.0,
        dt_out: float = 0.1,
        method: str = "BDF",
        rtol: float = 1e-7,
        atol: ArrayLike | None = None,
        feedback: Callable[[float, NDArray[np.float64]], ArrayLike] | None = None,
        first_step: float | None = None,
        max_step: float = np.inf,
        t_breaks: Sequence[float] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """BDF (default) from x0 over [0, t_end] on a dt_out grid; `u_of_t` gives the inputs,
        `feedback(t, x)` an alternative that sees the state. `first_step` / `max_step` pass to
        solve_ivp: a run that STARTS at an input discontinuity (a segment restarted at a step)
        needs a small first step (1e-3 s), because BDF's default initial-step guess assumes
        a smooth start and can land the SG solve in the two-phase corner (step 6.3 finding;
        the step-4c harness survived it only through its tightly toleranced quadrature
        states). `t_breaks` (review 2026-09-04 R4 / W3): the times of the input events; the
        integration is restarted there (piecewise on [0, b1], [b1, b2], ..., in absolute
        time, re-seeded from the end state of the previous piece, `first_step` 1e-3 s on a
        restarted piece unless given) so that no BDF step straddles a discontinuity. The
        output grid is the same dt_out grid as without breaks; `None` = one piece, the call
        unchanged."""
        if atol is None:
            atol = self.default_atol()
        uf = self._input_fn(u_of_t, feedback)
        return solve_segments(
            lambda t, x: self.rhs(t, x, uf(t, x)),
            np.asarray(x0, float),
            t_end,
            dt_out,
            method=method,
            rtol=rtol,
            atol=atol,
            first_step=first_step,
            max_step=max_step,
            t_breaks=t_breaks,
        )

    def simulate_euler(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike] | None = None,
        t_end: float = 300.0,
        dt: float = 0.005,
        feedback: Callable[[float, NDArray[np.float64]], ArrayLike] | None = None,
        lag_surge: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fixed-step forward Euler as in Complete_Model_Code_3.m. lag_surge=True reproduces the
        code's one-step lag: the surge flow used at step k is the one formed from the
        temperature derivatives of step k-1 (Ws = 0 at the first step)."""
        if lag_surge and self.p.surge_dp_term:
            raise ValueError(
                "lag_surge passes the previous step's surge flow, which bypasses "
                "surge_dp_term (evaluate uses the dp term only when m_su is None); "
                "disable one of the two (review C4)"
            )
        uf = self._input_fn(u_of_t, feedback)
        n = int(round(t_end / dt)) + 1
        t = np.arange(n) * dt
        X = np.empty((n, self.nx))
        x = np.array(x0, float)
        m_su_prev = 0.0
        for i in range(n):
            X[i] = x
            e = self.evaluate(x, uf(t[i], x), m_su=m_su_prev if lag_surge else None)
            if lag_surge:
                m_su_prev = float(e.surge_c @ e.dx) + e.surge_offset
            x = x + dt * e.dx
        return t, X
