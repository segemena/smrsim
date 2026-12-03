"""Pressurizer model (dissertation Ch. 3.4, Eqs. 3.46-3.55; MATLAB pressurizer2.m, "approach 2").

Two-region (saturated liquid / saturated vapour) pressurizer with an ideal-gas closure for
the vapour, which turns the mass/energy/volume balances into one pressure ODE plus the two
mass balances.

States  x = [p_P, m_l, m_v]
    p_P   pressurizer (primary) pressure           [Pa]
    m_l   liquid mass                              [kg]
    m_v   vapour mass                              [kg]

Inputs  u = [Q_h, m_su, m_sp, T_HL, T_DR]
    Q_h   heater power                             [W]
    m_su  surge flow (+ into pressurizer / - out)  [kg/s]
    m_sp  spray flow                               [kg/s]
    T_HL  hot-leg riser temperature (insurge enthalpy h_HL = h(p, T_HL))   [degC]
    T_DR  downcomer temperature     (spray enthalpy   h_DR = h(p, T_DR))   [degC]

Equations (SI form of the 2016 code, re-derived from Eqs. 3.46-3.54):
    D   = V_v - R m_v dT_sat/dp - p m_l dv_f/dp
    A   = R T_sat / D,   B = p v_f / D
    m_ec = (dp/dt - B (m_su + m_sp)) / (A - B)                       (3.54 + 3.46)
    [m_l (dh_f/dp - v_f) + h_fg/(A - B)] dp/dt
        = Q_h + m_su (h_su - h_f + B h_fg/(A-B)) + m_sp (h_DR - h_f + B h_fg/(A-B))
    with h_su = h_HL for insurge (m_su >= 0) and h_su = h_f for outsurge.
    dm_l/dt = m_su + m_sp - m_ec,   dm_v/dt = m_ec,   V_v = V_T - m_l v_f(p)

Simplifications present in the 2016 MATLAB code, each exposed as a parameter so the port
can reproduce the old runs exactly (PRESSURIZER_MATLAB_2016) or run the full model
(PRESSURIZER_DISSERTATION_C1):
  integrate_masses=False   m_l, m_v and V_v frozen at their initial values
  frozen_Tsat=True         T_sat in A evaluated once at p0 (and with a 460.67 R offset)
  const_derivs=True        dh_f/dp, dv_f/dp, dT_sat/dp are hand-picked constants
  h_at_p0=True             h_HL, h_DR evaluated at p0 instead of the current pressure
The "gas constant" R = 53.35 ft lbf/(lb R) = 287 J/kg/K in the code is the value for AIR,
but it equals Z*R_steam at 12.4 MPa (Z ~ 0.62), i.e. it is an effective constant fitted at
the operating point. R_eff=None computes p0 v_g(p0)/T_sat(p0) instead (281.8 J/kg/K).
Not modelled (as in the code): the ~0.35 MPa elevation head between pressurizer and hot
leg (dissertation p. 45), heat losses, wall condensation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from . import props
from . import units as U
from .design_points import DCA2020, US460
from .integration import output_grid


@dataclass(frozen=True)
class PressurizerParams:
    V_T: float = 5.8  # total pressurizer volume [m^3] (Table C.1: V_l = V_v = 2.9)
    V_v0: float = 2.9  # vapour volume at the nominal point [m^3]
    R_eff: float | None = None  # effective vapour gas constant [J/kg/K]; None -> p0 v_g/T_sat
    # constant saturation-line derivatives, SI (used only when const_derivs=True)
    dh_f_dp: float = 0.119 * U.BTU_LB_TO_J_KG / U.PSI_TO_PA  # [J/kg/Pa]
    dv_f_dp: float = 4e-6 * U.FT3_LB_TO_M3_KG / U.PSI_TO_PA  # [m^3/kg/Pa]
    dT_sat_dp: float = 0.0771 / 1.8 / U.PSI_TO_PA  # [K/Pa]
    # switches reproducing the 2016 code (see module docstring)
    integrate_masses: bool = True
    frozen_Tsat: bool = False
    T_sat_frozen: float | None = None  # [K] value used when frozen_Tsat; None -> T_sat(p0)
    const_derivs: bool = False
    h_at_p0: bool = False
    # Non-equilibrium vapour / liquid (step-6 gate Q8, 2026-09-03; D36): "equilibrium" = the
    # two-region saturated model above (every 2016 preset; bit-identical path);
    # "nonequilibrium" adds two states, the vapour temperature T_v [degC] and the liquid
    # enthalpy h_l [J/kg]: the steam space is an ideal gas (R_eff, isentropic exponent
    # gamma_v) compressed by the surge, the liquid carries its own energy balance, and the
    # interface relaxes both to saturation with ONE time constant tau_c -- heat Q_c =
    # m_v c_v (T_v - T_sat) / tau_c from the vapour to the liquid, phase change m_ec =
    # m_l (h_l - h_f) / (h_fg tau_c) (flashing > 0, condensation onto subcooled liquid < 0).
    # tau_c -> 0 is the equilibrium model, tau_c -> inf the isentropic bound (pzr note Sec.
    # 3.2: +0.7 / +23 psi for the 1 %-V_v insurge). tau_c = 30 s is [A] until the DCA Ch.
    # 15.2 loss-of-load pressure trace is digitised [F] (gate Q8; Cowork follow-up).
    vapor: str = "equilibrium"  # "equilibrium" | "nonequilibrium"
    tau_c: float = 30.0  # [s] interface relaxation time constant ([A])
    gamma_v: float | None = None  # isentropic exponent of the vapour; None -> w^2 rho / p at p0
    # insurge enthalpy switch h_su = h_HL (m_su >= 0) | h_f (m_su < 0), Eq. 3.55: "sharp" as
    # written (discontinuous RHS), "smooth" blends over +-surge_switch_width for the MPC layer
    surge_switch: str = "sharp"
    surge_switch_width: float = 0.1  # [kg/s]
    # nominal operating point
    p0: float = 12.41e6  # [Pa]
    m_l0: float | None = None  # [kg]; None -> (V_T - V_v0)/v_f(p0)
    m_v0: float | None = None  # [kg]; None -> p0 V_v0/(R_eff T_sat(p0))  (ideal-gas closure)
    T_HL0: float = 291.0  # [degC]  hot leg riser (Table 4.3)
    T_DR0: float = 246.0  # [degC]  downcomer   (Table 4.3)

    def with_(self, **kw) -> PressurizerParams:
        return replace(self, **kw)


# --- preset 1: exact conversion of pressurizer2.m / Complete_Model_Code_3.m ----------------
_p0_us = 1800.0 * U.PSI_TO_PA
_Vs_us = 102.0 * U.FT3_TO_M3
_mw_us = 4129.55 * U.LB_TO_KG
_Tsat_F_1800 = props.T_sat(_p0_us) * 1.8 - 459.67
PRESSURIZER_MATLAB_2016 = PressurizerParams(
    V_T=_Vs_us + _mw_us * props.sat_liquid(_p0_us)[0],
    V_v0=_Vs_us,
    R_eff=53.35 * U.FT_LBF_LB_R_TO_J_KG_K,  # 287.05 J/kg/K
    integrate_masses=False,
    frozen_Tsat=True,
    T_sat_frozen=(_Tsat_F_1800 + 460.67) / 1.8,  # code adds 460.67 (not 459.67) to T[F]
    const_derivs=True,
    h_at_p0=True,
    p0=_p0_us,
    m_l0=_mw_us,
    m_v0=458.57 * U.LB_TO_KG,
    T_HL0=U.F_to_C(555.1),
    T_DR0=U.F_to_C(474.0),
)

# --- preset 2: dissertation Table C.1, full model -----------------------------------------
PRESSURIZER_DISSERTATION_C1 = PressurizerParams()

# --- preset 3: DCA-2020 (step 5a, docs/proposals/step5-presets.md Q16) -----------------------
# FSAR Rev. 5 Table 5.1-1 "PZR Region" 578 ft3 (with the RPV top head; the cylindrical row is
# 487 ft3 -- the full region is carried, D34), 1,850 psia; the hot-leg / downcomer
# references are the DCA T_hot / T_cold. V_v0 = 0.4 V_T reads the nominal '60 % level'
# (Table 15.0-6; linear 50 -> 60 % on power, Ch. 7 Sec. 7.0.4.5) as a volume fraction of
# the full PZR region [A]; the cylindrical reading gives V_v 8.09 m3 (pzr note S-3, D34:
# 19-24 % on dp/dV). Closures as the dissertation preset (full model); R_eff = p0 v_g /
# T_sat = 277.9 J/kg/K. The model is the saturated-equilibrium bound of the insurge
# response (D36). Step-6 actuator bounds (pzr note Sec. 4): heaters 800 kW (2 bundles x
# 400 kW, 6 x 133 kW groups, 'at least 785 kW' incl. a 15 % margin, Sec. 5.4.5.2), spray
# 2.26 kg/s (CVCS recirculation 45 gpm at T_cold; Ch. 9 Table 9.3.4-1 via the survey).
PRESSURIZER_DCA2020 = PressurizerParams(  # literals: smrsim.design_points.DCA2020 (audit C3)
    V_T=DCA2020.V_pzr,
    V_v0=0.4 * DCA2020.V_pzr,
    p0=DCA2020.p_P,
    T_HL0=DCA2020.T_hot,
    T_DR0=DCA2020.T_cold,
    vapor="nonequilibrium",  # step-6 gate Q8 (2026-09-03); tau_c 30 s [A], gamma from IAPWS
)

# --- preset 4: US460 (step 5b, docs/proposals/step5-presets.md Sec. 5.5) --------------------
# FSAR Rev. 2 Table 5.1-1 "PZR Region" 583 ft3 = main steam plenums + PZR + RPV top head; the
# table's second row, the cylindrical PZR without the top head, is 500 ft3 -- the full region
# is carried, as for the DCA (D34); 2,000 psia; hot-leg / downcomer references = the Rev. 2
# T_hot / T_cold. V_v0 = 0.4 V_T reads the nominal '60 % level' at power (Sec. 5.4.5.2,
# programmed on T_avg; ~40 % below 15 % power) as a volume fraction of the full region [A];
# the cylindrical reading gives V_v 8.01 m3 (pzr note S-3, D34: 19-24 % on dp/dV). R_eff =
# p0 v_g / T_sat = 266.2 J/kg/K. The model is the saturated-equilibrium bound of the insurge
# response (D36). Step-6 actuator bounds (pzr note Sec. 4): heaters 800 kW (2 bundles x 400
# kW, 4 x 200 kW groups), spray 2.56 kg/s (CVCS recirculation 50 gpm at T_cold; Ch. 9 via
# the survey).
PRESSURIZER_US460 = PressurizerParams(  # literals: smrsim.design_points.US460 (audit C3)
    V_T=US460.V_pzr,
    V_v0=0.4 * US460.V_pzr,
    p0=US460.p_P,
    T_HL0=US460.T_hot,
    T_DR0=US460.T_cold,
    vapor="nonequilibrium",  # step-6 gate Q8 (2026-09-03); tau_c 30 s [A], gamma from IAPWS
)


class Pressurizer:
    """Two-region saturated pressurizer, 3 states (+ T_v, h_l with vapor="nonequilibrium",
    appended at the END: step-6 gate Q8)."""

    nx, nu = 3, 5
    state_names = ("p_P", "m_l", "m_v")
    input_names = ("Q_h", "m_su", "m_sp", "T_HL", "T_DR")

    def __init__(self, p: PressurizerParams = PRESSURIZER_DISSERTATION_C1):
        self.p = p
        if p.vapor not in ("equilibrium", "nonequilibrium"):
            raise ValueError(f"unknown vapor {p.vapor!r}")
        T_sat0 = props.T_sat(p.p0)
        v_g0 = props.sat_vapor(p.p0)[0]
        self.R = p.R_eff if p.R_eff is not None else p.p0 * v_g0 / T_sat0
        self.nonequilibrium = p.vapor == "nonequilibrium"
        if self.nonequilibrium:
            self.nx = 5
            self.state_names = Pressurizer.state_names + ("T_v", "h_l")
            if p.gamma_v is None:
                from iapws import IAPWS97

                g = IAPWS97(P=p.p0 / 1e6, x=1)  # saturated vapour at p0
                self.gamma = g.w**2 * g.rho / p.p0  # real isentropic exponent (1.23 at 13 MPa)
            else:
                self.gamma = p.gamma_v
            self.c_v = self.R / (self.gamma - 1.0)
            self.c_p = self.gamma * self.c_v
            # D43 (step 5f, Q2): the vapour's stored energy is anchored at the IAPWS
            # saturated-vapour state at p0, u_v = u_g(p0) + c_v (T_v - T_sat0), so that the
            # enthalpy transferred across the interface is h_g(p) in BOTH balances
            self.T_sat0 = T_sat0
            self.h_g0 = props.sat_vapor(p.p0)[1]
        self.T_sat_frozen = p.T_sat_frozen if p.T_sat_frozen is not None else T_sat0
        v_f0 = props.sat_liquid(p.p0)[0]
        self.m_l0 = p.m_l0 if p.m_l0 is not None else (p.V_T - p.V_v0) / v_f0
        self.m_v0 = p.m_v0 if p.m_v0 is not None else p.p0 * p.V_v0 / (self.R * T_sat0)

    # ---- algebraic relations ---------------------------------------------------------
    def coefficients(
        self, p_P: float, m_l: float, m_v: float
    ) -> tuple[float, float, float, float, float, float]:
        """(A, B, v_f, h_f, h_fg, dh_f/dp) at the current state."""
        P = self.p
        v_f, h_f = props.sat_liquid(p_P)
        _, h_g = props.sat_vapor(p_P)
        T_sat = self.T_sat_frozen if P.frozen_Tsat else props.T_sat(p_P)
        if P.const_derivs:
            dh_f, dv_f, dT_s = P.dh_f_dp, P.dv_f_dp, P.dT_sat_dp
        else:
            dh_f, dv_f, dT_s = props.dsat_dp(p_P)
        V_v = P.V_T - m_l * v_f if P.integrate_masses else P.V_v0
        D = V_v - self.R * m_v * dT_s - p_P * m_l * dv_f
        A = self.R * T_sat / D
        B = p_P * v_f / D
        return A, B, v_f, h_f, h_g - h_f, dh_f

    def enthalpies(self, p_P: float, T_HL: float, T_DR: float) -> tuple[float, float]:
        p_h = self.p.p0 if self.p.h_at_p0 else p_P
        return props.h_pT(p_h, T_HL), props.h_pT(p_h, T_DR)

    # ---- ODE right-hand side ---------------------------------------------------------
    def exchange(self, x: ArrayLike) -> tuple[float, float]:
        """(Q_c [W], m_ec [kg/s]) of the non-equilibrium interface at the state: heat from
        the vapour to the liquid and the net phase change (flashing > 0), both relaxing to
        saturation with tau_c."""
        P = self.p
        p_P, m_l, m_v, T_v, h_l = x
        T_sat = props.T_sat(p_P)
        v_f, h_f = props.sat_liquid(p_P)
        h_g = props.sat_vapor(p_P)[1]
        Q_c = m_v * self.c_v * (T_v + 273.15 - T_sat) / P.tau_c
        m_ec = m_l * (h_l - h_f) / ((h_g - h_f) * P.tau_c)
        return Q_c, m_ec

    def liquid_volume_closure(self, p_P: float, h_l: float) -> tuple[float, float, float]:
        """(v_l, dv_dp_h, dv_dh_p) of the single-phase liquid at (p, h_l), linearised about
        the saturation line: v_l = v_f + (dv/dh)_p (h_l - h_f); (dv/dp)_h = dv_f/dp -
        (dv/dh)_p dh_f/dp (the true, small compressibility at fixed enthalpy -- NOT the
        saturation-line slope the equilibrium model uses, which is what makes its liquid
        follow every pressure change). (dv/dh)_p by central difference on the subcooled
        side of the dome."""
        v_f, h_f = props.sat_liquid(p_P)
        dh_f, dv_f, _ = props.dsat_dp(p_P)
        d = 2e3  # [J/kg]
        h = min(h_l, h_f - 2.0 * d)
        beta_h = (1.0 / props.rho_ph(p_P, h + d) - 1.0 / props.rho_ph(p_P, h - d)) / (2.0 * d)
        return v_f + beta_h * (h_l - h_f), dv_f - beta_h * dh_f, beta_h

    def _rhs_nonequilibrium(self, x, u):
        """States (p_P, m_l, m_v, T_v, h_l). Unknown rates (dp, dT_v, dh_l) from three linear
        balances at the given interface exchange (Q_c, m_ec): the ideal-gas law of the vapour
        differentiated with V_v = V_T - m_l v_l(p, h_l); the vapour energy (ideal gas, c_v,
        stored as u_v = u_g(p0) + c_v (T_v - T_sat0); the mass exchanged carries the IAPWS
        saturated-vapour enthalpy h_g(p), so h_g(p) - u_v = h_g(p) - h_g(p0) + c_p T_sat0 -
        c_v T_v -- D43, step 5f; before it c_p T_sat(p) - c_v T_v, the ideal gas's own datum,
        whose saturated enthalpy has the wrong slope in pressure; the form takes R = p0 v_g0 /
        T_sat0, the `R_eff=None` branch the shipped non-equilibrium presets use -- with `R_eff`
        set, the vapour datum carries the offset p0 v_g0 - R_eff T_sat0, review 2026-11-06
        H-1); the liquid energy with the
        real saturation properties, d(m_l h_l)/dt - V_l dp/dt = Q_h + surge + spray -
        m_ec h_g + Q_c. E_l + E_v then changes by the external flows only, to the dropped
        derivatives of the volume closure's linearisation coefficient. tau_c -> 0 approaches
        the equilibrium model (0.8 % above it on a heater step: the limit keeps this vapour
        energy balance, which the equilibrium form does not carry), tau_c -> inf the
        isentropic steam-space bound (gamma p dV / V_v)."""
        P = self.p
        p_P, m_l, m_v, T_v, h_l = x
        Q_h, m_su, m_sp, T_HL, T_DR = u
        h_g = props.sat_vapor(p_P)[1]
        Tv = T_v + 273.15
        R, c_v, c_p = self.R, self.c_v, self.c_p
        v_l, dv_dp, dv_dh = self.liquid_volume_closure(p_P, h_l)
        V_v = P.V_T - m_l * v_l
        h_HL, h_DR = self.enthalpies(p_P, T_HL, T_DR)
        if P.surge_switch == "smooth":
            w = 0.5 * (1.0 + np.tanh(m_su / P.surge_switch_width))
            h_su = h_l + w * (h_HL - h_l)
        else:
            h_su = h_HL if m_su >= 0 else h_l  # outsurge leaves at the liquid's own enthalpy
        Q_c, m_ec = self.exchange(x)
        m_in = m_su + m_sp
        dm_l = m_in - m_ec
        # -p dV_v/dt = p (v_l dm_l + m_l dv_dp dp + m_l dv_dh dh_l); unknowns (dp, dT_v, dh_l)
        # rows: (G) gas law, (Ev) vapour energy, (El) liquid energy
        A = np.array(
            [
                [V_v - p_P * m_l * dv_dp, -R * m_v, -p_P * m_l * dv_dh],
                [-p_P * m_l * dv_dp, m_v * c_v, -p_P * m_l * dv_dh],
                [-m_l * v_l, 0.0, m_l],
            ]
        )
        b = np.array(
            [
                p_P * v_l * dm_l + R * Tv * m_ec,
                p_P * v_l * dm_l - Q_c + m_ec * (h_g - self.h_g0 + c_p * self.T_sat0 - c_v * Tv),
                Q_h + m_su * h_su + m_sp * h_DR - m_ec * h_g + Q_c - h_l * dm_l,
            ]
        )
        dp, dT_v, dh_l = np.linalg.solve(A, b)
        return np.array([dp, dm_l, m_ec, dT_v, dh_l])

    def rhs(self, t: float, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        if self.nonequilibrium:
            return self._rhs_nonequilibrium(np.asarray(x, float), u)
        p_P, m_l, m_v = x
        Q_h, m_su, m_sp, T_HL, T_DR = u
        A, B, v_f, h_f, h_fg, dh_f = self.coefficients(p_P, m_l, m_v)
        h_HL, h_DR = self.enthalpies(p_P, T_HL, T_DR)
        if self.p.surge_switch == "smooth":
            w = 0.5 * (1.0 + np.tanh(m_su / self.p.surge_switch_width))
            h_su = h_f + w * (h_HL - h_f)
        else:
            h_su = h_HL if m_su >= 0 else h_f
        k = B * h_fg / (A - B)
        denom = m_l * (dh_f - v_f) + h_fg / (A - B)
        dp = (Q_h + m_su * (h_su - h_f + k) + m_sp * (h_DR - h_f + k)) / denom
        if not self.p.integrate_masses:
            return np.array([dp, 0.0, 0.0])
        m_ec = (dp - B * (m_su + m_sp)) / (A - B)
        return np.array([dp, m_su + m_sp - m_ec, m_ec])

    # ---- steady state ----------------------------------------------------------------
    def steady_state(
        self, p_P: float | None = None, T_HL: float | None = None, T_DR: float | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Equilibrium at pressure p_P with zero heater/surge/spray (heat losses neglected,
        so every pressure is an equilibrium). Masses from the nominal liquid volume and the
        ideal-gas closure so that the model's invariant p V_v = m_v R T_sat holds at t=0."""
        P = self.p
        p_P = P.p0 if p_P is None else p_P
        T_HL = P.T_HL0 if T_HL is None else T_HL
        T_DR = P.T_DR0 if T_DR is None else T_DR
        if p_P == P.p0:
            m_l, m_v = self.m_l0, self.m_v0
        else:
            V_l0 = P.V_T - P.V_v0
            m_l = V_l0 / props.sat_liquid(p_P)[0]
            m_v = p_P * P.V_v0 / (self.R * props.T_sat(p_P))
        x0 = np.array([p_P, m_l, m_v])
        if self.nonequilibrium:  # both regions saturated at rest
            x0 = np.append(x0, [props.T_sat(p_P) - 273.15, props.sat_liquid(p_P)[1]])
        u0 = np.array([0.0, 0.0, 0.0, T_HL, T_DR])
        return x0, u0

    # ---- simulation helpers ----------------------------------------------------------
    def simulate(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike],
        t_end: float,
        dt_out: float = 0.01,
        method: str = "BDF",
        rtol: float = 1e-8,
        atol: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if atol is None:
            atol = np.array([1e-2, 1e-6, 1e-6] + ([1e-6, 1e-2] if self.nonequilibrium else []))
        t_eval = output_grid(t_end, dt_out)
        sol = solve_ivp(
            lambda t, x: self.rhs(t, x, u_of_t(t)),
            (0.0, t_end),
            x0,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:  # step 5f (audit F11): a failed solve is not a trajectory
            raise RuntimeError(f"Pressurizer.simulate: {sol.message} (reached t = {sol.t[-1]:g} s)")
        return sol.t, sol.y.T

    def simulate_euler(
        self, x0: ArrayLike, u_of_t: Callable[[float], ArrayLike], t_end: float, dt: float = 0.005
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fixed-step forward Euler, matching the 2016 MATLAB scripts (validation only)."""
        n = int(round(t_end / dt)) + 1
        t = np.arange(n) * dt
        X = np.empty((n, self.nx))
        x = np.array(x0, float)
        for i in range(n):
            X[i] = x
            x = x + dt * self.rhs(t[i], x, u_of_t(t[i]))
        return t, X
