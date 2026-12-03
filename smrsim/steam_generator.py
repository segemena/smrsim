"""Helical-coil once-through steam generator: three-region moving-boundary model.

Dissertation Ch. 3.3 (Eqs. 3.24-3.45, Table 3.2), App. B; MATLAB Steam_Generator_4.m /
Complete_Model_Code_3.m (final form with the literal `ind` = inv(D) at 100 % power).
See docs/proposals/step3-steam-generator.md for the derivation
notes; docs/DISCREPANCIES.md D14-D23 for the catalogue of 2016 quirks.

Single characteristic tube (all N tubes identical), counterflow: feedwater enters the tube at
z = 0, steam leaves at z = L; primary coolant enters the shell side at z = L (region 3, T_Pi)
and leaves at z = 0 (region 1, T_Po). Secondary regions: subcooled (length L1), two-phase
(L2), superheated (L3 = L - L1 - L2). One tube-metal lump and one primary lump per region.

States  x = [L1, L2, p_S, h_o, T_M1, T_M2, T_M3, T_P1, T_P2, T_P3]
    L1, L2   region lengths                          [m]      (L3 = L - L1 - L2)
    p_S      secondary (steam) pressure, uniform     [Pa]
    h_o      steam outlet enthalpy                   [J/kg]
    T_Mk     tube-metal average temperature, region k [degC]
    T_Pk     primary-coolant average temperature, region k [degC]

Inputs  u = [m_Si, m_So, T_Si, T_Pi, m_P]
    m_Si   feedwater mass flow                       [kg/s]
    m_So   steam mass flow (valve: m_So = C_L p_S)   [kg/s]
    T_Si   feedwater temperature (h_i = h(p_S, T_Si)) [degC]
    T_Pi   primary inlet temperature (hot-leg riser) [degC]
    m_P    primary mass flow                         [kg/s]

Model:  D(x,u) dx/dt = f(x,u)  (Eq. 3.45).  `mass_matrix` returns D (Table 3.2), `forcing`
returns f, `rhs` solves the 10x10 system. D is block lower-triangular: a dense 4x4 secondary
block (L1, L2, p_S, h_o) and six diagonal metal/primary rows coupled to dL1/dt, dL2/dt only.
All areas (A_S, A_M, A_P) and per-length conductances (UA_i, UA_o [W/m/K]) are totals for
the whole bundle of N tubes.

Property evaluation (live, every call): saturation line at p_S with p-derivatives; single-
phase (p,h) states for the subcooled average h1 = (h_i + h_f)/2 and the superheated average
h3 = (h_g + h_o)/2 with drho/dp|h, drho/dh|p; feedwater enthalpy; primary rho*cp.

Switches (SteamGeneratorParams):
  D_mode      "live" (default) rebuilds D each call; "frozen" uses the inverse of D taken
              once by an explicit `freeze_D(x0, u0)` (rhs raises until it has been called, so
              results cannot depend on call order); "matlab_ind" reproduces the 2016 code:
              literal inverse matrix, linear property fits in p_S/h, constant coefficients,
              h_i at p_S0, primary rows normalised with the initial lengths. Validation only.
  freeze_ho   dh_o/dt forced to 0 after the solve (the 2016 code hard-codes dho = 0).
  htc         "constant": UA_i, UA_o from the params (2016 values back-calculated at 100 %);
              "correlation": Eq. 3.41 (tube bank, primary) and Eq. 3.42 (Dittus-Boelter,
              secondary single-phase) with wall conduction folded in; two-phase UA_i2 stays
              the constant (no correlation in the dissertation). htc_scale = (f_i, f_o)
              multiplies the inside / outside values of this branch (step-5 re-fit).
  interface_T "table32": Leibniz boundary terms use the two-phase-region average as the
              interface temperature (Table 3.2, final `ind`); "weighted": length-weighted
              interface temperatures, the same interpolation the convective terms use.
  interface_interp  primary interface temperatures for the convective terms, the "lmtd"
              driving forces, the cp bounds, the outputs and the profiles (step 5d, D31):
              "length_weighted" (default, New.m / Table 3.2): T_P12, T_P23 are length-
              weighted means of the neighbouring lumps and T_Po = 2 T_P1 - T_P12;
              "cascade": inlet-anchored, lump-consistent, T_P23 = 2 T_P3 - T_Pi, T_P12 =
              2 T_P2 - T_P23, T_Po = 2 T_P1 - T_P12 -- every lump is the mean of its two
              interfaces (SG_DCA2020, SG_US460). The Leibniz rows of D keep interface_T.
  void        mean void fraction: Jensen & Tummescheit with Zivi slip S = (rho_f/rho_g)^(1/3)
              reproduces the code's 0.8586 at 450 psia (0.8587); `gamma_const` overrides.
  void_dp_term include d(gamma)/dp in D. Table 3.2 neglects it, which makes the secondary
              mass bookkeeping wrong by ~3 % at 100 % power; default True (decision 2026-08-25,
              validation/validate_sg_full.py).
  cp_P        per-region constant primary cp [J/kg/K] (None -> live at the primary pressure
              `evaluate` is given -- the plant's pressurizer pressure; the preset's p_P by
              default -- and T_Pk; D44, step 5f).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import root

from . import props
from . import units as U
from .design_points import DCA2020, R_FOUL_INNER, US460
from .integration import output_grid

_UA_US_TO_SI = U.BTU_TO_J / U.FT_TO_M * 1.8  # Btu/(s ft F) -> W/(m K)


class SGDomainError(ValueError):
    """A region length left the three-region model's domain (L_k < L_min).

    D(x,u) has the rows CM_k L_k and CP_k L_k, so it is exactly singular at L_k = 0 and, for
    L_k < 0, returns a finite but meaningless dx/dt (review 2026-08-25, R3). The message names
    the degenerate region. What the model should do beyond L3 = 0 is step4-plant.md Q9.
    """


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class SteamGeneratorParams:
    # geometry (Table B.1; d_o = 0.625 in, d_i from Table B.1)
    L: float = 22.25  # tube length [m]
    d_o: float = 1.5875e-2  # tube outer diameter [m]
    d_i: float = 1.42e-2  # tube inner diameter [m]
    d_wall_o: float = (
        1.60e-2  # outer diameter used in the wall conduction term (New.m: d_i + 2 t, t = 0.09 cm)
    )
    N: int = 1012  # number of tubes
    pitch_t: float = 1.8  # transverse pitch / d_o
    pitch_l: float = 1.5  # longitudinal pitch / d_o
    # tube metal (Inconel 690): SG_lsim_5.m rho_m = 511.488 lb/ft3, cp per region
    rho_M: float = 511.488 * U.LB_FT3_TO_KG_M3
    c_M: tuple[float, float, float] = (
        0.1211 * U.BTU_LB_F_TO_J_KG_K,
        0.1232 * U.BTU_LB_F_TO_J_KG_K,
        0.12425 * U.BTU_LB_F_TO_J_KG_K,
    )
    k_M: tuple[float, float, float] = (16.16, 16.73, 16.92)  # [W/m/K] at 240/270/280 C (New.m)
    # effective conductances per unit tube length, whole bundle [W/m/K] (wall conduction
    # folded in), back-calculated at 100 % in the 2016 code (Steam_Generator_4.m coefficients)
    UA_i: tuple[float, float, float] = (
        32.1951 * _UA_US_TO_SI,
        32.014 * _UA_US_TO_SI,
        16.784 * _UA_US_TO_SI,
    )
    UA_o: tuple[float, float, float] = (
        5.57978 / 1.14 * 32.1951 * _UA_US_TO_SI,
        5.711 / 1.1143 * 32.014 * _UA_US_TO_SI,
        5.796 / 0.5793 * 16.784 * _UA_US_TO_SI,
    )
    htc: str = "constant"  # or "correlation"
    # multipliers (f_i, f_o) on the inside / outside conductances of the "correlation" branch
    # only: the two knobs of the step-5 re-fit (smrsim.calibrate.fit_conductances, proposal
    # Q6). The two-phase inside conductance has no correlation and is UA_i[1] * f_i. No effect
    # under htc="constant" (every 2016 preset).
    htc_scale: tuple[float, float] = (1.0, 1.0)
    # tube fouling (H6, FSAR SG note Sec. 4.3): "clean" (every preset; BOL, the FSAR's
    # best-estimate points) | "eoc" adds the Table 5.4-2 fouling resistance R_foul on the
    # inner surface to every region's inside conductance, 1/UA'_i += R_foul / (pi d_i N),
    # under both htc branches (3-9 % of the inner-film resistance per region at the fitted
    # points). The plugging margin (fewer tubes) is a different thing and not a switch.
    fouling: str = "clean"
    R_foul: float = R_FOUL_INNER  # [m2 K/W] inner-surface fouling resistance (Table 5.4-2)
    # region heat-transfer driving force (step 5a2, docs/proposals/step5a2-sg-driving-force.md):
    # "arith" (Table 3.2, every 2016 preset) exchanges on the difference of the lump
    # averages -- no second-law cap (D32); "lmtd" (SG_DCA2020, later US460) uses the
    # counterflow stream-to-stream LMTD duty in regions 1 and 3 with the metal anchor
    # split (region 2, isothermal secondary, keeps the arithmetic form). Heat-transfer
    # terms only; the storage terms of D(x,u) stay on the mean states in both.
    driving_force: str = "arith"
    # closures / switches
    void_slip_exponent: float = 1.0 / 3.0  # Zivi; gamma_const overrides when set
    gamma_const: float | None = None
    void_dp_term: bool = True  # False = Table 3.2 form (breaks mass bookkeeping by ~3 %)
    interface_T: str = "table32"  # or "weighted"
    # primary interface interpolation (step 5d, docs/proposals/step5d-interface-interpolation.md,
    # D31): "length_weighted" (Table 3.2 / New.m, every 2016 preset) | "cascade" (inlet-anchored,
    # lump-consistent: T_P23 = 2 T_P3 - T_Pi, T_P12 = 2 T_P2 - T_P23, T_Po = 2 T_P1 - T_P12;
    # SG_DCA2020, SG_US460). Enters evaluate() only; the Leibniz rows of D keep interface_T.
    interface_interp: str = "length_weighted"
    D_mode: str = "live"  # "live" | "frozen" | "matlab_ind"
    freeze_ho: bool = False
    cp_P: tuple[float, float, float] | None = None  # None -> live cp(p_P, T_Pk)
    # primary convective terms m_P cp (T_in,k - T_out,k): "lump" uses cp at the region average
    # T_Pk (dissertation form); "enthalpy" uses (h(T_in,k) - h(T_out,k)) / (T_in,k - T_out,k)
    # so that the three rows sum to m_P (h(T_Pi) - h(T_Po)) exactly (the step-4 plant needs
    # this to close its primary energy balance; the 2016 lump form overstates it by ~1.5 %)
    cp_P_mode: str = "lump"
    p_P: float = 12.41e6  # primary pressure for property evaluation [Pa]
    # smallest admissible region length [m]; rhs / mass_matrix / forcing / outputs raise
    # SGDomainError below it instead of LinAlgError (L_k = 0) or a wrong finite dx (L_k < 0).
    # Defensive only: no effect inside the domain (review 2026-08-25, C6).
    L_min: float = 1e-2
    C_L: float = 2.2983 / 1e5  # steam valve coefficient [kg/s/Pa] (Table B.1: 2.2983 kg/s/bar)
    # central-difference steps for the property derivatives in D (review 2026-08-25, C2);
    # fd_dh is also how far below h3 the (p, h) closure is probed, i.e. the superheat margin
    # at which the model reaches the dome before h3 itself does
    fd_dp: float = 1e3  # [Pa]   d/dp along the saturation line and drho/dp|h
    fd_dh: float = 2e2  # [J/kg] drho/dh|p
    # nominal operating point (Table 4.3 / B.1) and steady-state initial guess
    m_S0: float = 71.25  # [kg/s]
    T_Si0: float = 148.9  # [degC]
    T_Pi0: float = 291.1  # [degC]
    m_P0: float = 708.0  # [kg/s]
    p_S0: float = 3.1e6  # [Pa]
    T_So0: float = 264.0  # [degC] steam outlet, initial guess for h_o
    L1_0: float = 2.90
    L2_0: float = 17.60
    x0_override: tuple[float, ...] | None = None  # literal nominal state (2016 preset)

    def with_(self, **kw) -> SteamGeneratorParams:
        return replace(self, **kw)

    # derived geometry (totals for N tubes)
    @property
    def A_S(self) -> float:
        return self.N * math.pi * self.d_i**2 / 4.0

    @property
    def A_M(self) -> float:
        return self.N * math.pi * (self.d_o**2 - self.d_i**2) / 4.0

    @property
    def A_P(self) -> float:
        St, Sl = self.pitch_t * self.d_o, self.pitch_l * self.d_o
        return self.N * (St * Sl - math.pi * self.d_o**2 / 4.0)


# --------------------------------------------------------------------------- 2016 preset
# Literal inverse matrix from Steam_Generator_4.m / Complete_Model_Code_3.m (US units:
# states ft, ft, psia, Btu/lb, F x6; RHS Btu/s x3, lb/s, F/s x6).
_IND_2016 = np.zeros((10, 10))
_IND_2016[0, :4] = [-1.2872e-04, 4.6421e-05, 9.5168e-05, -0.0196]
_IND_2016[1, :4] = [9.7191e-04, -3.463e-04, -4.9283e-04, 0.2292]
_IND_2016[2, :4] = [3.6864e-05, 0.0031, 0.0064, -1.3255]
_IND_2016[3, :4] = [0.0062, -0.0012, 0.2428, 1.1051]
_IND_2016[4, :4] = [-7.7799e-04, 2.8058e-4, 5.7521e-04, -0.1185]
_IND_2016[6, :4] = [0.004, -0.0014, -0.0019, 0.9892]
_IND_2016[7, :4] = [-7.1245e-04, 2.5694e-04, 5.2676e-04, -0.1085]
_IND_2016[9, :4] = [0.003, -0.0011, -0.0014, 0.7564]
for _k in range(4, 10):
    _IND_2016[_k, _k] = 1.0
_X0_2016_US = (
    9.4989,
    58.0033,
    450.1275,
    1243.8,
    463.9013,
    521.3345,
    547.2716,
    481.4203,
    534.0132,
    553.8418,
)  # Complete_Model_Code_3.m initial state
_X_US_TO_SI = np.array([U.FT_TO_M, U.FT_TO_M, U.PSI_TO_PA, U.BTU_LB_TO_J_KG] + [1.0 / 1.8] * 6)
_L_2016 = 73.0  # ft

SG_MATLAB_2016 = SteamGeneratorParams(
    L=_L_2016 * U.FT_TO_M,
    d_i=0.555 * 0.0254,
    D_mode="matlab_ind",
    freeze_ho=True,
    gamma_const=0.8586,
    cp_P=None,
    p_P=1800.0 * U.PSI_TO_PA,
    m_S0=157.143 * U.LB_TO_KG,
    T_Si0=U.F_to_C(300.0),  # h(450.1275 psia, 300 F) = 270.4637 Btu/lb = code's hi 270.4635
    T_Pi0=U.F_to_C(555.1706),
    m_P0=1561.5 * U.LB_TO_KG,
    p_S0=450.1275 * U.PSI_TO_PA,
    T_So0=U.F_to_C(487.0),
    L1_0=9.4989 * U.FT_TO_M,
    L2_0=58.0033 * U.FT_TO_M,
    x0_override=tuple(
        float(v)
        for v in [_X0_2016_US[k] * _X_US_TO_SI[k] for k in range(4)]
        + [U.F_to_C(_X0_2016_US[k]) for k in range(4, 10)]
    ),
)

SG_DISSERTATION_B1 = SteamGeneratorParams()

# --------------------------------------------------------------------------- DCA-2020 preset
# Step 5a (docs/proposals/step5-presets.md Q6-Q7). Geometry: FSAR Rev. 5 Table 5.4-2 (survey
# App. B): 1,380 tubes, OD 0.625 in, wall 0.050 in, area 17,928 ft2 -> L = 24.2 m; the wall
# conduction term uses the true OD (the 2016 d_wall_o was New.m's d_i + 2 t). Tube pitch,
# metal properties: carried from the dissertation (not public). Design point: Table 10.1-1
# steam 500 psia / 584 F (3.4474 MPa / 306.7 C), feedwater 300 F (148.9 C), primary 310.1 C
# in at 587.0 kg/s (Tables 5.1-1/5.1-2). Steam flow: 160 MW / (h(306.7 C) - h(148.9 C)) =
# 67.56 kg/s, NOT the cited 532,300 lbm/hr = 67.07 kg/s: the model has no heat sink but the
# SG, and the FSAR's own SG duty is 159.1 MW (Table 5.4-1) -- the +0.7 % closes the
# balance at rated power and puts the primary outlet at 258.2 C (FSAR 258.1) by itself
# (STATUS_LOG 2026-08-30).
# Conductances: FITTED 2026-09-02 (step 5d re-fit) by smrsim.calibrate.fit_conductances --
# one multiplier f = 0.908086 on the correlation shape (Eq. 3.41 outside, Eq. 3.42 inside,
# two-phase inside = the 2016 per-tube value x 1380/1012) under the counterflow driving
# force (driving_force="lmtd", D32) AND the inlet-anchored interface cascade
# (interface_interp="cascade", D31) so that the SG steady state at the design point has
# T_So = 306.7 C; SG_DCA2020 applies the fitted multiplier to live correlations. The
# pre-fit shape is SG_DCA2020_UNFITTED (what the fit consumes; the tests re-run it).
# History: step 5a f = 0.708 (the arithmetic-mean closure compensating its missing
# second-law cap in region 3, D32), step 5a2 f = 0.8788 (lmtd, legacy length-weighted
# interfaces), step 5d f = 0.9081 (the legacy interfaces had put the region-2 lump 2.6 K
# above the mean of its own interfaces, D31): the correlations with the carried pitch reach
# the design point within 9 % (D18; reviews 2026-08-30 R2, 2026-09-02 R4).
# Achieved: Q = 160.0 MW, T_Po = 258.24 C, L1/L2/L3 = 2.88/13.62/7.70 m (5a2:
# 2.98/13.28/7.95), superheat 65.0 K.
_IN = U.FT_TO_M / 12.0
# design-point literals (500 psia, 306.7 / 148.9 C, 310.1 C, 587.0 kg/s, 12.755 MPa, 160 MW)
# come from smrsim.design_points.DCA2020 (audit C3, 2026-09-03)
M_S_DCA2020 = DCA2020.P / (
    props.h_pT(DCA2020.p_S, DCA2020.T_So) - props.h_pT(DCA2020.p_S, DCA2020.T_fw)
)
"""Steam flow [kg/s] of the DCA-2020 design point: the 160 MW heat balance (see above)."""
_N_DCA = 1380
SG_DCA2020_UNFITTED = SteamGeneratorParams(
    L=24.2,
    d_o=0.625 * _IN,
    d_i=(0.625 - 2 * 0.050) * _IN,
    d_wall_o=0.625 * _IN,
    N=_N_DCA,
    UA_i=(0.0, SteamGeneratorParams.UA_i[1] * _N_DCA / SteamGeneratorParams.N, 0.0),
    htc="correlation",
    cp_P_mode="enthalpy",
    driving_force="lmtd",
    interface_interp="cascade",
    p_P=DCA2020.p_P,
    C_L=M_S_DCA2020 / DCA2020.p_S,
    m_S0=M_S_DCA2020,
    T_Si0=DCA2020.T_fw,
    T_Pi0=DCA2020.T_hot,
    m_P0=DCA2020.m_P,
    p_S0=DCA2020.p_S,
    T_So0=DCA2020.T_So,
    L1_0=3.23,
    L2_0=15.78,
)
# Step-6 gate Q7 (2026-09-03): the shipping preset runs the CORRELATION branch at the fitted
# f, so the conductances fall with the flows at part load (the frozen fit had put the US460
# 50 % program row inside the DWO boundary, H1). The 100 % point is unchanged by
# construction (the frozen literals below ARE f x the correlation at that point).
F_DCA2020 = 0.9080862348054397
"""Fitted conductance multiplier of the DCA-2020 SG (step 5d re-fit; calibrate.fit_conductances)."""
SG_DCA2020 = SG_DCA2020_UNFITTED.with_(htc_scale=(F_DCA2020, F_DCA2020))
# the frozen-conductance form of the same fit: the legacy switch value (htc="constant"),
# what shipped from step 5d to the step-6 gate; part-load rows and transients differ
SG_DCA2020_FROZEN = SG_DCA2020_UNFITTED.with_(
    htc="constant",
    UA_i=(210086.52104321265, 247000.93616879094, 90847.77309311889),
    UA_o=(826516.7820869235, 857370.3617361493, 878639.2351952046),
)

# --------------------------------------------------------------------------- US460 preset
# Step 5b (docs/proposals/step5-presets.md Sec. 5.5, Q8 = (a)). Geometry IDENTICAL to the
# DCA and primary-sourced for US460 itself (survey App. C: FSAR Rev. 2 Table 5.4-2, 1,380
# tubes, OD 0.625 in, wall 0.050 in, 17,928 ft2). Design point: Ch. 10 Table 10.1-2 stream
# table -- steam 475.0 psia / 542.2 F (3.2750 MPa / 283.44 C; Ch. 5 BOL prints 536 F =
# 280.0 C, a 3.4 K spread recorded per Q8), feedwater 250 F (121.11 C), primary 314.89 C in
# at 726.8 kg/s (Rev. 2 Tables 5.1-1/5.1-2). Steam flow: 250 MW / dh = 102.85 kg/s vs the
# cited 814,046 lb/h = 102.57 (+0.28 %): the model has no heat sink but the SG (the DCA
# convention; the FSAR's own SG duty is 249.6 MW).
# Conductances: FITTED 2026-09-02 (step 5d re-fit) by smrsim.calibrate.fit_conductances --
# one multiplier f = 0.963919 on the same correlation shape as the DCA under
# driving_force="lmtd" + interface_interp="cascade"; f_US460 / f_DCA = 1.061: the shape
# carries across the two designs within 6 %, the falsifiable 5b consistency check of
# proposal Sec. 5.4 (it read 0.990 under the legacy interfaces, whose region-2 bias is
# larger at this point and cancelled between the two fits -- step 5d proposal Sec. 5d.6;
# STATUS_LOG 2026-09-01 / 2026-09-02). Under the RELAP5-tested closure the correlations
# need only 4 % (US460) / 9 % (DCA) of scaling.
# Achieved: Q = 250.0 MW, T_Po = 248.93 C (cited 249.56, residual -0.62 K, reported not
# fitted), L1/L2/L3 = 3.83/17.92/2.45 m (5b: 4.25/17.24/2.71), superheat 44.7 K (the
# Q5-4 margin).
# design-point literals (475 psia, 542.2 / 250 F, 598.8 F, 726.8 kg/s, 2,000 psia, 250 MW)
# come from smrsim.design_points.US460 (audit C3, 2026-09-03)
M_S_US460 = US460.P / (props.h_pT(US460.p_S, US460.T_So) - props.h_pT(US460.p_S, US460.T_fw))
"""Steam flow [kg/s] of the US460 design point: the 250 MW heat balance (see above)."""
SG_US460_UNFITTED = SG_DCA2020_UNFITTED.with_(
    p_P=US460.p_P,
    C_L=M_S_US460 / US460.p_S,
    m_S0=M_S_US460,
    T_Si0=US460.T_fw,
    T_Pi0=US460.T_hot,
    m_P0=US460.m_P,
    p_S0=US460.p_S,
    T_So0=US460.T_So,
    L1_0=4.25,
    L2_0=17.24,
)
F_US460 = 0.9639188144398966
"""Fitted conductance multiplier of the US460 SG (step 5d re-fit; F_US460 / F_DCA2020 = 1.061)."""
SG_US460 = SG_US460_UNFITTED.with_(htc_scale=(F_US460, F_US460))  # step-6 gate Q7, as the DCA
SG_US460_FROZEN = SG_US460_UNFITTED.with_(
    htc="constant",
    UA_i=(287761.43446392025, 262187.4888439167, 133405.07822887046),
    UA_o=(940407.3998882835, 979494.6299582052, 1006012.1811522722),
)


# --------------------------------------------------------------------------- closures
def mean_void_fraction(rho_f: float, rho_g: float, slip_exponent: float = 1.0 / 3.0) -> float:
    """Jensen & Tummescheit mean void fraction for a linear quality profile (Eq. 3.43).

    gamma = 1/(1-m) + m ln(m)/(1-m)^2 with m = (rho_g/rho_f) * S, slip S = (rho_f/rho_g)^n.
    n = 1/3 (Zivi) reproduces the 2016 code's constant 0.8586 at 450 psia.
    """
    mu = rho_g / rho_f
    m = mu ** (1.0 - slip_exponent)
    return 1.0 / (1.0 - m) + m * math.log(m) / (1.0 - m) ** 2


def htc_tube_bank(
    m_dot: float,
    rho: float,
    mu: float,
    k: float,
    cp: float,
    d_o: float,
    St: float,
    Sl: float,
    N: int,
) -> float:
    """Primary-side HTC [W/m^2/K], Eq. 3.41 as implemented in New.m: Nu = 0.021 Re^0.84 Pr^0.36
    with Re on the maximum inter-tube velocity v_max = St/(St - d_o) * v."""
    A_pc = St * Sl - math.pi * d_o**2 / 4.0
    v = (m_dot / N) / (rho * A_pc)
    v_max = St / (St - d_o) * v
    Re = d_o * v_max * rho / mu
    Pr = cp * mu / k
    return 0.021 * Re**0.84 * Pr**0.36 * k / d_o


def htc_tube_inside(
    m_dot: float, rho: float, mu: float, k: float, cp: float, d_i: float, N: int
) -> float:
    """Secondary single-phase HTC [W/m^2/K], Eq. 3.42 as implemented in New.m
    (Dittus-Boelter, Nu = 0.023 Re^0.8 Pr^0.4; the coil factor (d/d_C)^0.1 is not applied)."""
    A_st = math.pi * d_i**2 / 4.0
    v = (m_dot / N) / (rho * A_st)
    Re = d_i * v * rho / mu
    Pr = cp * mu / k
    return 0.023 * Re**0.8 * Pr**0.4 * k / d_i


def ua_effective(H: float, d: float, k_M: float, d_o: float, d_i: float, N: int) -> float:
    """Per-length conductance for the whole bundle [W/m/K] with half the wall conduction
    resistance folded in: 1/UA = 1/(N pi d H) + R'_wall/2, R'_wall = ln(d_o/d_i)/(2 pi k_M N).
    d is the diameter the film coefficient H refers to; d_o, d_i are the wall diameters."""
    R_wall = math.log(d_o / d_i) / (2.0 * math.pi * k_M * N)
    return 1.0 / (1.0 / (N * math.pi * d * H) + 0.5 * R_wall)


# --------------------------------------------------------------------------- model
def _lmtd(dT_a: float, dT_b: float) -> float:
    """Counterflow log-mean of the two terminal temperature differences [K].

    Safeguarded: equal or near-equal ends use the arithmetic limit; a non-positive end
    (a crossed profile, which the steady-state root iteration may step through) returns
    the smaller terminal difference. That is the continuous limit (the true LMTD -> 0 as
    one end pinches) and it keeps the continuation duty <= 0 on a crossed profile, so no
    spurious equilibrium exists there -- the arithmetic-mean fallback the proposal
    sketched re-opens the second-law hole at large f (STATUS_LOG 2026-08-30, step 5a2)."""
    if dT_a <= 0.0 or dT_b <= 0.0:
        return min(dT_a, dT_b)
    r = dT_a / dT_b
    if abs(r - 1.0) < 1e-9:
        return 0.5 * (dT_a + dT_b)
    return (dT_a - dT_b) / math.log(r)


class SteamGenerator:
    """Three-region moving-boundary helical-coil SG, 10 states, D(x,u) dx/dt = f(x,u)."""

    nx, nu = 10, 5
    state_names = ("L1", "L2", "p_S", "h_o", "T_M1", "T_M2", "T_M3", "T_P1", "T_P2", "T_P3")
    input_names = ("m_Si", "m_So", "T_Si", "T_Pi", "m_P")

    def __init__(self, p: SteamGeneratorParams = SG_DISSERTATION_B1):
        self.p = p
        self._Dinv0 = None
        self._hi_cache = (None, None)

    # ---- properties -------------------------------------------------------------------
    def _sat(self, p_S):
        dp = self.p.fd_dp
        vf, hf = props.sat_liquid(p_S)
        vg, hg = props.sat_vapor(p_S)
        vfp, hfp = props.sat_liquid(p_S + dp)
        vfm, hfm = props.sat_liquid(p_S - dp)
        vgp, hgp = props.sat_vapor(p_S + dp)
        vgm, hgm = props.sat_vapor(p_S - dp)
        s = SimpleNamespace(
            hf=hf,
            hg=hg,
            rhof=1.0 / vf,
            rhog=1.0 / vg,
            Tsat=props.T_sat(p_S) - 273.15,
            dhf=(hfp - hfm) / (2 * dp),
            dhg=(hgp - hgm) / (2 * dp),
            drhof=(1.0 / vfp - 1.0 / vfm) / (2 * dp),
            drhog=(1.0 / vgp - 1.0 / vgm) / (2 * dp),
        )
        return s

    def _single(self, p_S, h):
        dp, dh = self.p.fd_dp, self.p.fd_dh
        T = props.T_ph(p_S, h) - 273.15
        rho = props.rho_ph(p_S, h)
        drho_dp = (props.rho_ph(p_S + dp, h) - props.rho_ph(p_S - dp, h)) / (2 * dp)
        drho_dh = (props.rho_ph(p_S, h + dh) - props.rho_ph(p_S, h - dh)) / (2 * dh)
        return T, rho, drho_dp, drho_dh

    def _h_i(self, p_S, T_Si):
        if self.p.D_mode == "matlab_ind":
            p_S = self.p.p_S0
            if self._hi_cache[0] == T_Si:
                return self._hi_cache[1]
            h = props.h_pT(p_S, T_Si)
            self._hi_cache = (T_Si, h)
            return h
        return props.h_pT(p_S, T_Si)

    def void_fraction(self, rhof: float, rhog: float) -> float:
        if self.p.gamma_const is not None:
            return self.p.gamma_const
        return mean_void_fraction(rhof, rhog, self.p.void_slip_exponent)

    def _rho_cp_P(self, T, k, p_P):
        cp = self.p.cp_P[k] if self.p.cp_P is not None else props.cp_pT(p_P, T)
        return props.rho_pT(p_P, T) * cp, cp

    def check_domain(self, x: ArrayLike) -> None:
        """Raise SGDomainError unless L1, L2 and L3 = L - L1 - L2 are all >= L_min."""
        P = self.p
        L1, L2 = float(x[0]), float(x[1])
        L3 = P.L - L1 - L2
        for name, Lk in (("L1 (subcooled)", L1), ("L2 (two-phase)", L2), ("L3 (superheated)", L3)):
            if not Lk >= P.L_min:  # also catches NaN
                raise SGDomainError(
                    f"region {name} length {Lk:.4g} m < L_min = {P.L_min:.4g} m "
                    f"(L1 = {L1:.4g}, L2 = {L2:.4g}, L = {P.L:.4g} m): the three-region model "
                    "is not defined here (step4-plant.md Q9)"
                )

    def evaluate(
        self, x: ArrayLike, u: ArrayLike, check: bool = True, p_P: float | None = None
    ) -> SimpleNamespace:
        """All algebraic quantities at (x, u) -- shared by mass_matrix and forcing.

        check=False skips the L_min domain check: used by steady_state's root iteration, which
        may step through L3 < 0 on its way to a valid solution (the check is applied to the
        converged state instead). p_P: the primary pressure of the primary-side property
        evaluations (rho, cp, mu, k of the three primary lumps); None = the preset's nominal
        `p_P`. The plant passes the pressurizer pressure (D44, step 5f)."""
        if check:
            self.check_domain(x)
        P = self.p
        p_P = P.p_P if p_P is None else p_P
        L1, L2, p_S, h_o, T_M1, T_M2, T_M3, T_P1, T_P2, T_P3 = x
        m_Si, m_So, T_Si, T_Pi, m_P = u
        L3 = P.L - L1 - L2
        s = self._sat(p_S)
        h_i = self._h_i(p_S, T_Si)
        if P.D_mode == "matlab_ind":
            dhi_dp = 0.0  # h_i is frozen at p_S0 on the 2016 code path
        else:
            # D45 (step 5f, Q5): h_i = h(p_S, T_Si) moves with the steam pressure at fixed
            # feedwater temperature; its dT_Si/dt part stays dropped (the 2016 approximation)
            dpi = P.fd_dp
            dhi_dp = (props.h_pT(p_S + dpi, T_Si) - props.h_pT(p_S - dpi, T_Si)) / (2 * dpi)
        h1 = 0.5 * (h_i + s.hf)
        h3 = 0.5 * (s.hg + h_o)
        T_S1, rho1, drho1_dp, drho1_dh = self._single(p_S, h1)
        T_S3, rho3, drho3_dp, drho3_dh = self._single(p_S, h3)
        gamma = self.void_fraction(s.rhof, s.rhog)
        dgamma_dp = 0.0
        if P.void_dp_term and P.gamma_const is None:
            dp = P.fd_dp
            sp, sm = self._sat(p_S + dp), self._sat(p_S - dp)
            dgamma_dp = (
                self.void_fraction(sp.rhof, sp.rhog) - self.void_fraction(sm.rhof, sm.rhog)
            ) / (2 * dp)
        # primary interface temperatures (convective terms, "lmtd" driving forces, cp bounds,
        # outputs, profiles): length-weighted (New.m) or the inlet-anchored cascade (5d, D31)
        if P.interface_interp == "length_weighted":
            T_P12 = (L2 * T_P1 + L1 * T_P2) / (L1 + L2)
            T_P23 = (L3 * T_P2 + L2 * T_P3) / (L2 + L3)
        elif P.interface_interp == "cascade":
            T_P23 = 2.0 * T_P3 - T_Pi
            T_P12 = 2.0 * T_P2 - T_P23
        else:
            raise ValueError(f"unknown interface_interp {P.interface_interp!r}")
        T_Po = 2.0 * T_P1 - T_P12
        rc = [self._rho_cp_P(T, k, p_P) for k, T in enumerate((T_P1, T_P2, T_P3))]
        cp_conv = [r[1] for r in rc]
        if P.cp_P_mode == "enthalpy":
            bounds = ((T_P12, T_Po), (T_P23, T_P12), (T_Pi, T_P23))
            cp_conv = [
                (props.h_pT(p_P, a) - props.h_pT(p_P, b)) / (a - b)
                if abs(a - b) > 1e-6
                else rc[k][1]
                for k, (a, b) in enumerate(bounds)
            ]
        elif P.cp_P_mode != "lump":
            raise ValueError(f"unknown cp_P_mode {P.cp_P_mode!r}")
        UA_i, UA_o = self._conductances(x, u, s, T_S1, T_S3, rho1, rho3, h1, h3, rc, p_P)
        return SimpleNamespace(
            L1=L1,
            L2=L2,
            L3=L3,
            p_S=p_S,
            p_P=p_P,
            h_o=h_o,
            T_M=(T_M1, T_M2, T_M3),
            T_P=(T_P1, T_P2, T_P3),
            m_Si=m_Si,
            m_So=m_So,
            T_Si=T_Si,
            T_Pi=T_Pi,
            m_P=m_P,
            sat=s,
            h_i=h_i,
            h1=h1,
            h3=h3,
            T_S1=T_S1,
            T_S3=T_S3,
            rho1=rho1,
            rho3=rho3,
            # total: h1 = (h_i(p_S, T_Si) + h_f(p_S)) / 2 at fixed T_Si (D45: the h_i chain)
            drho1_dp=drho1_dp + 0.5 * drho1_dh * (s.dhf + dhi_dp),
            drho1_dh=drho1_dh,
            dhi_dp=dhi_dp,
            drho3_dp=drho3_dp + 0.5 * drho3_dh * s.dhg,  # total, h3 tied to hg
            drho3_dh=drho3_dh,
            gamma=gamma,
            dgamma_dp=dgamma_dp,
            T_P12=T_P12,
            T_P23=T_P23,
            T_Po=T_Po,
            rhocp_P=tuple(r[0] for r in rc),
            cp_P=tuple(cp_conv),  # convective (per cp_P_mode)
            cp_P_lump=tuple(r[1] for r in rc),  # capacity
            UA_i=UA_i,
            UA_o=UA_o,
        )

    def _conductances(self, x, u, s, T_S1, T_S3, rho1, rho3, h1, h3, rc, p_P):
        UA_i, UA_o = self._conductances_clean(x, u, s, T_S1, T_S3, rho1, rho3, h1, h3, rc, p_P)
        P = self.p
        if P.fouling == "clean":
            return UA_i, UA_o
        if P.fouling != "eoc":
            raise ValueError(f"unknown fouling {P.fouling!r}")
        r = P.R_foul / (math.pi * P.d_i * P.N)  # [m K / W] per metre of bundle
        return tuple(1.0 / (1.0 / v + r) for v in UA_i), UA_o

    def _conductances_clean(self, x, u, s, T_S1, T_S3, rho1, rho3, h1, h3, rc, p_P):
        P = self.p
        if P.htc == "constant":
            return P.UA_i, P.UA_o
        m_Si, m_So, T_Si, T_Pi, m_P = u
        St, Sl = P.pitch_t * P.d_o, P.pitch_l * P.d_o
        UA_o, UA_i = [], []
        for k, T_Pk in enumerate(x[7:10]):
            rho = props.rho_pT(p_P, T_Pk)
            H = htc_tube_bank(
                m_P,
                rho,
                props.mu_pT(p_P, T_Pk),
                props.k_pT(p_P, T_Pk),
                rc[k][1],
                P.d_o,
                St,
                Sl,
                P.N,
            )
            UA_o.append(ua_effective(H, P.d_o, P.k_M[k], P.d_wall_o, P.d_i, P.N))
        # secondary single-phase regions at their average (p, h) states (region from h, C2)
        for k, (h, rho, m) in enumerate(((h1, rho1, m_Si), (h3, rho3, m_So))):
            kk = 0 if k == 0 else 2
            mu = props.mu_ph(x[2], h)
            kw = props.k_ph(x[2], h)
            cp = props.cp_ph(x[2], h)
            H = htc_tube_inside(m, rho, mu, kw, cp, P.d_i, P.N)
            UA_i.append(ua_effective(H, P.d_i, P.k_M[kk], P.d_wall_o, P.d_i, P.N))
        f_i, f_o = P.htc_scale
        return (
            (f_i * UA_i[0], f_i * P.UA_i[1], f_i * UA_i[1]),
            tuple(f_o * v for v in UA_o),
        )

    # ---- D and f ------------------------------------------------------------------------
    def mass_matrix(
        self, x: ArrayLike, u: ArrayLike, q: SimpleNamespace | None = None
    ) -> NDArray[np.float64]:
        """D(x,u) of Eq. 3.45 (Table 3.2), SI, whole bundle."""
        P = self.p
        q = self.evaluate(x, u) if q is None else q
        s = q.sat
        A_S = P.A_S
        L1, L2, L3, g = q.L1, q.L2, q.L3, q.gamma
        D = np.zeros((10, 10))
        # row 1: subcooled energy (m_S12 eliminated)
        D[0, 0] = A_S * q.rho1 * (q.h1 - s.hf)
        D[0, 2] = A_S * L1 * (0.5 * q.rho1 * (s.dhf + q.dhi_dp) + (q.h1 - s.hf) * q.drho1_dp - 1.0)
        # row 2: two-phase energy (both interface flows eliminated)
        d_rhofhf = s.drhof * s.hf + s.rhof * s.dhf
        d_rhoghg = s.drhog * s.hg + s.rhog * s.dhg
        D[1, 0] = A_S * (q.rho1 * s.hf - q.rho3 * s.hg)
        D[1, 1] = A_S * ((1 - g) * (s.rhof * s.hf - s.rhog * s.hg) + s.hg * (s.rhog - q.rho3))
        D[1, 2] = A_S * (
            L1 * s.hf * q.drho1_dp
            + L2
            * (
                g * d_rhoghg
                + (1 - g) * d_rhofhf
                - 1.0
                + q.dgamma_dp * (s.rhog * s.hg - s.rhof * s.hf)
            )
            + L3 * s.hg * q.drho3_dp
        )
        D[1, 3] = A_S * L3 * s.hg * 0.5 * q.drho3_dh
        # row 3: superheated energy
        D[2, 0] = D[2, 1] = A_S * q.rho3 * (s.hg - q.h3)
        D[2, 2] = A_S * L3 * (q.drho3_dp * (q.h3 - s.hg) + 0.5 * q.rho3 * s.dhg - 1.0)
        D[2, 3] = A_S * L3 * (0.5 * q.drho3_dh * (q.h3 - s.hg) + 0.5 * q.rho3)
        # row 4: total secondary mass
        D[3, 0] = A_S * (q.rho1 - q.rho3)
        D[3, 1] = A_S * ((1 - g) * (s.rhof - s.rhog) + (s.rhog - q.rho3))
        D[3, 2] = A_S * (
            L1 * q.drho1_dp
            + L2 * (g * s.drhog + (1 - g) * s.drhof + q.dgamma_dp * (s.rhog - s.rhof))
            + L3 * q.drho3_dp
        )
        D[3, 3] = A_S * L3 * 0.5 * q.drho3_dh
        # rows 5-7: tube metal; rows 8-10: primary
        T_M, T_P = q.T_M, q.T_P
        CM = [P.A_M * P.rho_M * c for c in P.c_M]
        CP = [P.A_P * rc for rc in q.rhocp_P]
        Ls = (L1, L2, L3)
        for k in range(3):
            D[4 + k, 4 + k] = CM[k] * Ls[k]
            D[7 + k, 7 + k] = CP[k] * Ls[k]
        if P.interface_T == "table32":
            D[4, 0] = CM[0] * (T_M[0] - T_M[1])
            D[6, 0] = D[6, 1] = CM[2] * (T_M[1] - T_M[2])
            D[7, 0] = CP[0] * (T_P[0] - T_P[1])
            D[9, 0] = D[9, 1] = CP[2] * (T_P[1] - T_P[2])
        elif P.interface_T == "weighted":
            for r0, T, C in ((4, T_M, CM), (7, T_P, CP)):
                T12 = (L2 * T[0] + L1 * T[1]) / (L1 + L2)
                T23 = (L3 * T[1] + L2 * T[2]) / (L2 + L3)
                D[r0, 0] = C[0] * (T[0] - T12)
                D[r0 + 1, 0] = C[1] * (T12 - T23)
                D[r0 + 1, 1] = C[1] * (T[1] - T23)
                D[r0 + 2, 0] = D[r0 + 2, 1] = C[2] * (T23 - T[2])
        else:
            raise ValueError(f"unknown interface_T {P.interface_T!r}")
        return D

    def _heat_flows(self, q: SimpleNamespace) -> tuple[list[float], list[float]]:
        """Per-region heat flows (Q_i metal -> secondary, Q_o primary -> metal) [W] per the
        driving_force switch (step 5a2, docs/proposals/step5a2-sg-driving-force.md).

        "arith" (Table 3.2 default): each film exchanges on the difference of the lump
        averages. "lmtd": regions 1 and 3 exchange the counterflow stream-to-stream duty
        Q_k = U_k L_k LMTD_k with 1/U_k = 1/UA_i,k + 1/UA_o,k, split about the metal
        anchor T_M*_k (the resistance-weighted mean of the two stream averages):
        Q_o = Q + UA_o L (T_M* - T_M), Q_i = Q - UA_i L (T_M* - T_M), so that at steady
        state T_M = T_M* and Q_o = Q_i = Q -- the closure reduces to the counterflow
        eps-NTU relation, restoring the second-law cap the arithmetic form lacks (D32);
        region 2 (isothermal secondary) keeps the arithmetic form (gate Q1)."""
        s = q.sat
        L = (q.L1, q.L2, q.L3)
        T_S = (q.T_S1, s.Tsat, q.T_S3)
        q_i = [q.UA_i[k] * L[k] * (q.T_M[k] - T_S[k]) for k in range(3)]  # metal -> secondary [W]
        q_o = [q.UA_o[k] * L[k] * (q.T_P[k] - q.T_M[k]) for k in range(3)]  # primary -> metal [W]
        if self.p.driving_force == "arith":
            return q_i, q_o
        if self.p.driving_force != "lmtd":
            raise ValueError(f"unknown driving_force {self.p.driving_force!r}")
        T_So = props.T_ph(q.p_S, q.h_o) - 273.15
        for k, T_p_in, T_p_out, T_s_in, T_s_out in (
            (0, q.T_P12, q.T_Po, q.T_Si, s.Tsat),
            (2, q.T_Pi, q.T_P23, s.Tsat, T_So),
        ):
            U = 1.0 / (1.0 / q.UA_i[k] + 1.0 / q.UA_o[k])
            Q = U * L[k] * _lmtd(T_p_in - T_s_out, T_p_out - T_s_in)
            T_M_star = (q.UA_i[k] * T_S[k] + q.UA_o[k] * q.T_P[k]) / (q.UA_i[k] + q.UA_o[k])
            d = T_M_star - q.T_M[k]
            q_o[k] = Q + q.UA_o[k] * L[k] * d
            q_i[k] = Q - q.UA_i[k] * L[k] * d
        return q_i, q_o

    def forcing(
        self, x: ArrayLike, u: ArrayLike, q: SimpleNamespace | None = None
    ) -> NDArray[np.float64]:
        """f(x,u) of Eq. 3.45, SI, whole bundle."""
        q = self.evaluate(x, u) if q is None else q
        s = q.sat
        q_i, q_o = self._heat_flows(q)
        f = np.empty(10)
        f[0] = q.m_Si * (q.h_i - s.hf) + q_i[0]
        f[1] = q.m_Si * s.hf - q.m_So * s.hg + q_i[1]
        f[2] = q.m_So * (s.hg - q.h_o) + q_i[2]
        f[3] = q.m_Si - q.m_So
        for k in range(3):
            f[4 + k] = q_o[k] - q_i[k]
        f[7] = q.m_P * q.cp_P[0] * (q.T_P12 - q.T_Po) - q_o[0]
        f[8] = q.m_P * q.cp_P[1] * (q.T_P23 - q.T_P12) - q_o[1]
        f[9] = q.m_P * q.cp_P[2] * (q.T_Pi - q.T_P23) - q_o[2]
        return f

    # ---- 2016 code path -----------------------------------------------------------------
    def _rhs_matlab2016(self, x, u):
        """Steam_Generator_4.m right-hand side, verbatim (US units inside), SI in/out."""
        L1, L2, pS, ho = (x[k] / _X_US_TO_SI[k] for k in range(4))
        Tm1, Tm2, Tm3, Tp1, Tp2, Tp3 = (U.C_to_F(v) for v in x[4:10])
        m_Si, m_So, T_Si, T_Pi, m_P = u
        msi, mso, mpi = m_Si / U.LB_TO_KG, m_So / U.LB_TO_KG, m_P / U.LB_TO_KG
        Tpi = U.C_to_F(T_Pi)
        hi = self._h_i(pS, T_Si) / U.BTU_LB_TO_J_KG
        L = self.p.L / U.FT_TO_M  # ft; the 2016 preset has L = 73 ft exactly
        L3 = L - L1 - L2
        hf = 0.2535 * pS + 323.23
        hg = -0.004 * pS + 1207.0
        Ts1 = 195.7 + 0.117887 * pS + 0.4784 * hi
        Tsat = 0.2241 * pS + 355.48
        Ts3 = -542.9 + 0.21452 * pS + 0.746 * ho
        R = np.empty(10)
        R[0] = msi * (hi - hf) + 32.1951 * L1 * (Tm1 - Ts1)
        R[1] = msi * hf - mso * hg + 32.014 * L2 * (Tm2 - Tsat)
        R[2] = mso * (hg - ho) + 16.784 * L3 * (Tm3 - Ts3)
        R[3] = msi - mso
        R[4] = 5.57978 * (Tp1 - Tm1) - 1.14 * (Tm1 - Ts1)
        R[5] = 5.711 * (Tp2 - Tm2) - 1.1143 * (Tm2 - Tsat)
        R[6] = 5.796 * (Tp3 - Tm3) - 0.5793 * (Tm3 - Ts3)
        R[7] = 3.96e-4 * mpi * (2 * (Tp1 * L2 + Tp2 * L1) / (L1 + L2) - 2 * Tp1) - 0.055 * L1 * (
            Tp1 - Tm1
        )
        R[8] = 6.89e-5 * mpi * (
            -Tp1 * L2 / (L1 + L2)
            + Tp2 * ((L - L1 - L2) / (L - L1) - L1 / (L1 + L2))
            + Tp3 * L2 / (L - L1)
        ) - 9.261e-3 * L2 * (Tp2 - Tm2)
        R[9] = 7.49e-4 * mpi * (
            Tpi - (Tp2 * (L - L1 - L2) + Tp3 * L2) / (L - L1)
        ) - 0.09861 * L3 * (Tp3 - Tm3)
        dx = _X_US_TO_SI * (_IND_2016 @ R)
        return dx

    # ---- ODE right-hand side --------------------------------------------------------------
    def freeze_D(self, x: ArrayLike, u: ArrayLike) -> None:
        """Evaluate D once at (x, u) and keep its inverse (D_mode='frozen')."""
        self._Dinv0 = np.linalg.inv(self.mass_matrix(x, u))

    def rhs(
        self,
        t: float,
        x: ArrayLike,
        u: ArrayLike,
        q: SimpleNamespace | None = None,
        p_P: float | None = None,
    ) -> NDArray[np.float64]:
        """dx/dt at (x, u). `q` = a previous `evaluate(x, u)` to reuse (the plant does);
        `p_P` = the primary pressure for a fresh evaluate (None = the preset's, D44)."""
        P = self.p
        self.check_domain(x)
        if P.D_mode == "matlab_ind":
            dx = self._rhs_matlab2016(x, u)
        else:
            q = self.evaluate(x, u, p_P=p_P) if q is None else q
            f = self.forcing(x, u, q)
            if P.D_mode == "frozen":
                if self._Dinv0 is None:
                    raise RuntimeError("D_mode='frozen': call freeze_D(x0, u0) first")
                dx = self._Dinv0 @ f
            elif P.D_mode == "live":
                dx = np.linalg.solve(self.mass_matrix(x, u, q), f)
            else:
                raise ValueError(f"unknown D_mode {P.D_mode!r}")
        if P.freeze_ho:
            dx[3] = 0.0
        return dx

    # ---- outputs ------------------------------------------------------------------------
    def outputs(self, x: ArrayLike, u: ArrayLike, p_P: float | None = None) -> dict[str, Any]:
        """Derived quantities: T_Po, T_So, region heat flows, secondary inventory. `p_P` as
        in `evaluate` (the plant passes the pressurizer pressure, D44)."""
        q = self.evaluate(x, u, p_P=p_P)
        s = q.sat
        T_So = props.T_ph(q.p_S, q.h_o) - 273.15
        Q = self._heat_flows(q)[1]  # primary -> metal per region (= the duty at steady state)
        rho2 = (1 - q.gamma) * s.rhof + q.gamma * s.rhog
        inventory = self.p.A_S * (q.rho1 * q.L1 + rho2 * q.L2 + q.rho3 * q.L3)
        return dict(
            T_Po=q.T_Po,
            T_So=T_So,
            T_S1=q.T_S1,
            T_S3=q.T_S3,
            Tsat=s.Tsat,
            L3=q.L3,
            Q=tuple(Q),
            Q_total=sum(Q),
            m_S_inventory=inventory,
            gamma=q.gamma,
            h_i=q.h_i,
            UA_i=q.UA_i,
            UA_o=q.UA_o,
            T_P12=q.T_P12,
            T_P23=q.T_P23,
        )

    def temperature_profile(
        self, x: ArrayLike, u: ArrayLike, mode: str = "lump"
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Axial profile arrays: positions and (primary, metal, secondary) temperatures at
        [0, L1/2, L1, L1+L2, L1+L2+L3/2, L].

        mode="lump" (default): as plotted in New.m / Fig. 4.13 -- through the lump states,
        metal endpoints linearly extrapolated. At long L3 the region-3 primary lump T_P3
        exceeds T_Pi and the extrapolated metal endpoint exceeds both fluids: those
        segments are the D31 interpolation artifact, not model heat flows.
        mode="terminal" (plot-only, step 5a2): reconstruction from the enthalpy-consistent
        terminal temperatures (T_Po, T_P12, T_P23, T_Pi; exact at steady state), with the
        metal drawn at the local film-resistance-weighted point between the two streams,
        (UA_i T_s + UA_o T_p) / (UA_i + UA_o) per region (region-averaged at the two
        interfaces). No lump state is used, so the D31 artifact is absent; intended for
        steady-state figures. Under interface_interp="cascade" (step 5d) the primary
        polylines of the two modes coincide at steady state (D31 closed)."""
        q = self.evaluate(x, u)
        L1, L2, L3 = q.L1, q.L2, q.L3
        z = np.array([0.0, L1 / 2, L1, L1 + L2, L1 + L2 + L3 / 2, self.p.L])
        T_So = props.T_ph(q.p_S, q.h_o) - 273.15
        Tsat = q.sat.Tsat
        T_s = np.array([u[2], q.T_S1, Tsat, Tsat, q.T_S3, T_So])
        if mode == "lump":
            T_M = q.T_M
            T_M12 = (L2 * T_M[0] + L1 * T_M[1]) / (L1 + L2)
            T_M23 = (L3 * T_M[1] + L2 * T_M[2]) / (L2 + L3)
            T_p = np.array([q.T_Po, q.T_P[0], q.T_P12, q.T_P23, q.T_P[2], q.T_Pi])
            T_m = np.array([2 * T_M[0] - T_M12, T_M[0], T_M12, T_M23, T_M[2], 2 * T_M[2] - T_M23])
        elif mode == "terminal":
            T_p = np.array(
                [
                    q.T_Po,
                    0.5 * (q.T_Po + q.T_P12),
                    q.T_P12,
                    q.T_P23,
                    0.5 * (q.T_P23 + q.T_Pi),
                    q.T_Pi,
                ]
            )

            def w(k: int, T_s_loc: float, T_p_loc: float) -> float:
                return (q.UA_i[k] * T_s_loc + q.UA_o[k] * T_p_loc) / (q.UA_i[k] + q.UA_o[k])

            T_m = np.array(
                [
                    w(0, T_s[0], T_p[0]),
                    w(0, T_s[1], T_p[1]),
                    0.5 * (w(0, Tsat, q.T_P12) + w(1, Tsat, q.T_P12)),
                    0.5 * (w(1, Tsat, q.T_P23) + w(2, Tsat, q.T_P23)),
                    w(2, T_s[4], T_p[4]),
                    w(2, T_So, q.T_Pi),
                ]
            )
        else:
            raise ValueError(f"unknown profile mode {mode!r} (use 'lump' or 'terminal')")
        return z, T_p, T_m, T_s

    # ---- steady state ---------------------------------------------------------------------
    def steady_state(
        self,
        m_S: float | None = None,
        T_Si: float | None = None,
        T_Pi: float | None = None,
        m_P: float | None = None,
        p_S: float | None = None,
        x_guess: ArrayLike | None = None,
        tol: float = 1e-10,
        p_P: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve f(x,u) = 0 for (L1, L2, h_o, T_M1..3, T_P1..3) at given inputs and steam
        pressure (m_Si = m_So = m_S, so f4 = 0 identically). Returns (x0, u0). `p_P` = the
        primary pressure of the primary-side properties (None = the preset's; the plant
        passes its own, D44).

        For the 2016 preset (x0_override set) the literal initial state of the code is
        returned instead (it is not an exact equilibrium of that code)."""
        P = self.p
        m_S = P.m_S0 if m_S is None else m_S
        T_Si = P.T_Si0 if T_Si is None else T_Si
        T_Pi = P.T_Pi0 if T_Pi is None else T_Pi
        m_P = P.m_P0 if m_P is None else m_P
        p_S = P.p_S0 if p_S is None else p_S
        u0 = np.array([m_S, m_S, T_Si, T_Pi, m_P])
        if P.x0_override is not None:
            return np.array(P.x0_override, float), u0
        x_guess = self._initial_guess(u0, p_S) if x_guess is None else np.array(x_guess, float)
        idx = [0, 1, 2, 4, 5, 6, 7, 8, 9]  # residual rows (row 3, mass, is identically 0)
        z_scale = np.array([1.0, 1.0, 1e5, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        Q0 = m_S * 2e6
        f_scale = np.array([Q0, Q0, Q0, Q0 / 10, Q0 / 10, Q0 / 10, Q0, Q0, Q0])

        def resid(zs):
            z = zs * z_scale
            x = np.array([z[0], z[1], p_S, z[2], *z[3:9]])
            q = self.evaluate(x, u0, check=False, p_P=p_P)
            return self.forcing(x, u0, q)[idx] / f_scale

        z0 = x_guess[[0, 1, 3, 4, 5, 6, 7, 8, 9]] / z_scale
        sol = root(resid, z0, method="hybr", tol=tol)
        # acceptance on the scaled residual: 1e-7 x f_scale ~ Q0 = a few W absolute. The
        # LMTD branch (driving_force="lmtd") is stiff near an effectiveness pinch
        # (T_So -> T_Pi; the log flattens) and has a derivative kink at the crossed-profile
        # safeguard: hybr can stall there mid-polish, so restart it from its own last
        # iterate up to twice before giving up (no effect on a first-try convergence,
        # which is every "arith" case; step 5a2, STATUS_LOG 2026-08-30).
        for _ in range(2):
            if sol.success and np.max(np.abs(sol.fun)) <= 1e-7:
                break
            sol = root(resid, sol.x, method="hybr", tol=tol)
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-7:
            raise RuntimeError(
                f"SG steady state did not converge: {sol.message}, "
                f"max|f| = {np.max(np.abs(sol.fun)):.2e}"
            )
        z = sol.x * z_scale
        x0 = np.array([z[0], z[1], p_S, z[2], *z[3:9]])
        self.check_domain(x0)
        return x0, u0

    def _initial_guess(self, u0, p_S):
        """New.m-style marching estimate with the nominal lengths (only a starting point)."""
        P = self.p
        m_S, _, T_Si, T_Pi, m_P = u0
        s = self._sat(p_S)
        h_i = props.h_pT(p_S, T_Si)
        h_o = props.h_pT(p_S, P.T_So0)
        L1, L2 = P.L1_0, P.L2_0
        L3 = P.L - L1 - L2
        Q = [m_S * (s.hf - h_i), m_S * (s.hg - s.hf), m_S * (h_o - s.hg)]
        cp = props.cp_pT(P.p_P, T_Pi)  # first pass at the inlet, then at the mean temperature
        cp = props.cp_pT(P.p_P, T_Pi - 0.5 * sum(Q) / (m_P * cp))
        T_Po = T_Pi - sum(Q) / (m_P * cp)
        T_P12 = T_Po + Q[0] / (m_P * cp)
        T_P23 = T_P12 + Q[1] / (m_P * cp)
        T_P1 = 0.5 * (T_Po + T_P12)
        if P.interface_interp == "cascade":  # lump = mean of its interfaces (step 5d)
            T_P2 = 0.5 * (T_P12 + T_P23)
            T_P3 = 0.5 * (T_P23 + T_Pi)
        else:  # invert the length-weighted relation
            T_P2 = (T_P12 * (L1 + L2) - T_P1 * L2) / L1
            T_P3 = (T_P23 * (L2 + L3) - T_P2 * L3) / L2
        UA_o = P.UA_o
        T_M = [T_P - Q[k] / (UA_o[k] * (L1, L2, L3)[k]) for k, T_P in enumerate((T_P1, T_P2, T_P3))]
        return np.array([L1, L2, p_S, h_o, *T_M, T_P1, T_P2, T_P3])

    # ---- linearisation --------------------------------------------------------------------
    def jacobian(self, x: ArrayLike, u: ArrayLike, rel: float = 1e-6) -> NDArray[np.float64]:
        """Numerical Jacobian d(rhs)/dx at (x, u), central differences with per-state steps.

        With freeze_ho the h_o row and column are identically zero (one zero eigenvalue)."""
        x = np.asarray(x, float)
        J = np.zeros((self.nx, self.nx))
        for j in range(self.nx):
            h = rel * max(abs(x[j]), 1.0)
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            J[:, j] = (self.rhs(0.0, xp, u) - self.rhs(0.0, xm, u)) / (2 * h)
        return J

    # ---- simulation helpers ---------------------------------------------------------------
    @staticmethod
    def _input_fn(u_of_t, feedback):
        if feedback is not None:
            return feedback
        return lambda t, x: u_of_t(t)

    def simulate(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike] | None = None,
        t_end: float = 100.0,
        dt_out: float = 0.05,
        method: str = "BDF",
        rtol: float = 1e-8,
        atol: ArrayLike | None = None,
        feedback: Callable[[float, NDArray[np.float64]], ArrayLike] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Integrate with scipy (BDF by default). Inputs either from `u_of_t(t)` or, for
        closed-loop boundary conditions such as the steam valve, from `feedback(t, x)`."""
        if atol is None:
            atol = np.array([1e-7, 1e-7, 1.0, 1e-2] + [1e-6] * 6)
        uf = self._input_fn(u_of_t, feedback)
        t_eval = output_grid(t_end, dt_out)
        sol = solve_ivp(
            lambda t, x: self.rhs(t, x, uf(t, x)),
            (0.0, t_end),
            x0,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.t, sol.y.T

    def simulate_euler(
        self,
        x0: ArrayLike,
        u_of_t: Callable[[float], ArrayLike] | None = None,
        t_end: float = 100.0,
        dt: float = 0.005,
        feedback: Callable[[float, NDArray[np.float64]], ArrayLike] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Fixed-step forward Euler, matching the 2016 MATLAB scripts (validation only)."""
        uf = self._input_fn(u_of_t, feedback)
        n = int(round(t_end / dt)) + 1
        t = np.arange(n) * dt
        X = np.empty((n, self.nx))
        x = np.array(x0, float)
        for i in range(n):
            X[i] = x
            x = x + dt * self.rhs(t[i], x, uf(t[i], x))
        return t, X


def valve_flow(p_S: float, C_L: float) -> float:
    """Critical-flow steam valve, Eq. 3.44: m_So = C_L p_S [kg/s]."""
    return C_L * p_S


def valve_feedback(
    C_L: float,
    T_Si: float,
    T_Pi: float,
    m_P: float,
    step_at: float | None = None,
    dC_L: float = 0.0,
    dT_Si: float = 0.0,
    dT_Pi: float = 0.0,
    dm_P: float = 0.0,
    feedwater: str = "follow",
    m_Si0: float | None = None,
) -> Callable[[float, ArrayLike], tuple[float, float, float, float, float]]:
    """Input function u(t, x) for the isolated SG with the steam valve closed in
    (m_So = C_L p_S) and optional steps at `step_at`.

    feedwater="follow": perfect feedwater control, m_Si = m_So (dissertation assumption;
    conserves the secondary inventory). feedwater="fixed": m_Si = m_Si0 constant (the
    inventory drains or fills when p_S moves; this is what the Sec. 4.2 figures appear to
    show -- see validation/validate_sg_full.py)."""

    def u(t, x):
        on = step_at is not None and t > step_at - 1e-3
        m = valve_flow(x[2], C_L + dC_L * on)
        m_i = m if feedwater == "follow" else m_Si0
        return (m_i, m, T_Si + dT_Si * on, T_Pi + dT_Pi * on, m_P + dm_P * on)

    return u
