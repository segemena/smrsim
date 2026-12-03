"""Cited design points, operating envelopes and part-load programs of the two NuScale designs
(repo audit C3, 2026-09-03; hand-off H1 / H5 of the FSAR SG note, docs/notes/fsar_sg/).

One record per design holds the printed 100 % point that the presets are built on, the
Table 5.1-2 flow ladder, the reactor-trip envelope of the main-steam side (Ch. 7), the
US460 approach-temperature boundary (Fig. 5.4-16) and the two part-load programs of the
plant's own operating specification (Ch. 15 Table 15.0-6): the steam-pressure program
p_S(P) and the feedwater-temperature program T_fw(P) (DCA [F] from the Fig. 10.1-2 heat
balance, US460 an ESTIMATE [A] from the stream table), plus the single-expansion turbine
efficiency that returns the printed gross output (H-P2). Presets, tests and validation
scripts import these records instead of re-typing the literals (the audit found the six
100 % literals typed in six files); `tests/test_design_points.py` asserts that every preset
literal equals its record.

Provenance codes as in the study notes: [P] printed (table / page cited in `sources`),
[F] read off a figure, [D] derived, [A] assumed. The 2016 dissertation presets have no
record here (their point is Table 4.3 / B.1 of the dissertation and stays in the presets).

Units: SI (W, kg/s, Pa, degC; temperature differences in K; the boundary's abscissa in US
gal/min per steam generator at feedwater conditions, as the FSAR figure prints it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from . import props
from . import units as U

PSI = U.PSI_TO_PA
LBH = U.LB_TO_KG / 3600.0  # lbm/hr -> kg/s
GPM = 6.30902e-5  # US gal/min -> m3/s


def K(dF: float) -> float:
    """Temperature difference degF -> K."""
    return dF / 1.8


# Ch. 5 Table 5.4-2 (DCA p. 5.4-43 / US460 p. 5.4-38) [P]: SG tube fouling resistance,
# 1e-4 hr-ft2-F/BTU on the inner (secondary) surface, EOC -- the same in both designs;
# = 1.761e-5 m2 K/W (FSAR SG note Sec. 2.1 / 4.3; the SG's fouling="eoc" switch, H6)
R_FOUL_INNER = 1e-4 * 3600.0 * U.FT_TO_M**2 / 1.8 / U.BTU_TO_J  # [m2 K/W]


# ------------------------------------------------------------------ envelope and programs
@dataclass(frozen=True)
class ApproachBoundary:
    """US460 FSAR Rev. 2 Fig. 5.4-16 [F]: minimum approach temperature T_hot - T_MS above
    which no density-wave-oscillation time accrues (Region 2), versus feedwater flow per
    steam generator [gpm at feedwater conditions]: flat at dT0 up to q0, then linear to
    dT1 at q1 (held at dT1 beyond q1: the figure ends at full flow, S-9)."""

    dT0: float  # [K]
    q0: float  # [gpm per SG]
    dT1: float  # [K]
    q1: float  # [gpm per SG]

    def min_approach(self, q_gpm: float) -> float:
        """Minimum admissible T_hot - T_So [K] at feedwater flow q_gpm per SG."""
        if q_gpm <= self.q0:
            return self.dT0
        if q_gpm >= self.q1:
            return self.dT1
        return self.dT0 + (self.dT1 - self.dT0) * (q_gpm - self.q0) / (self.q1 - self.q0)


@dataclass(frozen=True)
class OperatingEnvelope:
    """Main-steam-side reactor-trip setpoints (Ch. 7) and the operating rule (Ch. 5) that
    bound the SG at every steady state (the constraint set of the FSAR SG note Sec. 5.1),
    and the RCS-side T-p operating map (Ch. 4 Fig. 4.4-9 / 4.4-2 text labels [F]; FSAR RCS
    note Sec. 2.3 / 3.7, H-R2): the pressurizer-pressure operating band and analytical
    limits (= the MPS reactor-trip analytical limits of Ch. 7 Table 7.1-4 / 7.1-3), the
    Ch. 15 initial-condition bias, the T_avg band, the T_hot ceiling and the subcooled
    margin. Margins are signed in `Plant.constraints`."""

    p_S_trip_high: float  # [Pa] high main-steam pressure reactor trip
    p_S_trip_low: float  # [Pa] low main-steam pressure trip (>= 15 % RTP)
    p_S_trip_lowlow: float  # [Pa] low-low main-steam pressure trip
    superheat_trip_high: float  # [K] high main-steam superheat trip
    superheat_trip_low: float  # [K] low main-steam superheat trip (wet steam)
    T_avg_const_above: float  # [-] power fraction above which T_avg is held constant
    T_avg_min_dwo: float | None  # [degC] DWO rule's T_avg floor (US460 520 F); None: no rule
    n_sg: int  # steam generators per module (the boundary's flow is per SG)
    p_fw: float  # [Pa] feedwater pressure at which the boundary's gpm is evaluated
    approach_boundary: ApproachBoundary | None  # None: the design carries no DWO rule
    # --- RCS side (H-R2) ---
    p_P_op_low: float  # [Pa] low edge of the pressurizer-pressure operating band
    p_P_op_high: float  # [Pa] high edge of the operating band
    p_P_al_low: float  # [Pa] low RCS-pressure analytical limit (MPS trip), above T_hot_lp_switch
    p_P_al_lowlow: float  # [Pa] low-low analytical limit, applies below T_hot_lp_switch
    p_P_al_high: float  # [Pa] high RCS-pressure analytical limit (MPS trip)
    p_P_bias: float  # [Pa] Ch. 15 Table 15.0-6 initial-condition bias (+-70 psia)
    T_hot_al_high: float  # [degC] high T_hot analytical limit
    T_hot_lp_switch: float  # [degC] T_hot where the low-pressure limit switches lowlow -> low
    T_avg_op_low: float  # [degC] low normal T_avg
    T_avg_op_high: float | None  # [degC] high normal T_avg; None: the map labels no such edge
    subcool_margin: float  # [K] subcooled-margin curve of the map (5 F)

    def feedwater_gpm_per_sg(self, m_fw: float, T_fw: float) -> float:
        """Feedwater flow per SG [gpm] at (p_fw, T_fw) from the module's total m_fw [kg/s]."""
        return m_fw / self.n_sg / props.rho_pT(self.p_fw, T_fw) / GPM

    def min_approach(self, m_fw: float, T_fw: float) -> float:
        """Minimum admissible T_hot - T_So [K] at the module's feedwater flow; nan when the
        design carries no approach rule."""
        if self.approach_boundary is None:
            return float("nan")
        return self.approach_boundary.min_approach(self.feedwater_gpm_per_sg(m_fw, T_fw))


@dataclass(frozen=True)
class LinearPressureProgram:
    """Main-steam pressure as a function of the power fraction: linear through (f0, p0) and
    (f1, p1), held below p_cap (None: uncapped). US460: the printed line [P]; DCA-2020: the
    US460 line scaled by the ratio of the 100 % pressures and capped below the 800 psia
    trip [A] (user decision 2026-09-03, H1)."""

    f0: float
    p0: float  # [Pa]
    f1: float
    p1: float  # [Pa]
    p_cap: float | None = None  # [Pa]
    code: str = "P"
    # step-6 gate Q9 (D38, 2026-09-03): the printed line has no basis below f0 (the US460
    # deck runs 182 psia at 5 % where the line would give 920); held at p(f0) below it
    hold_below_f0: bool = False

    def __call__(self, frac: float) -> float:
        if self.hold_below_f0:
            frac = max(frac, self.f0)
        # written from the (f1, p1) end so that the 100 % value is p1 exactly
        p = self.p1 + (self.p0 - self.p1) * (self.f1 - frac) / (self.f1 - self.f0)
        return p if self.p_cap is None else min(p, self.p_cap)


@dataclass(frozen=True)
class StodolaFeedwaterProgram:
    """Feedwater temperature as a function of the power fraction [A]: the last feedwater
    heater's extraction pressure scales with the turbine steam flow (Stodola; ~ power), its
    saturation temperature minus the terminal temperature difference plus the feed-pump
    rise gives T_fw. TTD and pump rise from the US460 Ch. 10 stream table at 100 %
    (257.1 -> 248.9 -> 249.9 F); p_ex3 is the printed 33.8 psia for the US460 and, for the
    DCA-2020, the printed HP-heater extraction pressure and TTD (Fig. 10.1-2: 72.21 psia,
    5.0 F, pump upstream so dT_pump = 0; code "F") (FSAR SG note Sec. 5.2, S-10; user
    decision 2026-09-03, H1; pzr note Sec. 3.6, H-P3)."""

    p_ex3: float  # [Pa] last-heater extraction pressure at 100 %
    TTD: float  # [K] terminal temperature difference
    dT_pump: float  # [K] feed-pump temperature rise
    code: str = "A"
    # load exponent of the extraction pressure, p_ex = p_ex3 frac^n: 1 = Stodola proper
    # (the DCA, no part-load point to fit). US460 (step-6 gate Q10, 2026-09-03): fitted so
    # the printed Ch. 15.9 20 % point (177.7 F) is met exactly with the printed p_ex3 and TTD
    # -- fitting (p_ex3, TTD) instead, as the gate first proposed, gives TTD = -33 F,
    # unphysical: the 20 % point is hotter than a proportional extraction allows
    n: float = 1.0

    def __call__(self, frac: float) -> float:
        return props.T_sat(self.p_ex3 * frac**self.n) - 273.15 - self.TTD + self.dT_pump


@dataclass(frozen=True)
class LadderRow:
    """One row of FSAR Table 5.1-2 (best-estimate primary conditions vs power)."""

    frac: float  # [-] fraction of rated thermal power
    m_P: float  # [kg/s] RCS flow
    T_cold: float  # [degC]
    T_hot: float  # [degC]


# ------------------------------------------------------------------ actuator limits (step 6)
@dataclass(frozen=True)
class ActuatorLimits:
    """The printed / read actuator numbers the step-6 controllers act through (gate Q3 /
    Q16; core note Sec. 9 for the regulating bank, pzr note Sec. 4 for heaters and spray).
    The model's rod actuator is a reactivity rate limit = speed x the differential worth of
    the bank in its 100 %-power window (one BOC number per design, the EOC value the stated
    sensitivity); the worth BUDGET inside the insertion-limit window (core note Sec. 9.3) is
    recorded there, not modelled (Q3 amendment (a) only, user 2026-09-04)."""

    rod_worth_pcm_per_in: float  # [pcm/in] BOC mean over the +-10 % window at 100 % [F]
    rod_worth_eoc_pcm_per_in: float  # [pcm/in] the same at EOC (sensitivity) [F]
    rod_speed_max_in_min: float  # [in/min] design-maximum CRA speed [P]
    rod_speed_normal_in_min: float  # [in/min] expected normal speed [P, secondary]
    rod_step_in: float  # [in] CRDM step [P] (US460) / [A] (DCA)
    rod_travel_steps: int  # [-] steps of travel [P]
    pdil_100_steps: int  # [-] regulating-bank insertion limit at 100 % power [F]
    Q_heater_total: float  # [W] pressurizer heater capacity [P]
    heater_modulating_frac: float  # [-] share of the capacity in the proportional group [A]
    n_heater_groups: int  # [-] heater groups [P]
    m_spray_max: float  # [kg/s] CVCS recirculation bound on the spray [P]

    def rho_rate(self, speed_in_min: float | None = None) -> float:
        """[1/s] absolute reactivity rate at `speed_in_min` (default: the design maximum)."""
        v = self.rod_speed_max_in_min if speed_in_min is None else speed_in_min
        return self.rod_worth_pcm_per_in * 1e-5 * v / 60.0

    @property
    def rho_rate_max(self) -> float:
        """[1/s] at the design-maximum speed (DCA 7.5, US460 6.25 pcm/s)."""
        return self.rho_rate()

    @property
    def rho_rate_normal(self) -> float:
        """[1/s] at the expected normal speed (DCA 3.0, US460 2.5 pcm/s)."""
        return self.rho_rate(self.rod_speed_normal_in_min)


# ------------------------------------------------------------------ the design point record
@dataclass(frozen=True)
class DesignPoint:
    """The printed 100 % point a preset is built on, with the ladder, the envelope and the
    part-load programs. Values are what the PRESETS carry (rounded as the presets round
    them; `sources` says where each comes from and how it was rounded)."""

    name: str
    P: float  # [W] rated thermal power
    p_P: float  # [Pa] pressurizer (RCS) pressure
    m_P: float  # [kg/s] RCS flow, best estimate
    T_hot: float  # [degC]
    T_cold: float  # [degC]
    T_avg: float  # [degC]
    p_S: float  # [Pa] main-steam pressure
    T_So: float  # [degC] main-steam temperature (the SG fit target)
    T_fw: float  # [degC] feedwater temperature
    p_fw: float  # [Pa] feedwater pressure at the SG inlet
    m_S_cited: float  # [kg/s] printed steam flow (the presets carry the rated-power balance)
    Q_SG_cited: float  # [W] printed SG duty
    P_gross: float  # [W] printed gross electrical output
    eta_turb_eff: float  # [-] single-expansion efficiency that returns P_gross (pzr note)
    V_core: float  # [m3] RCS region volumes, Table 5.1-1
    V_riser: float  # [m3]
    V_sg: float  # [m3]
    V_downcomer: float  # [m3]
    V_pzr: float  # [m3]
    ladder: tuple[LadderRow, ...]
    ladder_min: LadderRow  # Table 5.1-2 minimum design flow at 100 % (H-R3)
    ladder_max: LadderRow  # Table 5.1-2 maximum design flow at 100 %
    envelope: OperatingEnvelope
    p_S_program: LinearPressureProgram
    T_fw_program: StodolaFeedwaterProgram
    actuators: ActuatorLimits  # step-6 actuator bounds (gate Q3 / Q16)
    # Step 5g (2026-11-06, docs/proposals/step5g-ua-fc.md Q1 (a) / Q3 (a)): the core
    # volume-average fuel temperature the safety analysis starts from, read at t = 0 of a
    # Ch. 15 figure [F], with that case's initial power and RCS average temperature [P]
    # (its initial-conditions table). `ua_fc` derives the fuel-to-coolant conductance [D].
    T_F_avg_ch15: float  # [degC] volume-average fuel temperature at t = 0 of the figure [F]
    P_ch15: float  # [W] the case's initial power (102 % of rated) [P]
    T_avg_ch15: float  # [degC] the case's initial RCS average temperature [P]
    sources: Mapping[str, str]

    @property
    def superheat(self) -> float:
        """[K] T_So - T_sat(p_S) of the design point [D]."""
        return self.T_So - (props.T_sat(self.p_S) - 273.15)

    def ua_fc(self, f_d: float) -> float:
        """[W/K] the fuel-to-coolant conductance (UA)_FC = f_d P_ch15 / (T_F_avg_ch15 -
        T_avg_ch15) [D]: the model's fuel balance at rest, f_d P = (UA)_FC (T_F - T_C1), with
        T_C1 = T_avg at the design point (step 5g). The analyses bias the initial fuel
        temperature high for heat-up events (review 2026-11-06 R3), so the value is more
        likely a lower bound of the nominal conductance than a central estimate."""
        return f_d * self.P_ch15 / (self.T_F_avg_ch15 - self.T_avg_ch15)

    def ladder_row(self, frac: float) -> LadderRow:
        for row in self.ladder:
            if abs(row.frac - frac) < 1e-9:
                return row
        raise KeyError(f"{self.name}: no Table 5.1-2 row at {frac * 100:.0f} %")


# ------------------------------------------------------------------ DCA-2020 (FSAR Rev. 5)
_TTD_US = K(257.1 - 248.9)  # [K] FWH-3 terminal temperature difference, stream table [P]
_PUMP_US = K(249.9 - 248.9)  # [K] feed-pump rise, stream table [P]
_P_S_DCA = 3.4474e6  # [Pa] 500 psia (Table 10.1-1), as the presets round it
_T_FW_DCA = 148.9  # [degC] 300 F, as the presets round it

DCA2020 = DesignPoint(
    name="DCA-2020 (NuScale DCA FSAR Rev. 5, 2020)",
    P=160e6,
    p_P=12.755e6,
    m_P=587.0,
    T_hot=310.1,
    T_cold=258.1,
    T_avg=284.1,
    p_S=_P_S_DCA,
    T_So=306.7,
    T_fw=_T_FW_DCA,
    p_fw=510.4 * PSI,
    m_S_cited=532300 * LBH,
    Q_SG_cited=159.13e6,
    P_gross=50.462e6,
    eta_turb_eff=0.7779,
    V_core=89.0 * U.FT3_TO_M3,
    V_riser=635.0 * U.FT3_TO_M3,
    V_sg=621.0 * U.FT3_TO_M3,
    V_downcomer=578.0 * U.FT3_TO_M3,
    V_pzr=578.0 * U.FT3_TO_M3,
    ladder=(
        LadderRow(0.15, 280.2, U.F_to_C(528.5), U.F_to_C(558.2)),
        LadderRow(0.50, 443.7, U.F_to_C(512.2), U.F_to_C(574.4)),
        LadderRow(0.75, 521.6, U.F_to_C(503.8), U.F_to_C(582.9)),
        LadderRow(1.00, 587.0, U.F_to_C(496.6), U.F_to_C(590.1)),
    ),
    ladder_min=LadderRow(1.00, 538.5, U.F_to_C(487.4), U.F_to_C(590.1)),
    ladder_max=LadderRow(1.00, 660.5, U.F_to_C(507.8), U.F_to_C(590.0)),
    envelope=OperatingEnvelope(
        p_S_trip_high=800 * PSI,
        p_S_trip_low=300 * PSI,
        p_S_trip_lowlow=20 * PSI,
        superheat_trip_high=K(150.0),
        superheat_trip_low=0.0,
        T_avg_const_above=0.15,
        T_avg_min_dwo=None,
        n_sg=2,
        p_fw=510.4 * PSI,
        approach_boundary=None,
        p_P_op_low=1780 * PSI,
        p_P_op_high=1920 * PSI,
        p_P_al_low=1720 * PSI,
        p_P_al_lowlow=1600 * PSI,
        p_P_al_high=2000 * PSI,
        p_P_bias=70 * PSI,
        T_hot_al_high=U.F_to_C(610.0),
        T_hot_lp_switch=U.F_to_C(600.0),
        T_avg_op_low=U.F_to_C(535.0),
        T_avg_op_high=None,
        subcool_margin=K(5.0),
    ),
    # [A] the US460 line scaled by 500/475, held 35 psia (the Ch. 15 analysis band) below
    # the 800 psia trip: 746 / 623 / 500 psia at 50 / 75 / 100 %; the cap binds below 46 %
    p_S_program=LinearPressureProgram(
        f0=0.20,
        p0=850 * PSI * _P_S_DCA / (475 * PSI),
        f1=1.00,
        p1=_P_S_DCA,
        p_cap=(800 - 35) * PSI,
        code="A",
    ),
    # [F] Fig. 10.1-2: HP-heater extraction 72.21 psia, TTD 5.0 F, the feed pump upstream of
    # the heater (H-P3, 2026-09-03); 96.7 / 124.5 / 138.4 / 148.9 C at 20 / 50 / 75 / 100 %.
    # The H1 estimate [A] (p_sat(300 F + the US460 TTD - pump) = 74.6 psia) was the same
    # curve to 0.2 K over 50-100 % (124.3 / 138.3 C; pzr note Sec. 3.6, F3)
    T_fw_program=StodolaFeedwaterProgram(p_ex3=72.21 * PSI, TTD=K(5.0), dT_pump=0.0, code="F"),
    # core note Sec. 9 (2026-09-04): the slope of Fig. 4.3-20 over the 90 % PDIL -> top-of-
    # worth window (155-200 steps) at BOC / EOC [F]; Table 4.1-3 / Sec. 4.3.1.4 speed [P];
    # step 0.375 in [A] (= the US460's printed step; the DCA Ch. 3 is not on disk, S-14);
    # pzr note Sec. 4: 800 kW in 6 groups, the modulating share 1/3 [A]; spray 45 gpm at
    # T_cold = 2.26 kg/s (Ch. 9 Table 9.3.4-1)
    actuators=ActuatorLimits(
        rod_worth_pcm_per_in=30.0,
        rod_worth_eoc_pcm_per_in=50.0,
        rod_speed_max_in_min=15.0,
        rod_speed_normal_in_min=6.0,
        rod_step_in=0.375,
        rod_travel_steps=224,
        pdil_100_steps=170,
        Q_heater_total=800e3,
        heater_modulating_frac=1.0 / 3.0,
        n_heater_groups=6,
        m_spray_max=2.26,
    ),
    T_F_avg_ch15=U.F_to_C(940.0),
    P_ch15=1.02 * 160e6,
    T_avg_ch15=U.F_to_C(535.0),
    sources=MappingProxyType(
        {
            "T_F_avg_ch15, P_ch15, T_avg_ch15": "Ch. 15 Fig. 15.2-12 p. 15.2-79 (ML20224A504 "
            "p. 299) [F] 'Volume Average Fuel Temperature - Peak RCS Pressure Case (15.2.4 "
            "MSIV Closure)': 940 F at t = 0 (pixel read on a 300-dpi render, band 939-941; "
            "reproduced 940-941 by the review 2026-11-06 R1); Table 15.2-8 p. 15.2-42 [P] "
            "102 % RTP (163.2 MWth), RCS Tave low bias 535 F. ua_fc(0.975) = 707.2 kW/K [D] "
            "(step-5g gate Q1 (a), 2026-11-06). The table lists no fuel-temperature row and "
            "Sec. 15.2's system-bias lines read 'high fuel temperature' for heat-up events "
            "(review R3), so the conductance is more likely a lower bound than a central "
            "estimate (D47)",
            "P, m_P, T_hot, T_cold, T_avg, ladder": "FSAR Rev. 5 Table 5.1-2 p. 5.1-8 [P] "
            "(590.1 / 496.6 / 543.3 F; the presets round the C values to 0.1)",
            "ladder_min, ladder_max": "Table 5.1-2 [P] minimum / maximum design flow at 100 %: "
            "538.5 kg/s (487.4 / 538.7 / 590.1 F), 660.5 kg/s (507.8 / 548.9 / 590.0 F) -- T_hot "
            "held, T_avg moves (RCS note Sec. 2.2, F4; the validation scripts' H-R3 section)",
            "p_P": "Ch. 15 Table 15.0-6 p. 15.0-51 nominal 1,850 psia [P] = 12.755 MPa",
            "p_S, T_So, T_fw, m_S_cited, P_gross": "Ch. 10 Table 10.1-1 p. 10.1-4 [P]: 500 psia "
            "/ 584 F / 300 F / 532,300 lb/h / 50,462 kWe (Table 5.4-1 prints 500.1 psia / "
            "584.4 F / 299.7 F / 532,298 lb/h; S-1: Table 10.3-1's 575 F is not used)",
            "p_fw": "Ch. 10 Fig. 10.1-2 p. 10.1-6 [F] 510.4 psia",
            "Q_SG_cited": "Ch. 5 Table 5.4-1 p. 5.4-42 [P] 159.13 MW (the presets push 160 MW)",
            "V_*": "Table 5.1-1 p. 5.1-7 [P] core 89 / riser 635 / SG region 621 / downcomer "
            "578 / PZR region 578 ft3 (D34: the full PZR region)",
            "envelope": "Ch. 7 Table 7.1-4 [P] trips 800 / 300 / 20 psia, superheat 150 / 0 F; "
            "Ch. 15 Table 15.0-6 [P] T_avg constant above 15 %; no approach rule (Sec. 5.1)",
            "envelope (RCS side)": "Ch. 4 Fig. 4.4-9 p. 4.4-48 text labels [F] (RCS note Sec. "
            "2.3): normal 1,850 psia, operating band 1,780..1,920, analytical limits low-low / "
            "low / high 1,600 / 1,720 / 2,000 psia (= Ch. 7 Table 7.1-4 MPS RCS-pressure "
            "analytical limits [P]; the low-low limit applies below T_hot 600 F, the low one "
            "above), high T_hot analytical 610 F, low normal T_avg 535 F, 5 F subcooled margin; "
            "the map labels a 555 F 'High TAvg Initial Condition', NOT a band edge (S-9), so "
            "T_avg_op_high is None; Ch. 15 Table 15.0-6 [P] pressure bias +-70 psia",
            "p_S_program": "[A] not printed ('a function of reactor power'): the US460 shape x "
            "500/475, capped at 765 psia (H1, user decision 2026-09-03)",
            "T_fw_program": "Fig. 10.1-2 p. 10.1-6 [F]: HP heater extraction 72.21 psia at the "
            "heater (74.34 at the turbine), saturated 305 F, feedwater 300.0 F (TTD 5.0 F); the "
            "feed pump is upstream of the HP heater (0.5 F rise, inside the heater inlet state) "
            "-- the Stodola form of the FSAR SG note Sec. 5.2 on the DCA's own printed values "
            "(H-P3; the H1 [A] anchor at 300 F agreed to 0.2 K)",
            "actuators": "core note Sec. 9 (2026-09-04) [F] regulating-bank worth 30 / 50 pcm/in "
            "(BOC / EOC, the 155-200 step window of Fig. 4.3-20), 224 steps, 15 in/min [P] "
            "Table 4.1-3, 0.375 in [A] (S-14), PDIL 170 at 100 % [F] Fig. 4.3-2; pzr note Sec. 4: "
            "heaters 800 kW / 6 groups [P] Sec. 5.4.5.2, modulating share 1/3 [A]; spray 45 gpm "
            "[P] Ch. 9 Table 9.3.4-1 (the CVCS recirculation capacity) = 2.26 kg/s at T_cold [D] "
            "(step-6 gate Q3 amendment (a), Q16)",
            "eta_turb_eff": "single-expansion equivalent from the SG-outlet state (492.8 psia / "
            "1290 Btu/lb, Fig. 10.1-2) to p_c = 1.17 psia that returns P_gross with the printed "
            "532.3 klb/hr (pzr note Sec. 3.4 / 3.5; Q16 of the step-5 proposal answered, H-P2)",
        }
    ),
)

# ------------------------------------------------------------------ US460 (FSAR Rev. 2)
_P_S_US = 475.0 * PSI
US460 = DesignPoint(
    name="US460 / NPM-20 (NuScale US460 SDAA FSAR Rev. 2, 2025)",
    P=250e6,
    p_P=2000.0 * PSI,
    m_P=726.8,
    T_hot=U.F_to_C(598.8),
    T_cold=U.F_to_C(481.2),
    T_avg=U.F_to_C(540.0),
    p_S=_P_S_US,
    T_So=U.F_to_C(542.2),
    T_fw=U.F_to_C(250.0),
    p_fw=527.3 * PSI,
    m_S_cited=814046 * LBH,
    Q_SG_cited=249.6e6,
    P_gross=79.993e6,
    eta_turb_eff=0.8135,
    V_core=88.0 * U.FT3_TO_M3,
    V_riser=634.0 * U.FT3_TO_M3,
    V_sg=625.0 * U.FT3_TO_M3,
    V_downcomer=630.0 * U.FT3_TO_M3,
    V_pzr=583.0 * U.FT3_TO_M3,
    ladder=(
        LadderRow(0.20, 407.6, U.F_to_C(518.9), U.F_to_C(561.1)),
        LadderRow(0.50, 564.8, U.F_to_C(501.9), U.F_to_C(578.1)),
        LadderRow(0.75, 654.5, U.F_to_C(490.8), U.F_to_C(589.2)),
        LadderRow(1.00, 726.8, U.F_to_C(481.2), U.F_to_C(598.8)),
    ),
    ladder_min=LadderRow(1.00, 647.0, U.F_to_C(474.0), U.F_to_C(606.0)),
    ladder_max=LadderRow(1.00, 821.0, U.F_to_C(487.0), U.F_to_C(593.0)),
    envelope=OperatingEnvelope(
        p_S_trip_high=1200 * PSI,
        p_S_trip_low=300 * PSI,
        p_S_trip_lowlow=20 * PSI,
        superheat_trip_high=K(150.0),
        superheat_trip_low=0.0,
        T_avg_const_above=0.20,
        T_avg_min_dwo=U.F_to_C(520.0),
        n_sg=2,
        p_fw=527.3 * PSI,
        approach_boundary=ApproachBoundary(dT0=K(3.0), q0=288.0, dT1=K(20.0), q1=865.0),
        p_P_op_low=1930 * PSI,
        p_P_op_high=2070 * PSI,
        p_P_al_low=1850 * PSI,
        p_P_al_lowlow=1200 * PSI,
        p_P_al_high=2100 * PSI,
        p_P_bias=70 * PSI,
        T_hot_al_high=U.F_to_C(620.0),
        T_hot_lp_switch=U.F_to_C(500.0),
        T_avg_op_low=U.F_to_C(535.0),
        T_avg_op_high=U.F_to_C(545.0),
        subcool_margin=K(5.0),
    ),
    # [P] the Table 15.0-6 sentence = the control program (step-6 gate Q9, 2026-09-03); the
    # Ch. 15.9 stability deck's 20 % case at 700 psia is a reported off-program point (D38);
    # held at the 20 % value below 20 %, where the line had no basis (920 psia at 5 %)
    p_S_program=LinearPressureProgram(
        f0=0.20, p0=850 * PSI, f1=1.00, p1=_P_S_US, code="P", hold_below_f0=True
    ),
    # [F] the Stodola form (SG note Sec. 5.2) with the printed p_ex3 and TTD and the load
    # exponent n fitted through the printed Ch. 15.9 20 % point (177.7 F; Table 15.9-4); the
    # printed 5 % point (120.0 F, Table 15.9-1) is the check: 127.5 F, +7.5 F, inside the
    # +-20 F Ch. 15 feedwater bias. 177.7 / 216.7 / 235.7 / 250.0 F at 20 / 50 / 75 / 100 %
    # (the n = 1 [A] form gave 168.0 / 211.9 / 233.6 / 250.0; step-6 gate Q10, 2026-09-03)
    T_fw_program=StodolaFeedwaterProgram(
        p_ex3=33.8 * PSI, TTD=_TTD_US, dT_pump=_PUMP_US, code="F", n=0.8669147577012609
    ),
    # core note Sec. 9 (2026-09-04): Fig. 4.3-22 integrated over the 90 % PDIL -> top-of-
    # worth window (184-200 steps) at BOC / EOC [F]; Sec. 4.3.1.4 speed [P]; Ch. 3 Sec.
    # 3.9.4 step [P]; Fig. 4.3-1 PDIL 190 at 100 % [P, marker label]; pzr note Sec. 4: 800 kW
    # in 4 groups, the modulating share 1/2 [A]; spray 50 gpm at T_cold = 2.56 kg/s
    actuators=ActuatorLimits(
        rod_worth_pcm_per_in=25.0,
        rod_worth_eoc_pcm_per_in=55.0,
        rod_speed_max_in_min=15.0,
        rod_speed_normal_in_min=6.0,
        rod_step_in=0.375,
        rod_travel_steps=219,
        pdil_100_steps=190,
        Q_heater_total=800e3,
        heater_modulating_frac=0.5,
        n_heater_groups=4,
        m_spray_max=2.56,
    ),
    T_F_avg_ch15=U.F_to_C(1085.0),
    P_ch15=1.02 * 250e6,
    T_avg_ch15=U.F_to_C(545.0),
    sources=MappingProxyType(
        {
            "T_F_avg_ch15, P_ch15, T_avg_ch15": "Ch. 15 Fig. 15.2-12 p. 15.2-75 (ML25099A272 "
            "p. 282) [F] 'Volume Average Fuel Temperature - Peak Reactor Coolant System "
            "Pressure Case (15.2.4 Main Steam Isolation Valve Closure)': 1085 F at t = 0 "
            "(pixel read on a 300-dpi render, band 1084-1086; reproduced 1085-1086 by the "
            "review 2026-11-06 R1); Table 15.2-8 p. 15.2-40 [P] 102 %, RCS Tave high bias "
            "545 F. ua_fc(0.975) = 828.8 kW/K [D] (step-5g gate Q2 (b): the case with printed "
            "inputs only, 2026-11-06). The consistency check is Fig. 15.1-41 p. 15.1-87 "
            "(p. 200) [F], the 15.1.5 steam-piping-failure limiting-MCHFR case, 1091 F at "
            "t = 0 with Table 15.1-14's T_avg 'Low' (540 - 8 F assumed): 800.6 kW/K, "
            "812-820 at 540-545 F -- US460_CH15_FUEL_CHECK, within 4 % (H-2 of the review). "
            "Secs. 15.2.8 / 15.2.9 / 15.5.1 / 15.6.6 bias the initial fuel temperature high "
            "for heat-up events (review R3): the conductance is more likely a lower bound "
            "than a central estimate (D47)",
            "P, m_P, T_hot, T_cold, T_avg, ladder": "FSAR Rev. 2 Table 5.1-2 p. 5.1-8 [P] "
            "(598.8 / 481.2 / 540.0 F, best-estimate pair; carries 99.2 % of 250 MW)",
            "ladder_min, ladder_max": "Table 5.1-2 [P] minimum / maximum design flow at 100 %: "
            "647 kg/s (474.0 / 540.0 / 606.0 F), 821 kg/s (487.0 / 540.0 / 593.0 F) -- T_avg "
            "held, T_hot moves (RCS note Sec. 2.2, F4; the validation scripts' H-R3 section)",
            "p_P": "Ch. 15 Table 15.1-9 [P] nominal 2,000 psia",
            "p_S, T_So, T_fw, p_fw, m_S_cited, P_gross": "Ch. 10 Table 10.1-2 stream table [P]: "
            "475.0 psia / 542.2 F (stream 1), 250 F (Ch. 5 / Ch. 15; 249.9 F stream 15), "
            "527.3 psia (stream 15), 814,046 lb/h, 79,993 kWe (Table 10.1-1); Ch. 5 Table "
            "5.4-1 BOL prints 536 F (S-2)",
            "Q_SG_cited": "Ch. 5 Table 5.4-1 p. 5.4-37 [P] 249.6 MW (the presets push 250 MW)",
            "V_*": "Rev. 2 Table 5.1-1 p. 5.1-7 [P] core 88 / hot leg 634 / SG region 625 / "
            "cold leg 630 / PZR region 583 ft3 (D34)",
            "envelope": "Ch. 7 Table 7.1-3 p. 7.1-60 [P] trips 1,200 / 300 / 20 psia, superheat "
            "150 / 0 F; Ch. 15 Table 15.0-6 [P] T_avg constant above 20 %; Ch. 5 Fig. 5.4-16 "
            "p. 5.4-67 [F] approach boundary 3.0 F flat to 288 gpm/SG, 20.0 F at 865 gpm/SG "
            "(digitised 2026-09-02, +-5 gpm / +-0.1 F; abscissa at feedwater conditions [A]); "
            "DWO rule text p. 5.4-8 [P]: T_avg >= 520 F and superheat > 0 besides the boundary",
            "envelope (RCS side)": "Ch. 4 Fig. 4.4-2 p. 4.4-34 text labels [F] (RCS note Sec. "
            "2.3): normal 2,000 psia, operating band 1,930..2,070, analytical limits low-low / "
            "low / high 1,200 / 1,850 / 2,100 psia (= Ch. 7 Table 7.1-3 MPS RCS-pressure "
            "analytical limits [P]; low-low below T_hot 500 F, low above), high T_hot analytical "
            "620 F, normal T_avg band 535..545 F (555 F is the high T_avg analytical limit, "
            "not carried), 5 F subcooled margin; Ch. 15 Table 15.0-6 [P] pressure bias +-70 psia",
            "p_S_program": "Ch. 15 Table 15.0-6 [P] 'decreases approximately linearly from "
            "approximately 850 psia at 20 % RTP to 475 psia at 100 % RTP', held below 20 %; "
            "Ch. 15.9 Table 15.9-4 runs the 20 % stability case at 700 psia (D38: the "
            "sentence is the program, the deck row a reported point; step-6 gate Q9)",
            "T_fw_program": "[F] the Stodola form of the FSAR SG note Sec. 5.2 (FWH-3 "
            "extraction 33.8 psia, TTD 8.2 F, pump rise 1.0 F, stream table [P]) with the "
            "load exponent n = 0.867 fitted through the printed Ch. 15.9 20 % point 177.7 F "
            "(Table 15.9-4 [P]); the printed 5 % point 120.0 F (Table 15.9-1) is the check, "
            "+7.5 F (MCS note F3; step-6 gate Q10, 2026-09-03)",
            "actuators": "core note Sec. 9 (2026-09-04) [F] regulating-bank worth 25 / 55 pcm/in "
            "(BOC / EOC, the 184-200 step window of Fig. 4.3-22), 219 steps [P], 15 in/min [P] "
            "Sec. 4.3.1.4, 0.375 in [P] Ch. 3 Sec. 3.9.4, PDIL 190 at 100 % [P] Fig. 4.3-1; pzr "
            "note Sec. 4: heaters 800 kW / 4 groups [P], modulating share 1/2 [A]; spray 2 x 25 "
            "gpm [P] Ch. 9 (the CVCS recirculation capacity) = 2.56 kg/s at T_cold [D] (step-6 "
            "gate Q3 amendment (a), Q16)",
            "eta_turb_eff": "single-expansion equivalent from the SG-outlet state (stream 1, "
            "475.0 psia / 1264.6 Btu/lb) to p_c = 0.950 psia (stream 6) that returns P_gross "
            "with the printed 814,046 lb/h (pzr note Sec. 3.4 / 3.5; Q16 answered, H-P2)",
        }
    ),
)

# The second US460 fuel-temperature read, kept beside the literal as the consistency check
# (review 2026-11-06 H-2): Fig. 15.1-41 p. 15.1-87 [F] (15.1.5 steam piping failure,
# limiting MCHFR case) 1091 F at t = 0; Table 15.1-14 [P] +2 % power, RCS average temperature
# "Low" = 540 - 8 F [A] (the table prints +8 for the other two cases). With US460.ua_fc's
# form: 800.6 kW/K, 3.4 % below the adopted 828.8 (812-820 at a 540-545 F T_avg).
US460_CH15_FUEL_CHECK = (U.F_to_C(1091.0), 1.02 * 250e6, U.F_to_C(532.0))  # [degC, W, degC]

DESIGN_POINTS: Mapping[str, DesignPoint] = MappingProxyType({"DCA2020": DCA2020, "US460": US460})
