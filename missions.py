"""Mission mode: engineering challenges with physically based scoring.

Every mission fixes part of the configuration, lets the player change the rest,
and grades the run against engineering criteria (time, safety factor,
temperature limits, impulse, efficiency relative to a thermodynamic ideal).
No arbitrary game points are used: the score is the fraction of the ideal
performance that was achieved, and a mission only counts as passed when every
hard constraint is satisfied.
"""
from dataclasses import dataclass, field
from typing import Callable, List
import numpy as np

from thermo.simulation import SimConfig
from thermo.nozzle import optimum_area_ratio, nozzle_performance
from thermo.gases import GASES


@dataclass
class Criterion:
    label: str
    value: float
    target: str
    passed: bool
    unit: str = ""


@dataclass
class Mission:
    key: str
    title: str
    briefing: str
    controls: List[str]                 # which controls the player may change
    setup: Callable[[SimConfig], None]  # fixes the scenario
    grade: Callable[[dict, SimConfig], tuple]
    hint: str = ""


# ----------------------------------------------------------------- 1
def _setup_charge(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.P_init, c.T_init = c.Pa, 293.15      # an open, empty tank sits at the local ambient pressure
    c.P_cutoff = 200e5
    c.t_fire, c.t_end = None, 900.0
    c.compressor_enabled = True
    c.vessel.material, c.vessel.r, c.vessel.L, c.vessel.t = "Steel AISI 4130", 0.06, 0.40, 0.006


def _grade_charge(r, c):
    s = r["summary"]
    t_fill = s["time_to_cutoff"]
    crit = [
        Criterion("Time to reach 200 bar", t_fill, "< 600 s", np.isfinite(t_fill) and t_fill < 600, "s"),
        Criterion("Peak compressor discharge T", s["comp_T_max"], "< 450 K", s["comp_T_max"] < 450, "K"),
        Criterion("Minimum vessel safety factor", s["SF_min"], "≥ 1.5", s["SF_min"] >= 1.5),
    ]
    # Engineering score: isothermal (minimum-work) efficiency of the charge
    gas = r["gas"]
    m_in = s["mass_charged"]
    W_min = m_in * gas.R * c.compressor.T_in * np.log(c.P_cutoff / c.Pa)
    eff = W_min / (s["comp_work_kJ"] * 1e3) if s["comp_work_kJ"] > 0 else 0
    return crit, eff, "Isothermal compression efficiency W_min / W_actual"


# ----------------------------------------------------------------- 2
def _setup_hotfire(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.compressor_enabled = False
    c.T_init = 293.15
    c.P_init = 150e5          # pre-charged vessel; raise toward 200 bar to clear the impulse target
    c.t_fire, c.t_end = 0.0, 300.0
    c.altitude = 0.0
    c.vessel.material, c.vessel.r, c.vessel.L = "Aluminum 6061-T6", 0.06, 0.40


def _grade_hotfire(r, c):
    s = r["summary"]
    crit = [
        Criterion("Total impulse", s["total_impulse"], "≥ 800 N s", s["total_impulse"] >= 800, "N s"),
        Criterion("Minimum safety factor", s["SF_min"], "≥ 1.5", s["SF_min"] >= 1.5),
        Criterion("Vessel intact", 1.0 if r["status"] != "VESSEL YIELDED" else 0.0, "yes",
                  r["status"] != "VESSEL YIELDED"),
    ]
    # Score: impulse delivered per kg of vessel structure, normalised by 400 N s/kg
    score = min(s["impulse_per_vessel_kg"] / 400.0, 1.0)
    return crit, score, "Structural efficiency: impulse per kg of vessel (400 N s/kg = 100 %)"


# ----------------------------------------------------------------- 3
def _setup_altitude(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.compressor_enabled = False
    c.P_init = 150e5
    c.t_fire, c.t_end = 0.0, 300.0
    c.altitude = 20_000.0
    c.vessel.material, c.vessel.t = "Steel AISI 4130", 0.006


def _grade_altitude(r, c):
    s = r["summary"]
    gas = r["gas"]
    # Ideal: same blowdown but with the optimum area ratio at each instant is not
    # physical; benchmark instead against the best fixed area ratio, found by
    # evaluating the time-averaged Isp over the recorded P0(t), T0(t) history.
    fire = np.array([p == "FIRE" for p in r["phase"]])
    P0s, T0s, ts = r["P"][fire], r["T"][fire], r["t"][fire]
    def avg_isp(eps):
        F = np.array([nozzle_performance(gas, P, T, c.Pa, c.nozzle.d_throat, eps)["thrust"] for P, T in zip(P0s, T0s)])
        md = np.array([nozzle_performance(gas, P, T, c.Pa, c.nozzle.d_throat, eps)["mdot"] for P, T in zip(P0s, T0s)])
        return np.trapezoid(F, ts) / (np.trapezoid(md, ts) * 9.80665)
    eps_grid = np.linspace(1.5, 60, 60)
    best = max(avg_isp(e) for e in eps_grid)
    # Fraction of the total impulse produced while a normal shock sat inside
    # the nozzle (always happens in the final tail of a blowdown)
    shock = np.array([x == "shock_in_nozzle" for x in r["regime"]])
    I_shock = np.trapezoid(np.where(shock, r["thrust"], 0.0), r["t"])
    frac = I_shock / max(s["total_impulse"], 1e-9)
    crit = [
        Criterion("Average Isp", s["avg_Isp"], "≥ 95%% of best fixed nozzle (%.1f s)" % best,
                  s["avg_Isp"] >= 0.95 * best, "s"),
        Criterion("Impulse delivered with a shock in the nozzle", 100 * frac, "< 5 %",
                  frac < 0.05, "%"),
    ]
    return crit, s["avg_Isp"] / best, "Average Isp relative to the best fixed area ratio"


# ----------------------------------------------------------------- 4
def _setup_sustain(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.P_init = 150e5
    c.compressor_enabled = True
    c.run_compressor_during_fire = True
    c.P_cutoff = 150e5
    c.t_fire, c.t_end = 0.0, 120.0
    c.stop_when_depleted = True
    c.vessel.material = "Steel AISI 4130"


def _grade_sustain(r, c):
    t, F = r["t"], r["thrust"]
    above = F >= 50.0
    # longest continuous interval with F >= 50 N
    best, run, prev_t = 0.0, 0.0, None
    for ti, a in zip(t, above):
        if a and prev_t is not None:
            run += ti - prev_t
        elif not a:
            run = 0.0
        best = max(best, run)
        prev_t = ti
    s = r["summary"]
    crit = [
        Criterion("Continuous time with F >= 50 N", best, "≥ 60 s", best >= 60, "s"),
        Criterion("Peak compressor discharge T", s["comp_T_max"], "< 450 K",
                  not np.isfinite(s["comp_T_max"]) or s["comp_T_max"] < 450, "K"),
        Criterion("Minimum safety factor", s["SF_min"], "≥ 1.5", s["SF_min"] >= 1.5),
    ]
    # Score: compressor energy needed per unit impulse vs. an ideal benchmark
    # (isothermal compression of the expelled gas to the mean tank pressure)
    gas = r["gas"]
    W_ideal = s["mass_expelled"] * gas.R * 293.15 * np.log(np.mean(r["P"]) / c.Pa)
    score = min(W_ideal / max(s["comp_work_kJ"] * 1e3, 1.0), 1.0) if s["comp_work_kJ"] > 0 else 0.0
    return crit, score, "Compressor isothermal efficiency over the sustained burn"


# ----------------------------------------------------------------- 5
def _setup_light(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.compressor_enabled = False
    c.P_init = 200e5          # pre-charged vessel; tune pressure and geometry for the lightest design
    c.t_fire, c.t_end = 0.0, 300.0
    c.altitude = 0.0


def _grade_light(r, c):
    s = r["summary"]
    total_mass = s["vessel_mass"] + r["m"][0]
    crit = [
        Criterion("Total impulse", s["total_impulse"], "≥ 1500 N s", s["total_impulse"] >= 1500, "N s"),
        Criterion("Minimum safety factor", s["SF_min"], "≥ 1.5", s["SF_min"] >= 1.5),
        Criterion("Thin-wall validity r/t", c.vessel.r / c.vessel.t, "≥ 10", c.vessel.thin_wall_ok),
    ]
    score = min(s["total_impulse"] / total_mass / 300.0, 1.0)
    return crit, score, "Impulse per kg of loaded vessel (vessel + gas), 300 N s/kg = 100 %"


# ----------------------------------------------------------------- 6
def _setup_copv(c: SimConfig):
    c.gas = "Nitrogen (N2)"
    c.compressor_enabled = False
    c.P_init = 250e5
    c.t_fire, c.t_end = 0.0, 300.0
    c.altitude = 0.0
    v = c.vessel
    v.construction = "Type IV - polymer liner + fibre overwrap"
    v.polymer_liner, v.fiber = "HDPE", "Carbon T700S / epoxy"
    v.r, v.L, v.t, v.t_comp, v.helix_deg = 0.06, 0.60, 0.003, 0.006, 15.0
    v.h_inner = 15.0
    v.SF_min = 1.5


def _grade_copv(r, c):
    s = r["summary"]
    v = c.vessel
    in_window = s["T_min"] >= v.T_service_min and s["T_max"] <= v.T_service_max
    crit = [
        Criterion("Total impulse", s["total_impulse"], "≥ 1200 N s", s["total_impulse"] >= 1200, "N s"),
        Criterion("Burst safety factor (AIAA S-081 flight COPV)", s["SF_min"], "≥ 1.5", s["SF_min"] >= 1.5),
        Criterion("Gas T inside composite service window", s["T_min"],
                  "%.0f-%.0f K" % (v.T_service_min, v.T_service_max), in_window, "K (min)"),
        Criterion("Construction", 1.0 if v.is_composite else 0.0, "Type III or IV COPV", v.is_composite),
        Criterion("Thin-wall validity r/t", v.r / v.t_total, "≥ 10", v.thin_wall_ok),
    ]
    total_mass = s["vessel_mass"] + r["m"][0]
    score = min(s["total_impulse"] / total_mass / 450.0, 1.0)
    return crit, score, "Impulse per kg of loaded composite vessel (450 N s/kg = 100 %)"


MISSIONS = [
    Mission("charge", "1. Charge the Run Tank",
            "Fill the 5.4 L steel run tank from 1 atm to 200 bar of nitrogen in under 10 minutes. "
            "The compressor discharge must stay below 450 K or the seals and lubricant fail.",
            ["compressor.mdot", "compressor.stages", "compressor.intercool", "compressor.aftercool",
             "compressor.eta", "vessel.h_inner"],
            _setup_charge, _grade_charge,
            "A single stage at a pressure ratio of ~200 heats nitrogen above 1500 K. Split the "
            "compression into stages and intercool between them."),
    Mission("hotfire", "2. Hot-Fire Qualification",
            "Deliver at least 800 N s of total impulse at sea level from a single aluminum vessel "
            "charge without letting the wall safety factor drop below 1.5.",
            ["P_init", "vessel.t", "vessel.L", "nozzle.d_throat", "nozzle.eps"],
            _setup_hotfire, _grade_hotfire,
            "Impulse grows with stored mass (P x V) but the wall stress grows with P r / t. "
            "Find the pressure/thickness combination that maximizes impulse per kg of tank."),
    Mission("altitude", "3. High-Altitude Nozzle",
            "The stand is moved to a 20 km altitude chamber (Pa = 5.5 kPa). Choose the nozzle "
            "area ratio that maximizes average specific impulse over the whole blowdown.",
            ["nozzle.eps", "nozzle.d_throat"],
            _setup_altitude, _grade_altitude,
            "The best area ratio expands the gas close to ambient pressure for most of the burn - "
            "but P0 keeps falling during blowdown."),
    Mission("sustain", "4. Sustained Burn",
            "Keep the thrust above 50 N for at least 60 continuous seconds. The compressor may run "
            "during the burn, but its discharge must stay below 450 K.",
            ["compressor.mdot", "compressor.stages", "compressor.intercool", "compressor.aftercool",
             "nozzle.d_throat", "nozzle.eps", "vessel.L"],
            _setup_sustain, _grade_sustain,
            "In steady state the compressor flow must equal the nozzle flow: mdot = Gamma A* P0 / sqrt(R T0)."),
    Mission("light", "5. Flight-Weight Vessel",
            "Design the lightest vessel that still delivers 1500 N s at sea level with SF >= 1.5. "
            "Choose the material, wall thickness, size and charge pressure.",
            ["vessel.material", "vessel.t", "vessel.r", "vessel.L", "P_init", "gas"],
            _setup_light, _grade_light,
            "For a thin-walled vessel the mass of wall needed scales with P V / (S_y / rho): "
            "compare materials by their specific strength."),
    Mission("copv", "6. Composite Flight Tank (COPV)",
            "Qualify a composite overwrapped pressure vessel for a flight cold-gas system: at least 1200 N s at "
            "sea level, burst factor 1.5, and the gas must stay inside the -40 C to +85 C qualification window "
            "of the liner and epoxy for the entire blowdown.",
            ["vessel.construction", "vessel.fiber", "vessel.polymer_liner", "vessel.material", "vessel.t",
             "vessel.t_comp", "vessel.helix_deg", "vessel.r", "vessel.L", "vessel.h_inner", "P_init",
             "nozzle.d_throat"],
            _setup_copv, _grade_copv,
            "Blowdown is nearly isentropic, T/T0 = (P/P0)^((k-1)/k), so a 250 bar tank chills far below -40 C "
            "unless heat reaches the gas. Options: a heat-exchanger insert (higher h_inner), a lower charge pressure, "
            "or a larger tank. Then thin the overwrap: fibre stress = 1.5 P r / t_c."),
]
MISSION_BY_KEY = {m.key: m for m in MISSIONS}


def evaluate(mission: Mission, result, cfg):
    crit, score, score_label = mission.grade(result, cfg)
    passed = all(c.passed for c in crit)
    return {"criteria": crit, "passed": passed,
            "score": float(np.clip(score, 0, 1)) if passed else 0.0,
            "raw_score": float(np.clip(score, 0, 1)), "score_label": score_label}
