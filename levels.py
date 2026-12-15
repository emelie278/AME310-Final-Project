"""Engineer levels: test-stand access rights, progression, training, faults and investigations.

The four levels follow the instructor's progression:

  Level 1 Junior Engineer  - learn the system, understand components, basic thermo challenges.
  Level 2 Test Engineer    - diagnose system faults, interpret sensor readings, meet performance targets.
  Level 3 Lead Engineer    - manage competing constraints, investigate failures, defend decisions.
  Level 4 Mission Director - run complete test campaigns: budget, reliability and team performance.

Each level is also an access level on the test stand (who may touch what), the way a real
test facility separates observers, operators, design authority and the test director.
"""
from dataclasses import dataclass, field
import copy
import numpy as np

from thermo.simulation import SimConfig, simulate
from thermo.gases import GASES
from thermo.nozzle import choked_flux_parameter

# ------------------------------------------------------------------ levels
OPERATING = ["P_init", "T_init", "t_fire", "t_end"]
OPERATOR = OPERATING + ["gas", "altitude", "P_cutoff", "compressor_enabled", "run_compressor_during_fire",
                        "compressor.mdot", "compressor.stages", "compressor.intercool", "compressor.aftercool",
                        "compressor.eta", "vessel.h_inner", "nozzle.Cd"]
DESIGN = OPERATOR + ["vessel.material", "vessel.r", "vessel.L", "vessel.t", "vessel.construction",
                     "vessel.fiber", "vessel.t_comp", "vessel.helix_deg", "vessel.polymer_liner",
                     "vessel.SF_min", "nozzle.d_throat", "nozzle.eps"]


@dataclass
class Level:
    n: int
    title: str
    role: str                 # test-stand access role
    summary: str
    access: list              # what this role may do on the stand
    controls: list            # parameter names editable in Free play (None = all)
    pages: list
    unlock: str               # requirement to reach the NEXT level


LEVELS = [
    Level(1, "Junior Engineer", "Observer",
          "Learn the system, understand components, and complete basic thermodynamics challenges.",
          ["View live telemetry and the 3D hardware", "Run pre-approved test procedures",
           "Change operating points only: initial pressure/temperature, valve timing",
           "No access to compressor settings, hardware or safety limits"],
          OPERATING,
          ["Overview", "Hardware explorer", "Training", "Free play", "Theory and assumptions", "Validation lab",
           "Levels and access"],
          "Pass 3 of the 4 training challenges."),
    Level(2, "Test Engineer", "Operator",
          "Diagnose system faults, interpret sensor readings, and meet performance targets.",
          ["Everything a Junior Engineer can do", "Operate the compressor, pressure switch and valves",
           "Change test site (altitude) and working gas", "Run fault diagnosis on the stand",
           "Attempt Missions 1-4 (performance targets)", "Hardware geometry and safety factor stay locked"],
          OPERATOR,
          ["Overview", "Hardware explorer", "Training", "Free play", "Fault diagnosis", "Mission mode",
           "Theory and assumptions", "Validation lab", "Levels and access"],
          "Diagnose 2 faults correctly and pass 2 missions."),
    Level(3, "Lead Engineer", "Design authority",
          "Manage competing constraints, investigate failures, and defend engineering decisions.",
          ["Everything a Test Engineer can do", "Change hardware: vessel construction (metal or composite), "
           "fibre, liner, wall and overwrap thickness, nozzle throat and area ratio",
           "Set the required safety factor", "Lead failure investigations",
           "Missions 5-6 (flight-weight and composite tanks)", "Record design justifications for the test report"],
          DESIGN,
          ["Overview", "Hardware explorer", "Training", "Free play", "Fault diagnosis", "Mission mode",
           "Failure investigation", "Comparison mode", "Theory and assumptions", "Validation lab",
           "Levels and access"],
          "Solve 2 failure investigations and pass Mission 6 (composite flight tank)."),
    Level(4, "Mission Director", "Test director",
          "Manage complete simulated missions, budgets, reliability, and team performance.",
          ["Full access to every control", "Plan test campaigns: number of firings, hardware, crew",
           "Own the budget, schedule and reliability targets", "Sign off engineering test reports"],
          None,
          ["Overview", "Hardware explorer", "Training", "Free play", "Fault diagnosis", "Mission mode",
           "Failure investigation", "Campaign planner", "Comparison mode", "Theory and assumptions",
           "Validation lab", "Levels and access"],
          "Top level."),
]
LEVEL_BY_N = {l.n: l for l in LEVELS}

MISSIONS_FOR_LEVEL = {1: [], 2: ["charge", "hotfire", "altitude", "sustain"],
                      3: ["charge", "hotfire", "altitude", "sustain", "light", "copv"],
                      4: ["charge", "hotfire", "altitude", "sustain", "light", "copv"]}


def unlocked_level(progress: dict) -> int:
    """Highest level the user has earned from their progress record."""
    lvl = 1
    if progress.get("training", 0) >= 3:
        lvl = 2
        if progress.get("faults", 0) >= 2 and progress.get("missions", 0) >= 2:
            lvl = 3
            if progress.get("investigations", 0) >= 2 and progress.get("copv_passed", False):
                lvl = 4
    return lvl


# ------------------------------------------------------------------ training (Level 1)
@dataclass
class Challenge:
    key: str
    title: str
    question: str
    answer: float
    unit: str
    solution: str
    hints: tuple = ()
    tol: float = 0.03


def training_challenges():
    g = GASES["Nitrogen (N2)"]
    V = np.pi * 0.06 ** 2 * 0.40 + 4 / 3 * np.pi * 0.06 ** 3
    m = 150e5 * V / (g.R * 293.15)
    At = np.pi * 0.004 ** 2 / 4
    Gam = choked_flux_parameter(g.k)
    mdot = Gam * At * 150e5 / np.sqrt(g.R * 293.15)
    r = 10.0
    T2s = 293.15 * r ** ((g.k - 1) / g.k)
    T2 = 293.15 + (T2s - 293.15) / 0.75
    Tfill = g.k * 300.0
    return [
        Challenge("ideal_gas", "1. How much gas is in the run tank?",
                  f"V-101 has an internal volume of {V * 1e3:.2f} L. It holds nitrogen (R = {g.R:.1f} J/kg·K) "
                  "at 150 bar and 293.15 K. What mass of nitrogen is stored, in grams?",
                  m * 1e3, "g",
                  f"Ideal gas: m = PV/(RT) = (150×10⁵ Pa)({V:.5f} m³)/({g.R:.1f}×293.15) = **{m * 1e3:.0f} g**.",
                  ("Which equation of state relates P, V, T and mass for an ideal gas?",
                   "Use P V = m R T and solve for m. Keep everything in SI units.",
                   "Convert bar to Pa (1 bar = 10⁵ Pa) and litres to m³ (1 L = 10⁻³ m³); the result comes out in kg.")),
        Challenge("choked", "2. Choked mass flow through the nozzle",
                  "The tank above is opened through a 4.0 mm diameter throat (Cd = 1). The throat is choked. "
                  f"With k = {g.k:.3f}, find the mass flow rate in g/s at the instant the valve opens.",
                  mdot * 1e3, "g/s",
                  f"ṁ = Γ A* P₀/√(RT₀), Γ = √k (2/(k+1))^((k+1)/(2(k−1))) = {Gam:.4f}, "
                  f"A* = {At * 1e6:.3f} mm². ṁ = **{mdot * 1e3:.0f} g/s**. It depends only on the tank state.",
                  ("When the throat is choked, the mass flow depends only on the stagnation (tank) state and the throat area.",
                   "Use ṁ = Γ A* P₀ / √(R T₀) with Γ = √k · (2/(k+1))^((k+1)/(2(k−1))).",
                   "A* = π d²/4 with d in metres; P₀ in Pa. The result is in kg/s.")),
        Challenge("compressor", "3. Single-stage compressor discharge",
                  "A single compressor stage takes nitrogen at 293.15 K and compresses it with a pressure ratio "
                  "of 10 and an isentropic efficiency of 0.75. What is the actual discharge temperature in K?",
                  T2, "K",
                  f"T₂s = T₁ r^((k−1)/k) = {T2s:.1f} K; T₂ = T₁ + (T₂s − T₁)/η = **{T2:.0f} K**. "
                  "This is why the stand needs several intercooled stages to reach 200 bar under the 450 K limit.",
                  ("Start from the ideal (isentropic) compression, then account for the inefficiency.",
                   "Isentropic: T₂s = T₁ · r^((k−1)/k). Efficiency is defined on the temperature rise.",
                   "η = (T₂s − T₁)/(T₂ − T₁): the actual temperature rise is larger than the ideal one.")),
        Challenge("filling", "4. Filling an evacuated tank",
                  "An evacuated, insulated rigid tank is filled from a line at 300 K until the valve closes. "
                  "Treating nitrogen as an ideal gas with constant specific heats, what is the final gas "
                  "temperature in K?",
                  Tfill, "K",
                  f"Transient first law with m₁ = 0: m₂u₂ = m₂h_in → c_v T₂ = c_p T_in → T₂ = k·T_in = **{Tfill:.0f} K**. "
                  "The flow work Pv of the entering gas becomes internal energy.",
                  ("Write the transient first law for the tank: no work, no heat, one inlet, initially empty.",
                   "With m₁ = 0 the energy balance reduces to m₂u₂ = m₂h_in. Which property carries energy in with the flow?",
                   "Express u and h with constant specific heats: u = c_v T, h = c_p T.")),
    ]


# ------------------------------------------------------------------ faults (Level 2)
@dataclass
class Fault:
    key: str
    name: str
    symptom_hint: str
    apply: callable = None          # changes the hardware config
    sensor: dict = field(default_factory=dict)   # telemetry-only effects, e.g. {"PT-101": 1.08}


def _f_erosion(c): c.nozzle.d_throat *= 1.22
def _f_blocked(c): c.nozzle.Cd = 0.72
def _f_intercooler(c): c.compressor.intercool = False
def _f_valves(c): c.compressor.eta = 0.52
def _f_none(c): pass


FAULTS = [
    Fault("erosion", "Nozzle throat erosion", "Thrust and mass flow are higher than nominal, but the burn is shorter.",
          _f_erosion),
    Fault("blocked", "Partially blocked throat (debris / ice)", "Mass flow and thrust are low and the burn is longer.",
          _f_blocked),
    Fault("intercooler", "Intercooler failure (no coolant flow)",
          "Compressor discharge temperature and power are far above nominal during the charge.", _f_intercooler),
    Fault("valves", "Worn compressor valves (low isentropic efficiency)",
          "Discharge temperature and shaft power rise, filling takes the same time.", _f_valves),
    Fault("pt_drift", "PT-101 pressure transducer drift (+8 %)",
          "The pressure reading disagrees with the ideal-gas pressure from TT-101 and the known stored mass.",
          _f_none, {"PT-101": 1.08}),
]
FAULT_BY_KEY = {f.key: f for f in FAULTS}


def acceptance_test_config():
    """Standard charge-and-fire acceptance test used for fault diagnosis."""
    c = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=180.0, t_end=400.0)
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 5, True, True
    c.compressor.mdot = 0.008
    return c


# ------------------------------------------------------------------ failure investigations (Level 3)
@dataclass
class Investigation:
    key: str
    title: str
    report: str
    setup: callable
    causes: list              # candidate root causes
    correct: int              # index into causes
    actions: list             # candidate corrective actions
    correct_action: int
    explanation: str


def _inv_hot_fill(c: SimConfig):
    c.vessel.construction = "Type IV - polymer liner + fibre overwrap"
    c.vessel.t, c.vessel.t_comp = 0.003, 0.003
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 5, True, False
    c.compressor.mdot = 0.03
    c.vessel.h_inner = 15.0
    c.P_init, c.P_cutoff, c.t_fire, c.t_end = 101_325.0, 250e5, None, 300.0


def _inv_overpressure(c: SimConfig):
    c.vessel.construction = "Type I - all-metal"
    c.vessel.material, c.vessel.t = "Aluminum 6061-T6", 0.006
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 5, True, True
    c.compressor.mdot = 0.02
    c.P_init, c.P_cutoff, c.t_fire, c.t_end = 101_325.0, 340e5, None, 600.0


def _inv_shock(c: SimConfig):
    c.compressor_enabled = False
    c.P_init, c.t_fire, c.t_end = 150e5, 0.0, 200.0
    c.nozzle.eps = 30.0
    c.altitude = 0.0


INVESTIGATIONS = [
    Investigation(
        "hot_fill", "IR-001  Type IV COPV liner damage after fast fill",
        "After a 250 bar fill the Type IV run tank was removed for inspection. The HDPE liner shows blistering "
        "near the inlet boss and the liner has separated from the overwrap. No overpressure was recorded and "
        "the burst safety factor stayed above 1.5. Re-run the fill below and find the root cause.",
        _inv_hot_fill,
        ["Fibre overwrap burst safety factor too low",
         "Gas temperature exceeded the liner/resin qualification limit during the fill (compression heating of "
         "the tank contents, no aftercooler)",
         "Compressor discharge exceeded 450 K and damaged the fill line",
         "Thin-wall stress theory not valid (r/t < 10)"],
        1,
        ["Increase the overwrap thickness", "Add the aftercooler and/or reduce the fill rate so the gas stays below 358 K",
         "Switch to a steel Type I tank with the same volume", "Raise the required safety factor to 3"],
        1,
        "Filling a rigid tank turns the flow work of the entering gas into internal energy (T → k·T_in in the "
        "adiabatic limit), so the contents heat even when the line gas is cool. A polymer liner is a poor conductor "
        "and is qualified only to about +85 °C. Aftercooling and a slower fill keep the gas inside the window; "
        "the overwrap strength was never the problem."),
    Investigation(
        "overpressure", "IR-002  Aluminum run tank permanently deformed",
        "A 6 mm aluminum 6061-T6 run tank was found bulged after a charge. The test conductor had raised the "
        "compressor pressure switch to reach a higher impulse. Re-run the charge and find the root cause.",
        _inv_overpressure,
        ["Wall heat transfer to the gas was too high", "Compressor stages were not intercooled",
         "The pressure-switch set point was above the maximum allowable working pressure; hoop stress Pr/t "
         "reached the yield strength", "The nozzle area ratio was too large"],
        2,
        ["Lower the pressure switch below the MAWP at the required safety factor, or redesign the vessel "
         "(thicker wall or a composite overwrap) before raising it",
         "Add an aftercooler", "Increase the number of compressor stages", "Use helium instead of nitrogen"],
        0,
        "Wall stress grows linearly with pressure (σ_h = P r/t). The maximum allowable pressure for this tank at "
        "SF = 1.5 is about 212 bar, and yield occurs near 318 bar. Raising the set point to 340 bar yields the "
        "wall. Impulse can only be increased safely by redesigning the vessel."),
    Investigation(
        "shock", "IR-003  Thrust shortfall on the sea-level stand",
        "A new high-area-ratio nozzle (ε = 30) delivered much less impulse than the old ε = 4 nozzle at sea level, "
        "and the load cell showed rough, unsteady thrust. Re-run the firing and find the root cause.",
        _inv_shock,
        ["The tank was not fully charged", "The nozzle is grossly over-expanded at sea level: the exit pressure is "
         "far below ambient, so (Pe − Pa)·Ae is strongly negative, the flow is prone to separation and a normal shock "
         "enters the nozzle late in the burn", "The throat is choked so the flow cannot increase",
         "Wall heat transfer cooled the gas"],
        1,
        ["Use an area ratio sized for the mean chamber pressure (about 4-8 at sea level)",
         "Increase the charge pressure to 300 bar", "Increase the throat diameter", "Heat the tank"],
        0,
        "With ε = 30 the design exit pressure is only a few kPa, far below 1 atm. The pressure term (Pe − Pa)Ae is "
        "negative and large for the whole burn, the Summerfield criterion (Pe < 0.4 Pa) predicts separation, and late "
        "in the blowdown ambient pressure pushes a normal shock into the diverging section. The best fixed "
        "nozzle for a blowdown is sized for the mean tank pressure, not the initial one."),
]
INV_BY_KEY = {i.key: i for i in INVESTIGATIONS}


# ------------------------------------------------------------------ campaign (Level 4)
CREW_RATE = 95.0             # USD per person-hour (loaded labour rate)
ENERGY_RATE = 0.22           # USD per kWh
FAB_FIXED = {"metal": 600.0, "composite": 2500.0}   # machining / winding tooling, proof test, NDI [USD]
FAB_FACTOR = {"metal": 3.0, "composite": 12.0}     # fabrication cost / raw material cost
STRENGTH_COV = {"metal": 0.05, "composite": 0.08}


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def failure_probability(SF: float, composite: bool) -> float:
    """Probability that strength < applied stress, strength ~ Normal(mean, COV*mean), applied = mean/SF."""
    if not np.isfinite(SF) or SF <= 0:
        return 0.0
    cov = STRENGTH_COV["composite" if composite else "metal"]
    return _phi((1.0 / SF - 1.0) / cov)


def plan_campaign(cfg: SimConfig, n_firings: int, crew: int, budget: float, impulse_target: float,
                  hours_available: float, reliability_target: float):
    """Simulate one charge-and-fire cycle and scale it to a test campaign."""
    one = simulate(copy.deepcopy(cfg))
    s = one["summary"]
    composite = cfg.vessel.is_composite
    fill_h = (s["time_to_cutoff"] if np.isfinite(s["time_to_cutoff"]) else one["t"][-1]) / 3600
    burn_h = s["burn_time"] / 3600
    # team performance: setup / safing / inspection time per firing shrinks with crew size,
    # but a crew below 3 doubles the chance of a procedural error
    turnaround_h = 1.6 / np.sqrt(max(crew, 1)) + 0.25
    per_firing_h = fill_h + burn_h + turnaround_h
    total_h = n_firings * per_firing_h
    p_struct = failure_probability(s["SF_min"], composite)
    p_proc = 0.01 if crew >= 3 else 0.03
    p_fail = 1 - (1 - p_struct) * (1 - p_proc)
    reliability = (1 - p_fail) ** n_firings
    kind = "composite" if composite else "metal"
    hardware = FAB_FIXED[kind] + cfg.vessel.material_cost * FAB_FACTOR[kind]
    energy = n_firings * s["comp_work_kJ"] / 3600 / 0.9 * ENERGY_RATE
    labour = total_h * crew * CREW_RATE
    cost = hardware + energy + labour
    impulse = n_firings * s["total_impulse"]
    checks = [
        ("Campaign impulse", impulse, f"≥ {impulse_target:.0f} N·s", impulse >= impulse_target, "N·s"),
        ("Total cost", cost, f"≤ ${budget:,.0f}", cost <= budget, "USD"),
        ("Schedule", total_h, f"≤ {hours_available:.1f} h", total_h <= hours_available, "h"),
        ("Campaign reliability", reliability, f"≥ {reliability_target:.3f}", reliability >= reliability_target, ""),
        ("Per-firing safety factor", s["SF_min"], f"≥ {cfg.vessel.SF_min:.1f}", s["SF_min"] >= cfg.vessel.SF_min, ""),
    ]
    passed = all(c[3] for c in checks) and one["status"] != "VESSEL YIELDED"
    score = (impulse / max(cost, 1.0)) if passed else 0.0
    return {"run": one, "checks": checks, "passed": passed, "score": score,
            "breakdown": {"Hardware (fabrication + qualification)": hardware, "Compressor energy": energy,
                          "Crew labour": labour},
            "per_firing_h": per_firing_h, "turnaround_h": turnaround_h, "p_struct": p_struct, "p_proc": p_proc,
            "reliability": reliability, "impulse": impulse, "cost": cost, "hours": total_h}
