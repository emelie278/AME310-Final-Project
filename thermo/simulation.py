"""Integrated system simulation: compressor (SSSF) -> vessel (transient) -> nozzle (SSSF).

The steady-flow devices are evaluated algebraically at every instant from the
current tank state (quasi-steady assumption, valid because the residence time
of gas inside the compressor or nozzle is milliseconds, while the tank state
changes over seconds). The tank is the only control volume with storage, and
its mass and energy equations are integrated in time with SciPy's solve_ivp
(LSODA by default: an adaptive solver that switches automatically between
non-stiff Adams and stiff BDF methods).

State vector y:
    0 m        gas mass in tank                      [kg]
    1 U        gas internal energy in tank           [J]
    2 Tw       wall temperature                      [K]
  Running integrals used for conservation checks:
    3 M_in     mass delivered by compressor          [kg]
    4 M_out    mass expelled through nozzle          [kg]
    5 H_in     enthalpy carried in                   [J]
    6 H_out    enthalpy carried out                  [J]
    7 Q_wall   heat from wall to gas                 [J]
    8 Q_amb    heat from ambient to wall             [J]
    9 W_comp   compressor shaft work                 [J]
   10 Q_cool   heat removed by inter/aftercoolers    [J]
   11 I_tot    total impulse  (integral of F dt)     [N s]
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp

from .gases import GASES, P_ATM
from .compressor import CompressorSettings, compressor_state
from .nozzle import nozzle_performance
from .vessel import VesselSettings


def ambient_pressure(altitude_m: float) -> float:
    """1976 US Standard Atmosphere pressure (troposphere/lower stratosphere)."""
    h = max(altitude_m, 0.0)
    if h <= 11_000:
        return P_ATM * (1.0 - 2.25577e-5 * h) ** 5.25588
    P11 = P_ATM * (1.0 - 2.25577e-5 * 11_000) ** 5.25588
    return P11 * np.exp(-(h - 11_000) / 6341.62)


@dataclass
class NozzleSettings:
    d_throat: float = 0.004      # throat diameter [m]
    eps: float = 4.0             # area ratio Ae/A* [-]
    Cd: float = 1.0              # discharge coefficient [-]


@dataclass
class SimConfig:
    gas: str = "Nitrogen (N2)"
    P_init: float = 101_325.0            # initial tank pressure [Pa]
    T_init: float = 293.15               # initial tank temperature [K]
    altitude: float = 0.0                # test-stand altitude [m]
    vessel: VesselSettings = field(default_factory=VesselSettings)
    compressor: CompressorSettings = field(default_factory=CompressorSettings)
    nozzle: NozzleSettings = field(default_factory=NozzleSettings)
    compressor_enabled: bool = True
    P_cutoff: float = 200e5              # compressor pressure switch [Pa]
    run_compressor_during_fire: bool = False
    t_fire: float = None                 # time main valve opens [s]; None = never
    t_end: float = 600.0                 # maximum simulated time [s]
    stop_when_depleted: bool = True      # end run when tank ~ ambient during fire
    method: str = "LSODA"
    rtol: float = 1e-8
    atol_scale: float = 1e-10            # absolute tolerance relative to state scale
    n_points: int = 600                  # output samples

    @property
    def Pa(self) -> float:
        return ambient_pressure(self.altitude)


class SimulationResult(dict):
    """Dictionary of time histories plus `summary`, `validation`, `events`."""


def _tank_state(gas, y, V):
    m, U = y[0], y[1]
    T = U / (m * gas.cv)
    P = m * gas.R * T / V
    return m, T, P


def simulate(cfg: SimConfig) -> SimulationResult:
    gas = GASES[cfg.gas]
    ves, comp, noz = cfg.vessel, cfg.compressor, cfg.nozzle
    V = ves.volume
    Pa = cfg.Pa
    comp.P_in = Pa                       # compressor draws from the local atmosphere
    mw_cw = ves.wall_heat_capacity     # wall heat capacity [J/K] (sum over layers)

    m0 = gas.mass(cfg.P_init, cfg.T_init, V)
    y0 = np.zeros(12)
    y0[0], y0[1], y0[2] = m0, m0 * gas.cv * cfg.T_init, ves.T_amb
    scale = np.array([m0, abs(y0[1]), 300, m0, m0, abs(y0[1]), abs(y0[1]),
                      abs(y0[1]), abs(y0[1]), abs(y0[1]), abs(y0[1]), 1.0])
    atol = np.maximum(scale, 1e-6) * cfg.atol_scale

    # ---------------------------------------------------------------- RHS
    def rhs(t, y, comp_on, valve_open):
        m, T, P = _tank_state(gas, y, V)
        Tw = y[2]
        dy = np.zeros(12)
        mdot_in = h_in = w_dot = q_cool = 0.0
        if comp_on:
            cs = compressor_state(gas, comp, P)
            mdot_in, h_in = comp.mdot, cs["h_delivered"]
            w_dot = cs["power"]
            q_cool = cs["Q_intercool"] + cs["Q_aftercool"]
        mdot_out = F = 0.0
        if valve_open:
            nz = nozzle_performance(gas, P, T, Pa, noz.d_throat, noz.eps, noz.Cd)
            mdot_out, F = nz["mdot"], nz["thrust"]
        h_out = gas.h(T)
        Q_wall = ves.h_inner * ves.area_inner * (Tw - T)
        Q_amb = ves.h_outer * ves.area_outer * (ves.T_amb - Tw)
        dy[0] = mdot_in - mdot_out                          # mass balance
        dy[1] = mdot_in * h_in - mdot_out * h_out + Q_wall  # energy balance
        dy[2] = (-Q_wall + Q_amb) / mw_cw                   # wall energy balance
        dy[3], dy[4] = mdot_in, mdot_out
        dy[5], dy[6] = mdot_in * h_in, mdot_out * h_out
        dy[7], dy[8] = Q_wall, Q_amb
        dy[9], dy[10], dy[11] = w_dot, q_cool, F
        return dy

    def P_of(y):
        return _tank_state(gas, y, V)[2]

    # ---------------------------------------------------------- integrate
    segments, events_log = [], []
    t, y = 0.0, y0.copy()
    status = "completed"
    comp_latched_off = False      # pressure switch tripped and not yet reset
    for _ in range(200):          # hard cap on the number of segments
        if t >= cfg.t_end - 1e-9:
            break
        P = P_of(y)
        valve_open = cfg.t_fire is not None and t >= cfg.t_fire - 1e-12
        comp_allowed = cfg.compressor_enabled and (not valve_open or cfg.run_compressor_during_fire)
        if comp_allowed and P >= cfg.P_cutoff * (1 - 1e-9):
            comp_latched_off = True        # pressure switch already open at start
        sustain = cfg.run_compressor_during_fire and valve_open
        if comp_latched_off and sustain and P < 0.95 * cfg.P_cutoff:
            comp_latched_off = False       # sustain mode: pressure switch re-arms during firing
        comp_on = comp_allowed and not comp_latched_off and P < cfg.P_cutoff * (1 - 1e-9)

        # Events (each a function crossing zero)
        evs = []
        def ev_cutoff(t, y, *a): return P_of(y) - cfg.P_cutoff
        ev_cutoff.terminal, ev_cutoff.direction = True, 1
        def ev_reset(t, y, *a): return P_of(y) - 0.95 * cfg.P_cutoff
        ev_reset.terminal, ev_reset.direction = True, -1
        def ev_yield(t, y, *a): return ves.stresses(P_of(y) - Pa)["SF"] - 1.0
        ev_yield.terminal, ev_yield.direction = True, -1
        def ev_empty(t, y, *a): return P_of(y) - 1.001 * Pa   # open tank: blow down until it reaches ambient
        ev_empty.terminal, ev_empty.direction = True, -1
        if comp_on:
            evs.append(ev_cutoff)
        if comp_allowed and comp_latched_off and sustain:
            evs.append(ev_reset)   # only re-arm in sustain mode, not during a plain hold
        if ves.burst_check:
            evs.append(ev_yield)
        if valve_open and cfg.stop_when_depleted and not comp_on:
            evs.append(ev_empty)

        t_stop = cfg.t_end
        if cfg.t_fire is not None and t < cfg.t_fire < cfg.t_end:
            t_stop = cfg.t_fire
        sol = solve_ivp(rhs, (t, t_stop), y, method=cfg.method, rtol=cfg.rtol,
                        atol=atol, events=evs or None, dense_output=True,
                        args=(comp_on, valve_open), max_step=max((t_stop - t) / 50, 1e-3))
        if not sol.success:
            status = "solver failure: " + sol.message
            break
        segments.append((sol, comp_on, valve_open, t, sol.t[-1]))
        t, y = sol.t[-1], sol.y[:, -1].copy()

        if sol.status == 1:      # a terminal event fired
            fired = [e for e, te in zip(evs, sol.t_events) if len(te)]
            names = [e.__name__ for e in fired]
            if "ev_cutoff" in names:
                comp_latched_off = True
                msg = ("Pressure switch open: compressor OFF at %.1f bar"
                       if (cfg.run_compressor_during_fire and cfg.t_fire is not None and t >= cfg.t_fire)
                       else "Charge complete: compressor OFF, fill valve closed at %.1f bar")
                events_log.append((t, msg % (P_of(y) / 1e5)))
            if "ev_reset" in names:
                comp_latched_off = False
                events_log.append((t, "Pressure switch reset: compressor ON at %.1f bar" % (P_of(y) / 1e5)))
            if "ev_yield" in names:
                status = "VESSEL YIELDED"
                events_log.append((t, "FAILURE: %s at %.1f bar (SF = 1)" % (ves.stresses(P_of(y) - Pa)["mode"], P_of(y) / 1e5)))
                break
            if "ev_empty" in names:
                status = "tank depleted"
                events_log.append((t, "Tank pressure has reached ambient (%.2f kPa) - firing complete" % (Pa / 1e3)))
                break
        if cfg.t_fire is not None and abs(t - cfg.t_fire) < 1e-12:
            events_log.append((t, "Main valve OPEN - firing"))

    return _postprocess(cfg, gas, segments, events_log, status, y0, mw_cw)


# ------------------------------------------------------------------ outputs
def _postprocess(cfg, gas, segments, events_log, status, y0, mw_cw):
    ves, comp, noz, V, Pa = cfg.vessel, cfg.compressor, cfg.nozzle, cfg.vessel.volume, cfg.Pa
    t_total = segments[-1][4] if segments else 0.0
    cols = {k: [] for k in ["t", "m", "T", "P", "Tw", "mdot_in", "mdot_out", "thrust",
                            "Isp", "Me", "Pe", "regime", "comp_power", "T_discharge",
                            "Q_wall", "SF", "hoop", "phase", "T_delivered", "P_comp_out", "Pa", "M_in", "M_out", "H_in",
                            "H_out", "Q_wall_cum", "Q_amb_cum", "W_comp", "Q_cool", "I_tot", "U"]}
    for sol, comp_on, valve_open, ta, tb in segments:
        n = max(int(cfg.n_points * (tb - ta) / max(t_total, 1e-9)), 300 if valve_open else 25)  # dense output during firing
        ts = np.linspace(ta, tb, n)
        Y = sol.sol(ts)
        for j, tj in enumerate(ts):
            y = Y[:, j]
            m, T, P = _tank_state(gas, y, V)
            cs = compressor_state(gas, comp, P) if comp_on else None
            nz = nozzle_performance(gas, P, T, Pa, noz.d_throat, noz.eps, noz.Cd) if valve_open else None
            st = ves.stresses(P - Pa)
            cols["t"].append(tj); cols["m"].append(m); cols["T"].append(T); cols["P"].append(P)
            cols["U"].append(y[1]); cols["Tw"].append(y[2])
            cols["mdot_in"].append(comp.mdot if comp_on else 0.0)
            cols["mdot_out"].append(nz["mdot"] if nz else 0.0)
            cols["thrust"].append(nz["thrust"] if nz else 0.0)
            cols["Isp"].append(nz["Isp"] if nz else 0.0)
            cols["Me"].append(nz["Me"] if nz else 0.0)
            cols["Pe"].append(nz["Pe"] if nz else np.nan)
            cols["regime"].append(nz["regime"] if nz else "no_flow")
            cols["comp_power"].append(cs["power"] if cs else 0.0)
            cols["T_discharge"].append(cs["T_max_stage"] if cs else np.nan)
            # what the compressor actually delivers: it discharges AT the tank pressure, and the gas
            # entering the tank is at the aftercooler outlet temperature (not the last-stage temperature)
            cols["T_delivered"].append(cs["T_delivered"] if cs else np.nan)
            cols["P_comp_out"].append(P if cs else np.nan)
            cols["Pa"].append(Pa)
            cols["Q_wall"].append(ves.h_inner * ves.area_inner * (y[2] - T))
            cols["SF"].append(st["SF"]); cols["hoop"].append(st["hoop"])
            cols["phase"].append("FIRE" if valve_open else ("CHARGE" if comp_on else "HOLD"))
            for key, idx in [("M_in", 3), ("M_out", 4), ("H_in", 5), ("H_out", 6),
                             ("Q_wall_cum", 7), ("Q_amb_cum", 8), ("W_comp", 9),
                             ("Q_cool", 10), ("I_tot", 11)]:
                cols[key].append(y[idx])
    res = SimulationResult({k: (np.array(v) if k not in ("regime", "phase") else v)
                            for k, v in cols.items()})
    res["config"] = cfg
    res["gas"] = gas
    res["status"] = status
    res["events"] = events_log
    res["summary"] = _summary(res, cfg, gas)
    res["validation"] = conservation_check(res, gas, y0, mw_cw)
    res["warnings"] = _warnings(res, cfg)
    return res


def _summary(r, cfg, gas):
    fire = np.array([p == "FIRE" for p in r["phase"]])
    burn_time = 0.0
    if fire.any():
        tf = r["t"][fire]
        burn_time = tf[-1] - tf[0]
    M_out = r["M_out"][-1]
    I = r["I_tot"][-1]
    s = {
        "end_time": r["t"][-1],
        "P_max_bar": r["P"].max() / 1e5,
        "P_end_bar": r["P"][-1] / 1e5,
        "T_min": r["T"].min(), "T_max": r["T"].max(),
        "SF_min": np.nanmin(r["SF"]),
        "mass_charged": r["M_in"][-1],
        "mass_expelled": M_out,
        "total_impulse": I,
        "peak_thrust": r["thrust"].max(),
        "avg_Isp": I / (M_out * 9.80665) if M_out > 0 else 0.0,
        "burn_time": burn_time,
        "comp_work_kJ": r["W_comp"][-1] / 1e3,
        "comp_T_max": np.nanmax(r["T_discharge"]) if np.isfinite(r["T_discharge"]).any() else np.nan,
        "Q_cool_kJ": r["Q_cool"][-1] / 1e3,
        "vessel_mass": cfg.vessel.wall_mass,
        "impulse_per_vessel_kg": I / cfg.vessel.wall_mass,
        "work_per_impulse": r["W_comp"][-1] / I if I > 0 else np.nan,
        "Pa_kPa": cfg.Pa / 1e3,
    }
    # time to reach the compressor cut-off pressure
    hit = np.where(r["P"] >= 0.999 * cfg.P_cutoff)[0]
    s["time_to_cutoff"] = r["t"][hit[0]] if len(hit) else np.nan
    return s


def conservation_check(r, gas, y0, mw_cw):
    """Quantitative mass- and energy-conservation residuals for the run."""
    m0, U0, Tw0 = y0[0], y0[1], y0[2]
    m1, U1, Tw1 = r["m"][-1], r["U"][-1], r["Tw"][-1]
    # (1) integrated-flux balances (same integration as the state)
    mass_res = (m1 - m0) - (r["M_in"][-1] - r["M_out"][-1])
    energy_res = (U1 - U0) - (r["H_in"][-1] - r["H_out"][-1] + r["Q_wall_cum"][-1])
    # (2) whole system (gas + wall): only boundary-crossing terms remain
    sys_res = ((U1 - U0) + mw_cw * (Tw1 - Tw0)) - (r["H_in"][-1] - r["H_out"][-1] + r["Q_amb_cum"][-1])
    # (3) independent check: trapezoidal integration of the sampled flow rates
    t = r["t"]
    M_net_trap = np.trapezoid(r["mdot_in"] - r["mdot_out"], t)
    # (4) compressor SSSF closure:  W + H(suction) = H(delivered) + Q_cool
    cfg = r["config"]
    H_suction = r["M_in"][-1] * gas.h(cfg.compressor.T_in)
    comp_res = (r["W_comp"][-1] + H_suction) - (r["H_in"][-1] + r["Q_cool"][-1])
    E_scale = max(abs(r["H_in"][-1]) + abs(r["H_out"][-1]) + abs(r["Q_wall_cum"][-1]), abs(U0), 1.0)
    M_scale = max(r["M_in"][-1] + r["M_out"][-1], m0)
    return {
        "mass_residual_kg": mass_res,
        "mass_residual_rel": abs(mass_res) / M_scale,
        "energy_residual_J": energy_res,
        "energy_residual_rel": abs(energy_res) / E_scale,
        "system_energy_residual_rel": abs(sys_res) / E_scale,
        "trapezoid_mass_rel": abs((m1 - m0) - M_net_trap) / M_scale,
        "compressor_energy_residual_rel": abs(comp_res) / max(abs(r["W_comp"][-1]) + abs(H_suction), 1.0),
    }


def _warnings(r, cfg):
    w = []
    s = r["summary"]
    if r["status"] == "VESSEL YIELDED":
        w.append("CRITICAL: vessel reached its structural limit (%s) - test stand destroyed."
                 % cfg.vessel.stresses(np.nanmax(r["P"]) - cfg.Pa)["mode"])
    elif s["SF_min"] < cfg.vessel.SF_min:
        w.append("Safety factor fell to %.2f, below the required %.1f." % (s["SF_min"], cfg.vessel.SF_min))
    if np.isfinite(s["comp_T_max"]) and s["comp_T_max"] > cfg.compressor.T_limit:
        w.append("Compressor discharge reached %.0f K (limit %.0f K) - add stages/intercooling."
                 % (s["comp_T_max"], cfg.compressor.T_limit))
    if s["T_min"] < 150:
        w.append("Gas temperature fell to %.0f K - risk of seal embrittlement/condensation." % s["T_min"])
    if not cfg.vessel.thin_wall_ok:
        w.append("r/t = %.1f < 10: thin-wall stress theory is no longer accurate." % (cfg.vessel.r / cfg.vessel.t_total))
    w.extend(cfg.vessel.service_window_violations(s["T_min"], s["T_max"]))
    if cfg.vessel.is_composite and not cfg.vessel.ply_split["feasible"]:
        w.append("Helix angle above 54.7 deg: helical plies alone over-reinforce the hoop direction; "
                 "the netting laminate cannot be balanced.")
    t, F, reg = r["t"], r["thrust"], r["regime"]
    if len(t) > 1 and any(x == "shock_in_nozzle" for x in reg):
        shock_F = np.where(np.array([x == "shock_in_nozzle" for x in reg]), F, 0.0)
        I_shock = np.trapezoid(shock_F, t)
        I_total = max(np.trapezoid(F, t), 1e-9)
        frac = I_shock / I_total
        if frac > 0.02:
            w.append("A normal shock sat in the nozzle for %.0f %% of the delivered impulse "
                     "(overexpanded operation, reduced thrust)." % (100 * frac))
    return w
