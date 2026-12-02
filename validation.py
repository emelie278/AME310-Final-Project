"""Validation suite for the Rocket Test Stand simulator.

Each check compares the numerical model against an independent result:
  V1  Nozzle isentropic relations vs. published compressible-flow tables
  V2  Nozzle SSSF energy equation  h0 = h_e + V_e^2/2
  V3  Adiabatic choked blowdown vs. closed-form analytical solution
  V4  Adiabatic filling with constant inlet enthalpy vs. analytical solution
  V5  Mass and energy conservation for a full charge + fire mission
  V6  Solver/tolerance independence of the total impulse

Run from the command line:  python validation.py
"""
import copy
import numpy as np

from thermo.gases import GASES
from thermo.nozzle import (mach_from_area, P_ratio, T_ratio, area_ratio,
                           nozzle_performance, choked_flux_parameter,
                           normal_shock_p_ratio)
from thermo.simulation import SimConfig, simulate


# --------------------------------------------------------------- V1 & V2
def check_nozzle_tables():
    """Compare with isentropic / normal-shock tables for k = 1.4
    (Anderson, Modern Compressible Flow, Appendices A and B)."""
    k = 1.4
    rows = []
    # (quantity, computed, table value)
    rows.append(("M at A/A* = 4.0 (supersonic)", mach_from_area(4.0, k), 2.940))
    rows.append(("M at A/A* = 4.0 (subsonic)", mach_from_area(4.0, k, False), 0.1465))
    rows.append(("P/P0 at M = 2.0", P_ratio(2.0, k), 0.1278))
    rows.append(("T/T0 at M = 2.0", T_ratio(2.0, k), 0.5556))
    rows.append(("A/A* at M = 3.0", area_ratio(3.0, k), 4.235))
    rows.append(("P2/P1 normal shock M1 = 2.0", normal_shock_p_ratio(2.0, k), 4.500))
    rows.append(("Choked-flow parameter Gamma", choked_flux_parameter(k), 0.6847))
    out = []
    for name, calc, table in rows:
        out.append({"check": name, "computed": calc, "reference": table,
                    "rel_error": abs(calc - table) / table})
    return out


def check_nozzle_energy():
    """SSSF energy residual h0 - (h_e + Ve^2/2) across all flow regimes."""
    gas = GASES["Nitrogen (N2)"]
    res = []
    for P0 in [1.1e5, 1.6e5, 3e5, 8e5, 20e5, 200e5]:
        nz = nozzle_performance(gas, P0, 293.15, 101_325.0, 0.004, 4.0)
        res.append({"P0_bar": P0 / 1e5, "regime": nz["regime"],
                    "rel_residual": abs(nz["energy_residual"]) / (gas.cp * 293.15)})
    return res


# --------------------------------------------------------------- V3
def adiabatic_blowdown_exact(t, P0, T0, V, At, gas):
    """Closed form for an adiabatic, isentropically expanding tank exhausting
    through a choked throat:
        P/P0 = [1 + (k-1)/2 * c t]^(-2k/(k-1)),   c = Gamma A* sqrt(R T0) / V
    """
    k = gas.k
    c = choked_flux_parameter(k) * At * np.sqrt(gas.R * T0) / V
    return P0 * (1.0 + 0.5 * (k - 1.0) * c * t) ** (-2.0 * k / (k - 1.0))


def check_blowdown(gas_name="Nitrogen (N2)"):
    cfg = SimConfig(gas=gas_name, P_init=200e5, compressor_enabled=False,
                    t_fire=0.0, t_end=60.0, altitude=30_000)   # near-vacuum: always choked
    cfg.vessel.h_inner = 0.0           # adiabatic
    r = simulate(cfg)
    gas = r["gas"]
    At = 0.25 * np.pi * cfg.nozzle.d_throat ** 2
    choked = r["P"] > cfg.Pa / 0.5          # stay well inside the choked range
    P_exact = adiabatic_blowdown_exact(r["t"], cfg.P_init, cfg.T_init, cfg.vessel.volume, At, gas)
    err = np.abs(r["P"][choked] - P_exact[choked]) / P_exact[choked]
    return {"t": r["t"], "P_num": r["P"], "P_exact": P_exact, "max_rel_error": err.max(),
            "gas": gas_name}


# --------------------------------------------------------------- V4
def check_filling():
    """Adiabatic rigid tank filled at constant mdot with constant inlet
    enthalpy (aftercooler holds T_in = 300 K):
        m(t) = m0 + mdot t,   T(t) = (m0 cv T0 + mdot cp T_in t) / (m(t) cv)
    """
    cfg = SimConfig(P_init=101_325.0, compressor_enabled=True, P_cutoff=100e5,
                    t_end=400.0)
    cfg.vessel.h_inner = 0.0
    cfg.compressor.aftercool = True
    cfg.compressor.T_aftercool = 300.0
    cfg.compressor.mdot = 0.005
    r = simulate(cfg)
    gas = r["gas"]
    m0 = gas.mass(cfg.P_init, cfg.T_init, cfg.vessel.volume)
    on = np.array([p == "CHARGE" for p in r["phase"]])
    t = r["t"][on]
    # after the first instant, discharge T > 300 K so the aftercooler holds 300 K
    m_ex = m0 + cfg.compressor.mdot * t
    T_ex = (m0 * gas.cv * cfg.T_init + cfg.compressor.mdot * gas.cp * 300.0 * t) / (m_ex * gas.cv)
    sel = t > 1.0
    return {"t": t, "T_num": r["T"][on], "T_exact": T_ex,
            "max_rel_error_T": np.max(np.abs(r["T"][on][sel] - T_ex[sel]) / T_ex[sel]),
            "max_rel_error_m": np.max(np.abs(r["m"][on] - m_ex) / m_ex),
            "T_limit_exact": gas.k * 300.0}


# --------------------------------------------------------------- V5
def check_full_mission():
    cfg = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=120.0, t_end=400.0)
    cfg.compressor.stages, cfg.compressor.intercool, cfg.compressor.aftercool = 3, True, True
    cfg.compressor.mdot = 0.008
    r = simulate(cfg)
    return r["validation"], r["summary"]


# --------------------------------------------------------------- V6
def check_solver_independence():
    base = SimConfig(P_init=200e5, compressor_enabled=False, t_fire=0.0, t_end=300)
    rows = []
    for method in ["LSODA", "RK45", "BDF", "DOP853"]:
        for rtol in [1e-4, 1e-6, 1e-8, 1e-10]:
            c = copy.deepcopy(base)
            c.method, c.rtol = method, rtol
            r = simulate(c)
            rows.append({"method": method, "rtol": rtol,
                         "impulse": r["summary"]["total_impulse"],
                         "burn_time": r["summary"]["burn_time"]})
    ref = [x for x in rows if x["method"] == "DOP853" and x["rtol"] == 1e-10][0]["impulse"]
    for x in rows:
        x["rel_diff"] = abs(x["impulse"] - ref) / ref
    return rows


def run_all(verbose=True):
    results = {
        "nozzle_tables": check_nozzle_tables(),
        "nozzle_energy": check_nozzle_energy(),
        "blowdown": check_blowdown(),
        "blowdown_He": check_blowdown("Helium (He)"),
        "filling": check_filling(),
        "mission": check_full_mission(),
        "solver": check_solver_independence(),
    }
    if verbose:
        print("V1 Nozzle relations vs. tables (k = 1.4)")
        for x in results["nozzle_tables"]:
            print("   %-32s computed %.4f  table %.4f  error %.2e" %
                  (x["check"], x["computed"], x["reference"], x["rel_error"]))
        print("V2 Nozzle SSSF energy residual")
        for x in results["nozzle_energy"]:
            print("   P0 = %6.1f bar  %-16s residual %.1e" % (x["P0_bar"], x["regime"], x["rel_residual"]))
        print("V3 Adiabatic blowdown vs. exact: N2 max error %.2e, He max error %.2e" %
              (results["blowdown"]["max_rel_error"], results["blowdown_He"]["max_rel_error"]))
        f = results["filling"]
        print("V4 Adiabatic filling vs. exact: T error %.2e, m error %.2e" %
              (f["max_rel_error_T"], f["max_rel_error_m"]))
        v, s = results["mission"]
        print("V5 Full mission conservation:")
        for k_, val in v.items():
            print("   %-32s %.2e" % (k_, val))
        print("V6 Solver independence (total impulse):")
        for x in results["solver"]:
            print("   %-7s rtol %.0e  I = %.3f N s  diff %.1e" %
                  (x["method"], x["rtol"], x["impulse"], x["rel_diff"]))
    return results


if __name__ == "__main__":
    run_all()
