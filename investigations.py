"""Five parametric investigations used in the technical report.

    python investigations.py      ->  figures/*.png  and  figures/results.json

Each investigation changes one group of parameters and records the response of
the integrated system. All runs use the same validated model as the app.
"""
import copy
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermo.simulation import SimConfig, simulate
from thermo.nozzle import optimum_area_ratio
from thermo.gases import GASES
from thermo.vessel import HEAT_MODELS
import validation

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # validated categorical order
LS = ["-", "--", "-.", ":"]                            # secondary encoding
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
RESULTS = {}


def blowdown_cfg(**kw):
    c = SimConfig(P_init=150e5, compressor_enabled=False, t_fire=0.0, t_end=600.0)
    for k, v in kw.items():
        obj, attr = c, k
        if "." in k:
            part, attr = k.split(".")
            obj = getattr(c, part)
        setattr(obj, attr, v)
    return c


# ---------------------------------------------------------------- I1
def inv1_area_ratio_altitude():
    alts = [0, 10_000, 20_000, 30_000]
    eps_grid = np.r_[1.0, 1.5, 2, 3, 4, 6, 8, 10, 14, 20, 28, 40, 55]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    best = {}
    for j, h in enumerate(alts):
        isp, imp = [], []
        for e in eps_grid:
            r = simulate(blowdown_cfg(altitude=h, **{"nozzle.eps": e}))
            isp.append(r["summary"]["avg_Isp"]); imp.append(r["summary"]["total_impulse"])
        isp = np.array(isp)
        k = int(np.argmax(isp))
        best[h] = {"eps_best": float(eps_grid[k]), "Isp_best": float(isp[k]),
                   "Isp_eps1": float(isp[0]), "Pa_kPa": blowdown_cfg(altitude=h).Pa / 1e3,
                   "eps_opt_initial": optimum_area_ratio(150e5, blowdown_cfg(altitude=h).Pa, 1.4)}
        lab = f"{h/1000:.0f} km (Pa = {best[h]['Pa_kPa']:.1f} kPa)"
        ax[0].plot(eps_grid, isp, LS[j], color=C[j], marker="o", ms=4, label=lab)
        ax[0].plot(eps_grid[k], isp[k], "*", color=C[j], ms=14, mec="k", mew=0.6)
        ax[1].plot(eps_grid, imp, LS[j], color=C[j], marker="o", ms=4, label=lab)
    ax[0].set(xscale="log", xlabel="Nozzle area ratio Ae/A*", ylabel="Blowdown-average Isp [s]",
              title="Average specific impulse (★ = best fixed nozzle)")
    ax[1].set(xscale="log", xlabel="Nozzle area ratio Ae/A*", ylabel="Total impulse [N·s]",
              title="Total impulse from one 150 bar charge")
    ax[1].legend(fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/I1_area_ratio_altitude.png"); plt.close(fig)

    # regime history for an over-sized nozzle at sea level
    r = simulate(blowdown_cfg(altitude=0, **{"nozzle.eps": 10}))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(r["t"], r["thrust"], color=C[0])
    cmap = {"underexpanded": "#cce3fd", "ideal": "#b8ecdf", "overexpanded": "#fde2c7",
            "shock_in_nozzle": "#f6c1b8", "subsonic": "#eeeeee"}
    t, reg = r["t"], r["regime"]
    start = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or reg[i] != reg[start]:
            ax.axvspan(t[start], t[i - 1], color=cmap.get(reg[start], "#fff"), lw=0)
            if t[i - 1] - t[start] > 0.08 * t[-1]:
                ax.text(0.5 * (t[start] + t[i - 1]), 0.85 * r["thrust"].max(),
                        reg[start].replace("_", " "), ha="center", fontsize=8)
            start = i
    ax.annotate("under-/ideally expanded\n(first 0.15 s)", xy=(0.1, r["thrust"].max() * 0.95),
                xytext=(1.2, r["thrust"].max() * 0.6), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set(xlabel="time [s]", ylabel="Thrust [N]", title="Sea level, Ae/A* = 10: nozzle regime during blowdown")
    fig.savefig(f"{OUT}/I1b_regime_history.png"); plt.close(fig)
    shock_start = next((t[i] for i, x in enumerate(reg) if x == "shock_in_nozzle"), None)
    RESULTS["I1"] = {"best": {str(k): v for k, v in best.items()}, "shock_start_eps10_sl": shock_start}


# ---------------------------------------------------------------- I2
def inv2_pressure_thickness():
    P_grid = np.linspace(25, 300, 12) * 1e5
    thick = [0.004, 0.006, 0.008]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    rows = []
    for j, t in enumerate(thick):
        I, SF, spec = [], [], []
        for P in P_grid:
            c = blowdown_cfg(P_init=P, **{"vessel.t": t, "vessel.burst_check": False})
            c.vessel.material = "Aluminum 6061-T6"
            r = simulate(c)
            s = r["summary"]
            I.append(s["total_impulse"]); SF.append(s["SF_min"]); spec.append(s["impulse_per_vessel_kg"])
            rows.append({"t_mm": t * 1e3, "P_bar": P / 1e5, "I": s["total_impulse"], "SF": s["SF_min"],
                         "I_per_kg": s["impulse_per_vessel_kg"], "mass": s["vessel_mass"]})
        lab = f"t = {t*1e3:.0f} mm ({c.vessel.wall_mass:.2f} kg)"
        if j == 0:   # impulse depends on P and V only, not on wall thickness
            ax[0].plot(P_grid / 1e5, I, color=C[0], marker="o", ms=4)
            ax[0].text(0.05, 0.9, "identical for every wall thickness\n(stored mass = PV/RT)",
                       transform=ax[0].transAxes, fontsize=8, va="top")
        ax[1].plot(P_grid / 1e5, SF, LS[j], color=C[j], label=lab)
        ok = np.array(SF) >= 1.5
        ax[2].plot(P_grid[ok] / 1e5, np.array(spec)[ok], LS[j], color=C[j], marker="o", ms=4, label=lab)
    ax[1].axhline(1.5, color="#555", lw=1, ls="--"); ax[1].text(30, 1.6, "required SF = 1.5", fontsize=8)
    ax[1].axhline(1.0, color="#c0392b", lw=1); ax[1].text(30, 1.07, "yield", fontsize=8, color="#c0392b")
    ax[0].set(xlabel="Charge pressure [bar]", ylabel="Total impulse [N·s]", title="Impulse vs. charge pressure")
    ax[1].set(xlabel="Charge pressure [bar]", ylabel="Minimum safety factor", title="Wall safety factor (Al 6061-T6)",
              ylim=(0, 8))
    ax[2].set(xlabel="Charge pressure [bar]", ylabel="Impulse per kg of vessel [N·s/kg]",
              title="Structural efficiency (SF ≥ 1.5 only)")
    ax[2].legend(fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/I2_pressure_thickness.png"); plt.close(fig)
    RESULTS["I2"] = rows


# ---------------------------------------------------------------- I3
def inv3_heat_transfer():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    rows = []
    for j, (name, h) in enumerate(HEAT_MODELS.items()):
        r = simulate(blowdown_cfg(P_init=200e5, **{"vessel.h_inner": h}))
        s = r["summary"]
        lab = name.split(" (")[0] + f" (h = {h:g})"
        ax[0].plot(r["t"], r["P"] / 1e5, LS[j], color=C[j], label=lab)
        ax[1].plot(r["t"], r["T"], LS[j], color=C[j], label=lab)
        ax[2].plot(r["t"], r["thrust"], LS[j], color=C[j], label=lab)
        rows.append({"model": name, "h": h, "I": s["total_impulse"], "T_min": s["T_min"],
                     "burn": s["burn_time"], "Isp": s["avg_Isp"]})
    ax[0].set(xlabel="time [s]", ylabel="Tank pressure [bar]", title="Pressure")
    ax[1].set(xlabel="time [s]", ylabel="Gas temperature [K]", title="Temperature")
    ax[2].set(xlabel="time [s]", ylabel="Thrust [N]", title="Thrust")
    ax[1].axhline(77, color="#888", lw=1, ls=":"); ax[1].text(1, 85, "N₂ boils at 1 atm (77 K)", fontsize=8)
    ax[2].legend(fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/I3_heat_transfer.png"); plt.close(fig)
    RESULTS["I3"] = rows


# ---------------------------------------------------------------- I4
def inv4_working_gas():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    rows = []
    for j, g in enumerate(GASES):
        r = simulate(blowdown_cfg(gas=g, P_init=150e5, altitude=0))
        s = r["summary"]
        ax[0].plot(r["t"], r["thrust"], LS[j], color=C[j], label=g)
        ax[1].plot(r["t"], np.where(r["mdot_out"] > 0, r["Isp"], np.nan), LS[j], color=C[j], label=g)
        rows.append({"gas": g, "k": GASES[g].k, "R": GASES[g].R, "m0_g": r["m"][0] * 1e3,
                     "I": s["total_impulse"], "Isp": s["avg_Isp"], "burn": s["burn_time"],
                     "F_peak": s["peak_thrust"], "T_min": s["T_min"]})
    ax[0].set(xlabel="time [s]", ylabel="Thrust [N]", title="Thrust (same tank, 150 bar)")
    ax[1].set(xlabel="time [s]", ylabel="Specific impulse [s]", title="Instantaneous Isp")
    x = np.arange(len(rows))
    ax[2].bar(x - 0.2, [r_["I"] for r_ in rows], 0.38, color=C[0], label="Total impulse [N·s]")
    ax[2].bar(x + 0.2, [r_["m0_g"] for r_ in rows], 0.38, color=C[1], label="Stored mass [g]")
    for xi, r_ in zip(x, rows):
        ax[2].text(xi - 0.2, r_["I"], f"{r_['I']:.0f}", ha="center", va="bottom", fontsize=8)
        ax[2].text(xi + 0.2, r_["m0_g"], f"{r_['m0_g']:.0f}", ha="center", va="bottom", fontsize=8)
    ax[2].set_xticks(x, [r_["gas"].split(" ")[0] for r_ in rows])
    ax[2].set(title="Impulse and propellant mass", ylim=(0, 1150)); ax[2].legend(fontsize=8, frameon=False, loc="upper right")
    ax[0].legend(fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/I4_working_gas.png"); plt.close(fig)
    RESULTS["I4"] = rows


# ---------------------------------------------------------------- I5
def inv5_compressor():
    """Charge an empty 5.4 L steel vessel to 200 bar with different compressor layouts.

    Total work is not a fair comparison on its own, because hot gas fills the
    tank with less mass. The fair metric is work per kg of gas stored.
    """
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    rows = []
    stages = [1, 2, 3, 4, 5, 6]
    gas = GASES["Nitrogen (N2)"]
    for j, (ic, ac, lab) in enumerate([(False, False, "No cooling"), (True, False, "Intercooled"),
                                       (True, True, "Intercooled + aftercooler")]):
        w, mass, Tmax = [], [], []
        for n in stages:
            c = SimConfig(P_init=101_325.0, P_cutoff=200e5, t_fire=None, t_end=3000)
            c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = n, ic, ac
            c.compressor.mdot = 0.005
            c.vessel.material, c.vessel.t = "Steel AISI 4130", 0.006
            c.vessel.burst_check = False
            r = simulate(c)
            k = np.where(r["P"] >= 0.999 * 200e5)[0][0]
            dm = r["m"][k] - r["m"][0]
            w.append(r["W_comp"][k] / dm / 1e3)
            mass.append(r["m"][k] * 1e3)
            Tmax.append(np.nanmax(r["T_discharge"][:k + 1]))
            j2 = np.searchsorted(r["t"], r["t"][k] + 120)
            rows.append({"cooling": lab, "stages": n, "W_kJ": r["W_comp"][k] / 1e3, "w_kJ_per_kg": w[-1],
                         "T_dis_max": Tmax[-1], "T_tank_at_cutoff": r["T"][k], "mass_g": mass[-1],
                         "t_fill": r["t"][k], "P_after_120s": r["P"][min(j2, len(r["P"]) - 1)] / 1e5})
        ax[0].plot(stages, w, LS[j], color=C[j], marker="o", label=lab)
        ax[1].plot(stages, mass, LS[j], color=C[j], marker="o", label=lab)
        ax[2].plot(stages, Tmax, LS[j], color=C[j], marker="o", label=lab)
    # Reversible isothermal benchmark for filling: the discharge pressure rises
    # with the tank pressure. Integrating dW = R T ln(P/P0) dm with dm = V dP/(R T)
    # from P0 to P2 and dividing by the stored mass gives
    #   w_min = R T [P2 ln(P2/P0) - P2 + P0] / (P2 - P0)
    P0_, P2_ = 101_325.0, 200e5
    w_iso = gas.R * 293.15 * (P2_ * np.log(P2_ / P0_) - P2_ + P0_) / (P2_ - P0_) / 1e3
    ax[0].axhline(w_iso, color="#555", ls="--", lw=1)
    ax[0].text(1, w_iso + 12, f"reversible isothermal filling limit = {w_iso:.0f} kJ/kg", fontsize=8)
    ax[2].axhline(450, color="#c0392b", lw=1); ax[2].text(1, 470, "discharge limit 450 K", fontsize=8, color="#c0392b")
    ax[0].set(xlabel="Number of stages", ylabel="Work per kg stored [kJ/kg]", title="Specific compressor work")
    ax[1].set(xlabel="Number of stages", ylabel="Gas stored at 200 bar [g]", title="Mass in tank when switch trips")
    ax[2].set(xlabel="Number of stages", ylabel="Max. discharge T [K]", title="Discharge temperature", yscale="log")
    ax[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.savefig(f"{OUT}/I5_compressor.png"); plt.close(fig)
    RESULTS["I5"] = {"rows": rows, "w_isothermal_kJ_per_kg": w_iso}


# ---------------------------------------------------------------- overview + validation
def overview_and_validation():
    c = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=150.0, t_end=400.0)
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 4, True, True
    c.compressor.mdot = 0.008
    r = simulate(c)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
    ax[0].plot(r["t"], r["P"] / 1e5, color=C[0]); ax[0].set(ylabel="P [bar]", title="Tank pressure")
    ax[1].plot(r["t"], r["T"], color=C[1], label="gas"); ax[1].plot(r["t"], r["Tw"], "--", color=C[2], label="wall")
    ax[1].set(ylabel="T [K]", title="Temperatures"); ax[1].legend(frameon=False, fontsize=8)
    ax[2].plot(r["t"], r["m"] * 1e3, color=C[0]); ax[2].set(ylabel="m [g]", title="Stored mass")
    ax[3].plot(r["t"], r["thrust"], color=C[0]); ax[3].set(ylabel="F [N]", title="Thrust")
    for a in ax:
        a.axvline(c.t_fire, color="#888", lw=1, ls=":"); a.set_xlabel("time [s]")
    fig.savefig(f"{OUT}/O1_mission_overview.png"); plt.close(fig)
    RESULTS["overview"] = {"summary": {k: float(v) for k, v in r["summary"].items()},
                           "validation": {k: float(v) for k, v in r["validation"].items()},
                           "events": [(float(t), m) for t, m in r["events"]]}

    v = validation.run_all(verbose=False)
    b = v["blowdown"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(b["t"], b["P_exact"] / 1e5, color="#bbbbbb", lw=6, label="exact")
    ax[0].plot(b["t"], b["P_num"] / 1e5, "--", color=C[0], label="simulator")
    ax[0].set(xlabel="time [s]", ylabel="P [bar]", title="Adiabatic blowdown (N₂, choked)")
    ax[0].legend(frameon=False)
    sol = [x for x in v["solver"]]
    for j, mth in enumerate(["LSODA", "RK45", "BDF", "DOP853"]):
        xs = [x["rtol"] for x in sol if x["method"] == mth]
        ys = [max(x["rel_diff"], 1e-12) for x in sol if x["method"] == mth]
        ax[1].plot(xs, ys, LS[j], color=C[j], marker="o", label=mth)
    ax[1].set(xscale="log", yscale="log", xlabel="relative tolerance rtol",
              ylabel="|I - I_ref| / I_ref", title="Total impulse vs. solver settings")
    ax[1].invert_xaxis(); ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(f"{OUT}/V_validation.png"); plt.close(fig)
    RESULTS["validation"] = {
        "nozzle_tables": v["nozzle_tables"],
        "nozzle_energy": v["nozzle_energy"],
        "blowdown_N2": b["max_rel_error"], "blowdown_He": v["blowdown_He"]["max_rel_error"],
        "filling": {k: float(v["filling"][k]) for k in ["max_rel_error_T", "max_rel_error_m", "T_limit_exact"]},
        "mission": {k: float(x) for k, x in v["mission"][0].items()},
        "solver": v["solver"],
    }


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    return o


if __name__ == "__main__":
    for f in [inv1_area_ratio_altitude, inv2_pressure_thickness, inv3_heat_transfer,
              inv4_working_gas, inv5_compressor, overview_and_validation]:
        print("running", f.__name__)
        f()
    with open(f"{OUT}/results.json", "w") as fh:
        json.dump(_clean(RESULTS), fh, indent=1)
    print("done ->", OUT)
