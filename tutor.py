"""Engineering tutor.

analyze() reads a finished run and explains what happened with the governing
equation, the numbers from this run, and what an engineer would change. It is
deterministic, so every explanation is traceable to the model.

ask() answers free-form questions. If an Anthropic API key is configured in the
Streamlit secrets (ANTHROPIC_API_KEY), the question is sent to Claude together
with a summary of the current run; otherwise a built-in glossary is searched.
"""
import json
import numpy as np

from thermo.nozzle import optimum_area_ratio


def _f(x, n=3):
    return f"{x:.{n}g}"


def analyze(res):
    cfg, s, gas = res["config"], res["summary"], res["gas"]
    v, comp = cfg.vessel, cfg.compressor
    out = []   # (level, title, explanation)
    # ---------------------------------------------------------------- structure
    st_max = v.stresses(s["P_max_bar"] * 1e5 - cfg.Pa)
    if res["status"] == "VESSEL YIELDED":
        out.append(("alarm", "The vessel failed",
                    f"The governing stress reached the material limit ({st_max['mode']}). For a thin-walled "
                    f"cylinder σ_h = P r / t, so stress grows linearly with pressure. With this wall the maximum "
                    f"allowable pressure at SF {v.SF_min:.1f} is {v.max_pressure(v.SF_min) / 1e5:.0f} bar. "
                    "Lower the pressure switch or redesign the wall (thicker, stronger material, or a composite overwrap)."))
    elif s["SF_min"] < v.SF_min:
        out.append(("warn", "Safety factor below requirement",
                    f"Minimum SF {_f(s['SF_min'])} < {v.SF_min:.1f}. Peak pressure {s['P_max_bar']:.0f} bar; the "
                    f"allowable at SF {v.SF_min:.1f} is {v.max_pressure(v.SF_min) / 1e5:.0f} bar."))
    else:
        out.append(("ok", "Structure",
                    f"Minimum SF {_f(s['SF_min'])} (governed by {st_max['mode']}), required {v.SF_min:.1f}. "
                    f"Vessel mass {v.wall_mass:.2f} kg."))
    if v.is_composite:
        share = v.liner_share()
        out.append(("info", "How the composite wall carries load",
                    f"Netting analysis: the fibres carry the membrane forces N_h = P r and N_a = P r/2. In a balanced "
                    f"hoop + helical (±{v.helix_deg:.0f}°) laminate the fibre stress is σ_f = 1.5 P r / t_c, "
                    f"so the layup is {100 * v.ply_split['hoop']:.0f} % hoop and {100 * v.ply_split['helical']:.0f} % "
                    f"helical plies by thickness. "
                    + (f"The bonded metal liner takes {100 * share:.0f} % of the hoop load (equal hoop strain), "
                       f"which is why a Type III liner can yield before the fibres burst."
                       if not v.is_type4 else "The polymer liner is only a gas barrier and carries no load.")))
        viol = v.service_window_violations(s["T_min"], s["T_max"])
        for w in viol:
            out.append(("warn", "Composite service temperature", w + " During blowdown T/T₀ ≈ (P/P₀)^((k−1)/k); "
                        "heat transfer from the wall or a lower charge pressure keeps the gas warmer. During filling "
                        "the contents heat toward k·T_in; aftercooling and a slower fill limit this."))
    # ---------------------------------------------------------------- compressor
    if np.isfinite(s["comp_T_max"]) and s["comp_work_kJ"] > 0:
        r_stage = (s["P_max_bar"] * 1e5 / cfg.Pa) ** (1 / comp.stages)
        msg = (f"{comp.stages} stage(s), pressure ratio per stage up to {r_stage:.1f}, peak discharge "
               f"{s['comp_T_max']:.0f} K (limit {comp.T_limit:.0f} K). Each stage: T₂ = T₁ + T₁(r^((k−1)/k) − 1)/η.")
        if s["comp_T_max"] > comp.T_limit:
            out.append(("warn", "Compressor too hot", msg + " Add stages and intercooling: splitting the ratio "
                        "lowers each stage's temperature rise and moves the process toward isothermal compression."))
        else:
            m_in = s["mass_charged"]
            if m_in > 0:
                W_min = m_in * gas.R * comp.T_in * np.log(max(s["P_max_bar"] * 1e5, cfg.Pa * 1.0001) / cfg.Pa)
                out.append(("ok", "Compressor", msg + f" Isothermal efficiency W_min/W = "
                            f"{100 * W_min / (s['comp_work_kJ'] * 1e3):.0f} %."))
    # ---------------------------------------------------------------- nozzle
    if s["burn_time"] > 0:
        regs = [x for x, p in zip(res["regime"], res["phase"]) if p == "FIRE"]
        frac = {k: regs.count(k) / max(len(regs), 1) for k in set(regs)}
        P_mean = np.mean([P for P, p in zip(res["P"], res["phase"]) if p == "FIRE"])
        eps_mean = optimum_area_ratio(P_mean, cfg.Pa, gas.k)
        txt = (f"Burn {s['burn_time']:.1f} s, total impulse {s['total_impulse']:.0f} N·s, average Isp "
               f"{s['avg_Isp']:.1f} s. Regimes over the burn: "
               + ", ".join(f"{k.replace('_', ' ')} {100 * v_:.0f} %" for k, v_ in sorted(frac.items(), key=lambda a: -a[1]))
               + f". The area ratio that ideally expands the mean tank pressure ({P_mean / 1e5:.0f} bar) is "
                 f"{eps_mean:.1f}; yours is {cfg.nozzle.eps:.1f}.")
        if frac.get("shock_in_nozzle", 0) + frac.get("overexpanded", 0) > 0.6 and cfg.nozzle.eps > 1.5 * eps_mean:
            out.append(("warn", "Nozzle over-expanded", txt + " Thrust F = ṁVₑ + (Pₑ − Pₐ)Aₑ: when Pₑ < Pₐ the pressure "
                        "term is negative. A smaller area ratio would deliver more impulse here."))
        elif frac.get("underexpanded", 0) > 0.6 and cfg.nozzle.eps < 0.6 * eps_mean:
            out.append(("info", "Nozzle under-expanded", txt + " Energy is left in the exhaust as excess pressure; "
                        "a larger area ratio would convert more of it into kinetic energy."))
        else:
            out.append(("ok", "Nozzle", txt))
        if s["T_min"] < 150:
            out.append(("warn", "Cold gas", f"The tank gas reached {s['T_min']:.0f} K. As the remaining gas expands "
                        "it does flow work pushing the exiting gas out, so its internal energy falls "
                        "(nearly isentropic). Below ~150 K real-gas effects grow and nitrogen can condense at 77 K."))
    # ---------------------------------------------------------------- energy
    if res["validation"]["energy_residual_rel"] < 1e-6:
        out.append(("ok", "First-law check", "Mass and energy balances close to "
                    f"{res['validation']['energy_residual_rel']:.0e}: dU = H_in − H_out + Q_wall holds for this run."))
    return out


GLOSSARY = {
    "choked": "The throat is choked when P₀/Pₐ exceeds ((k+1)/2)^(k/(k−1)) ≈ 1.89 for k = 1.4. Then M = 1 at the throat "
              "and ṁ = Γ A* P₀/√(RT₀) depends only on the tank state, not on the back pressure.",
    "first law": "Transient control volume: d(mu)/dt = Q̇ + ṁ_in h_in − ṁ_out h_out − Ẇ. Entering gas brings enthalpy "
                 "(u + Pv), so filling heats the tank; leaving gas removes enthalpy, so blowdown cools it.",
    "netting": "Netting analysis assumes only the fibres carry load. For a cylinder N_h = Pr and N_a = Pr/2; a balanced "
               "hoop + helical laminate has fibre stress 1.5 P r / t_c, the same as geodesic winding at 54.7°.",
    "copv": "A composite overwrapped pressure vessel (COPV) has a thin liner (metal: Type III, polymer: Type IV) wrapped "
            "in carbon fibre/epoxy. It is 2-4 times lighter than a metal tank but must be kept inside the resin's "
            "temperature window and protected from impact damage and stress rupture.",
    "intercool": "Intercooling returns the gas to the inlet temperature between stages. With N equal stages the work "
                 "approaches the isothermal minimum W = mRT ln(P₂/P₁) as N grows.",
    "isp": "Specific impulse Isp = F/(ṁ g₀) is thrust per unit weight flow. For a cold-gas system Isp grows with √(RT₀): "
           "helium (high R) gives about twice the Isp of nitrogen.",
    "shock": "If the ambient pressure is above the nozzle's design exit pressure, the flow is over-expanded. Above the "
             "'shock at exit' pressure a normal shock moves into the diverging section and the exit flow is subsonic.",
    "safety factor": "SF = strength / applied stress. Metals use yield (von Mises); COPVs use fibre burst strength. "
                     "Flight COPVs typically need a burst factor of 1.5 (AIAA S-081).",
}


def ask(question: str, res=None, api_key: str = None, model: str = "claude-sonnet-5-5"):
    q = question.lower()
    if api_key:
        try:
            import requests
            ctx = ""
            if res is not None:
                s = {k: (float(v) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else str(v))
                     for k, v in res["summary"].items()}
                ctx = "Current run summary: " + json.dumps(s) + "\nWarnings: " + "; ".join(res["warnings"])
            body = {"model": model, "max_tokens": 600,
                    "system": "You are an engineering tutor for an AME 310 thermodynamics virtual lab of a pressure-fed "
                              "cold-gas rocket test stand (compressor SSSF, tank transient CV, C-D nozzle SSSF, metal or "
                              "composite COPV tanks). Explain with the governing equations, short and precise.",
                    "messages": [{"role": "user", "content": ctx + "\n\nQuestion: " + question}]}
            r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=40,
                              headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                                       "content-type": "application/json"})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json().get("content", []))
        except Exception as e:     # fall back to the glossary
            fallback = f"(AI tutor unavailable: {e}.) "
    else:
        fallback = ""
    hits = [v for k, v in GLOSSARY.items() if any(w in q for w in k.split())]
    if hits:
        return fallback + "\n\n".join(hits)
    return fallback + ("Try asking about: " + ", ".join(GLOSSARY) + ". Or open the run analysis above, which "
                       "explains this run term by term.")
