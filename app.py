"""Pressure-Fed Rocket Test Stand - an interactive thermodynamics virtual laboratory.

AME 310 Engineering Thermodynamics I - Final Project (Part F: SSSF + transient)

    Compressor (SSSF) -> Pressure vessel (transient CV) -> C-D nozzle (SSSF)

Run locally with:   streamlit run app.py

This file contains only the user interface. All thermodynamics lives in the
`thermo` package, mission logic in missions.py, plotting in viz.py and the
verification checks in validation.py.
"""
import copy
import time

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from thermo.gases import GASES
from thermo.vessel import MATERIALS, HEAT_MODELS
from thermo.simulation import SimConfig, simulate
from thermo.nozzle import optimum_area_ratio, REGIMES
from missions import MISSIONS, MISSION_BY_KEY, evaluate
import validation
import viz

st.set_page_config(page_title="Rocket Test Stand | Thermo Virtual Lab", page_icon="🚀", layout="wide")

PAGES = ["🏠 Main Menu", "🧪 Free Play", "🎯 Mission Mode", "⚖️ Comparison Mode",
         "✅ Validation Lab", "📘 Theory & Assumptions"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "mission_log" not in st.session_state:
    st.session_state.mission_log = {}


# =============================================================== controls
def _heat_label(h):
    for k, v in HEAT_MODELS.items():
        if abs(v - h) < 1e-9:
            return k
    return list(HEAT_MODELS)[1]


def build_controls(cfg: SimConfig, prefix: str, allowed=None, show_schedule=True):
    """Draw the equipment controls and write the chosen values into cfg.

    allowed: None = everything editable; otherwise a list of parameter names
    (as used in missions.py). Locked parameters are shown but disabled.
    """
    def lock(name):
        return allowed is not None and name not in allowed
    k = lambda name: f"{prefix}_{name}"

    tabs = st.tabs(["Working gas & site", "Pressure vessel", "Compressor", "Nozzle", "Test sequence"])
    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        cfg.gas = c1.selectbox("Working gas", list(GASES), index=list(GASES).index(cfg.gas),
                               key=k("gas"), disabled=lock("gas"))
        cfg.P_init = c2.slider("Initial tank pressure [bar]", 1.0, 300.0, float(cfg.P_init / 1e5), 1.0,
                               key=k("P_init"), disabled=lock("P_init")) * 1e5
        cfg.T_init = c3.slider("Initial tank temperature [K]", 250.0, 350.0, float(cfg.T_init), 1.0,
                               key=k("T_init"), disabled=lock("T_init"))
        cfg.altitude = c1.slider("Test-stand altitude [m]", 0.0, 30000.0, float(cfg.altitude), 500.0,
                                 key=k("altitude"), disabled=lock("altitude"),
                                 help="Sets the ambient (back) pressure with the US Standard Atmosphere.")
        c2.metric("Ambient pressure", f"{cfg.Pa / 1e3:.2f} kPa")
        g = GASES[cfg.gas]
        c3.metric("Gas properties", f"k = {g.k:.3f}", f"R = {g.R:.1f} J/kg·K", delta_color="off")
    with tabs[1]:
        v = cfg.vessel
        c1, c2, c3 = st.columns(3)
        v.material = c1.selectbox("Wall material", list(MATERIALS), index=list(MATERIALS).index(v.material),
                                  key=k("material"), disabled=lock("vessel.material"))
        v.r = c2.slider("Inner radius [cm]", 2.0, 15.0, float(v.r * 100), 0.5, key=k("r"),
                        disabled=lock("vessel.r")) / 100
        v.L = c3.slider("Cylinder length [cm]", 0.0, 100.0, float(v.L * 100), 1.0, key=k("L"),
                        disabled=lock("vessel.L")) / 100
        v.t = c1.slider("Wall thickness [mm]", 1.0, 20.0, float(v.t * 1000), 0.5, key=k("t"),
                        disabled=lock("vessel.t")) / 1000
        hm = c2.selectbox("Wall heat-transfer model", list(HEAT_MODELS),
                          index=list(HEAT_MODELS).index(_heat_label(v.h_inner)),
                          key=k("hmodel"), disabled=lock("vessel.h_inner"))
        v.h_inner = HEAT_MODELS[hm]
        c3.metric("Volume", f"{v.volume * 1e3:.2f} L")
        c3.metric("Vessel mass", f"{v.wall_mass:.2f} kg")
        c2.metric("Max. pressure at SF = %.1f" % v.SF_min, f"{v.max_pressure(v.SF_min) / 1e5:.0f} bar")
        if not v.thin_wall_ok:
            st.warning(f"r/t = {v.r / v.t:.1f} < 10 - thin-wall stress formulas lose accuracy.")
    with tabs[2]:
        c = cfg.compressor
        c1, c2, c3 = st.columns(3)
        cfg.compressor_enabled = c1.toggle("Compressor ON", value=cfg.compressor_enabled, key=k("comp_on"),
                                           disabled=lock("compressor_enabled"))
        c.mdot = c1.slider("Mass flow [g/s]", 1.0, 200.0, float(c.mdot * 1000), 1.0, key=k("mdot"),
                           disabled=lock("compressor.mdot")) / 1000
        c.eta = c2.slider("Isentropic efficiency per stage", 0.50, 0.95, float(c.eta), 0.01, key=k("eta"),
                          disabled=lock("compressor.eta"))
        c.stages = int(c2.number_input("Number of stages", 1, 6, int(c.stages), key=k("stages"),
                                       disabled=lock("compressor.stages")))
        c.intercool = c3.checkbox("Intercooling between stages", value=c.intercool, key=k("ic"),
                                  disabled=lock("compressor.intercool"))
        c.aftercool = c3.checkbox("Aftercooler to 300 K", value=c.aftercool, key=k("ac"),
                                  disabled=lock("compressor.aftercool"))
        cfg.P_cutoff = c3.slider("Pressure switch (cut-off) [bar]", 5.0, 300.0, float(cfg.P_cutoff / 1e5), 5.0,
                                 key=k("cutoff"), disabled=lock("P_cutoff")) * 1e5
        cfg.run_compressor_during_fire = c1.checkbox("Keep compressor running during firing",
                                                     value=cfg.run_compressor_during_fire, key=k("cdf"),
                                                     disabled=lock("run_compressor_during_fire"))
    with tabs[3]:
        n = cfg.nozzle
        c1, c2, c3 = st.columns(3)
        n.d_throat = c1.slider("Throat diameter [mm]", 1.0, 12.0, float(n.d_throat * 1000), 0.25,
                               key=k("dt"), disabled=lock("nozzle.d_throat")) / 1000
        n.eps = c2.slider("Area ratio Ae/A*", 1.0, 60.0, float(n.eps), 0.5, key=k("eps"),
                          disabled=lock("nozzle.eps"))
        n.Cd = c3.slider("Discharge coefficient Cd", 0.85, 1.0, float(n.Cd), 0.01, key=k("cd"),
                         disabled=lock("nozzle.Cd"))
        g = GASES[cfg.gas]
        eps_opt = optimum_area_ratio(max(cfg.P_init, cfg.P_cutoff), cfg.Pa, g.k)
        st.caption(f"Area ratio that would expand the initial tank pressure exactly to ambient: "
                   f"**{eps_opt:.1f}**  (it falls as the tank empties).")
    with tabs[4]:
        if show_schedule:
            c1, c2, c3 = st.columns(3)
            fire = c1.checkbox("Open main valve during the run", value=cfg.t_fire is not None, key=k("fire"),
                               disabled=lock("t_fire"))
            tf = c2.number_input("Main valve opens at t [s]", 0.0, 3000.0,
                                 float(cfg.t_fire if cfg.t_fire is not None else 0.0), 5.0,
                                 key=k("tfire"), disabled=lock("t_fire") or not fire)
            cfg.t_fire = tf if fire else None
            cfg.t_end = c3.number_input("Maximum run time [s]", 5.0, 3600.0, float(cfg.t_end), 10.0,
                                        key=k("tend"), disabled=lock("t_end"))
        else:
            st.info("The test sequence is fixed by the mission.")
    return cfg


# =============================================================== results
def performance_panel(res):
    s = res["summary"]
    c = st.columns(6)
    c[0].metric("Peak pressure", f"{s['P_max_bar']:.1f} bar")
    c[1].metric("Min. safety factor", f"{s['SF_min']:.2f}")
    c[2].metric("Total impulse", f"{s['total_impulse']:.0f} N·s")
    c[3].metric("Average Isp", f"{s['avg_Isp']:.1f} s")
    c[4].metric("Compressor work", f"{s['comp_work_kJ']:.1f} kJ")
    c[5].metric("Burn time", f"{s['burn_time']:.1f} s")
    c = st.columns(6)
    c[0].metric("Peak thrust", f"{s['peak_thrust']:.1f} N")
    c[1].metric("Gas T range", f"{s['T_min']:.0f}–{s['T_max']:.0f} K")
    c[2].metric("Max. compressor T", "–" if not np.isfinite(s["comp_T_max"]) else f"{s['comp_T_max']:.0f} K")
    c[3].metric("Mass charged / expelled", f"{s['mass_charged'] * 1e3:.0f} / {s['mass_expelled'] * 1e3:.0f} g")
    c[4].metric("Mass balance error", f"{res['validation']['mass_residual_rel']:.1e}")
    c[5].metric("Energy balance error", f"{res['validation']['energy_residual_rel']:.1e}")
    if res["status"] == "VESSEL YIELDED":
        st.error("💥 " + res["warnings"][0])
    for w in res["warnings"][(1 if res["status"] == "VESSEL YIELDED" else 0):]:
        st.warning("⚠️ " + w)
    if not res["warnings"]:
        st.success("✅ All operating limits respected.")
    if res["events"]:
        with st.expander("Event log"):
            for t, msg in res["events"]:
                st.write(f"**t = {t:.2f} s** - {msg}")


def playback(res, key):
    """Animated system diagram with play / pause / reset controls.

    The time-index slider is the single source of truth for the displayed
    instant. Play advances it in a loop; pressing any button (e.g. Pause)
    makes Streamlit rerun the script, which stops the loop where it is.
    """
    n = len(res["t"])
    sk = f"{key}_slider"
    if sk not in st.session_state or st.session_state[sk] > n - 1:
        st.session_state[sk] = 0
    P_max = max(res["P"].max(), res["config"].P_cutoff)
    F_max = max(res["thrust"].max(), 1.0)
    c1, c2, c3, c4 = st.columns([1, 1, 1, 5])
    play = c1.button("▶ Play", key=f"{key}_play")
    c2.button("⏸ Pause", key=f"{key}_pause")
    if c3.button("⏮ Reset", key=f"{key}_reset"):
        st.session_state[sk] = 0
    speed = c4.select_slider("Playback speed", [1, 2, 5, 10, 20], value=5, key=f"{key}_speed")
    holder = st.empty()
    if play:
        start = st.session_state[sk] if st.session_state[sk] < n - 1 else 0
        step = speed * max(1, n // 300)
        for i in list(range(start, n, step)) + [n - 1]:
            with holder:
                components.html(viz.system_svg(viz.state_at(res, i), res["config"], P_max, F_max), height=320)
            st.session_state[sk] = i
            time.sleep(0.04)
    idx = st.slider("Time index", 0, n - 1, key=sk)
    st.caption(f"Showing t = {res['t'][idx]:.2f} s of {res['t'][-1]:.1f} s")
    with holder:
        components.html(viz.system_svg(viz.state_at(res, idx), res["config"], P_max, F_max), height=320)


def results_block(res, key, label="Run"):
    playback(res, key)
    st.subheader("Performance feedback")
    performance_panel(res)
    t1, t2, t3, t4 = st.tabs(["Time histories", "Nozzle regime", "Process path (T-s, P-v)", "Energy balance"])
    with t1:
        st.plotly_chart(viz.history_figure({label: res}), key=f"{key}_hist")
    with t2:
        st.plotly_chart(viz.regime_strip(res), key=f"{key}_reg")
        st.caption("Regimes are found by comparing ambient pressure with the three critical exit "
                   "pressures of the nozzle (subsonic-choked, normal shock at exit, design).")
    with t3:
        st.plotly_chart(viz.ts_figure({label: res}), key=f"{key}_ts")
    with t4:
        st.plotly_chart(viz.energy_figure(res), key=f"{key}_en")
    df = pd.DataFrame({k: res[k] for k in ["t", "P", "T", "Tw", "m", "mdot_in", "mdot_out", "thrust",
                                           "Isp", "SF", "comp_power"]})
    df["phase"], df["regime"] = res["phase"], res["regime"]
    st.download_button("Download time history (CSV)", df.to_csv(index=False), f"{key}_run.csv",
                       key=f"{key}_dl")


# =============================================================== pages
def page_home():
    st.title("🚀 Pressure-Fed Rocket Test Stand")
    st.markdown("#### An interactive thermodynamics virtual laboratory - AME 310 Final Project")
    st.markdown(
        "Operate a cold-gas rocket test stand built from three thermodynamic devices:\n\n"
        "1. **Multistage compressor** (steady-state, steady-flow) charges the run tank from the atmosphere.\n"
        "2. **Pressure vessel** (transient control volume) stores the gas; its mass, pressure and temperature "
        "change with time, and its wall stress is monitored against the material yield strength.\n"
        "3. **Converging-diverging nozzle** (steady-state, steady-flow) expands the gas to produce thrust, "
        "switching between subsonic, shock-in-nozzle, over-, ideally- and under-expanded operation.\n")
    demo = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=200.0, t_end=400.0)
    demo.compressor.stages, demo.compressor.intercool, demo.compressor.aftercool = 4, True, True
    demo.compressor.mdot = 0.006
    res = cached_run(demo)
    i = int(np.argmax(res["thrust"]))
    components.html(viz.system_svg(viz.state_at(res, i), demo, res["P"].max(), res["thrust"].max()),
                    height=320)
    st.markdown("### Choose a module")
    cols = st.columns(3)
    blurbs = [
        ("🧪 Free Play", "Change any operating condition and run unlimited experiments."),
        ("🎯 Mission Mode", "Five engineering challenges graded on real performance criteria."),
        ("⚖️ Comparison Mode", "Run two cases side by side and compare every property."),
        ("✅ Validation Lab", "Check the model against exact solutions and conservation laws."),
        ("📘 Theory & Assumptions", "Governing equations, assumptions and numerical methods."),
    ]
    for j, (pg, text) in enumerate(blurbs):
        with cols[j % 3]:
            st.markdown(f"**{pg}**  \n{text}")
            if st.button("Open", key=f"open_{j}"):
                st.session_state.page = [p for p in PAGES if p.endswith(pg.split(' ', 1)[1])][0]
                st.rerun()


@st.cache_data(show_spinner=False, max_entries=64)
def _run_cached(cfg_repr, _cfg):
    return simulate(_cfg)


def cached_run(cfg):
    return _run_cached(repr(cfg), copy.deepcopy(cfg))


def page_free_play():
    st.title("🧪 Free Play")
    st.caption("No restrictions - build any test sequence. Changes take effect when you press Run.")
    if "fp_cfg" not in st.session_state:
        cfg = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=200.0, t_end=400.0)
        cfg.compressor.stages, cfg.compressor.intercool = 3, True
        cfg.compressor.mdot = 0.006
        st.session_state.fp_cfg = cfg
    cfg = build_controls(copy.deepcopy(st.session_state.fp_cfg), "fp")
    if st.button("🔥 Run simulation", type="primary", key="fp_run"):
        with st.spinner("Integrating mass and energy equations..."):
            st.session_state.fp_res = simulate(cfg)
            st.session_state.fp_cfg = cfg
            st.session_state.fp_viz_idx = 0
        runs = st.session_state.setdefault("fp_history", [])
        s = st.session_state.fp_res["summary"]
        runs.append({"run": len(runs) + 1, "gas": cfg.gas, "P_peak [bar]": round(s["P_max_bar"], 1),
                     "impulse [N s]": round(s["total_impulse"], 1), "avg Isp [s]": round(s["avg_Isp"], 1),
                     "SF min": round(s["SF_min"], 2), "comp. work [kJ]": round(s["comp_work_kJ"], 1),
                     "status": st.session_state.fp_res["status"]})
    if "fp_res" in st.session_state:
        results_block(st.session_state.fp_res, "fp_viz")
        st.subheader("Run log (this session)")
        st.dataframe(pd.DataFrame(st.session_state.fp_history), hide_index=True)


def page_missions():
    st.title("🎯 Mission Mode")
    titles = [m.title for m in MISSIONS]
    sel = st.selectbox("Select a mission", titles, key="mission_sel")
    m = MISSIONS[titles.index(sel)]
    st.info(f"**Briefing:** {m.briefing}")
    with st.expander("Engineering hint"):
        st.write(m.hint)
    base = SimConfig()
    m.setup(base)
    st.caption("Greyed-out controls are fixed by the mission.")
    cfg = build_controls(base, "ms_" + m.key, allowed=m.controls, show_schedule=False)
    if st.button("🚀 Attempt mission", type="primary", key=f"run_{m.key}"):
        with st.spinner("Running..."):
            res = simulate(cfg)
            ev = evaluate(m, res, cfg)
        st.session_state[f"mres_{m.key}"] = (res, ev)
        best = st.session_state.mission_log.get(m.key)
        if ev["passed"] and (best is None or ev["score"] > best):
            st.session_state.mission_log[m.key] = ev["score"]
    if f"mres_{m.key}" in st.session_state:
        res, ev = st.session_state[f"mres_{m.key}"]
        if ev["passed"]:
            st.success(f"✅ MISSION PASSED - engineering score {100 * ev['score']:.1f} %  ({ev['score_label']})")
        else:
            st.error(f"❌ MISSION FAILED - performance would have scored {100 * ev['raw_score']:.1f} % "
                     f"({ev['score_label']}) but at least one requirement was not met.")
        st.table(pd.DataFrame([{"Requirement": c.label, "Achieved": f"{c.value:.3g} {c.unit}",
                                "Target": c.target, "Result": "✅" if c.passed else "❌"}
                               for c in ev["criteria"]]))
        results_block(res, f"ms_viz_{m.key}", label=m.title)
    st.subheader("Mission progress")
    st.dataframe(pd.DataFrame([{"Mission": mm.title,
                                "Best passing score": (f"{100 * st.session_state.mission_log[mm.key]:.1f} %"
                                                       if mm.key in st.session_state.mission_log else "-")}
                               for mm in MISSIONS]), hide_index=True)


def page_compare():
    st.title("⚖️ Comparison Mode")
    st.caption("Configure two cases and run them together. Differences are reported as B - A.")
    cases = {}
    cols = st.columns(2)
    for label, col, defaults in [("A", cols[0], dict(gas="Nitrogen (N2)")), ("B", cols[1], dict(gas="Helium (He)"))]:
        with col:
            st.markdown(f"### Case {label}")
            cfg = SimConfig(P_init=150e5, compressor_enabled=False, t_fire=0.0, t_end=300.0, **defaults)
            cases[label] = build_controls(cfg, f"cmp{label}")
    if st.button("Run both cases", type="primary", key="cmp_run"):
        st.session_state.cmp = {k: simulate(v) for k, v in cases.items()}
    if "cmp" in st.session_state:
        res = st.session_state.cmp
        st.plotly_chart(viz.history_figure({f"Case {k}": v for k, v in res.items()}))
        metrics = [("total_impulse", "Total impulse [N s]"), ("avg_Isp", "Average Isp [s]"),
                   ("burn_time", "Burn time [s]"), ("SF_min", "Min. safety factor"),
                   ("comp_work_kJ", "Compressor work [kJ]")]
        st.plotly_chart(viz.bar_compare({f"Case {k}": v["summary"] for k, v in res.items()}, metrics))
        rows = []
        keys = [("P_max_bar", "Peak pressure [bar]"), ("T_min", "Min. gas T [K]"), ("T_max", "Max. gas T [K]"),
                ("mass_charged", "Mass charged [kg]"), ("mass_expelled", "Mass expelled [kg]"),
                ("total_impulse", "Total impulse [N s]"), ("peak_thrust", "Peak thrust [N]"),
                ("avg_Isp", "Average Isp [s]"), ("burn_time", "Burn time [s]"),
                ("comp_work_kJ", "Compressor work [kJ]"), ("Q_cool_kJ", "Heat removed by coolers [kJ]"),
                ("SF_min", "Min. safety factor"), ("vessel_mass", "Vessel mass [kg]")]
        for k_, name in keys:
            a, b = res["A"]["summary"][k_], res["B"]["summary"][k_]
            rows.append({"Quantity": name, "Case A": f"{a:.4g}", "Case B": f"{b:.4g}",
                         "B - A": f"{b - a:+.4g}",
                         "Change": f"{100 * (b - a) / a:+.1f} %" if a not in (0,) and np.isfinite(a) else "-"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.plotly_chart(viz.ts_figure({f"Case {k}": v for k, v in res.items()}))


@st.cache_data(show_spinner=False)
def _validation():
    return validation.run_all(verbose=False)


def page_validation():
    st.title("✅ Validation Lab")
    st.markdown("The model is checked against independent results. Every number below is recomputed live.")
    v = _validation()
    st.subheader("V1 - Nozzle relations vs. compressible-flow tables (k = 1.4)")
    st.dataframe(pd.DataFrame([{"Check": x["check"], "Model": f"{x['computed']:.4f}",
                                "Table": f"{x['reference']:.4f}", "Relative error": f"{x['rel_error']:.1e}"}
                               for x in v["nozzle_tables"]]), hide_index=True)
    st.subheader("V2 - Nozzle steady-flow energy equation  h₀ = hₑ + Vₑ²/2")
    st.dataframe(pd.DataFrame([{"P0 [bar]": x["P0_bar"], "Regime": REGIMES[x["regime"]],
                                "Relative residual": f"{x['rel_residual']:.1e}"} for x in v["nozzle_energy"]]),
                 hide_index=True)
    st.subheader("V3 - Adiabatic blowdown vs. exact solution")
    st.latex(r"\frac{P}{P_0}=\left[1+\frac{k-1}{2}\,\frac{\Gamma A^{*}\sqrt{RT_0}}{V}\,t\right]^{-\frac{2k}{k-1}}")
    import plotly.graph_objects as go
    b = v["blowdown"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b["t"], y=b["P_exact"] / 1e5, name="Exact", line=dict(width=6, color="#bbb")))
    fig.add_trace(go.Scatter(x=b["t"], y=b["P_num"] / 1e5, name="Simulator", line=dict(dash="dash", color="#2a6fdb")))
    fig.update_layout(height=320, xaxis_title="t [s]", yaxis_title="P [bar]", template="plotly_white")
    st.plotly_chart(fig)
    st.write(f"Maximum relative error while choked: N₂ **{b['max_rel_error']:.1e}**, "
             f"He **{v['blowdown_He']['max_rel_error']:.1e}**")
    st.subheader("V4 - Adiabatic filling vs. exact solution")
    f = v["filling"]
    st.write(f"Temperature error **{f['max_rel_error_T']:.1e}**, mass error **{f['max_rel_error_m']:.1e}**. "
             f"Filling an evacuated tank adiabatically drives T toward k·T_in = {f['T_limit_exact']:.0f} K.")
    st.subheader("V5 - Conservation for a full charge-and-fire mission")
    st.dataframe(pd.DataFrame([{"Check": k_, "Relative residual": f"{val:.1e}"}
                               for k_, val in v["mission"][0].items() if k_.endswith("rel")]),
                 hide_index=True)
    st.subheader("V6 - Solver and tolerance independence (total impulse)")
    df = pd.DataFrame(v["solver"])
    df["rel_diff"] = df["rel_diff"].map(lambda x: f"{x:.1e}")
    st.dataframe(df, hide_index=True)


def page_theory():
    st.title("📘 Theory & Assumptions")
    st.subheader("Governing equations")
    st.markdown("**Pressure vessel - transient control volume**")
    st.latex(r"\frac{dm_{cv}}{dt}=\dot m_{in}-\dot m_{out}")
    st.latex(r"\frac{d(m u)_{cv}}{dt}=\dot Q_{wall}+\dot m_{in}h_{in}-\dot m_{out}h_{cv}")
    st.latex(r"P=\frac{mRT}{V},\qquad u=c_vT,\qquad h=c_pT")
    st.markdown("**Compressor - SSSF, N stages**")
    st.latex(r"T_{2s}=T_1\,r^{(k-1)/k},\quad T_2=T_1+\frac{T_{2s}-T_1}{\eta_c},\quad \dot W=\dot m\,c_p\sum(T_2-T_1)")
    st.markdown("**Nozzle - SSSF, isentropic with normal shocks**")
    st.latex(r"\dot m=C_d\,\Gamma\,\frac{A^*P_0}{\sqrt{RT_0}},\quad \Gamma=\sqrt{k}\left(\frac{2}{k+1}\right)^{\frac{k+1}{2(k-1)}}")
    st.latex(r"h_0=h_e+\frac{V_e^2}{2},\qquad F=\dot m V_e+(P_e-P_a)A_e,\qquad I_{sp}=\frac{F}{\dot m g_0}")
    st.markdown("**Vessel wall - thin-wall stresses**")
    st.latex(r"\sigma_h=\frac{Pr}{t},\quad \sigma_a=\frac{Pr}{2t},\quad SF=\frac{S_y}{\sigma_{vm}}")
    st.subheader("Modeling assumptions")
    st.markdown("""
* Ideal gas with constant specific heats (N₂, air, He; Borgnakke & Sonntag Table A.5).
* Uniform pressure and temperature inside the tank at every instant (well-mixed control volume).
* Compressor and nozzle are **quasi-steady**: they respond instantly to the current tank state because their
  gas residence time (ms) is far shorter than the tank time constant (s).
* Compressor stages are adiabatic with a constant isentropic efficiency; intercoolers/aftercooler return the gas
  to a fixed temperature with negligible pressure drop.
* Nozzle flow is adiabatic and quasi-one-dimensional; isentropic except across a single normal shock.
  Stagnation conditions equal tank conditions (negligible tank velocity).
* Kinetic and potential energy inside the tank and pipes are negligible; no leakage; valves open instantly.
* Wall heat transfer: convection with a chosen coefficient to a lumped-capacitance wall, which itself
  exchanges heat with ambient air (h = 10 W/m²K).
* Structural check uses thin-wall theory (valid for r/t ≥ 10) and the von Mises criterion.
""")
    st.subheader("Numerical methods")
    st.markdown("""
* The transient tank equations are integrated with `scipy.integrate.solve_ivp` (LSODA, adaptive step,
  rtol = 1e-8). LSODA switches automatically between Adams (non-stiff) and BDF (stiff) methods.
* Discrete events - pressure switch, valve opening, tank depletion, wall yield - are located exactly with
  the solver's root-finding event detection, and integration restarts from the event state.
* The supersonic/subsonic Mach number for a given area ratio and the shock location are found with
  Brent's bracketed root-finding method (`scipy.optimize.brentq`).
* Running integrals of mass, enthalpy, heat, work and impulse are integrated alongside the state so that
  conservation can be checked to machine precision after every run.
""")


# =============================================================== router
with st.sidebar:
    st.markdown("## 🚀 Test Stand")
    choice = st.radio("Navigate", PAGES, index=PAGES.index(st.session_state.page))
    if choice != st.session_state.page:
        st.session_state.page = choice
        st.rerun()
    st.markdown("---")
    st.caption("Compressor (SSSF) → Pressure vessel (transient) → C-D nozzle (SSSF)")
    st.caption("AME 310 · Engineering Thermodynamics I")

{
    PAGES[0]: page_home, PAGES[1]: page_free_play, PAGES[2]: page_missions,
    PAGES[3]: page_compare, PAGES[4]: page_validation, PAGES[5]: page_theory,
}[st.session_state.page]()
