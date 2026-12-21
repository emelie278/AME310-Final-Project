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
from thermo.vessel import MATERIALS, HEAT_MODELS, CONSTRUCTIONS, FIBERS, POLYMER_LINERS
from thermo.simulation import ambient_pressure, SimConfig, simulate
from thermo.nozzle import optimum_area_ratio, REGIMES
from missions import MISSIONS, MISSION_BY_KEY, evaluate
import validation
import viz
import viz3d
import viz_three
import levels as lv
import telemetry
import tutor
import report
import progression as pg
from thermo.nozzle import nozzle_performance

st.set_page_config(page_title="Test Stand | Thermodynamic Simulator", layout="wide")

# Engineering-console styling. The base colours come from .streamlit/config.toml;
# this CSS repeats the black background so the look holds even without that file.
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #000000; color: #e6e9ee; }
[data-testid="stSidebar"] { background-color: #07090c; border-right: 1px solid #1c2128; }
h1 { font-size: 1.5rem !important; letter-spacing: .10em; text-transform: uppercase; }
h2, h3 { letter-spacing: .06em; text-transform: uppercase; }
h3 { font-size: 1.0rem !important; color: #c9d1db !important; border-bottom: 1px solid #1c2128; padding-bottom: .3rem; }
[data-testid="stMetric"] { background: #0b0d10; border: 1px solid #1c2128; border-radius: 3px; padding: 8px 12px; }
[data-testid="stMetricValue"] { font-family: Menlo, Consolas, "Courier New", monospace; font-size: 1.15rem !important; }
[data-testid="stMetricLabel"] p { text-transform: uppercase; font-size: .7rem !important; letter-spacing: .06em; color: #8b95a3; }
.stButton > button, .stDownloadButton > button { border-radius: 3px; }
.eng-sub { font-family: Menlo, Consolas, monospace; color: #8b95a3; font-size: .8rem; letter-spacing: .08em; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)


def embed_html(html, height):
    """Embed self-contained HTML (schematic, telemetry console). Uses st.iframe where available."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


_HDR = {}


def page_header(title, subtitle):
    # the level-up banner and objective bar are filled in at the end of the run (see bottom of file),
    # so they already reflect whatever the user just completed on this page
    _HDR["banner"] = st.empty()
    st.title(title)
    st.markdown(f'<div class="eng-sub">{subtitle}</div>', unsafe_allow_html=True)
    _HDR["objectives"] = st.empty()


def render_header_slots():
    if "objectives" not in _HDR:
        return
    if st.session_state.get("levelup"):
        n = st.session_state.pop("levelup")
        L = lv.LEVEL_BY_N[n]
        new_pages = [p for p in L.pages if p not in lv.LEVEL_BY_N[n - 1].pages]
        _HDR["banner"].success(f"**LEVEL UP: you are now Level {n}, {L.title}.** Test-stand access: {L.role}. "
                               f"Unlocked: {', '.join(new_pages)}.", icon=":material/military_tech:")
    with _HDR["objectives"].container():
        objective_bar()


def objective_bar():
    """Next-level objectives, shown on every page so it is always obvious what to do next."""
    gs = game_state()
    earned = lv.unlocked_level(gs["progress"])
    obs = pg.objectives(gs, earned)
    target = ("Level %d · %s" % (earned + 1, lv.LEVEL_BY_N[earned + 1].title)) if earned < 4 \
        else "Mission Director certification"
    with st.container(border=True):
        c0, c1 = st.columns([3, 1])
        c0.markdown(f"**NEXT OBJECTIVE → {target}**")
        c1.markdown(f"<div style='text-align:right'><b>{pg.xp_total(gs):,} XP</b> · Level {earned}</div>",
                    unsafe_allow_html=True)
        st.progress(pg.level_progress(gs, earned))
        for i, (text, done, have, need, page, mkey) in enumerate(obs):
            a, b = st.columns([5, 1])
            a.markdown((":material/check_circle: ~~" + text + "~~" if done else ":material/radio_button_unchecked: **" + text + "**")
                       + f"  ({min(have, need)}/{need})")
            if not done and st.session_state.page != page:
                if b.button("Go", key=f"obj_{page}_{i}", icon=":material/arrow_forward:", use_container_width=True):
                    go(page, mkey)


PAGES = ["Overview", "Hardware explorer", "Training", "Free play", "Fault diagnosis", "Mission mode",
         "Failure investigation", "Campaign planner", "Comparison mode", "Validation lab",
         "Theory and assumptions", "Levels and access"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "mission_log" not in st.session_state:
    st.session_state.mission_log = {}
if "progress" not in st.session_state:
    st.session_state.progress = {"training": 0, "faults": 0, "missions": 0, "investigations": 0, "copv_passed": False}
    st.session_state.solved = {"training": set(), "faults": set(), "investigations": set()}
    st.session_state.flags = {}
    # progress is saved in the page link (?p=...), so a refresh or a bookmark keeps it
    saved = pg.decode(st.query_params.get("p", "")) if "p" in st.query_params else None
    if saved:
        st.session_state.progress = saved["progress"]
        st.session_state.solved = {**st.session_state.solved, **saved["solved"]}
        st.session_state.mission_log = saved["mission_log"]
        st.session_state.flags = saved["flags"]
        st.session_state.level = max(1, min(saved["level"], lv.unlocked_level(saved["progress"])))
        st.session_state.engineer = saved["engineer"]
        st.session_state.max_level_seen = lv.unlocked_level(saved["progress"])
if "flags" not in st.session_state:
    st.session_state.flags = {}
if "level" not in st.session_state:
    st.session_state.level = 1

PAGE_MIN_LEVEL = {pname: min(L.n for L in lv.LEVELS if pname in L.pages) for pname in PAGES}


def game_state():
    return {"solved": st.session_state.solved, "mission_log": st.session_state.mission_log,
            "flags": st.session_state.flags, "progress": st.session_state.progress,
            "level": st.session_state.level, "engineer": st.session_state.get("engineer", "")}


def go(page, mission=None):
    """Navigate to a page (used by the objective buttons)."""
    st.session_state.page = page
    if mission:
        st.session_state.mission_sel = next(m.title for m in MISSIONS if m.key == mission)
    st.rerun()


def current_level():
    return lv.LEVEL_BY_N[st.session_state.level]


def record(kind, key):
    """Record a solved item once, update counters and promote the engineer when a level is earned."""
    sol = st.session_state.solved.setdefault(kind, set())
    if key not in sol:
        sol.add(key)
        if kind in st.session_state.progress:
            st.session_state.progress[kind] = len(sol)
        check_level_up()


def check_level_up():
    new = lv.unlocked_level(st.session_state.progress)
    if new > st.session_state.get("max_level_seen", 1):
        st.session_state.max_level_seen = new
        st.session_state.level = new
        st.session_state.levelup = new
        st.session_state.needs_rerun = True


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
        # Altitude first: the tank is open to the surroundings, so its pressure can never start below the local
        # ambient pressure, and a tank that was sitting at ambient follows the ambient pressure when the site changes.
        prev_alt = st.session_state.get(k("_prev_alt"))
        cfg.altitude = c1.slider("Test-stand altitude [m]", 0.0, 30000.0, float(cfg.altitude), 500.0,
                                 key=k("altitude"), disabled=lock("altitude"),
                                 help="Sets the ambient (back) pressure with the US Standard Atmosphere.")
        pk, p_lo = k("P_init"), cfg.Pa / 1e5
        if prev_alt is not None and prev_alt != cfg.altitude and pk in st.session_state:
            if abs(st.session_state[pk] * 1e5 - ambient_pressure(prev_alt)) <= 0.03 * ambient_pressure(prev_alt) + 1e3:
                st.session_state[pk] = p_lo
        if pk in st.session_state:
            st.session_state[pk] = float(max(st.session_state[pk], p_lo))
        st.session_state[k("_prev_alt")] = cfg.altitude
        # pass an explicit starting value only on first draw: once the widget has state, a default value
        # alongside a session-state value would raise Streamlit's "default value but also set via Session State" warning
        p_kw = {} if pk in st.session_state else {"value": float(max(cfg.P_init / 1e5, p_lo))}
        cfg.P_init = c2.slider("Initial tank pressure [bar]", float(p_lo), 300.0, step=1.0,
                               key=pk, disabled=lock("P_init"),
                               help="An empty, open tank sits at the ambient pressure of the test site.", **p_kw) * 1e5
        cfg.T_init = c3.slider("Initial tank temperature [K]", 250.0, 350.0, float(cfg.T_init), 1.0,
                               key=k("T_init"), disabled=lock("T_init"))
        c2.metric("Ambient pressure", f"{cfg.Pa / 1e3:.2f} kPa")
        g = GASES[cfg.gas]
        c3.metric("Gas properties", f"k = {g.k:.3f}", f"R = {g.R:.1f} J/kg·K", delta_color="off")
    with tabs[1]:
        v = cfg.vessel
        c1, c2, c3 = st.columns(3)
        v.construction = c1.selectbox("Construction", CONSTRUCTIONS, index=CONSTRUCTIONS.index(v.construction),
                                      key=k("construction"), disabled=lock("vessel.construction"),
                                      help="Type I: all-metal. Type III: load-sharing metal liner + fibre overwrap. "
                                           "Type IV: polymer liner (gas barrier only) + fibre overwrap.")
        if v.is_type4:
            v.polymer_liner = c2.selectbox("Polymer liner", list(POLYMER_LINERS),
                                           index=list(POLYMER_LINERS).index(v.polymer_liner),
                                           key=k("pliner"), disabled=lock("vessel.polymer_liner"))
        else:
            v.material = c2.selectbox("Wall material" if not v.is_composite else "Metal liner", list(MATERIALS),
                                      index=list(MATERIALS).index(v.material),
                                      key=k("material"), disabled=lock("vessel.material"))
        v.t = c3.slider(("Wall thickness [mm]" if not v.is_composite else "Liner thickness [mm]"), 0.5, 20.0,
                        float(v.t * 1000), 0.5, key=k("t"), disabled=lock("vessel.t")) / 1000
        if v.is_composite:
            d1, d2, d3 = st.columns(3)
            v.fiber = d1.selectbox("Overwrap fibre", list(FIBERS), index=list(FIBERS).index(v.fiber),
                                   key=k("fiber"), disabled=lock("vessel.fiber"))
            v.t_comp = d2.slider("Overwrap thickness [mm]", 0.5, 20.0, float(v.t_comp * 1000), 0.25,
                                 key=k("tcomp"), disabled=lock("vessel.t_comp")) / 1000
            v.helix_deg = d3.slider("Helical winding angle [deg]", 5.0, 54.0, float(v.helix_deg), 1.0,
                                    key=k("helix"), disabled=lock("vessel.helix_deg"),
                                    help="Angle of the helical plies from the tank axis. Hoop plies are added so "
                                         "both ply families carry the same fibre stress (balanced netting design).")
            sp = v.ply_split
            st.caption(f"Layup: **{100 * sp['hoop']:.0f} % hoop / {100 * sp['helical']:.0f} % helical** by thickness. "
                       f"{v.fib.note} Liner carries **{100 * v.liner_share():.0f} %** of the hoop load. "
                       f"Qualification window {v.T_service_min - 273.15:.0f} °C to {v.T_service_max - 273.15:.0f} °C.")
        e1, e2, e3 = st.columns(3)
        v.r = e1.slider("Inner radius [cm]", 2.0, 15.0, float(v.r * 100), 0.5, key=k("r"),
                        disabled=lock("vessel.r")) / 100
        v.L = e2.slider("Cylinder length [cm]", 0.0, 100.0, float(v.L * 100), 1.0, key=k("L"),
                        disabled=lock("vessel.L")) / 100
        hm = e3.selectbox("Wall heat-transfer model", list(HEAT_MODELS),
                          index=list(HEAT_MODELS).index(_heat_label(v.h_inner)),
                          key=k("hmodel"), disabled=lock("vessel.h_inner"),
                          help="Near-isothermal represents a tank with an internal heat-exchanger insert.")
        v.h_inner = HEAT_MODELS[hm]
        v.SF_min = e1.slider("Required safety factor (burst factor for COPVs)", 1.2, 4.0, float(v.SF_min), 0.1,
                             key=k("sfmin"), disabled=lock("vessel.SF_min"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Volume", f"{v.volume * 1e3:.2f} L")
        m2.metric("Vessel mass", f"{v.wall_mass:.2f} kg")
        m3.metric("MAWP at SF %.1f" % v.SF_min, f"{v.max_pressure(v.SF_min) / 1e5:.0f} bar")
        m4.metric("Governing failure mode", v.stresses(100e5)["mode"])
        if not v.thin_wall_ok:
            st.warning(f"r/t = {v.r / v.t_total:.1f} < 10 - thin-wall stress formulas lose accuracy.")
        if v.is_composite and not v.ply_split["feasible"]:
            st.warning("A helix angle above 54.7° cannot be balanced with hoop plies.")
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
    c[1].metric("Min. safety factor", "inf" if not np.isfinite(s["SF_min"]) or s["SF_min"] > 999 else f"{s['SF_min']:.2f}")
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
        st.error("VESSEL FAILURE: " + res["warnings"][0])
    for w in res["warnings"][(1 if res["status"] == "VESSEL YIELDED" else 0):]:
        st.warning("WARNING: " + w)
    if not res["warnings"]:
        st.success("All operating limits respected.")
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
    play = c1.button("Play", key=f"{key}_play")
    c2.button("Pause", key=f"{key}_pause")
    if c3.button("Reset", key=f"{key}_reset"):
        st.session_state[sk] = 0
    speed = c4.select_slider("Playback speed", [1, 2, 5, 10, 20], value=5, key=f"{key}_speed")
    holder = st.empty()
    if play:
        start = st.session_state[sk] if st.session_state[sk] < n - 1 else 0
        step = speed * max(1, n // 300)
        for i in list(range(start, n, step)) + [n - 1]:
            with holder:
                embed_html(viz.system_svg(viz.state_at(res, i), res["config"], P_max, F_max), 310)
            st.session_state[sk] = i
            time.sleep(0.04)
    idx = st.slider("Time index", 0, n - 1, key=sk)
    st.caption(f"t = {res['t'][idx]:.2f} s of {res['t'][-1]:.1f} s   |   phase {res['phase'][idx]}")
    with holder:
        embed_html(viz.system_svg(viz.state_at(res, idx), res["config"], P_max, F_max), 310)


def chart_grid(figs, key, ncols=2):
    """Lay separate charts out in rows of ncols columns (no shared subplot grid)."""
    for i in range(0, len(figs), ncols):
        cols = st.columns(ncols)
        for j, fig in enumerate(figs[i:i + ncols]):
            with cols[j]:
                st.plotly_chart(fig, key=f"{key}_{i + j}")


def results_charts(results: dict, key, T_limit=None):
    """Result charts in tabs; firing and charging are shown on their own time axes."""
    any_fire = any(viz.has_fire(r) for r in results.values())
    any_charge = any(viz.has_charge(r) for r in results.values())
    single = len(results) == 1
    names = (["Firing"] if any_fire else []) + (["Charging"] if any_charge else []) + \
            ["Full timeline", "Process path (T-s, P-v)"] + \
            (["Nozzle regime"] if any_fire and single else []) + (["Energy balance"] if single else [])
    # only the selected group of charts is built and sent to the browser
    sel = st.segmented_control("Charts", names, default=names[0], key=f"{key}_chartsel")
    if sel == "Firing":
        st.caption("Time is measured from the instant the main valve opens.")
        chart_grid(viz.firing_figures(results), f"{key}_fire")
    elif sel == "Charging":
        chart_grid(viz.charging_figures(results, T_limit), f"{key}_charge")
    elif sel == "Full timeline":
        st.caption("Whole test on one time axis; the dotted line marks the main valve opening.")
        chart_grid(viz.timeline_figures(results), f"{key}_tl")
    elif sel == "Process path (T-s, P-v)":
        chart_grid(viz.process_figures(results), f"{key}_pp")
    elif sel == "Nozzle regime":
        st.plotly_chart(viz.regime_strip(list(results.values())[0]), key=f"{key}_reg")
        st.caption("Regimes are found by comparing ambient pressure with the three critical exit "
                   "pressures of the nozzle (subsonic-choked, normal shock at exit, design).")
    elif sel == "Energy balance":
        st.plotly_chart(viz.energy_figure(list(results.values())[0]), key=f"{key}_en")


def _instant(res, key, label="Instant shown"):
    n = len(res["t"])
    default = int(np.argmax(res["thrust"])) if res["thrust"].max() > 0 else n - 1
    idx = st.slider(label, 0, n - 1, default, key=f"{key}_3didx",
                    help="Drag to see the hardware at any point of the test.")
    state = viz.state_at(res, idx)
    state["thrust_frac"] = state["thrust"] / max(res["thrust"].max(), 1e-9)
    return state


@st.fragment
def hardware_3d(res, key):
    """Photorealistic 3D stand at one instant. A fragment: moving the slider reruns only this block."""
    state = _instant(res, key)
    st.caption(f"t = {state['t']:.2f} s  |  {state['phase']}  |  drag to rotate, scroll to zoom, right-drag to pan. "
               "Use the buttons for close-ups and the tank cutaway.")
    embed_html(viz_three.scene_html(res["config"], state, height=540, P_max=float(res["P"].max())), 550)


@st.fragment
def engineering_views(res, key):
    """Plotly cutaways (Mach field, stress); only one is drawn at a time."""
    state = _instant(res, key + "_ev")
    cfg = res["config"]
    view = st.segmented_control("Engineering view", ["Nozzle Mach field", "Tank layers", "Tank stress"],
                                default="Nozzle Mach field", key=f"{key}_evsel")
    if view == "Nozzle Mach field":
        nz = nozzle_performance(res["gas"], state["P"], state["T"], cfg.Pa, cfg.nozzle.d_throat, cfg.nozzle.eps,
                                cfg.nozzle.Cd) if state["phase"] == "FIRE" else None
        st.plotly_chart(viz3d.nozzle_figure(cfg, state, res["gas"], nz, height=440), key=f"{key}_noz")
    elif view in ("Tank layers", "Tank stress"):
        st.plotly_chart(viz3d.tank_figure(cfg, max(state["P"] - cfg.Pa, 0),
                                          "stress" if view == "Tank stress" else "appearance", height=440),
                        key=f"{key}_tank")


def tutor_panel(res, key):
    icons = {"alarm": "🔴", "warn": "🟠", "ok": "🟢", "info": "🔵"}
    for lvl, title, txt in tutor.analyze(res):
        st.markdown(f"{icons[lvl]} **{title}**  \n{txt}")
    st.markdown("---")
    q = st.text_input("Ask the tutor a question about this run or the theory", key=f"{key}_q",
                      placeholder="e.g. Why does the tank get cold during the burn?")
    if q:
        try:
            api = st.secrets["ANTHROPIC_API_KEY"]
        except Exception:
            api = None
        st.info(tutor.ask(q, res, api))
    st.caption("The run analysis is computed directly from the model. Free-form questions use Claude when an "
               "ANTHROPIC_API_KEY is set in the app's secrets, and a built-in glossary otherwise.")


def report_panel(res, key, mission=None):
    lvl = lv.LEVEL_BY_N[st.session_state.level]
    just = st.text_area("Design justification (defend your engineering decisions; included in the report)",
                        key=f"{key}_just", height=110,
                        placeholder="e.g. I chose a Type IV COPV because ... The burst factor of 1.8 gives margin for ...")
    if lvl.n >= 3 and just.strip():
        st.session_state.setdefault("justifications", {})[key] = just
    if st.button("Generate engineering test report (PDF)", key=f"{key}_rep"):
        pdf, tid = report.build_report(res, st.session_state.get("engineer", ""), f"{lvl.title} ({lvl.role})",
                                       justification=just, mission=mission)
        st.session_state[f"{key}_pdf"] = (pdf, tid)
    if f"{key}_pdf" in st.session_state:
        pdf, tid = st.session_state[f"{key}_pdf"]
        st.download_button(f"Download {tid}.pdf", pdf, f"{tid}.pdf", "application/pdf", key=f"{key}_repdl")


RESULT_VIEWS = ["Live telemetry", "3D test stand", "Engineering views", "Charts", "Process schematic",
                "Engineering tutor", "Test report"]


def results_block(res, key, label="Run", sensor_faults=None, mission=None, show_3d=True):
    st.subheader("Performance")
    performance_panel(res)
    _results_views(res, key, label, sensor_faults, mission, show_3d)


@st.fragment
def _results_views(res, key, label, sensor_faults, mission, show_3d):
    """Only the selected view is built and sent to the browser, and switching views reruns
    only this fragment instead of the whole page."""
    views = [v for v in RESULT_VIEWS if show_3d or v not in ("3D test stand", "Engineering views")]
    view = st.segmented_control("Show", views, default=views[0], key=f"{key}_view")
    if view == "Live telemetry":
        embed_html(telemetry.console_html(res, sensor_faults), 660)
    elif view == "3D test stand":
        hardware_3d(res, key)
    elif view == "Engineering views":
        engineering_views(res, key)
    elif view == "Charts":
        results_charts({label: res}, key, T_limit=res["config"].compressor.T_limit)
        df = pd.DataFrame({k: res[k] for k in ["t", "P", "T", "Tw", "m", "mdot_in", "mdot_out", "thrust",
                                               "Isp", "SF", "comp_power"]})
        df["phase"], df["regime"] = res["phase"], res["regime"]
        st.download_button("Download time history (CSV)", df.to_csv(index=False), f"{key}_run.csv",
                           key=f"{key}_dl")
    elif view == "Process schematic":
        playback(res, key)
    elif view == "Engineering tutor":
        tutor_panel(res, key)
    elif view == "Test report":
        report_panel(res, key, mission)


# =============================================================== pages
def page_home():
    page_header("Pressure-fed rocket test stand",
                "THERMODYNAMIC SIMULATOR  //  AME 310 ENGINEERING THERMODYNAMICS I  //  PART F: SSSF + TRANSIENT")
    lvl = current_level()
    st.markdown(
        "A virtual cold-gas rocket test stand built from three thermodynamic devices, operated the way a real test "
        "facility is: with live telemetry, access levels, fault diagnosis, failure investigations and signed test reports.\n\n"
        "1. **C-101 multistage compressor** (steady-state, steady-flow) charges the run tank from the atmosphere.\n"
        "2. **V-101 run tank** (transient control volume): an all-metal tank or a **composite overwrapped pressure "
        "vessel (COPV)**. Its mass, pressure and temperature change with time, and the wall is checked for yield, "
        "fibre burst and the composite service-temperature window.\n"
        "3. **N-101 converging-diverging nozzle** (steady-state, steady-flow) expands the gas to produce thrust, "
        "switching between subsonic, shock-in-nozzle, over-, ideally- and under-expanded operation.\n")
    demo = _demo_cfg()
    res = cached_run(demo)
    i = int(np.argmax(res["thrust"]))
    state = viz.state_at(res, i)
    state["thrust_frac"] = 1.0
    embed_html(viz_three.scene_html(demo, state, height=520, P_max=float(res["P"].max())), 530)
    st.caption("Type III COPV demonstration run at peak thrust. Drag to rotate; try the Cutaway and Nozzle buttons.")
    st.subheader(f"You are Level {lvl.n}: {lvl.title} ({lvl.role} access)")
    st.write(lvl.summary)
    cols = st.columns(4)
    earned = lv.unlocked_level(st.session_state.progress)
    for col, L in zip(cols, lv.LEVELS):
        with col:
            with st.container(border=True):
                state = ("CURRENT" if L.n == earned else "COMPLETE") if L.n <= earned else "LOCKED"
                icon = {"CURRENT": ":material/my_location:", "COMPLETE": ":material/check_circle:",
                        "LOCKED": ":material/lock:"}[state]
                st.markdown(f"{icon} **LEVEL {L.n} · {L.title.upper()}**")
                st.caption(f"{state} · {L.role} access")
                st.progress(1.0 if L.n < earned else (pg.level_progress(game_state(), L.n) if L.n == earned else 0.0))
                st.caption(L.summary)
    st.subheader("Achievements")
    achievements_grid()
    st.subheader("Modules")
    cols = st.columns(3)
    blurbs = [
        ("Hardware explorer", "3D test article, composite parts and component data sheet."),
        ("Training", "Level 1: basic thermodynamics challenges with worked solutions."),
        ("Free play", "Operate the stand within your access level and watch live telemetry."),
        ("Fault diagnosis", "Level 2: find the hidden fault from sensor readings."),
        ("Mission mode", "Six engineering challenges graded on real performance criteria."),
        ("Failure investigation", "Level 3: find the root cause and defend the corrective action."),
        ("Campaign planner", "Level 4: budget, schedule, reliability and crew for a test campaign."),
        ("Comparison mode", "Run two cases side by side and compare every property."),
        ("Validation lab", "Check the model against exact solutions and conservation laws."),
    ]
    for j, (pname, text) in enumerate(blurbs):
        with cols[j % 3]:
            st.markdown(f"**{pname.upper()}**  \n{text}")
            if pname in lvl.pages and st.button("Open", key=f"open_{j}"):
                st.session_state.page = pname
                st.rerun()
            elif pname not in lvl.pages:
                st.caption("Locked at your level")


@st.cache_data(show_spinner=False, max_entries=64)
def _run_cached(cfg_repr, _cfg):
    return simulate(_cfg)


def cached_run(cfg):
    return _run_cached(repr(cfg), copy.deepcopy(cfg))


def page_free_play():
    page_header("Free play", "OPERATE THE STAND  //  ACCESS DEPENDS ON YOUR LEVEL  //  CHANGES TAKE EFFECT WHEN YOU RUN")
    if "fp_cfg" not in st.session_state:
        cfg = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=200.0, t_end=400.0)
        cfg.compressor.stages, cfg.compressor.intercool = 3, True
        cfg.compressor.mdot = 0.006
        st.session_state.fp_cfg = cfg
    lvl = current_level()
    if lvl.controls is not None:
        st.info(f"**{lvl.title} access ({lvl.role}).** Locked controls are greyed out. "
                f"Higher levels unlock more of the test stand: see *Levels and access*.")
    cfg = build_controls(copy.deepcopy(st.session_state.fp_cfg), "fp", allowed=lvl.controls)
    if st.button("Run simulation", type="primary", key="fp_run"):
        st.session_state.flags["first_run"] = True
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
    page_header("Mission mode", "ENGINEERING CHALLENGES  //  SCORED AGAINST THERMODYNAMIC LIMITS")
    allowed_keys = lv.MISSIONS_FOR_LEVEL[st.session_state.level]
    avail = [m for m in MISSIONS if m.key in allowed_keys]
    locked = [m.title for m in MISSIONS if m.key not in allowed_keys]
    if not avail:
        st.warning("Missions open at Level 2 (Test Engineer).")
        return
    if locked:
        st.caption("Locked at your level: " + ", ".join(locked))
    titles = [m.title for m in avail]
    sel = st.selectbox("Select a mission", titles, key="mission_sel")
    m = avail[titles.index(sel)]
    st.info(f"**Briefing:** {m.briefing}")
    with st.expander("Engineering hint"):
        st.write(m.hint)
    base = SimConfig()
    m.setup(base)
    st.caption("Greyed-out controls are fixed by the mission.")
    cfg = build_controls(base, "ms_" + m.key, allowed=m.controls, show_schedule=False)
    if st.button("Run mission", type="primary", key=f"run_{m.key}"):
        with st.spinner("Running..."):
            res = simulate(cfg)
            ev = evaluate(m, res, cfg)
        st.session_state[f"mres_{m.key}"] = (res, ev)
        best = st.session_state.mission_log.get(m.key)
        if ev["passed"] and (best is None or ev["score"] > best):
            st.session_state.mission_log[m.key] = ev["score"]
        if ev["passed"]:
            st.session_state.progress["missions"] = len(st.session_state.mission_log)
            if m.key == "copv":
                st.session_state.progress["copv_passed"] = True
            check_level_up()
    if f"mres_{m.key}" in st.session_state:
        res, ev = st.session_state[f"mres_{m.key}"]
        if ev["passed"]:
            st.success(f"MISSION PASSED - engineering score {100 * ev['score']:.1f} %  ({ev['score_label']})")
        else:
            st.error(f"MISSION FAILED - performance would have scored {100 * ev['raw_score']:.1f} % "
                     f"({ev['score_label']}) but at least one requirement was not met.")
        st.dataframe(pd.DataFrame([{"Requirement": c.label, "Achieved": f"{c.value:.3g} {c.unit}".strip(),
                                    "Target": c.target, "Result": "PASS" if c.passed else "FAIL"}
                                   for c in ev["criteria"]]), hide_index=True)
        results_block(res, f"ms_viz_{m.key}", label=m.title, mission=m.title)
    st.subheader("Mission progress")
    st.dataframe(pd.DataFrame([{"Mission": mm.title,
                                "Best passing score": (f"{100 * st.session_state.mission_log[mm.key]:.1f} %"
                                                       if mm.key in st.session_state.mission_log else "-")}
                               for mm in avail]), hide_index=True)


def page_compare():
    page_header("Comparison mode", "TWO CONFIGURATIONS  //  IDENTICAL PHYSICS  //  DIFFERENCES REPORTED AS B - A")
    cases = {}
    cols = st.columns(2)
    for label, col, defaults in [("A", cols[0], dict(gas="Nitrogen (N2)")), ("B", cols[1], dict(gas="Helium (He)"))]:
        with col:
            st.subheader(f"Case {label}")
            cfg = SimConfig(P_init=150e5, compressor_enabled=False, t_fire=0.0, t_end=300.0, **defaults)
            cases[label] = build_controls(cfg, f"cmp{label}")
    if st.button("Run both cases", type="primary", key="cmp_run"):
        st.session_state.cmp = {k: simulate(v) for k, v in cases.items()}
    if "cmp" in st.session_state:
        res = st.session_state.cmp
        labeled = {f"Case {k}": v for k, v in res.items()}
        st.subheader("Summary")
        metrics = [("total_impulse", "Total impulse [N s]"), ("avg_Isp", "Average Isp [s]"),
                   ("burn_time", "Burn time [s]"), ("peak_thrust", "Peak thrust [N]")]
        chart_grid(viz.metric_bars({k: v["summary"] for k, v in labeled.items()}, metrics), "cmp_bar", ncols=4)
        rows = []
        keys = [("P_max_bar", "Peak pressure [bar]"), ("T_min", "Min. gas T [K]"), ("T_max", "Max. gas T [K]"),
                ("mass_charged", "Mass charged [kg]"), ("mass_expelled", "Mass expelled [kg]"),
                ("total_impulse", "Total impulse [N s]"), ("peak_thrust", "Peak thrust [N]"),
                ("avg_Isp", "Average Isp [s]"), ("burn_time", "Burn time [s]"),
                ("comp_work_kJ", "Compressor work [kJ]"), ("Q_cool_kJ", "Heat removed by coolers [kJ]"),
                ("SF_min", "Min. safety factor"), ("vessel_mass", "Vessel mass [kg]")]
        for k_, name in keys:
            a, b = res["A"]["summary"][k_], res["B"]["summary"][k_]
            ok = np.isfinite(a) and np.isfinite(b)
            rows.append({"Quantity": name, "Case A": f"{a:.4g}", "Case B": f"{b:.4g}",
                         "B - A": f"{b - a:+.4g}" if ok else "-",
                         "Change": f"{100 * (b - a) / a:+.1f} %" if ok and a != 0 else "-"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.subheader("Data")
        results_charts(labeled, "cmp")


@st.cache_data(show_spinner=False)
def _validation():
    return validation.run_all(verbose=False)


def page_validation():
    page_header("Validation lab", "INDEPENDENT CHECKS  //  EVERY NUMBER BELOW IS RECOMPUTED LIVE")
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
    b = v["blowdown"]
    st.plotly_chart(viz.simple_line([(b["t"], b["P_exact"] / 1e5, "Exact", viz.MUTED, None),
                                     (b["t"], b["P_num"] / 1e5, "Simulator", viz.CYAN, "dash")],
                                    "Tank pressure, adiabatic choked blowdown", "t [s]", "P [bar]"), key="val_bd")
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
    page_header("Theory and assumptions", "GOVERNING EQUATIONS  //  MODELING ASSUMPTIONS  //  NUMERICAL METHODS")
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
    st.markdown("**Composite overwrapped vessel (Type III / IV) - netting analysis**")
    st.latex(r"N_h=Pr,\quad N_a=\frac{Pr}{2},\quad \sigma_f=\frac{N_h+N_a}{t_c}=\frac{1.5\,Pr}{t_c},\quad "
             r"\frac{t_{hel}}{t_c}=\frac{1}{3\cos^2\alpha},\quad SF_{burst}=\frac{X_t}{\sigma_f}")
    st.latex(r"\text{Type III load share: }\ \frac{N_{h,liner}}{N_h}=\frac{E_l t_l}{E_l t_l+E_{c,hoop}t_c},\qquad "
             r"SF=\min(SF_{liner},\,SF_{burst})")
    st.markdown("**Composite service window** (resin / liner qualification): "
                "T_min ≤ T_gas ≤ T_max, typically 233-358 K (−40 °C to +85 °C).")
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
* Composite overwraps: netting analysis (fibres carry all membrane load, resin carries none), balanced
  hoop + helical laminate, lamina strength at ~60 % fibre volume fraction. Type III liners share the hoop
  load by equal hoop strain; Type IV polymer liners carry no load. The layered wall is still lumped for
  heat transfer (its heat capacity is the sum over layers); a polymer liner's low conductivity would
  reduce the effective h_inner, so the near-isothermal setting represents an internal heat-exchanger insert.
* Telemetry channels show the true simulated state (tank P and T, compressor discharge P and delivered T, nozzle exit pressure, ambient pressure). Sensor faults (Level 2) alter the reading only.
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




# =============================================================== new pages (v2)
def _demo_cfg(construction="Type III - metal liner + fibre overwrap"):
    c = SimConfig(P_init=101_325.0, P_cutoff=150e5, t_fire=200.0, t_end=400.0)
    c.compressor.stages, c.compressor.intercool, c.compressor.aftercool = 5, True, True
    c.compressor.mdot = 0.006
    c.vessel.construction = construction
    if c.vessel.is_composite:
        c.vessel.t, c.vessel.t_comp = 0.002, 0.004
    return c


def page_hardware():
    page_header("Hardware explorer", "TEST ARTICLE  //  COMPONENTS AND COMPOSITE PARTS  //  BUILT FROM THE MODEL DIMENSIONS")
    st.caption("Every part is drawn from the dimensions in the model, so changing the hardware changes the picture. "
               "Drag to rotate, scroll to zoom.")
    c1, c2, c3 = st.columns(3)
    con = c1.selectbox("Run tank construction", CONSTRUCTIONS, index=1, key="hx_con")
    fib = c2.selectbox("Overwrap fibre", list(FIBERS), key="hx_fib", disabled=con.startswith("Type I "))
    helix = c3.slider("Helical winding angle [deg]", 5.0, 54.0, 15.0, 1.0, key="hx_hel",
                      disabled=con.startswith("Type I "))
    cfg = _demo_cfg(con)
    cfg.vessel.fiber, cfg.vessel.helix_deg = fib, helix
    res = cached_run(cfg)
    st.subheader("Assembly")
    hardware_3d(res, "hx")
    st.subheader("Engineering views")
    engineering_views(res, "hx")
    st.subheader("Component data sheet")
    v = cfg.vessel
    rows = [
        {"Tag": "C-101", "Component": "Multistage reciprocating compressor", "Model": "SSSF, per-stage isentropic efficiency",
         "Key data": f"{cfg.compressor.stages} stages, η = {cfg.compressor.eta}, intercooled, aftercooler to 300 K"},
        {"Tag": "XV-101", "Component": "Fill valve (pneumatic ball valve)", "Model": "Instant open/close",
         "Key data": "Closes when PSH-101 trips at the cut-off pressure"},
        {"Tag": "V-101", "Component": "Run tank", "Model": "Transient control volume, lumped wall",
         "Key data": f"{v.construction}; {v.volume * 1e3:.2f} L; {v.wall_mass:.2f} kg; MAWP {v.max_pressure(v.SF_min) / 1e5:.0f} bar"},
        {"Tag": "PT-101 / TT-101", "Component": "Pressure transducer / thermocouple", "Model": "Sampled with noise",
         "Key data": "±0.15 bar, ±0.4 K (1σ)"},
        {"Tag": "XV-102", "Component": "Main run valve", "Model": "Instant open", "Key data": "Starts the firing"},
        {"Tag": "N-101", "Component": "Conical C-D nozzle (316 stainless)", "Model": "Quasi-1D isentropic + normal shock",
         "Key data": f"d* = {cfg.nozzle.d_throat * 1e3:.1f} mm, ε = {cfg.nozzle.eps}, 15° divergence"},
        {"Tag": "LC-101", "Component": "Thrust load cell", "Model": "F = ṁVₑ + (Pₑ − Pₐ)Aₑ", "Key data": "±0.6 N (1σ)"},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Composite parts: what a COPV is and how it is modelled")
    a, b = st.columns(2)
    with a:
        st.markdown("""
**Construction types**
* **Type I**: all-metal (steel, aluminum, titanium). Heavy, tolerant of damage and temperature.
* **Type III**: thin seamless **metal liner** (usually 6061-T6) **fully overwrapped** with carbon fibre/epoxy.
  The liner shares the hoop load with the fibres and is often autofrettaged (yielded once during proof test).
* **Type IV**: **polymer liner** (HDPE or PA6) that only stops gas permeation. The **fibres carry all the load**.
  Metal **polar bosses** at the domes carry the valve and fittings.

**Winding**
* **Helical (or polar) plies** at a low angle α to the axis carry the axial load and form the domes.
* **Hoop plies** at ~90° carry the extra hoop load on the cylinder.
* A balanced design gives both ply families the same fibre stress. Then σ_f = 1.5 P r / t_c for any α,
  identical to geodesic winding at 54.7°.
""")
    with b:
        st.markdown("""
**Why composites matter thermodynamically**
* The epoxy matrix and polymer liners are qualified only over a limited range, typically
  **−40 °C to +85 °C** (SAE J2579 / ISO 11119 practice).
* **Filling** heats the contents (adiabatic limit T → k·T_in), so fast fills of Type IV tanks are limited by
  liner temperature, not pressure.
* **Blowdown** is nearly isentropic, T/T₀ = (P/P₀)^((k−1)/k), so a 200 bar tank can chill far below −40 °C.
  The liner contracts away from the overwrap and the resin can micro-crack.
* A polymer liner is a poor conductor (k ≈ 0.4 W/m·K vs 167 for aluminum), so less wall heat reaches the gas.

**Failure modes checked by the simulator**
* Overwrap **fibre burst** (netting analysis, burst factor).
* **Liner yield** (Type III, equal hoop strain load sharing).
* **Service temperature window** (high and low).
* Flight COPVs use a burst factor of 1.5 (AIAA S-081). Ground cylinders use much higher stress ratios.
""")
    st.dataframe(pd.DataFrame([{"Overwrap": f.name, "Fibre-direction strength [MPa]": f.yield_strength / 1e6,
                                "E₁ [GPa]": f.E / 1e9, "Density [kg/m³]": f.density,
                                "Specific strength [kN·m/kg]": round(f.yield_strength / f.density / 1e3),
                                "Notes": f.note} for f in FIBERS.values()]
                              + [{"Overwrap": m.name + " (metal, yield)", "Fibre-direction strength [MPa]": m.yield_strength / 1e6,
                                  "E₁ [GPa]": m.E / 1e9, "Density [kg/m³]": m.density,
                                  "Specific strength [kN·m/kg]": round(m.yield_strength / m.density / 1e3),
                                  "Notes": m.note} for m in MATERIALS.values()]), hide_index=True)
    st.caption("Laminate values are typical unidirectional lamina properties at ~60 % fibre volume fraction.")


def page_training():
    page_header("Training", "LEVEL 1  //  JUNIOR ENGINEER  //  BASIC THERMODYNAMICS CHALLENGES")
    st.write("Answer each question with a number. Answers within 3 % pass. A wrong answer tells you whether you are "
             "high or low and unlocks one more hint; the worked solution only appears once you have solved it. "
             "Passing 3 of 4 unlocks **Level 2 - Test Engineer**.")
    for ch in lv.training_challenges():
        with st.container(border=True):
            st.markdown(f"**{ch.title}**")
            st.write(ch.question)
            c1, c2 = st.columns([2, 1])
            val = c1.number_input(f"Your answer [{ch.unit}]", value=None, key=f"tr_{ch.key}", format="%.3f")
            tries_key = f"tr_tries_{ch.key}"
            solved = ch.key in st.session_state.solved.get("training", set())
            if c2.button("Check", key=f"trb_{ch.key}", disabled=solved):
                if val is None:
                    st.session_state[f"tr_msg_{ch.key}"] = "empty"
                elif abs(val - ch.answer) <= ch.tol * abs(ch.answer):
                    if st.session_state.get(tries_key, 0) == 0:
                        st.session_state.flags["first_try"] = True
                    record("training", ch.key)
                    solved = True
                    st.session_state[f"tr_msg_{ch.key}"] = "correct"
                else:
                    st.session_state[tries_key] = st.session_state.get(tries_key, 0) + 1
                    st.session_state[f"tr_msg_{ch.key}"] = "high" if val > ch.answer else "low"
            msg = st.session_state.get(f"tr_msg_{ch.key}")
            tries = st.session_state.get(tries_key, 0)
            if solved:
                st.success(f"Correct. Attempts needed: {tries + 1}.")
                with st.expander("Worked solution"):
                    st.markdown(ch.solution)
            elif msg == "empty":
                st.warning("Enter a number first.")
            elif msg in ("high", "low"):
                st.error(f"Not quite: your answer is too {msg}. Try again (attempt {tries}).")
                for h in ch.hints[:min(tries, len(ch.hints))]:
                    st.info("Hint: " + h)
    st.progress(min(st.session_state.progress["training"] / 3, 1.0),
                text=f"Training challenges passed: {st.session_state.progress['training']} / 4 (3 needed)")


def page_faults():
    page_header("Fault diagnosis", "LEVEL 2  //  TEST ENGINEER  //  INTERPRET SENSOR READINGS")
    if st.session_state.level < 2:
        st.warning("Fault diagnosis opens at Level 2 (Test Engineer).")
        return
    st.write("The stand runs its standard acceptance test (charge to 150 bar, hold, fire). A hidden fault may be "
             "present in the hardware or the instrumentation. Compare the telemetry with the nominal reference run "
             "and identify the fault. Correct diagnoses count toward **Level 3 - Lead Engineer**.")
    if "fd_fault" not in st.session_state or st.button("Load a new test article", key="fd_new"):
        rng = np.random.default_rng()
        st.session_state.fd_fault = lv.FAULTS[int(rng.integers(len(lv.FAULTS)))].key
        st.session_state.pop("fd_answer", None)
    fault = lv.FAULT_BY_KEY[st.session_state.fd_fault]
    nominal = cached_run(lv.acceptance_test_config())
    cfg = lv.acceptance_test_config()
    fault.apply(cfg)
    res = cached_run(cfg)
    st.subheader("Reference: nominal acceptance test")
    sn, sf = nominal["summary"], res["summary"]
    comp = pd.DataFrame([
        {"Reading": "Peak thrust LC-101 [N]", "Nominal": sn["peak_thrust"], "This article": sf["peak_thrust"]},
        {"Reading": "Burn time [s]", "Nominal": sn["burn_time"], "This article": sf["burn_time"]},
        {"Reading": "Total impulse [N s]", "Nominal": sn["total_impulse"], "This article": sf["total_impulse"]},
        {"Reading": "Peak compressor discharge TT-201 [K]", "Nominal": sn["comp_T_max"], "This article": sf["comp_T_max"]},
        {"Reading": "Compressor work [kJ]", "Nominal": sn["comp_work_kJ"], "This article": sf["comp_work_kJ"]},
        {"Reading": "PT-101 at end of charge [bar]", "Nominal": sn["P_max_bar"],
         "This article": sf["P_max_bar"] * fault.sensor.get("PT-101", 1.0)},
        {"Reading": "TT-101 at end of charge [K]", "Nominal": float(nominal["T"][np.argmax(nominal["P"])]),
         "This article": float(res["T"][np.argmax(res["P"])])},
    ])
    comp["Difference"] = (100 * (comp["This article"] - comp["Nominal"]) / comp["Nominal"]).map(lambda x: f"{x:+.1f} %")
    st.dataframe(comp.round(1), hide_index=True)
    st.caption("Hint for sensor faults: the stored mass is known from the compressor (ṁ × fill time). "
               "Check whether PT-101 agrees with P = mRT/V using TT-101.")
    st.subheader("Telemetry from this test article")
    embed_html(telemetry.console_html(res, fault.sensor), 660)
    st.subheader("Your diagnosis")
    opts = ["No fault (article is nominal)"] + [f.name for f in lv.FAULTS]
    pick = st.radio("Most likely fault", opts, key="fd_pick")
    if st.button("Submit diagnosis", type="primary", key="fd_submit"):
        st.session_state.fd_answer = pick
    if "fd_answer" in st.session_state:
        if st.session_state.fd_answer == fault.name:
            st.success(f"Correct: {fault.name}. {fault.symptom_hint}")
            record("faults", fault.key)
        else:
            wrong = \
                next((f for f in lv.FAULTS if f.name == st.session_state.fd_answer), None)
            why = (f" If it were *{wrong.name.lower()}*, you would expect: {wrong.symptom_hint.lower()} "
                   "Does the telemetry show that?") if wrong else (
                " Compare each reading with the nominal reference: something on this article is off.")
            st.error("Not correct." + why + " Look at the data again and resubmit.")
    st.progress(min(st.session_state.progress["faults"] / 2, 1.0),
                text=f"Faults diagnosed: {st.session_state.progress['faults']} (2 needed, plus 2 missions)")


def page_investigation():
    page_header("Failure investigation", "LEVEL 3  //  LEAD ENGINEER  //  ROOT CAUSE AND CORRECTIVE ACTION")
    if st.session_state.level < 3:
        st.warning("Failure investigations open at Level 3 (Lead Engineer).")
        return
    titles = [i.title for i in lv.INVESTIGATIONS]
    sel = st.selectbox("Incident report", titles, key="inv_sel")
    inv = lv.INVESTIGATIONS[titles.index(sel)]
    st.info(inv.report)
    cfg = SimConfig()
    inv.setup(cfg)
    res = cached_run(cfg)
    st.subheader("Reconstructed test data")
    results_block(res, f"inv_{inv.key}", label=inv.key, mission=inv.title, show_3d=True)
    st.subheader("Findings")
    cause = st.radio("Root cause", inv.causes, key=f"inv_c_{inv.key}", index=None)
    action = st.radio("Corrective action", inv.actions, key=f"inv_a_{inv.key}", index=None)
    just = st.text_area("Defend your conclusion with numbers from the data (goes into the report)",
                        key=f"inv_j_{inv.key}", height=90)
    if st.button("Close investigation", type="primary", key=f"inv_b_{inv.key}"):
        ok_c = cause == inv.causes[inv.correct]
        ok_a = action == inv.actions[inv.correct_action]
        verdict = "closed" if (ok_c and ok_a and len(just.strip()) >= 40) else ("defend" if ok_c and ok_a else "reject")
        st.session_state[f"inv_v_{inv.key}"] = verdict
        if verdict == "closed":
            record("investigations", inv.key)
    verdict = st.session_state.get(f"inv_v_{inv.key}")
    if verdict == "closed" or inv.key in st.session_state.solved.get("investigations", set()):
        st.success("Investigation closed. " + inv.explanation)
    elif verdict == "defend":
        st.warning("Root cause and action are right, but a Lead Engineer must defend the decision: write at "
                   "least a couple of sentences citing the data.")
    elif verdict == "reject":
        st.error("The review board does not accept these findings. Look again at the limit that was crossed "
                 "first in the telemetry.")
    st.progress(min(st.session_state.progress["investigations"] / 2, 1.0),
                text=f"Investigations closed: {st.session_state.progress['investigations']} (2 needed, plus Mission 6)")


def page_campaign():
    page_header("Campaign planner", "LEVEL 4  //  MISSION DIRECTOR  //  BUDGET, SCHEDULE, RELIABILITY, TEAM")
    if st.session_state.level < 4:
        st.warning("The campaign planner opens at Level 4 (Mission Director).")
        return
    st.write("Plan a qualification campaign for the stand. Each firing is a full charge-hold-fire cycle with the "
             "hardware you choose. The plan must deliver the total impulse inside the budget and schedule with the "
             "required probability that no firing fails.")
    c1, c2, c3 = st.columns(3)
    target = c1.number_input("Campaign impulse target [N·s]", 1000.0, 100000.0, 8000.0, 500.0)
    budget = c2.number_input("Budget [USD]", 1000.0, 200000.0, 15000.0, 1000.0)
    hours = c3.number_input("Schedule available [h]", 1.0, 200.0, 24.0, 1.0)
    rel_t = c1.slider("Required campaign reliability", 0.80, 0.999, 0.90, 0.005)
    n = int(c2.number_input("Number of firings", 1, 200, 20))
    crew = int(c3.slider("Crew size (technicians + test conductor)", 1, 8, 3,
                         help="A larger crew turns the stand around faster but costs more per hour. "
                              "Below 3 people the chance of a procedural error per firing triples."))
    if "cp_cfg" not in st.session_state:
        st.session_state.cp_cfg = lv.acceptance_test_config()
    st.caption("Hardware and test sequence for one firing:")
    cfg = build_controls(copy.deepcopy(st.session_state.cp_cfg), "cp")
    if st.button("Evaluate campaign", type="primary", key="cp_run"):
        with st.spinner("Simulating one firing and scaling to the campaign..."):
            st.session_state.cp_out = lv.plan_campaign(cfg, n, crew, budget, target, hours, rel_t)
            st.session_state.cp_cfg = cfg
            if st.session_state.cp_out["passed"]:
                st.session_state.flags["campaign"] = True
    if "cp_out" in st.session_state:
        out = st.session_state.cp_out
        if out["passed"]:
            st.success(f"CAMPAIGN APPROVED - {out['impulse']:.0f} N·s for ${out['cost']:,.0f} "
                       f"({out['impulse'] / out['cost']:.2f} N·s per dollar)")
        else:
            st.error("CAMPAIGN NOT APPROVED - at least one requirement is not met.")
        st.dataframe(pd.DataFrame([{"Requirement": a, "Achieved": f"{b:,.3f}" if c_u == "" else f"{b:,.1f} {c_u}",
                                    "Target": t, "Result": "PASS" if p else "FAIL"}
                                   for a, b, t, p, c_u in out["checks"]]), hide_index=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Time per firing", f"{out['per_firing_h']:.2f} h")
        m2.metric("Turnaround (crew)", f"{out['turnaround_h']:.2f} h")
        m3.metric("P(structural failure) / firing", f"{out['p_struct']:.1e}")
        m4.metric("P(procedural error) / firing", f"{out['p_proc']:.2f}")
        st.plotly_chart(viz.metric_bars({k: {"v": v} for k, v in out["breakdown"].items()},
                                        [("v", "Cost breakdown [USD]")])[0], key="cp_cost")
        st.caption("Reliability: strength is treated as normally distributed (COV 5 % metal, 8 % composite), so "
                   "P_f = Φ((1/SF − 1)/COV) per firing; the campaign succeeds if no firing fails: R = (1 − P_f)^N.")
        results_block(out["run"], "cp_viz", label="One firing", mission="Campaign firing", show_3d=False)


def page_levels():
    page_header("Levels and access", "ENGINEER PROGRESSION  //  TEST-STAND ACCESS RIGHTS")
    p = st.session_state.progress
    earned = lv.unlocked_level(p)
    cols = st.columns(4)
    for col, L in zip(cols, lv.LEVELS):
        with col:
            with st.container(border=True):
                state = "CURRENT" if L.n == st.session_state.level else ("UNLOCKED" if L.n <= earned else "LOCKED")
                st.markdown(f"**LEVEL {L.n}**  ·  {state}")
                st.markdown(f"### {L.title}")
                st.caption(f"Test-stand role: {L.role}")
                st.write(L.summary)
                st.markdown("\n".join(f"* {a}" for a in L.access))
                if L.n < 4:
                    st.caption("To reach the next level: " + L.unlock)
    st.subheader("Achievements")
    achievements_grid()
    st.subheader("Your progress")
    st.dataframe(pd.DataFrame([
        {"Item": "Training challenges passed", "Count": p["training"], "Needed for": "Level 2 (3)"},
        {"Item": "Faults diagnosed", "Count": p["faults"], "Needed for": "Level 3 (2)"},
        {"Item": "Missions passed", "Count": p["missions"], "Needed for": "Level 3 (2)"},
        {"Item": "Failure investigations closed", "Count": p["investigations"], "Needed for": "Level 4 (2)"},
        {"Item": "Mission 6 composite tank passed", "Count": int(p["copv_passed"]), "Needed for": "Level 4 (1)"},
    ]), hide_index=True)
    st.subheader("Instructor feedback: where each item lives in the app")
    st.dataframe(pd.DataFrame([
        {"Requested": "Level 1 - Junior Engineer", "Implemented as": "Training page (4 thermo challenges), Observer access, hardware explorer"},
        {"Requested": "Level 2 - Test Engineer", "Implemented as": "Fault diagnosis from telemetry (5 faults), Missions 1-4, Operator access"},
        {"Requested": "Level 3 - Lead Engineer", "Implemented as": "Failure investigations IR-001 to IR-003, Missions 5-6, design authority, written justifications"},
        {"Requested": "Level 4 - Mission Director", "Implemented as": "Campaign planner: budget, schedule, reliability, crew size; report sign-off"},
        {"Requested": "Interactive 3D simulation", "Implemented as": "3D assembly, nozzle cutaway (Mach), tank cutaway (layers / stress)"},
        {"Requested": "Real-time telemetry", "Implemented as": "Control-room console: 8 sensor channels with noise, alarm limits, annunciators, strip charts, event log"},
        {"Requested": "Mission-based progression", "Implemented as": "Levels unlock from training, diagnoses, missions and investigations"},
        {"Requested": "AI engineering tutor", "Implemented as": "Run analysis with equations + question box (Claude API if configured)"},
        {"Requested": "Automated engineering reports", "Implemented as": "PDF test report: configuration, results, limit checks, plots, analysis, justification, sign-off"},
        {"Requested": "Composite parts", "Implemented as": "Type III / IV COPVs: fibres, liners, winding angle, netting analysis, liner load share, service-temperature window, Mission 6"},
    ]), hide_index=True)


# =============================================================== router
PAGE_FUNCS = {
    "Overview": page_home, "Hardware explorer": page_hardware, "Training": page_training,
    "Free play": page_free_play, "Fault diagnosis": page_faults, "Mission mode": page_missions,
    "Failure investigation": page_investigation, "Campaign planner": page_campaign,
    "Comparison mode": page_compare, "Validation lab": page_validation,
    "Theory and assumptions": page_theory, "Levels and access": page_levels,
}
def page_locked(page):
    need = PAGE_MIN_LEVEL[page]
    page_header(page, f"LOCKED  //  REQUIRES LEVEL {need} · {lv.LEVEL_BY_N[need].title.upper()}")
    st.info(f"**{page}** opens at Level {need} ({lv.LEVEL_BY_N[need].title}). Complete the objectives above "
            "to get there, or turn on Instructor mode in the sidebar to review every level.",
            icon=":material/lock:")


def achievements_grid(ncols=4):
    items = pg.achievements(game_state())
    got = sum(a[3] for a in items)
    st.caption(f"{got} of {len(items)} achievements earned")
    cols = st.columns(ncols)
    for j, (icon, name, desc, ok) in enumerate(items):
        with cols[j % ncols]:
            with st.container(border=True):
                st.markdown(f":material/{icon}: **{name}**" if ok else f":gray[:material/{icon}: **{name}**]")
                st.caption(("EARNED · " if ok else "LOCKED · ") + desc)


with st.sidebar:
    st.markdown("**TEST STAND // SIMULATOR**")
    st.session_state.engineer = st.text_input("Engineer name", st.session_state.get("engineer", ""),
                                              placeholder="for test reports")
    earned = lv.unlocked_level(st.session_state.progress)
    instructor = st.toggle("Instructor mode (all levels)", key="instructor",
                           help="Unlocks every level for review and grading.")
    top = 4 if instructor else earned
    options = list(range(1, top + 1))
    if st.session_state.level > top:
        st.session_state.level = top
    st.session_state.level = st.selectbox(
        "Engineer level", options, index=options.index(st.session_state.level),
        format_func=lambda n: f"Level {n} · {lv.LEVEL_BY_N[n].title}")
    L = current_level()
    gs = game_state()
    st.markdown(f"Access: **{L.role}**  ·  **{pg.xp_total(gs):,} XP**  ·  "
                f"{sum(a[3] for a in pg.achievements(gs))}/{len(pg.achievements(gs))} achievements")
    if st.session_state.page not in PAGES:
        st.session_state.page = PAGES[0]

    def _nav_label(pname):
        lvl_needed = PAGE_MIN_LEVEL[pname]
        return pname if pname in L.pages else f"{pname}  ·  locked (L{lvl_needed})"
    choice = st.radio("Navigate", PAGES, index=PAGES.index(st.session_state.page), format_func=_nav_label)
    if choice != st.session_state.page:
        st.session_state.page = choice
        st.rerun()
    st.markdown("---")
    st.caption("Progress is saved in this page's link: bookmark it to continue later.")
    st.caption("C-101 compressor (SSSF) → V-101 run tank (transient) → N-101 C-D nozzle (SSSF)")
    st.caption("AME 310 · Engineering Thermodynamics I")

if st.session_state.page in current_level().pages:
    PAGE_FUNCS[st.session_state.page]()
else:
    page_locked(st.session_state.page)

if st.session_state.pop("needs_rerun", False):
    st.rerun()          # a level-up changes the sidebar (level, unlocked pages); redraw it once
render_header_slots()

# save progress in the URL so a refresh or a bookmark keeps it
_code = pg.encode(game_state())
if st.query_params.get("p") != _code:
    st.query_params["p"] = _code
