"""Visualization: engineering-style system schematic (SVG) and Plotly charts.

Nothing in this file affects the physics; it only displays results produced by
thermo/simulation.py. Every chart is its own figure (no subplots), so titles
and axis labels can never collide, and the firing phase is plotted on its own
time axis (time since the main valve opened) so a 10 s burn is not squashed
into the end of a several-minute charge.
"""
import numpy as np
import plotly.graph_objects as go

# ----------------------------------------------------------------- palette
BG = "#000000"
PANEL = "#0b0d10"
GRID = "#1c2128"
AXIS = "#3a424d"
TEXT = "#e6e9ee"
MUTED = "#8b95a3"
CYAN = "#38bdf8"
AMBER = "#ffb020"
RED = "#ff4d4f"
GREEN = "#22c55e"
SERIES = {"A": CYAN, "B": AMBER, "C": "#a78bfa", "D": GREEN}
MONO = "IBM Plex Mono, SFMono-Regular, Menlo, Consolas, monospace"

REGIME_COLORS = {
    "no_flow": "#4b5563", "subsonic": "#6b7280", "shock_in_nozzle": RED,
    "overexpanded": AMBER, "ideal": GREEN, "underexpanded": CYAN,
}
REGIME_LABELS = {
    "no_flow": "No flow", "subsonic": "Subsonic (unchoked)",
    "shock_in_nozzle": "Normal shock in nozzle", "overexpanded": "Overexpanded",
    "ideal": "Ideally expanded", "underexpanded": "Underexpanded",
}


# ================================================================ charts
def _layout(fig, title, xtitle, ytitle, height=290, legend=True):
    fig.update_layout(
        title=dict(text=title.upper(), x=0.0, xanchor="left", y=0.97,
                   font=dict(family=MONO, size=12, color=MUTED)),
        height=height, margin=dict(l=58, r=16, t=40, b=46),
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(family=MONO, size=11, color=TEXT),
        showlegend=legend,
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.02, yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=MUTED)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=PANEL, bordercolor=AXIS, font=dict(family=MONO, color=TEXT)),
    )
    ax = dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, showline=True,
              ticks="outside", tickcolor=AXIS, title_font=dict(size=11, color=MUTED))
    fig.update_xaxes(title_text=xtitle, **ax)
    fig.update_yaxes(title_text=ytitle, **ax)
    return fig


MAX_PTS = 450


def _thin(x, y):
    """Decimate long series for display (keeps first/last points and the peak)."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n <= MAX_PTS:
        return x, y
    idx = np.unique(np.concatenate([np.linspace(0, n - 1, MAX_PTS).astype(int),
                                    [int(np.nanargmax(np.where(np.isfinite(y), y, -np.inf)))] if np.isfinite(y).any() else []]).astype(int))
    return x[idx], y[idx]


def _line(fig, x, y, name, color, dash=None, width=2):
    x, y = _thin(x, y)
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines",
                             line=dict(color=color, width=width, dash=dash)))


def _phase_mask(res, phase):
    ph = res["phase"]
    if phase == "fire":
        return np.array([p == "FIRE" for p in ph])
    return np.array([p != "FIRE" for p in ph])          # charge + hold


def has_fire(res):
    return any(p == "FIRE" for p in res["phase"])


def has_charge(res):
    return any(p == "CHARGE" for p in res["phase"])


def _colors(results):
    return dict(zip(results, SERIES.values()))


def firing_figures(results: dict):
    """Firing-phase charts on a burn-relative time axis (t = 0 at valve opening)."""
    cols = _colors(results)
    specs = [("Tank pressure", "P [bar]"), ("Thrust", "F [N]"),
             ("Specific impulse", "Isp [s]"), ("Nozzle mass flow", "mdot [g/s]"),
             ("Tank gas temperature", "T [K]"), ("Total impulse delivered", "I [N s]")]
    figs = [go.Figure() for _ in specs]
    multi = len(results) > 1
    for label, r in results.items():
        m = _phase_mask(r, "fire")
        if not m.any():
            continue
        t = r["t"][m] - r["t"][m][0]
        F = r["thrust"][m]
        # Isp is only meaningful while the nozzle produces positive thrust
        isp = np.where(F > 0.01 * max(F.max(), 1e-9), r["Isp"][m], np.nan)
        I_cum = r["I_tot"][m] - r["I_tot"][m][0]
        c = cols[label]
        _line(figs[0], t, r["P"][m] / 1e5, label, c)
        _line(figs[1], t, F, label, c)
        _line(figs[2], t, isp, label, c)
        _line(figs[3], t, r["mdot_out"][m] * 1e3, label, c)
        _line(figs[4], t, r["T"][m], label + " gas", c)
        _line(figs[4], t, r["Tw"][m], label + " wall", c, dash="dot", width=1.5)
        _line(figs[5], t, I_cum, label, c)
        if r["mdot_in"][m].max() > 0:
            _line(figs[3], t, r["mdot_in"][m] * 1e3, label + " compressor in", c, dash="dot", width=1.5)
    for f, (title, yt) in zip(figs, specs):
        _layout(f, title, "time since valve opened [s]", yt, legend=multi or title in
                ("Tank gas temperature", "Nozzle mass flow"))
    return figs


def charging_figures(results: dict, T_limit=None):
    """Charge and hold phase charts on absolute time."""
    cols = _colors(results)
    specs = [("Tank pressure", "P [bar]"), ("Tank gas and wall temperature", "T [K]"),
             ("Stored gas mass", "m [g]"), ("Compressor discharge temperature", "T [K]"),
             ("Compressor shaft power", "W [kW]"), ("Cumulative compressor work", "W [kJ]")]
    figs = [go.Figure() for _ in specs]
    multi = len(results) > 1
    for label, r in results.items():
        m = _phase_mask(r, "charge")
        if not m.any():
            continue
        t, c = r["t"][m], cols[label]
        on = r["comp_power"][m] > 0
        _line(figs[0], t, r["P"][m] / 1e5, label, c)
        _line(figs[1], t, r["T"][m], label + " gas", c)
        _line(figs[1], t, r["Tw"][m], label + " wall", c, dash="dot", width=1.5)
        _line(figs[2], t, r["m"][m] * 1e3, label, c)
        _line(figs[3], t, np.where(on, r["T_discharge"][m], np.nan), label, c)
        _line(figs[4], t, r["comp_power"][m] / 1e3, label, c)
        _line(figs[5], t, r["W_comp"][m] / 1e3, label, c)
    if T_limit:
        figs[3].add_hline(y=T_limit, line=dict(color=RED, dash="dash", width=1),
                          annotation_text="discharge limit %.0f K" % T_limit,
                          annotation_font=dict(color=RED, size=10), annotation_position="top left")
    for f, (title, yt) in zip(figs, specs):
        _layout(f, title, "time [s]", yt, legend=multi or title.startswith("Tank gas"))
    return figs


def timeline_figures(results: dict):
    """Whole test on absolute time, with the valve-opening instant marked."""
    cols = _colors(results)
    specs = [("Tank pressure", "P [bar]"), ("Tank gas temperature", "T [K]"),
             ("Stored gas mass", "m [g]"), ("Wall safety factor", "SF [-]")]
    figs = [go.Figure() for _ in specs]
    for label, r in results.items():
        c = cols[label]
        _line(figs[0], r["t"], r["P"] / 1e5, label, c)
        _line(figs[1], r["t"], r["T"], label, c)
        _line(figs[2], r["t"], r["m"] * 1e3, label, c)
        _line(figs[3], r["t"], np.minimum(r["SF"], 20), label, c)
        tf = r["config"].t_fire
        if tf is not None and tf < r["t"][-1]:
            for f in figs:
                f.add_vline(x=tf, line=dict(color=MUTED, dash="dot", width=1))
    sf_req = list(results.values())[0]["config"].vessel.SF_min
    figs[3].add_hline(y=sf_req, line=dict(color=RED, dash="dash", width=1),
                      annotation_text="required SF %.1f" % sf_req,
                      annotation_font=dict(color=RED, size=10))
    for f, (title, yt) in zip(figs, specs):
        _layout(f, title, "time [s]", yt, legend=len(results) > 1)
    return figs


def regime_strip(r):
    """Nozzle flow regime over the burn, on burn-relative time."""
    m = _phase_mask(r, "fire")
    fig = go.Figure()
    if m.any():
        t = r["t"][m] - r["t"][m][0]
        regs = [r["regime"][i] for i in np.where(m)[0]]
        for reg in REGIME_COLORS:
            mask = np.array([x == reg for x in regs])
            if mask.any():
                fig.add_trace(go.Scatter(x=t[mask], y=[reg] * mask.sum(), mode="markers",
                                         marker=dict(color=REGIME_COLORS[reg], size=7, symbol="square"),
                                         name=REGIME_LABELS[reg]))
    _layout(fig, "Nozzle flow regime", "time since valve opened [s]", "", height=230)
    fig.update_yaxes(showticklabels=False)
    return fig


def process_figures(results: dict):
    """T-s and P-v paths of the tank gas (two separate charts)."""
    cols = _colors(results)
    fts, fpv = go.Figure(), go.Figure()
    for label, r in results.items():
        gas, cfg = r["gas"], r["config"]
        s = gas.cp * np.log(r["T"] / 293.15) - gas.R * np.log(r["P"] / 101_325.0)
        v = cfg.vessel.volume / r["m"]
        _line(fts, s, r["T"], label, cols[label])
        _line(fpv, v, r["P"] / 1e5, label, cols[label])
        for f, x, y in ((fts, s, r["T"]), (fpv, v, r["P"] / 1e5)):
            f.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", showlegend=False,
                                   marker=dict(color=cols[label], size=8, symbol="circle-open")))
    _layout(fts, "T-s path of tank gas", "s - s_ref [J/(kg K)]", "T [K]", height=330, legend=len(results) > 1)
    _layout(fpv, "P-v path of tank gas", "specific volume v [m^3/kg]", "P [bar]", height=330, legend=len(results) > 1)
    fpv.update_xaxes(type="log")
    fpv.update_yaxes(type="log")
    return [fts, fpv]


def energy_figure(r):
    """First-law bookkeeping for the tank control volume (kJ)."""
    U0, U1 = r["U"][0], r["U"][-1]
    names = ["H in (compressor)", "H out (nozzle)", "Q from wall", "dU tank", "Residual"]
    resid = (U1 - U0) - (r["H_in"][-1] - r["H_out"][-1] + r["Q_wall_cum"][-1])
    vals = [r["H_in"][-1] / 1e3, -r["H_out"][-1] / 1e3, r["Q_wall_cum"][-1] / 1e3,
            (U1 - U0) / 1e3, resid / 1e3]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[CYAN, AMBER, "#a78bfa", GREEN, MUTED],
                           text=["%.2f" % v for v in vals], textposition="outside",
                           textfont=dict(family=MONO, color=TEXT)))
    _layout(fig, "Tank first law: dU = H_in - H_out + Q", "", "energy [kJ]", height=330, legend=False)
    return fig


def metric_bars(summaries: dict, metrics: list):
    """One small bar chart per metric (avoids subplot title overlap)."""
    cols = dict(zip(summaries, SERIES.values()))
    figs = []
    for key, title in metrics:
        fig = go.Figure()
        for label, s in summaries.items():
            fig.add_trace(go.Bar(x=[label], y=[s[key]], marker_color=cols[label], showlegend=False,
                                 text=["%.3g" % s[key]], textposition="outside",
                                 textfont=dict(family=MONO, color=TEXT)))
        _layout(fig, title, "", "", height=250, legend=False)
        figs.append(fig)
    return figs


def simple_line(x_series, title, xtitle, ytitle, height=300):
    """x_series: list of (x, y, name, color, dash)."""
    fig = go.Figure()
    for x, y, name, color, dash in x_series:
        _line(fig, x, y, name, color, dash=dash, width=4 if dash is None and color == MUTED else 2)
    return _layout(fig, title, xtitle, ytitle, height=height)


# ============================================================== schematic
def _valve(x, y, is_open, tag):
    col = GREEN if is_open else RED
    fill = col if is_open else "none"
    return (f'<polygon points="{x-14},{y-10} {x},{y} {x-14},{y+10}" fill="{fill}" stroke="{col}" stroke-width="1.5"/>'
            f'<polygon points="{x+14},{y-10} {x},{y} {x+14},{y+10}" fill="{fill}" stroke="{col}" stroke-width="1.5"/>'
            f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y-16}" stroke="{col}" stroke-width="1.5"/>'
            f'<rect x="{x-7}" y="{y-24}" width="14" height="8" fill="none" stroke="{col}" stroke-width="1.5"/>'
            f'<text x="{x}" y="{y+26}" class="tag" text-anchor="middle">{tag}</text>'
            f'<text x="{x}" y="{y+38}" class="small" text-anchor="middle" fill="{col}">{"OPEN" if is_open else "CLOSED"}</text>')


def _instrument(x, y, tag, value, x_tap, y_tap):
    return (f'<line x1="{x_tap}" y1="{y_tap}" x2="{x}" y2="{y+15}" stroke="{AXIS}" stroke-width="1" stroke-dasharray="3 3"/>'
            f'<circle cx="{x}" cy="{y}" r="15" fill="{BG}" stroke="{MUTED}" stroke-width="1"/>'
            f'<text x="{x}" y="{y+4}" class="tag" text-anchor="middle">{tag}</text>'
            f'<text x="{x+22}" y="{y+4}" class="val">{value}</text>')


def _rmax(state):
    from thermo.nozzle import plume_geometry
    try:
        return plume_geometry(state["k"], state["Me"], state["Pe"], state["Pa"])["r_max"]
    except (KeyError, TypeError, ValueError):
        return None


def _plume(regime, frac, x0, y0, rmax=None):
    if regime in ("no_flow",) or frac <= 0.01:
        return ""
    L = 40 + 110 * float(np.clip(frac, 0, 1))
    c = REGIME_COLORS.get(regime, CYAN)
    a = 'stroke-dasharray="6 5"><animate attributeName="stroke-dashoffset" from="22" to="0" dur="0.35s" repeatCount="indefinite"/></path>'
    if regime == "underexpanded":
        b = 22 * float(np.clip(rmax if rmax else 1.9, 1.0, 3.2))      # widest half-width from the real Pe/Pa (isentropic jet)
        paths = [f'M{x0},{y0-22} C{x0+L*0.35},{y0-b} {x0+L*0.7},{y0-0.85*b} {x0+L},{y0-0.6*b}',
                 f'M{x0},{y0+22} C{x0+L*0.35},{y0+b} {x0+L*0.7},{y0+0.85*b} {x0+L},{y0+0.6*b}']
    elif regime == "overexpanded":
        paths = [f'M{x0},{y0-22} C{x0+L*0.3},{y0-10} {x0+L*0.6},{y0-14} {x0+L},{y0-8}',
                 f'M{x0},{y0+22} C{x0+L*0.3},{y0+10} {x0+L*0.6},{y0+14} {x0+L},{y0+8}']
    elif regime == "ideal":
        paths = [f'M{x0},{y0-22} L{x0+L},{y0-20}', f'M{x0},{y0+22} L{x0+L},{y0+20}']
    else:
        L = 30 + 30 * frac
        paths = [f'M{x0},{y0-22} L{x0+L},{y0-28}', f'M{x0},{y0+22} L{x0+L},{y0+28}']
    out = "".join(f'<path d="{p}" fill="none" stroke="{c}" stroke-width="1.6" {a}' for p in paths)
    out += f'<line x1="{x0}" y1="{y0}" x2="{x0+L}" y2="{y0}" stroke="{c}" stroke-width="1" stroke-dasharray="2 6" opacity="0.6"/>'
    if regime in ("overexpanded", "underexpanded", "ideal"):
        for i in range(1, 4):
            cx = x0 + i * L / 4
            out += (f'<polygon points="{cx-9},{y0} {cx},{y0-7} {cx+9},{y0} {cx},{y0+7}" '
                    f'fill="none" stroke="{c}" stroke-width="1"/>')
    return out


def system_svg(state: dict, cfg, P_max: float, F_max: float) -> str:
    """Process schematic of the test stand at one instant (P&ID style)."""
    comp, ves = cfg.compressor, cfg.vessel
    firing = state["phase"] == "FIRE"
    charging = state["comp_power"] > 0
    reg = state["regime"] if firing else "no_flow"
    frac = float(np.clip(state["P"] / max(P_max, 1.0), 0, 1))
    sf = state["SF"]
    sf_col = GREEN if sf >= ves.SF_min else (AMBER if sf >= 1.0 else RED)
    sf_txt = "&#8734;" if not np.isfinite(sf) or sf > 99 else "%.2f" % sf
    td = state.get("T_discharge")
    td_ok = td is not None and np.isfinite(td) and charging
    td_txt = "%.0f K" % td if td_ok else "---"
    td_col = RED if td_ok and td > comp.T_limit else TEXT
    flow = lambda on, dur: (f'stroke="{CYAN}" stroke-dasharray="8 6"><animate attributeName="stroke-dashoffset" '
                            f'from="28" to="0" dur="{dur}s" repeatCount="indefinite"/></line>') if on else f'stroke="{AXIS}"></line>'
    rot = ('<animateTransform attributeName="transform" type="rotate" from="0 130 150" to="360 130 150" '
           'dur="1s" repeatCount="indefinite"/>') if charging else ""
    cooler = ""
    if comp.intercool and comp.stages > 1:
        cooler += "IC "
    if comp.aftercool:
        cooler += "AC"
    fill_h = 104 * frac
    isp_txt = "%.1f s" % state["Isp"] if firing and state["thrust"] > 0 else "---"
    return f"""
<svg viewBox="0 0 1000 300" xmlns="http://www.w3.org/2000/svg" style="width:100%;background:{BG};font-family:{MONO}">
<style>
 .tag{{font-size:10px;fill:{MUTED};letter-spacing:.06em}}
 .val{{font-size:12px;fill:{TEXT}}}
 .small{{font-size:10px;fill:{MUTED}}}
 .hdr{{font-size:11px;fill:{MUTED};letter-spacing:.1em}}
 .big{{font-size:20px;fill:{TEXT}}}
</style>
<defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
<path d="M20 0 L0 0 0 20" fill="none" stroke="#0d1117" stroke-width="1"/></pattern>
<clipPath id="tankclip"><rect x="380" y="98" width="260" height="104" rx="52"/></clipPath></defs>
<rect x="0" y="0" width="1000" height="300" fill="{BG}"/>
<rect x="0" y="0" width="1000" height="300" fill="url(#grid)"/>
<rect x="0.5" y="0.5" width="999" height="299" fill="none" stroke="{GRID}"/>
<text x="16" y="22" class="hdr">PRESSURE-FED TEST STAND  //  PROCESS SCHEMATIC</text>
<text x="984" y="22" class="hdr" text-anchor="end">T+{state['t']:.2f} s   PHASE {state['phase']}   {REGIME_LABELS.get(reg,'').upper()}</text>
<line x1="16" y1="30" x2="984" y2="30" stroke="{GRID}"/>

<text x="22" y="112" class="tag">AMBIENT</text>
<text x="22" y="126" class="small">{cfg.Pa/1e3:.1f} kPa</text>
<text x="22" y="139" class="small">{comp.T_in:.0f} K</text>
<line x1="70" y1="150" x2="94" y2="150" stroke-width="3" {flow(charging, 0.6)}

<circle cx="130" cy="150" r="34" fill="{BG}" stroke="{TEXT}" stroke-width="1.6"/>
<line x1="100" y1="134" x2="160" y2="140" stroke="{TEXT}" stroke-width="1.2"/>
<line x1="100" y1="166" x2="160" y2="160" stroke="{TEXT}" stroke-width="1.2"/>
<g>{rot}<line x1="130" y1="124" x2="130" y2="176" stroke="{CYAN if charging else AXIS}" stroke-width="1.5"/>
<line x1="104" y1="150" x2="156" y2="150" stroke="{CYAN if charging else AXIS}" stroke-width="1.5"/></g>
<text x="130" y="200" class="tag" text-anchor="middle">C-101 COMPRESSOR</text>
<text x="130" y="214" class="small" text-anchor="middle">{comp.stages} STG  {cooler}</text>
<text x="130" y="232" class="val" text-anchor="middle" fill="{td_col}" style="fill:{td_col}">TDIS {td_txt}</text>
<text x="130" y="248" class="val" text-anchor="middle">PWR {state['comp_power']/1e3:.2f} kW</text>

<line x1="164" y1="150" x2="296" y2="150" stroke-width="3" {flow(charging, 0.6)}
{_valve(310, 150, charging, "XV-101 FILL")}
<line x1="324" y1="150" x2="380" y2="150" stroke-width="3" {flow(charging, 0.6)}

<g clip-path="url(#tankclip)"><rect x="380" y="{202-fill_h:.1f}" width="260" height="{fill_h:.1f}" fill="{AMBER}" opacity="0.18"/></g>
<rect x="380" y="98" width="260" height="104" rx="52" fill="none" stroke="{sf_col}" stroke-width="2"/>
<text x="510" y="140" class="big" text-anchor="middle">{state['P']/1e5:.1f} bar</text>
<text x="510" y="160" class="val" text-anchor="middle">T {state['T']:.0f} K   m {state['m']*1e3:.0f} g</text>
<text x="510" y="176" class="small" text-anchor="middle">WALL {state['Tw']:.0f} K</text>
<text x="510" y="224" class="tag" text-anchor="middle">V-101 RUN TANK  //  {ves.material.upper()}  t={ves.t*1e3:.1f} mm  V={ves.volume*1e3:.2f} L</text>
<text x="510" y="242" class="val" text-anchor="middle" style="fill:{sf_col}">SF {sf_txt}  (REQ {ves.SF_min:.1f})</text>
{_instrument(450, 58, "PT", f"{state['P']/1e5:.1f} bar", 450, 100)}
{_instrument(570, 58, "TT", f"{state['T']:.0f} K", 570, 100)}

<line x1="640" y1="150" x2="696" y2="150" stroke-width="3" {flow(firing, 0.3)}
{_valve(710, 150, firing, "XV-102 MAIN")}
<line x1="724" y1="150" x2="760" y2="150" stroke-width="3" {flow(firing, 0.3)}

<path d="M760,128 L790,140 L800,140 L832,114 L832,186 L800,160 L790,160 L760,172 Z" fill="none" stroke="{TEXT}" stroke-width="1.6"/>
<text x="796" y="210" class="tag" text-anchor="middle">N-101 C-D NOZZLE</text>
<text x="796" y="224" class="small" text-anchor="middle">Ae/A* {cfg.nozzle.eps:.1f}  d* {cfg.nozzle.d_throat*1e3:.1f} mm</text>
{_plume(reg, state['thrust'] / max(F_max, 1e-9), 834, 150, _rmax(state))}
<rect x="824" y="236" width="164" height="52" fill="{PANEL}" stroke="{GRID}"/>
<text x="834" y="252" class="tag">LC-101 THRUST</text>
<text x="834" y="276" class="big" style="font-size:18px">{state['thrust']:.1f} N</text>
<text x="980" y="276" class="small" text-anchor="end">Isp {isp_txt}</text>
</svg>"""


def state_at(res, i):
    keys = ["t", "P", "T", "Tw", "m", "thrust", "SF", "comp_power", "T_discharge", "Isp"]
    s = {k: float(res[k][i]) for k in keys}
    s["phase"], s["regime"] = res["phase"][i], res["regime"][i]
    # nozzle exit state, so the plume graphics can be drawn from the actual Pe/Pa and Me
    s["Pe"], s["Me"], s["Pa"] = float(res["Pe"][i]), float(res["Me"][i]), float(res["Pa"][i])
    s["k"] = float(res["gas"].k)
    return s
