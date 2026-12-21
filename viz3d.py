"""Three-dimensional hardware views of the test stand (Plotly WebGL).

Every part is built from its real dimensions in the simulation config, so the
pictures change when the user changes the hardware:

  * assembly_figure  - the whole stand: skid-mounted compressor, fill line,
                       XV-101 / XV-102 ball valves, the run tank on its saddles
                       (bare metal or filament-wound composite), instrumentation,
                       thrust stand with load cell, C-D nozzle and exhaust plume.
  * nozzle_figure    - quarter-cutaway of the C-D nozzle; the flow passage is
                       coloured by the local Mach number from the area-Mach
                       relation (with the normal-shock jump when one is present).
  * tank_figure      - cutaway of the vessel wall showing the liner and the
                       hoop/helical overwrap layers, coloured by appearance or by
                       stress relative to the allowable.

Nothing here changes the physics; it only draws the parts and the state passed in.
"""
import numpy as np
import plotly.graph_objects as go

from thermo.nozzle import mach_from_area, area_ratio, normal_shock_p_ratio

BG = "#000000"
TEXT = "#e6e9ee"
MUTED = "#8b95a3"
MONO = "IBM Plex Mono, SFMono-Regular, Menlo, Consolas, monospace"

# Material appearance: (colorscale, lighting)
STEEL = [[0, "#2b3036"], [0.45, "#6c747d"], [0.7, "#a9b1ba"], [1, "#e3e7eb"]]
ALUMINUM = [[0, "#4a5058"], [0.5, "#9aa3ad"], [0.8, "#c9d0d7"], [1, "#f2f4f6"]]
TITANIUM = [[0, "#3b3a40"], [0.5, "#7d7a86"], [0.8, "#aaa6b3"], [1, "#d9d6df"]]
CARBON = [[0, "#050505"], [0.35, "#141619"], [0.6, "#2a2e33"], [0.85, "#4b5159"], [1, "#7c848d"]]
ARAMID = [[0, "#4a3a08"], [0.5, "#b8901c"], [1, "#f0cc55"]]
GLASS = [[0, "#3d4a3f"], [0.5, "#8fa394"], [1, "#d8e4da"]]
HDPE = [[0, "#bfbfb2"], [1, "#f4f4ea"]]
PAINT_BLUE = [[0, "#0e2238"], [0.5, "#1f4d7a"], [1, "#4f86bf"]]
PAINT_DARK = [[0, "#101215"], [1, "#2c3138"]]
BRASS = [[0, "#5c4512"], [0.6, "#b58f34"], [1, "#e6c675"]]

METAL_LIGHT = dict(ambient=0.32, diffuse=0.75, specular=1.2, roughness=0.25, fresnel=0.35)
MATTE_LIGHT = dict(ambient=0.45, diffuse=0.85, specular=0.25, roughness=0.8, fresnel=0.05)
COMPOSITE_LIGHT = dict(ambient=0.55, diffuse=0.75, specular=0.35, roughness=0.55, fresnel=0.1)
LIGHTPOS = dict(x=2000, y=-3000, z=4000)

STRESS_SCALE = "Turbo"
MACH_SCALE = "Plasma"


def _metal_scale(name):
    if "Steel" in name:
        return STEEL
    if "Titanium" in name:
        return TITANIUM
    return ALUMINUM


def _fiber_scale(name):
    if "Aramid" in name:
        return ARAMID
    if "glass" in name:
        return GLASS
    return CARBON


# ================================================================ primitives
def revolve(x, r, theta0=0.0, theta1=2 * np.pi, n_theta=56, center=(0, 0, 0), color=None,
            colorscale=STEEL, lighting=METAL_LIGHT, name="", cmin=0, cmax=1, opacity=1.0,
            showscale=False, colorbar=None, hover=None, axis="x"):
    """Surface of revolution of the profile r(x) about the chosen axis."""
    x, r = np.asarray(x, float), np.asarray(r, float)
    th = np.linspace(theta0, theta1, n_theta)
    X, TH = np.meshgrid(x, th, indexing="ij")
    R = np.repeat(r[:, None], n_theta, axis=1)
    a, b = R * np.cos(TH), R * np.sin(TH)
    cx, cy, cz = center
    if axis == "x":
        Xs, Ys, Zs = X + cx, a + cy, b + cz
    elif axis == "z":
        Xs, Ys, Zs = a + cx, b + cy, X + cz
    else:
        Xs, Ys, Zs = a + cx, X + cy, b + cz
    if color is None:
        color = np.full_like(X, 0.6)
    elif callable(color):
        color = color(X, TH, R)
    return go.Surface(x=Xs, y=Ys, z=Zs, surfacecolor=color, colorscale=colorscale, cmin=cmin, cmax=cmax,
                      showscale=showscale, colorbar=colorbar, lighting=lighting, lightposition=LIGHTPOS,
                      opacity=opacity, name=name, hoverinfo="text" if hover else "skip",
                      text=hover, hovertemplate=(hover + "<extra></extra>") if hover else None)


def tube(p0, p1, radius, n=28, colorscale=STEEL, lighting=METAL_LIGHT, name="", shade=0.65, hover=None):
    """Straight pipe between two points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    u = d / L
    a = np.cross(u, [0, 0, 1]) if abs(u[2]) < 0.9 else np.cross(u, [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    s = np.linspace(0, L, 2)
    th = np.linspace(0, 2 * np.pi, n)
    S, TH = np.meshgrid(s, th, indexing="ij")
    P = (p0[:, None, None] + u[:, None, None] * S
         + radius * (a[:, None, None] * np.cos(TH) + b[:, None, None] * np.sin(TH)))
    col = shade + 0.35 * np.cos(TH - 0.8)
    return go.Surface(x=P[0], y=P[1], z=P[2], surfacecolor=col, colorscale=colorscale, cmin=0, cmax=1,
                      showscale=False, lighting=lighting, lightposition=LIGHTPOS, name=name,
                      hoverinfo="text" if hover else "skip", text=hover,
                      hovertemplate=(hover + "<extra></extra>") if hover else None)


def box(center, size, color="#30353b", opacity=1.0, name="", hover=None, flat=True):
    """Axis-aligned box as a Mesh3d."""
    cx, cy, cz = center
    dx, dy, dz = (s / 2 for s in size)
    x = np.array([-1, 1, 1, -1, -1, 1, 1, -1]) * dx + cx
    y = np.array([-1, -1, 1, 1, -1, -1, 1, 1]) * dy + cy
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz + cz
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=color, opacity=opacity, flatshading=flat,
                     lighting=MATTE_LIGHT, lightposition=LIGHTPOS, name=name,
                     hoverinfo="text" if hover else "skip", hovertext=hover)


def disk(center, radius, axis="x", color_scale=STEEL, shade=0.6, n=40):
    """Flat end cap."""
    r = np.linspace(0, radius, 2)
    th = np.linspace(0, 2 * np.pi, n)
    R, TH = np.meshgrid(r, th, indexing="ij")
    a, b = R * np.cos(TH), R * np.sin(TH)
    cx, cy, cz = center
    if axis == "x":
        X, Y, Z = np.full_like(a, cx), a + cy, b + cz
    else:
        X, Y, Z = a + cx, b + cy, np.full_like(a, cz)
    return go.Surface(x=X, y=Y, z=Z, surfacecolor=np.full_like(a, shade), colorscale=color_scale,
                      cmin=0, cmax=1, showscale=False, lighting=METAL_LIGHT, lightposition=LIGHTPOS,
                      hoverinfo="skip")


def label(pos, text, color=TEXT, size=11):
    return go.Scatter3d(x=[pos[0]], y=[pos[1]], z=[pos[2]], mode="text", text=[text],
                        textfont=dict(family=MONO, size=size, color=color), hoverinfo="skip",
                        showlegend=False)


def ring(center, radius, axis="x", color="#38bdf8", width=3, n=48):
    th = np.linspace(0, 2 * np.pi, n)
    cx, cy, cz = center
    if axis == "x":
        x, y, z = np.full(n, cx), cy + radius * np.cos(th), cz + radius * np.sin(th)
    else:
        x, y, z = cx + radius * np.cos(th), cy + radius * np.sin(th), np.full(n, cz)
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False)


# ================================================================ geometry
def tank_profile(r_out, L, n_head=20, n_cyl=48):
    """Axial stations (x from 0) and radii for a cylinder with hemispherical heads."""
    phi = np.linspace(-np.pi / 2, 0, n_head)
    x1 = r_out + r_out * np.sin(phi)
    r1 = r_out * np.cos(phi)
    x2 = np.linspace(r_out, r_out + L, n_cyl)[1:-1]
    r2 = np.full_like(x2, r_out)
    x3 = r_out + L + r_out * np.sin(-phi[::-1])
    r3 = r_out * np.cos(-phi[::-1])
    x = np.concatenate([x1, x2, x3])
    r = np.concatenate([r1, r2, r3])
    zone = np.concatenate([np.zeros_like(x1), np.ones_like(x2), np.zeros_like(x3)])   # 0 head, 1 cylinder
    r = np.maximum(r, 1e-4)
    return x, r, zone


def nozzle_profile(d_throat, eps, n=90):
    """Conical C-D nozzle: 30 deg converging half-angle, circular throat, 15 deg conical diverging section.

    Returns x [m] (throat at x = 0), inner radius r [m], local area ratio A/A* and a
    flag that is True in the diverging section.
    """
    rt = d_throat / 2
    rc = 2.5 * rt                      # inlet radius (contraction ratio 6.25)
    re = rt * np.sqrt(max(eps, 1.0))
    a_c, a_d = np.radians(30), np.radians(15)
    Rcu, Rcd = 1.5 * rt, 0.4 * rt      # upstream / downstream throat radii of curvature
    # converging: straight cone then arc into the throat
    x_arc_u = -Rcu * np.sin(a_c)
    r_arc_u_end = rt + Rcu * (1 - np.cos(a_c))
    x_cone_start = x_arc_u - (rc - r_arc_u_end) / np.tan(a_c)
    xs = np.linspace(x_cone_start, x_arc_u, n // 4)
    rs = r_arc_u_end + (x_arc_u - xs) * np.tan(a_c)
    th = np.linspace(-a_c, 0, n // 6)
    xa, ra = Rcu * np.sin(th), rt + Rcu * (1 - np.cos(th))
    # diverging: short arc then 15 deg cone
    th2 = np.linspace(0, a_d, n // 8)
    xb, rb = Rcd * np.sin(th2), rt + Rcd * (1 - np.cos(th2))
    if re > rb[-1]:
        L_cone = (re - rb[-1]) / np.tan(a_d)
        xd = np.linspace(xb[-1], xb[-1] + L_cone, n // 2)
        rd = rb[-1] + (xd - xb[-1]) * np.tan(a_d)
    else:
        xd, rd = xb[-1:], rb[-1:]
    x = np.concatenate([xs, xa[1:], xb[1:], xd[1:]])
    r = np.concatenate([rs, ra[1:], rb[1:], rd[1:]])
    div = x > 0
    return x, r, (r / rt) ** 2, div


def mach_distribution(AR, div, k, regime, shock_AR=np.nan, P0=None, Pa=None):
    """Local Mach number along the nozzle for the current flow regime."""
    M = np.zeros_like(AR)
    for i, (a, d) in enumerate(zip(AR, div)):
        a = max(a, 1.0 + 1e-9)
        if regime in ("no_flow",):
            M[i] = 0.0
        elif regime == "subsonic":
            M[i] = np.nan      # filled below
        elif d and (regime != "shock_in_nozzle" or not np.isfinite(shock_AR) or a <= shock_AR):
            M[i] = mach_from_area(a, k, supersonic=True)
        elif d:
            # downstream of a normal shock: subsonic branch referenced to the new sonic area
            M1 = mach_from_area(shock_AR, k, supersonic=True)
            M2 = np.sqrt((1 + 0.5 * (k - 1) * M1 ** 2) / (k * M1 ** 2 - 0.5 * (k - 1)))
            A2s = shock_AR / area_ratio(M2, k)          # A/A* (original) of the new throat
            M[i] = mach_from_area(max(a / A2s, 1.0 + 1e-9), k, supersonic=False)
        else:
            M[i] = mach_from_area(a, k, supersonic=False)
    if regime == "subsonic" and P0 and Pa and P0 > Pa:
        Me = np.sqrt(2.0 / (k - 1.0) * ((P0 / Pa) ** ((k - 1.0) / k) - 1.0))
        Aref = AR[-1] / area_ratio(max(Me, 1e-6), k)    # virtual sonic area
        M = np.array([mach_from_area(max(a / Aref, 1.0 + 1e-9), k, supersonic=False) for a in AR])
    return M


# ================================================================ layout
def _scene(fig, height, eye=(1.6, -1.6, 0.9), title=None, center=None):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=34 if title else 0, b=0), paper_bgcolor=BG,
        title=dict(text=title.upper(), x=0.01, y=0.98, font=dict(family=MONO, size=12, color=MUTED)) if title else None,
        showlegend=False, font=dict(family=MONO, color=TEXT),
        scene=dict(bgcolor=BG, aspectmode="data",
                   xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]),
                               center=dict(x=0, y=0, z=0) if center is None else center),
                   dragmode="orbit"),
        hoverlabel=dict(bgcolor="#0b0d10", font=dict(family=MONO, color=TEXT)))
    return fig


# ================================================================ tank
def _tank_surface(ves, x0, z0, P_gauge=0.0, color_mode="appearance", theta=(0, 2 * np.pi), radius_offset=0.0,
                  layer="outer", opacity=1.0, showscale=False):
    """One wall layer of the tank. layer = 'outer' | 'liner' | 'hoop' | 'helical'."""
    if layer == "liner":
        r_out = ves.r + ves.t
    elif layer == "hoop":
        r_out = ves.r + ves.t + ves.t_comp * ves.ply_split["hoop"]
    else:
        r_out = ves.r + ves.t_total
    r_out += radius_offset
    x, r, zone = tank_profile(r_out, ves.L)
    x = x + x0 - r_out
    st = ves.stresses(P_gauge)
    sf_req = ves.SF_min
    if color_mode == "stress":
        # cylinder carries the full stress, hemispherical heads half of it (P r / 2t)
        util = np.where(zone > 0.5, 1.0, 0.5) * (sf_req / st["SF"] if np.isfinite(st["SF"]) else 0.0)
        color = lambda X, TH, R: np.repeat(util[:, None], X.shape[1], axis=1)
        cs, lt, cmin, cmax = STRESS_SCALE, MATTE_LIGHT, 0.0, 1.2
        cb = dict(title=dict(text="σ / σ_allow", font=dict(size=10, color=MUTED)), len=0.6, thickness=10,
                  tickfont=dict(size=9, color=MUTED), x=1.0) if showscale else None
        hover = f"V-101 run tank<br>governing stress {st['hoop'] / 1e6:.0f} MPa<br>SF {st['SF']:.2f} ({st['mode']})"
    else:
        cb, cmin, cmax = None, 0, 1
        if ves.is_composite and layer in ("outer", "helical"):
            a = np.radians(ves.helix_deg)
            n_band = 14
            def color(X, TH, R):
                s = (X - x0) / max(r_out, 1e-6)
                w1 = np.cos(n_band * (TH - s * np.tan(a)))
                w2 = np.cos(n_band * (TH + s * np.tan(a)))
                weave = 0.42 + 0.30 * np.sign(w1 * w2) * np.abs(w1 * w2) ** 0.25
                return np.clip(weave + 0.10 * np.cos(TH - 2.4), 0, 1)
            cs, lt = _fiber_scale(ves.fiber), COMPOSITE_LIGHT
        elif ves.is_composite and layer == "hoop":
            def color(X, TH, R):
                return np.clip(0.45 + 0.25 * np.sign(np.sin(220 * (X - x0))) + 0.1 * np.cos(TH), 0, 1)
            cs, lt = _fiber_scale(ves.fiber), COMPOSITE_LIGHT
        elif layer == "liner" and ves.is_type4:
            color = lambda X, TH, R: 0.55 + 0.3 * np.cos(TH - 0.6)
            cs, lt = HDPE, MATTE_LIGHT
        else:
            def color(X, TH, R):
                brushed = 0.04 * np.sin(900 * (X - x0) + 3 * np.sin(5 * TH))
                return np.clip(0.55 + 0.35 * np.cos(TH - 0.7) + brushed, 0, 1)
            cs, lt = _metal_scale(ves.liner.name if ves.is_composite else ves.material), METAL_LIGHT
        names = {"outer": ves.mat.name if not ves.is_composite else ves.fib.name + " overwrap",
                 "liner": ves.liner.name + " liner", "hoop": "hoop plies", "helical": "helical plies"}
        hover = f"V-101 run tank<br>{names[layer]}"
    return revolve(x, r, theta[0], theta[1], center=(0, 0, z0), color=color, colorscale=cs, lighting=lt,
                   cmin=cmin, cmax=cmax, showscale=showscale, colorbar=cb, hover=hover, opacity=opacity,
                   n_theta=96 if ves.is_composite else 48)


def tank_figure(cfg, P_gauge, color_mode="appearance", height=430):
    """Cutaway of the run tank showing every wall layer."""
    ves = cfg.vessel
    fig = go.Figure()
    # remove the upper-front quadrant (the one facing the camera); inner layers
    # extend progressively further into the cut so every layer is visible
    cut0, cut1 = np.pi, 2.5 * np.pi
    stack = ["liner"] + (["hoop", "helical"] if ves.is_composite else [])
    x, r, _ = tank_profile(ves.r, ves.L)
    fig.add_trace(revolve(x, r * 0.999, cut0 - 0.75, cut1, center=(0, 0, 0),
                          color=lambda X, TH, R: 0.2 + 0 * X, colorscale=PAINT_DARK, lighting=MATTE_LIGHT,
                          hover="gas space"))
    n = len(stack)
    for i, layer in enumerate(stack):
        th0 = cut0 - 0.55 * (n - 1 - i) / max(n - 1, 1) if n > 1 else cut0
        fig.add_trace(_tank_surface(ves, ves.r, 0.0, P_gauge, color_mode, theta=(th0, cut1),
                                    layer=layer, showscale=(color_mode == "stress" and i == n - 1)))
        # cut edge: a bright line marks each layer's thickness on the section plane
        r_lay = {"liner": ves.r + ves.t,
                 "hoop": ves.r + ves.t + ves.t_comp * ves.ply_split["hoop"],
                 "helical": ves.r + ves.t_total}[layer]
        xx, rr, _ = tank_profile(r_lay, ves.L)
        xx = xx - r_lay + ves.r
        fig.add_trace(go.Scatter3d(x=xx, y=rr * np.cos(th0), z=rr * np.sin(th0), mode="lines",
                                   line=dict(color={"liner": "#cbd5e1", "hoop": "#f59e0b", "helical": "#38bdf8"}[layer],
                                             width=4), hoverinfo="text", hovertext=layer, showlegend=False))
    # polar bosses (ports) at both ends
    xe = 2 * ves.r + ves.L
    for xb, sgn in ((0.0, -1), (xe, 1)):
        rb = max(0.22 * ves.r, 0.006)
        fig.add_trace(revolve([xb - sgn * 0.002, xb + sgn * 0.035], [rb, rb], center=(0, 0, 0),
                              colorscale=STEEL, lighting=METAL_LIGHT,
                              color=lambda X, TH, R: 0.55 + 0.35 * np.cos(TH - 0.7)))
    fig.add_trace(label((xe / 2, 0, ves.r + ves.t_total + 0.035),
                        "V-101  " + (ves.construction.split(" - ")[0]), size=12))
    t_txt = (f"{ves.liner.name} liner {ves.t * 1e3:.1f} mm + {ves.fib.name.split(' /')[0]} "
             f"{ves.t_comp * 1e3:.1f} mm (hoop {100 * ves.ply_split['hoop']:.0f} %, "
             f"helical ±{ves.helix_deg:.0f}° {100 * ves.ply_split['helical']:.0f} %)"
             if ves.is_composite else f"{ves.material} wall {ves.t * 1e3:.1f} mm")
    fig.add_trace(label((xe / 2, 0, -(ves.r + ves.t_total) - 0.03), t_txt, color=MUTED, size=10))
    return _scene(fig, height, eye=(0.45, -2.3, 1.35),
                  title="Run tank cutaway" + (" // stress relative to allowable" if color_mode == "stress" else ""))


# ================================================================ nozzle
def nozzle_figure(cfg, state, gas, nz=None, height=430):
    """Quarter-cutaway of the C-D nozzle, flow passage coloured by Mach number."""
    noz = cfg.nozzle
    x, r, AR, div = nozzle_profile(noz.d_throat, noz.eps)
    regime = state.get("regime", "no_flow")
    shock_AR = nz.get("shock_area_ratio", np.nan) if nz else np.nan
    M = mach_distribution(AR, div, gas.k, regime, shock_AR, state.get("P"), cfg.Pa)
    s = 1e3                                       # draw in millimetres
    fig = go.Figure()
    cut = (np.pi, 2.5 * np.pi)                      # open the quadrant facing the camera
    Mmax = max(3.0, np.nanmax(M) if np.isfinite(M).any() else 1.0)
    fig.add_trace(revolve(x * s, r * s * 0.995, cut[0] - 0.6, cut[1],
                          color=lambda X, TH, R: np.repeat(M[:, None], X.shape[1], axis=1),
                          colorscale=MACH_SCALE, cmin=0, cmax=Mmax, lighting=MATTE_LIGHT, showscale=True,
                          colorbar=dict(title=dict(text="Mach", font=dict(size=10, color=MUTED)), len=0.6,
                                        thickness=10, tickfont=dict(size=9, color=MUTED), x=1.0),
                          hover="flow passage (coloured by local Mach number)"))
    wall = r * s + max(0.8, 0.25 * noz.d_throat * s)
    fig.add_trace(revolve(x * s, wall, cut[0], cut[1], colorscale=STEEL,
                          color=lambda X, TH, R: 0.55 + 0.35 * np.cos(TH - 0.7), hover="N-101 nozzle wall (316 SS)"))
    # section faces: the wall thickness in the two cut planes
    for th in cut:
        n_ = len(x)
        vx = np.concatenate([x * s, x * s])
        vr = np.concatenate([r * s, wall])
        ii, jj, kk = [], [], []
        for q in range(n_ - 1):
            ii += [q, q + 1]; jj += [q + 1, n_ + q + 1]; kk += [n_ + q, n_ + q]
        fig.add_trace(go.Mesh3d(x=vx, y=vr * np.cos(th), z=vr * np.sin(th), i=ii, j=jj, k=kk,
                                color="#9aa3ad", flatshading=True, lighting=MATTE_LIGHT, hoverinfo="skip"))
    # normal shock plane
    if regime == "shock_in_nozzle" and np.isfinite(shock_AR):
        xs_ = np.interp(shock_AR, AR[div], x[div]) * s
        rs_ = noz.d_throat / 2 * np.sqrt(shock_AR) * s
        fig.add_trace(ring((xs_, 0, 0), rs_, color="#ff4d4f", width=6))
        fig.add_trace(label((xs_, 0, rs_ * 1.9), "normal shock", color="#ff4d4f", size=10))
    # exhaust plume
    fig.add_traces(_plume_traces(regime, x[-1] * s, r[-1] * s, frac=float(np.clip(state.get("thrust_frac", 0.6), 0, 1)),
                                 scale=0.14, geom=_state_plume(state)))
    fig.add_trace(label((0, 0, wall.max() * 1.6), f"throat  d* = {noz.d_throat * 1e3:.2f} mm", size=10))
    fig.add_trace(label((x[-1] * s, 0, -wall[-1] * 1.7), f"exit  Ae/A* = {noz.eps:.1f}  Me = {np.nan_to_num(M[-1]):.2f}",
                        color=MUTED, size=10))
    return _scene(fig, height, eye=(0.35, -1.9, 1.1), title=f"N-101 nozzle cutaway // {regime.replace('_', ' ')}")


def _state_plume(state):
    """Free-jet geometry from the real exit state, or None if the state has no nozzle data."""
    from thermo.nozzle import plume_geometry
    try:
        return plume_geometry(float(state["k"]), float(state["Me"]), float(state["Pe"]), float(state["Pa"]))
    except (KeyError, TypeError, ValueError):
        return None


def _plume_traces(regime, x0, r0, frac, scale=1.0, geom=None):
    """Translucent exhaust plume. Shape follows the expansion regime."""
    if regime in ("no_flow",) or frac <= 0.01:
        return []
    col = {"underexpanded": "#7dd3fc", "overexpanded": "#fbbf24", "ideal": "#86efac",
           "shock_in_nozzle": "#fca5a5", "subsonic": "#9ca3af"}.get(regime, "#7dd3fc")
    L = r0 * (6 + 22 * frac) * scale
    xs = np.linspace(0, L, 40)
    if regime == "underexpanded" and geom and geom.get("x_disk") and np.isfinite(geom["x_disk"]):
        # barrel + Mach disk from the real exit state (see thermo.nozzle.plume_geometry)
        xd = geom["x_disk"] * r0
        L = max(L, 1.8 * xd); xs = np.linspace(0, L, 60)
        u = np.clip(xs / xd, 0, 1)
        rr = np.where(xs <= xd, r0 * (1 + (geom["r_max"] - 1) * np.sin(np.pi * np.clip(u * 0.85, 0, 1)) ** 0.9),
                      r0 * (0.85 * (1 + (geom["r_max"] - 1) * np.sin(np.pi * 0.85) ** 0.9)) + 0.22 * (xs - xd))
    elif regime == "underexpanded":
        rr = r0 * (1 + 0.9 * np.sin(np.pi * np.clip(xs / L * 1.4, 0, 1)) + 0.25 * xs / L)
    elif regime == "overexpanded":
        rr = r0 * (1 - 0.35 * np.sin(np.pi * np.clip(xs / L * 1.6, 0, 1)) + 0.6 * xs / L)
    elif regime in ("shock_in_nozzle", "subsonic"):
        L = r0 * (3 + 4 * frac) * scale
        xs = np.linspace(0, L, 30)
        rr = r0 * (1 + 0.9 * xs / L)
    else:
        rr = r0 * (1 + 0.35 * xs / L)
    fade = np.repeat((1 - xs / L)[:, None], 40, axis=1)
    n_axial = len(xs)
    out = [revolve(xs + x0, rr, colorscale=[[0, "#000000"], [1, col]], color=lambda X, TH, R: fade,
                   lighting=dict(ambient=1, diffuse=0, specular=0), opacity=0.35, hover=f"exhaust plume ({regime})",
                   n_theta=40)]
    if regime == "underexpanded" and geom and geom.get("x_disk") and np.isfinite(geom["x_disk"]):
        xc = x0 + geom["x_disk"] * r0          # Mach disk: one normal-shock ring across the jet core
        out.append(ring((xc, 0, 0), np.interp(xc - x0, xs, rr) * 0.6, color="#ffffff", width=7))
    elif regime in ("underexpanded", "overexpanded", "ideal"):
        for i in range(1, 4):
            xc = x0 + i * L / 4.2
            out.append(ring((xc, 0, 0), np.interp(xc - x0, xs, rr) * 0.45, color=col, width=4))
    return out


# ================================================================ assembly
def assembly_figure(cfg, state, height=520):
    """Whole test stand at one instant."""
    ves, comp, noz = cfg.vessel, cfg.compressor, cfg.nozzle
    firing = state.get("phase") == "FIRE"
    charging = state.get("comp_power", 0) > 0
    P_g = max(state.get("P", 101325.0) - cfg.Pa, 0.0)
    fig = go.Figure()
    R = ves.r + ves.t_total
    zc = R + 0.14                                    # tank centreline height
    x_tank0 = 0.0
    x_tank1 = 2 * R + ves.L
    # ---------------------------------------------------------- skid + saddles
    fig.add_trace(box(((x_tank1 - 0.75) / 2, 0, 0.01), (x_tank1 + 1.25, 0.46, 0.02), "#1b1f24",
                      hover="Test-stand base plate"))
    for xr in (-0.68, x_tank1 + 0.1):
        pass
    for yy in (-0.2, 0.2):
        fig.add_trace(box(((x_tank1 - 0.75) / 2, yy, 0.035), (x_tank1 + 1.2, 0.04, 0.03), "#2f353c"))
    for xs_ in (R + 0.15 * ves.L, R + 0.85 * ves.L):
        fig.add_trace(box((xs_, 0, (zc - R) / 2 + 0.02), (0.04, 1.3 * R, zc - R + 0.01), "#3b434c",
                          hover="Tank saddle"))
        fig.add_trace(box((xs_, 0, zc - 0.55 * R), (0.05, 2.0 * R, 0.02), "#14171b"))
    # ---------------------------------------------------------- tank
    fig.add_trace(_tank_surface(ves, x_tank0 + R, zc, P_g, "appearance"))
    for xb in (x_tank0 - 0.02, x_tank1):
        fig.add_trace(revolve([xb, xb + 0.02], [0.012, 0.012], center=(0, 0, zc), colorscale=STEEL,
                              color=lambda X, TH, R_: 0.55 + 0.35 * np.cos(TH - 0.7), hover="Polar boss"))
    # instrumentation bosses on top: PT-101 and TT-101
    for xi, tag in ((R + 0.3 * ves.L, "PT-101"), (R + 0.7 * ves.L, "TT-101")):
        fig.add_trace(tube((xi, 0, zc + R - 0.005), (xi, 0, zc + R + 0.06), 0.008, colorscale=BRASS,
                           hover=f"{tag}"))
        fig.add_trace(revolve([0, 0.045], [0.017, 0.017], center=(xi, 0, zc + R + 0.06), axis="z",
                              colorscale=PAINT_BLUE, color=lambda X, TH, R_: 0.5 + 0.4 * np.cos(TH - 0.7),
                              hover=tag))
        val = (f"{state.get('P', 0) / 1e5:.1f} bar" if tag == "PT-101" else f"{state.get('T', 0):.0f} K")
        fig.add_trace(label((xi, 0, zc + R + 0.14), f"{tag} {val}", size=10))
    # ---------------------------------------------------------- compressor skid
    xc0 = -0.62
    fig.add_trace(box((xc0, 0, 0.05), (0.42, 0.34, 0.06), "#14212f", hover="Compressor skid"))
    # electric motor
    fig.add_trace(revolve([xc0 - 0.19, xc0 - 0.02], [0.075, 0.075], center=(0, 0, 0.16), colorscale=PAINT_BLUE,
                          color=lambda X, TH, R_: np.clip(0.5 + 0.4 * np.cos(TH - 0.7)
                                                          + 0.08 * np.sign(np.sin(14 * TH)), 0, 1),
                          hover="Drive motor"))
    fig.add_trace(disk((xc0 - 0.19, 0, 0.16), 0.075, color_scale=PAINT_BLUE, shade=0.5))
    # finned compressor head(s): one finned barrel per stage (up to 3 drawn)
    nst = min(comp.stages, 6)
    xs_h = np.linspace(xc0 + 0.0, xc0 + 0.17, 60)
    fins = 0.055 + 0.012 * (np.sin(xs_h * 2 * np.pi / 0.012) > 0)
    fig.add_trace(revolve(xs_h, fins, center=(0, 0, 0.16), colorscale=ALUMINUM, n_theta=40,
                          color=lambda X, TH, R_: 0.45 + 0.4 * np.cos(TH - 0.7) + 0.15 * (R_ > 0.06),
                          hover=f"C-101 compressor, {comp.stages} stage(s), η = {comp.eta:.2f}"))
    for i in range(1, min(nst, 4)):
        yy = 0.0
        xh = xc0 + 0.05 + 0.04 * i
        fig.add_trace(revolve([0, 0.05 + 0.012 * i], [0.03, 0.03], center=(xh, 0.0, 0.215), axis="z",
                              colorscale=ALUMINUM, color=lambda X, TH, R_: 0.5 + 0.35 * np.cos(TH - 0.7),
                              hover=f"stage {i + 1} cylinder"))
    if comp.intercool and comp.stages > 1:
        # intercooler coil: helix beside the compressor
        tt = np.linspace(0, 8 * np.pi, 300)
        fig.add_trace(go.Scatter3d(x=xc0 + 0.02 + 0.004 * tt, y=-0.13 + 0.03 * np.cos(tt), z=0.16 + 0.03 * np.sin(tt),
                                   mode="lines", line=dict(color="#c08457", width=6), hoverinfo="text",
                                   hovertext="Intercooler coil (copper)", showlegend=False))
    if comp.aftercool:
        fig.add_trace(box((xc0 + 0.1, 0.13, 0.17), (0.12, 0.03, 0.12), "#4b5563", hover="Aftercooler"))
        for k_ in range(6):
            fig.add_trace(box((xc0 + 0.05 + 0.02 * k_, 0.147, 0.17), (0.004, 0.006, 0.11), "#9aa3ad"))
    fig.add_trace(label((xc0, 0, 0.36), "C-101 COMPRESSOR", size=11))
    td = state.get("T_discharge")
    fig.add_trace(label((xc0, 0, 0.32), (f"{state.get('comp_power', 0) / 1e3:.2f} kW   T_dis {td:.0f} K"
                                         if charging and td is not None and np.isfinite(td) else "OFF"),
                        color="#38bdf8" if charging else MUTED, size=10))
    # ---------------------------------------------------------- fill line + XV-101
    flow_c = [[0, "#0c4a6e"], [1, "#38bdf8"]]
    line_scale = flow_c if charging else STEEL
    pts = [(xc0 + 0.17, 0, 0.16), (-0.22, 0, 0.16), (-0.22, 0, zc), (x_tank0 - 0.02, 0, zc)]
    for p, q in zip(pts[:-1], pts[1:]):
        fig.add_trace(tube(p, q, 0.006, colorscale=line_scale, hover="Fill line (316 SS tubing)"))
    fig.add_traces(_ball_valve((-0.22, 0, 0.3), charging, "XV-101"))
    # ---------------------------------------------------------- main valve + feed to nozzle
    xv = x_tank1 + 0.12
    fig.add_trace(tube((x_tank1 + 0.02, 0, zc), (x_tank1 + 0.3, 0, zc), 0.007,
                       colorscale=flow_c if firing else STEEL, hover="Run line"))
    fig.add_traces(_ball_valve((xv, 0, zc), firing, "XV-102"))
    # ---------------------------------------------------------- thrust structure + load cell + nozzle
    xs_ = x_tank1 + 0.3
    fig.add_trace(box((xs_ + 0.02, 0, (zc + 0.06) / 2), (0.03, 0.3, zc + 0.06), "#2f353c", hover="Thrust take-out frame"))
    fig.add_trace(revolve([xs_ + 0.035, xs_ + 0.075], [0.025, 0.025], center=(0, 0, zc), colorscale=STEEL,
                          color=lambda X, TH, R_: 0.4 + 0.45 * np.cos(TH - 0.7),
                          hover=f"LC-101 load cell: {state.get('thrust', 0):.1f} N"))
    fig.add_trace(label((xs_ + 0.06, 0, zc + 0.1), f"LC-101 {state.get('thrust', 0):.1f} N", size=10,
                        color="#38bdf8" if firing else TEXT))
    # nozzle drawn at true scale
    xn, rn, _, _ = nozzle_profile(noz.d_throat, noz.eps)
    xn = xn - xn[0] + xs_ + 0.075
    wall = rn + max(0.0015, 0.25 * noz.d_throat)
    fig.add_trace(revolve(xn, wall, center=(0, 0, zc), colorscale=STEEL,
                          color=lambda X, TH, R_: 0.5 + 0.4 * np.cos(TH - 0.7), hover="N-101 C-D nozzle"))
    fig.add_trace(label((xn[-1] + 0.05, 0, zc - 0.07), f"N-101  ε = {noz.eps:.1f}", size=10))
    frac = float(np.clip(state.get("thrust_frac", 0.0), 0, 1))
    if firing:
        for tr in _plume_traces(state.get("regime", "no_flow"), xn[-1], rn[-1], frac, scale=3.0, geom=_state_plume(state)):
            tr.update(z=np.asarray(tr.z) + zc) if tr.type in ("surface", "scatter3d") else None
            fig.add_trace(tr)
    # tank label
    st = ves.stresses(P_g)
    fig.add_trace(label((x_tank1 / 2, 0, zc + R + 0.22),
                        f"V-101 RUN TANK  {state.get('P', 0) / 1e5:.1f} bar   SF {st['SF']:.2f}"
                        if np.isfinite(st["SF"]) else f"V-101 RUN TANK  {state.get('P', 0) / 1e5:.1f} bar", size=11,
                        color="#22c55e" if st["SF"] >= ves.SF_min else ("#ffb020" if st["SF"] >= 1 else "#ff4d4f")))
    return _scene(fig, height, eye=(0.6, -1.45, 0.72), center=dict(x=0.0, y=0, z=-0.12))


def _ball_valve(center, is_open, tag):
    cx, cy, cz = center
    act = "#22c55e" if is_open else "#ef4444"
    return [
        box((cx, cy, cz), (0.05, 0.04, 0.04), "#8f98a3", hover=f"{tag} ball valve body"),
        revolve([0, 0.03], [0.006, 0.006], center=(cx, cy, cz + 0.02), axis="z", colorscale=STEEL,
                color=lambda X, TH, R: 0.6 + 0 * X),
        box((cx, cy, cz + 0.07), (0.07, 0.05, 0.045), act, hover=f"{tag} actuator: {'OPEN' if is_open else 'CLOSED'}"),
        label((cx, cy, cz + 0.13), f"{tag} {'OPEN' if is_open else 'CLOSED'}", color=act, size=10),
    ]
