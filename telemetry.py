"""Real-time telemetry console.

The simulation produces the true state. This module turns it into what a test
engineer actually sees in the control room: sampled sensor channels with
instrument noise, alarm limits, an annunciator panel, strip charts and an event
log, played back in real time (or faster) entirely in the browser.

Sensor faults (Level 2 fault diagnosis) are applied here, to the readings only:
the physics underneath is unchanged, which is exactly how a drifting transducer
behaves on a real stand.
"""
import json
import numpy as np

CHANNELS = [
    # tag, description, key, unit, scale, noise (1-sigma, in display units)
    ("PT-101", "Run tank pressure", "P", "bar", 1e-5, 0.15),
    ("TT-101", "Run tank gas temperature", "T", "K", 1.0, 0.4),
    ("TT-102", "Tank wall temperature", "Tw", "K", 1.0, 0.2),
    ("LC-101", "Thrust (load cell)", "thrust", "N", 1.0, 0.6),
    ("FT-102", "Nozzle mass flow", "mdot_out", "g/s", 1e3, 0.5),
    ("TT-201", "Compressor last-stage discharge T", "T_discharge", "K", 1.0, 0.6),
    ("JT-201", "Compressor shaft power", "comp_power", "kW", 1e-3, 0.01),
    ("SF-101", "Vessel safety factor (computed)", "SF", "-", 1.0, 0.0),
    # channels 8-11 added in v3: the compressor and nozzle states that were previously only implied
    ("PT-201", "Compressor discharge pressure (= tank P)", "P_comp_out", "bar", 1e-5, 0.15),
    ("TT-202", "Gas temperature delivered to tank", "T_delivered", "K", 1.0, 0.6),
    ("PT-102", "Nozzle exit static pressure Pe", "Pe", "kPa", 1e-3, 0.3),
    ("PT-001", "Ambient pressure Pa", "Pa", "kPa", 1e-3, 0.0),
]


def _series(res, key, scale):
    y = np.asarray(res[key], float) * scale
    y = np.where(np.isposinf(y), 1e9, y)          # infinite SF (unpressurised) -> pegged
    return np.where(np.isfinite(y), y, np.nan)


def telemetry_payload(res, sensor_faults=None, max_points=1600, seed=7, noise=False):
    """noise=False (default): every channel is the true simulated value, so the console shows the actual tank
    pressure and temperature. noise=True adds instrument noise for realism."""
    sensor_faults = sensor_faults or {}
    t = np.asarray(res["t"], float)
    idx = np.unique(np.linspace(0, len(t) - 1, min(max_points, len(t))).astype(int))
    rng = np.random.default_rng(seed)
    cfg = res["config"]
    ch = []
    noise_on = noise
    for tag, desc, key, unit, scale, noise in CHANNELS:
        y = _series(res, key, scale)[idx]
        if key == "SF":
            y = np.minimum(y, 99.0)
        y = y * sensor_faults.get(tag, 1.0)
        if noise_on and noise > 0:
            gate = 1.0
            if key in ("thrust", "mdot_out", "comp_power"):
                gate = (np.abs(y) > 1e-9).astype(float)     # no reading noise when the channel is idle
            y = y + gate * rng.normal(0, noise, len(y))
        if key in ("T_discharge", "T_delivered", "P_comp_out"):
            on = np.asarray(res["comp_power"])[idx] > 0
            y = np.where(on, y, np.nan)
        lo, hi, lolo, hihi = None, None, None, None
        if key == "P":
            hi = cfg.vessel.max_pressure(cfg.vessel.SF_min) / 1e5
            hihi = cfg.vessel.max_pressure(1.0) / 1e5
        elif key == "T":
            lo = cfg.vessel.T_service_min if cfg.vessel.is_composite else 150.0
            hi = cfg.vessel.T_service_max if cfg.vessel.is_composite else None
        elif key == "T_discharge":
            hi = cfg.compressor.T_limit
        elif key == "SF":
            lo, lolo = cfg.vessel.SF_min, 1.0
        ch.append(dict(tag=tag, desc=desc, unit=unit,
                       y=[None if not np.isfinite(v) else round(float(v), 4) for v in y],
                       lo=lo, hi=hi, lolo=lolo, hihi=hihi))
    phase = [res["phase"][i] for i in idx]
    regime = [res["regime"][i] for i in idx]
    return dict(t=[round(float(v), 4) for v in t[idx]], ch=ch, phase=phase, regime=regime,
                events=[[round(float(a), 3), b] for a, b in res["events"]],
                t_fire=cfg.t_fire, status=res["status"])


def console_html(res, sensor_faults=None, height=640, noise=False):
    data = json.dumps(telemetry_payload(res, sensor_faults, noise=noise))
    return f"""
<div id="tm" style="background:#000;color:#e6e9ee;font-family:'IBM Plex Mono',Menlo,Consolas,monospace;font-size:12px">
<style>
#tm .hdr{{display:flex;gap:14px;align-items:center;border-bottom:1px solid #1c2128;padding:6px 4px;flex-wrap:wrap}}
#tm .clk{{font-size:20px;color:#fff;min-width:150px}}
#tm .ann{{padding:3px 8px;border:1px solid #3a424d;border-radius:2px;color:#8b95a3}}
#tm .ann.on{{color:#000;background:#22c55e;border-color:#22c55e}}
#tm .ann.warn{{color:#000;background:#ffb020;border-color:#ffb020}}
#tm .ann.alarm{{color:#fff;background:#ff4d4f;border-color:#ff4d4f;animation:bl 0.8s steps(2) infinite}}
@keyframes bl{{50%{{opacity:.45}}}}
#tm button{{background:#0b0d10;color:#e6e9ee;border:1px solid #3a424d;padding:5px 12px;font-family:inherit;cursor:pointer;border-radius:2px}}
#tm button:hover{{border-color:#38bdf8}}
#tm select{{background:#0b0d10;color:#e6e9ee;border:1px solid #3a424d;font-family:inherit;padding:4px}}
#tm .grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin:8px 0}}
#tm .cell{{background:#0b0d10;border:1px solid #1c2128;padding:6px 8px}}
#tm .cell .tag{{color:#8b95a3;font-size:10px;letter-spacing:.06em}}
#tm .cell .val{{font-size:19px;color:#fff;margin-top:2px}}
#tm .cell.warn{{border-color:#ffb020}} #tm .cell.warn .val{{color:#ffb020}}
#tm .cell.alarm{{border-color:#ff4d4f}} #tm .cell.alarm .val{{color:#ff4d4f}}
#tm .charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}}
#tm canvas{{width:100%;height:120px;background:#05070a;border:1px solid #1c2128}}
#tm .log{{height:92px;overflow:auto;background:#05070a;border:1px solid #1c2128;padding:4px 6px;margin-top:6px;color:#8b95a3}}
#tm .log b{{color:#e6e9ee;font-weight:400}}
#tm input[type=range]{{width:260px}}
</style>
<div class="hdr">
 <span class="clk" id="clk">T+ 0.00 s</span>
 <span class="ann" id="a_ch">CHARGE</span><span class="ann" id="a_ho">HOLD</span><span class="ann" id="a_fi">FIRE</span>
 <span class="ann" id="a_rg">NO FLOW</span> <span class="ann" id="a_mc">MASTER CAUTION</span><span class="ann" id="a_ma">MASTER ALARM</span>
 <span style="flex:1"></span>
 <button id="bp">&#9654; Play</button><button id="br">&#8634; Restart</button>
 <select id="sp"><option value="1">1x real time</option><option value="5">5x</option><option value="20" selected>20x</option><option value="100">100x</option></select>
 <input type="range" id="sc" min="0" max="1000" value="0">
</div>
<div class="grid" id="cells"></div>
<div class="charts">
 <canvas id="c0"></canvas><canvas id="c1"></canvas><canvas id="c2"></canvas><canvas id="c3"></canvas>
</div>
<div class="log" id="log"></div>
</div>
<script>
const D = {data};
const N = D.t.length, T0 = D.t[0], T1 = D.t[N-1];
let cur = 0, playing = false, last = null;
const cells = document.getElementById('cells');
D.ch.forEach((c,i)=>{{ const d=document.createElement('div'); d.className='cell'; d.id='cell'+i;
  d.innerHTML='<div class="tag">'+c.tag+' &middot; '+c.desc.toUpperCase()+'</div><div class="val" id="v'+i+'">---</div>';
  cells.appendChild(d); }});
function state(c,v){{ if(v===null||v===undefined) return '';
  if((c.hihi!==null&&v>=c.hihi)||(c.lolo!==null&&v<=c.lolo)) return 'alarm';
  if((c.hi!==null&&v>=c.hi)||(c.lo!==null&&v<=c.lo)) return 'warn'; return ''; }}
function idxAt(tt){{ let lo=0,hi=N-1; while(lo<hi){{ const m=(lo+hi+1)>>1; if(D.t[m]<=tt) lo=m; else hi=m-1; }} return lo; }}
const CH = [[0,'#38bdf8','PT-101 pressure [bar]'],[1,'#ffb020','TT-101 gas / TT-102 wall [K]'],[3,'#22c55e','LC-101 thrust [N]'],[7,'#a78bfa','SF-101 safety factor [-]']];
function draw(cv, ch, color, title, upto, extra){{
  const r = cv.getBoundingClientRect(); cv.width = r.width*devicePixelRatio; cv.height = r.height*devicePixelRatio;
  const g = cv.getContext('2d'); g.scale(devicePixelRatio,devicePixelRatio);
  const W=r.width,H=r.height,pl=44,pr=8,pt=16,pb=16;
  g.fillStyle='#8b95a3'; g.font='10px monospace'; g.fillText(title,pl,11);
  let ys=ch.y.slice(0,N).filter(v=>v!==null); if(extra) ys=ys.concat(extra.y.filter(v=>v!==null));
  if(ch.tag==='SF-101') ys=ys.filter(v=>v<20);
  let mn=Math.min(...ys), mx=Math.max(...ys); if(!isFinite(mn)){{mn=0;mx=1}} if(mx-mn<1e-6){{mx=mn+1}}
  const lim=[ch.lo,ch.hi,ch.lolo,ch.hihi].filter(v=>v!==null&&v<mx*1.3&&v>mn-0.3*(mx-mn));
  const X=t=>pl+(t-T0)/(T1-T0+1e-9)*(W-pl-pr), Y=v=>H-pb-(v-mn)/(mx-mn)*(H-pt-pb);
  g.strokeStyle='#1c2128'; g.lineWidth=1; for(let k=0;k<=4;k++){{ const yy=pt+k*(H-pt-pb)/4; g.beginPath(); g.moveTo(pl,yy); g.lineTo(W-pr,yy); g.stroke();
    g.fillStyle='#5b6470'; g.fillText((mx-k*(mx-mn)/4).toPrecision(3),2,yy+3); }}
  lim.forEach(v=>{{ g.strokeStyle='#ff4d4f'; g.setLineDash([4,4]); g.beginPath(); g.moveTo(pl,Y(v)); g.lineTo(W-pr,Y(v)); g.stroke(); g.setLineDash([]); }});
  if(D.t_fire!==null && D.t_fire>=T0 && D.t_fire<=T1){{ g.strokeStyle='#3a424d'; g.setLineDash([2,4]); g.beginPath(); g.moveTo(X(D.t_fire),pt); g.lineTo(X(D.t_fire),H-pb); g.stroke(); g.setLineDash([]); }}
  [[ch,color],[extra,'#ffb02066']].forEach(([c,col])=>{{ if(!c) return; g.strokeStyle=col; g.lineWidth=1.4; g.beginPath(); let pen=false;
    for(let k=0;k<=upto;k++){{ const v=c.y[k]; if(v===null||(c.tag==='SF-101'&&v>=20)){{pen=false;continue}} const px=X(D.t[k]),py=Y(v); if(!pen){{g.moveTo(px,py);pen=true}} else g.lineTo(px,py); }} g.stroke(); }});
  g.strokeStyle='#e6e9ee55'; g.beginPath(); g.moveTo(X(D.t[upto]),pt); g.lineTo(X(D.t[upto]),H-pb); g.stroke();
}}
function render(){{
  const i = cur; document.getElementById('clk').textContent='T+ '+D.t[i].toFixed(2)+' s';
  const ph = D.phase[i];
  [['a_ch','CHARGE'],['a_ho','HOLD'],['a_fi','FIRE']].forEach(([id,p])=>document.getElementById(id).className='ann'+(ph===p?' on':''));
  let warn=false, alarm=false;
  D.ch.forEach((c,k)=>{{ const v=c.y[i]; const s=state(c,v); if(s==='warn')warn=true; if(s==='alarm')alarm=true;
    document.getElementById('cell'+k).className='cell '+s;
    document.getElementById('v'+k).textContent = (v===null?'---':(c.tag==='SF-101'&&v>=99?'> 99':v.toFixed(c.unit==='-'?2:(Math.abs(v)<10?2:1))))+' '+c.unit; }});
  const RG={{no_flow:'NO FLOW',subsonic:'UNCHOKED',shock_in_nozzle:'SHOCK IN NOZZLE',overexpanded:'OVEREXPANDED',ideal:'IDEAL EXPANSION',underexpanded:'UNDEREXPANDED'}};
  document.getElementById('a_rg').textContent=RG[D.regime[i]]||D.regime[i];
  document.getElementById('a_rg').className='ann'+(D.regime[i]==='no_flow'?'':(D.regime[i]==='underexpanded'||D.regime[i]==='ideal'?' on':' warn'));
  if(D.status==='VESSEL YIELDED' && i===N-1) alarm=true;
  document.getElementById('a_mc').className='ann'+(warn?' warn':'');
  document.getElementById('a_ma').className='ann'+(alarm?' alarm':'');
  CH.forEach(([k,col,title],j)=>draw(document.getElementById('c'+j), D.ch[k], col, title, i, k===1?D.ch[2]:null));
  const lg = document.getElementById('log'); lg.innerHTML = D.events.filter(e=>e[0]<=D.t[i]+1e-9).map(e=>'<div><b>T+'+e[0].toFixed(2)+' s</b>  '+e[1]+'</div>').join('') || 'No events yet.';
  lg.scrollTop = lg.scrollHeight;
  document.getElementById('sc').value = Math.round(1000*i/Math.max(N-1,1));
}}
function tick(ts){{ if(!playing) return; if(last===null) last=ts; const dt=(ts-last)/1000; last=ts;
  const sp = parseFloat(document.getElementById('sp').value);
  const tnew = D.t[cur] + dt*sp; cur = idxAt(tnew); if(D.phase[cur]!=='FIRE' && sp<20){{}}
  if(cur>=N-1){{cur=N-1; playing=false; document.getElementById('bp').innerHTML='&#9654; Play';}}
  render(); requestAnimationFrame(tick); }}
document.getElementById('bp').onclick=()=>{{ playing=!playing; last=null; if(cur>=N-1) cur=0;
  document.getElementById('bp').innerHTML = playing?'&#10074;&#10074; Pause':'&#9654; Play'; if(playing) requestAnimationFrame(tick); }};
document.getElementById('br').onclick=()=>{{ cur=0; render(); }};
document.getElementById('sc').oninput=e=>{{ cur=Math.round(e.target.value/1000*(N-1)); render(); }};
window.addEventListener('resize', render);
render();
</script>"""
