"""Photorealistic test-stand renderer (three.js, physically based rendering).

The scene is built in the browser from the real hardware dimensions and the
state at one instant of a run:

* PBR materials (MeshPhysicalMaterial) lit by an image-based environment, with
  ACES tone mapping and soft shadows: polished stainless tubing and nozzle,
  brushed aluminium, painted steel, clear-coated carbon-fibre twill, HDPE.
* Run tank: liner + hoop plies + helical plies as separate shells, polar bosses
  with hex nuts, mounting straps on padded saddles. "Cutaway" clips the tank with
  a section plane so every layer is visible.
* Compressor skid: TEFC motor with cooling fins and fan cowl, coupling guard,
  finned stage cylinders, copper intercooler coil, finned aftercooler, and a
  pressure gauge whose dial is drawn live from PT-101.
* Fill and run lines with real bends, pneumatic ball valves with position
  indicators, thrust frame with gussets, load cell with cable, flanged nozzle.
* Cold-gas exhaust plume rendered as an additive, flickering condensation plume
  whose shape follows the nozzle regime, with shock diamonds when supersonic.

Nothing here changes the physics.
"""
import json
import numpy as np

from viz3d import nozzle_profile

CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0/"


def scene_payload(cfg, state, P_max=None):
    v, comp, noz = cfg.vessel, cfg.compressor, cfg.nozzle
    xn, rn, _, _ = nozzle_profile(noz.d_throat, noz.eps, n=60)
    st = v.stresses(max(state.get("P", 101325.0) - cfg.Pa, 0.0))
    sf = st["SF"]
    return dict(
        vessel=dict(r=v.r, L=v.L, t=v.t, tc=v.t_comp if v.is_composite else 0.0,
                    composite=v.is_composite, type4=v.is_type4, construction=v.construction.split(" - ")[0],
                    material=v.material, fiber=v.fiber, helix=v.helix_deg,
                    hoop=v.ply_split["hoop"] if v.is_composite else 0.0, liner=v.liner.name,
                    util=float(v.SF_min / sf) if np.isfinite(sf) and sf > 0 else 0.0, sf_req=v.SF_min,
                    sf=float(sf) if np.isfinite(sf) else 999.0),
        comp=dict(stages=comp.stages, intercool=bool(comp.intercool and comp.stages > 1),
                  aftercool=bool(comp.aftercool)),
        nozzle=dict(x=[float(a) for a in (xn - xn[0])], r=[float(b) for b in rn], eps=noz.eps,
                    dt=noz.d_throat),
        state=dict(t=float(state.get("t", 0.0)), phase=state.get("phase", "HOLD"),
                   P=float(state.get("P", 101325.0)) / 1e5, T=float(state.get("T", 293.15)),
                   F=float(state.get("thrust", 0.0)), frac=float(np.clip(state.get("thrust_frac", 0.0), 0, 1)),
                   regime=state.get("regime", "no_flow"), charging=bool(state.get("comp_power", 0) > 0),
                   power=float(state.get("comp_power", 0.0)) / 1e3,
                   Pmax=float((P_max or max(state.get("P", 1e5), 1e5)) / 1e5)),
    )


def scene_html(cfg, state, height=560, P_max=None, base=CDN):
    data = json.dumps(scene_payload(cfg, state, P_max))
    return (TEMPLATE.replace("__DATA__", data).replace("__BASE__", base)
            .replace("__H__", str(height)))


TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;font-family:'IBM Plex Mono',Menlo,Consolas,monospace}
#wrap{position:relative;width:100%;height:__H__px}
#wrap canvas{display:block}
.lbl{color:#e6e9ee;font-size:11px;background:rgba(5,7,10,.72);border:1px solid #2a313a;padding:2px 6px;
     border-radius:2px;white-space:nowrap;pointer-events:none;letter-spacing:.04em}
.lbl b{color:#38bdf8;font-weight:500}
.lbl.ok b{color:#22c55e}.lbl.warn b{color:#ffb020}.lbl.bad b{color:#ff4d4f}
#ui{position:absolute;left:10px;top:10px;display:flex;gap:6px;flex-wrap:wrap;z-index:5}
#ui button{background:rgba(11,13,16,.85);color:#e6e9ee;border:1px solid #3a424d;padding:5px 10px;
  font:11px inherit;font-family:inherit;cursor:pointer;border-radius:2px}
#ui button.on{border-color:#38bdf8;color:#38bdf8}
#hud{position:absolute;right:10px;top:10px;z-index:5;background:rgba(5,7,10,.78);border:1px solid #2a313a;
  color:#e6e9ee;font-size:11px;padding:8px 10px;line-height:1.6;min-width:190px}
#hud .k{color:#8b95a3}
#err{position:absolute;inset:0;display:none;color:#8b95a3;align-items:center;justify-content:center;font-size:12px}
</style></head><body>
<div id="wrap"><div id="ui">
 <button data-v="iso" class="on">Assembly</button><button data-v="tank">Run tank</button>
 <button data-v="comp">Compressor</button><button data-v="noz">Nozzle</button>
 <button id="cut">Cutaway</button><button id="lab" class="on">Labels</button><button id="spin">Auto-rotate</button>
</div><div id="hud"></div><div id="err">Loading 3D renderer...</div></div>
<script type="importmap">{"imports":{"three":"__BASE__build/three.module.js","three/addons/":"__BASE__examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {CSS2DRenderer, CSS2DObject} from 'three/addons/renderers/CSS2DRenderer.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
const D = __DATA__;
const wrap = document.getElementById('wrap');
const W = () => wrap.clientWidth, H = () => wrap.clientHeight;

// ------------------------------------------------------------------ renderer
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
renderer.setSize(W(), H());
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.localClippingEnabled = true;
wrap.appendChild(renderer.domElement);
const labels = new CSS2DRenderer();
labels.setSize(W(), H());
labels.domElement.style.position = 'absolute'; labels.domElement.style.top = '0'; labels.domElement.style.pointerEvents = 'none';
wrap.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x05070a);
scene.fog = new THREE.Fog(0x05070a, 6, 14);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;

const camera = new THREE.PerspectiveCamera(32, W()/H(), 0.002, 60);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.08; controls.maxPolarAngle = Math.PI*0.495;

// lights
scene.add(new THREE.HemisphereLight(0xcfd8e3, 0x1a1d22, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(2.5, 4.5, 3.0); sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
Object.assign(sun.shadow.camera, {left:-3, right:3, top:3, bottom:-3, near:0.5, far:15});
scene.add(sun);
const rim = new THREE.DirectionalLight(0x9fc5ff, 0.6); rim.position.set(-3, 2, -3); scene.add(rim);

// ------------------------------------------------------------------ procedural textures
function canvasTex(w, h, draw, repeat=[1,1], srgb=true){
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat);
  t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t;
}
function noise(g,w,h,base,amp,n=9000,sz=2){ g.fillStyle=base; g.fillRect(0,0,w,h);
  for(let i=0;i<n;i++){ const v=Math.random()*amp|0; g.fillStyle=`rgba(${v},${v},${v},0.06)`; g.fillRect(Math.random()*w,Math.random()*h,sz,sz);} }
const concrete = canvasTex(512,512,(g,w,h)=>{ noise(g,w,h,'#3a3d41',255,26000,3);
  g.strokeStyle='rgba(0,0,0,.35)'; g.lineWidth=3; for(let k=0;k<=4;k++){ g.beginPath(); g.moveTo(0,k*w/4); g.lineTo(w,k*w/4); g.stroke(); g.beginPath(); g.moveTo(k*w/4,0); g.lineTo(k*w/4,h); g.stroke(); }}, [6,6]);
const brushed = canvasTex(512,64,(g,w,h)=>{ g.fillStyle='#808080'; g.fillRect(0,0,w,h);
  for(let i=0;i<1400;i++){ const v=110+Math.random()*60|0; g.strokeStyle=`rgba(${v},${v},${v},.35)`; g.beginPath(); const y=Math.random()*h; g.moveTo(0,y); g.lineTo(w,y+Math.random()*2-1); g.stroke(); }}, [1,4], false);
// carbon-fibre 2x2 twill: alternating tow blocks with fibre striations
const _cTex = {};
function carbonTex(angleDeg){
  if (_cTex[angleDeg]) return _cTex[angleDeg];
  return _cTex[angleDeg] = canvasTex(512,512,(g,w,h)=>{ g.fillStyle='#0b0c0e'; g.fillRect(0,0,w,h);
    const n=16, s=w/n;
    for(let i=0;i<n;i++) for(let j=0;j<n;j++){
      const warp = ((i + j) >> 1) % 2 === 0;
      const x=i*s, y=j*s;
      const grd = warp ? g.createLinearGradient(x,y,x+s,y) : g.createLinearGradient(x,y,x,y+s);
      grd.addColorStop(0,'#16181b'); grd.addColorStop(0.5,'#3a3f46'); grd.addColorStop(1,'#16181b');
      g.fillStyle=grd; g.fillRect(x+0.6,y+0.6,s-1.2,s-1.2);
      g.strokeStyle='rgba(255,255,255,0.05)'; g.lineWidth=1;
      for(let k=1;k<6;k++){ g.beginPath(); if(warp){ g.moveTo(x, y+k*s/6); g.lineTo(x+s, y+k*s/6);} else { g.moveTo(x+k*s/6, y); g.lineTo(x+k*s/6, y+s);} g.stroke(); }
    }}, [6, 2]);
}
const carbonRough = canvasTex(256,256,(g,w,h)=>noise(g,w,h,'#5a5a5a',255,8000,2), [8,3], false);

// ------------------------------------------------------------------ materials
const M = {
  stainless: new THREE.MeshPhysicalMaterial({color:0xc9ced4, metalness:1, roughness:0.22, roughnessMap:brushed}),
  polished: new THREE.MeshPhysicalMaterial({color:0xe3e6ea, metalness:1, roughness:0.08}),
  alu: new THREE.MeshPhysicalMaterial({color:0xbfc5cc, metalness:1, roughness:0.38, roughnessMap:brushed}),
  steel: new THREE.MeshPhysicalMaterial({color:0x8d949c, metalness:1, roughness:0.42, roughnessMap:brushed}),
  ti: new THREE.MeshPhysicalMaterial({color:0x9c98a8, metalness:1, roughness:0.35, roughnessMap:brushed}),
  paintFrame: new THREE.MeshPhysicalMaterial({color:0x2b3a4a, metalness:0.35, roughness:0.55, clearcoat:0.3}),
  paintYellow: new THREE.MeshPhysicalMaterial({color:0xd6a419, metalness:0.2, roughness:0.5, clearcoat:0.4}),
  paintMotor: new THREE.MeshPhysicalMaterial({color:0x1f4f86, metalness:0.3, roughness:0.45, clearcoat:0.6}),
  castIron: new THREE.MeshPhysicalMaterial({color:0x3d4247, metalness:0.7, roughness:0.7}),
  rubber: new THREE.MeshPhysicalMaterial({color:0x111214, metalness:0, roughness:0.9}),
  brass: new THREE.MeshPhysicalMaterial({color:0xc9a24a, metalness:1, roughness:0.3}),
  copper: new THREE.MeshPhysicalMaterial({color:0xc4774a, metalness:1, roughness:0.32}),
  hdpe: new THREE.MeshPhysicalMaterial({color:0xece9de, metalness:0, roughness:0.55, side:THREE.DoubleSide}),
  black: new THREE.MeshPhysicalMaterial({color:0x15171a, metalness:0.2, roughness:0.6}),
  glass: new THREE.MeshPhysicalMaterial({color:0xffffff, metalness:0, roughness:0.05, transmission:0.9, transparent:true, opacity:0.35}),
  ledG: new THREE.MeshStandardMaterial({color:0x0a3, emissive:0x22c55e, emissiveIntensity:2.2}),
  ledR: new THREE.MeshStandardMaterial({color:0x300, emissive:0xff3030, emissiveIntensity:2.2}),
  floor: new THREE.MeshStandardMaterial({map:concrete, roughness:0.92, metalness:0}),
};
const metalFor = n => n.includes('Steel') ? M.steel : (n.includes('Titanium') ? M.ti : M.alu);
function fiberMat(name){
  if (name.includes('Aramid')) return new THREE.MeshPhysicalMaterial({color:0xd8b23a, roughness:0.5, clearcoat:1, clearcoatRoughness:0.08, map:carbonTex(D.vessel.helix), side:THREE.DoubleSide});
  if (name.includes('glass')) return new THREE.MeshPhysicalMaterial({color:0xb8c9bd, roughness:0.35, clearcoat:1, clearcoatRoughness:0.05, transmission:0.15, map:carbonTex(D.vessel.helix), side:THREE.DoubleSide});
  return new THREE.MeshPhysicalMaterial({color:0xffffff, metalness:0.25, roughness:0.38, roughnessMap:carbonRough,
    clearcoat:1, clearcoatRoughness:0.06, map:carbonTex(D.vessel.helix), side:THREE.DoubleSide});
}
const shade = o => { o.traverse(c=>{ if(c.isMesh){ c.castShadow = true; c.receiveShadow = true; }}); return o; };
function mesh(geo, mat, pos=[0,0,0], rot=[0,0,0]){ const m = new THREE.Mesh(geo, mat); m.position.set(...pos); m.rotation.set(...rot); m.castShadow = m.receiveShadow = true; return m; }
function cyl(r, len, mat, pos, axis='y', seg=48, rTop=null){
  const m = mesh(new THREE.CylinderGeometry(rTop ?? r, r, len, seg), mat, pos);
  if (axis==='x') m.rotation.z = Math.PI/2; if (axis==='z') m.rotation.x = Math.PI/2; return m;
}
function hexNut(r, h, pos, axis='x'){ return cyl(r, h, M.steel, pos, axis, 6); }
function label(text, pos, cls=''){ const d = document.createElement('div'); d.className = 'lbl ' + cls; d.innerHTML = text;
  const o = new CSS2DObject(d); o.position.set(...pos); scene.add(o); LABELS.push(o); return o; }
const LABELS = [];
function pipe(points, r, mat){
  const curve = new THREE.CurvePath();
  for (let i=0;i<points.length-1;i++) curve.add(new THREE.LineCurve3(new THREE.Vector3(...points[i]), new THREE.Vector3(...points[i+1])));
  // rounded bends: smooth through a Catmull-Rom with tight tension
  const pts = []; points.forEach(p=>pts.push(new THREE.Vector3(...p)));
  const cr = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.02);
  return mesh(new THREE.TubeGeometry(cr, 64, r, 12, false), mat);
}

// ------------------------------------------------------------------ geometry from the model
const V = D.vessel, S = D.state;
const Ro = V.r + V.t + V.tc;              // outer radius
const Ltank = V.L + 2*Ro;
const zc = Ro + 0.16;                     // tank centre-line height (y up in three.js)
const x0 = 0.0;                           // tank starts at x = 0

// floor and test cell
const floor = mesh(new THREE.PlaneGeometry(14, 14), M.floor, [0.3, 0, 0], [-Math.PI/2, 0, 0]); floor.castShadow = false; scene.add(floor);
const wall = mesh(new THREE.BoxGeometry(5.2, 1.8, 0.2), new THREE.MeshStandardMaterial({map:concrete, roughness:0.95, color:0x8a8f96}), [0.4, 0.9, -1.15]); scene.add(wall);
for (let k=-2;k<=3;k++) scene.add(mesh(new THREE.BoxGeometry(0.02, 1.8, 0.01), M.black, [0.4 + k*0.85, 0.9, -1.04]));
// safety stripes on the floor around the stand
const stripe = canvasTex(256,32,(g,w,h)=>{ g.fillStyle='#d6a419'; g.fillRect(0,0,w,h); g.fillStyle='#111'; for(let i=-2;i<12;i++){ g.beginPath(); g.moveTo(i*28,0); g.lineTo(i*28+14,0); g.lineTo(i*28-2,h); g.lineTo(i*28-16,h); g.fill(); }}, [8,1]);
[[-1.3, 0.62],[ -1.3,-0.62]].forEach(([x,z])=>{ const s = mesh(new THREE.PlaneGeometry(Ltank+2.4, 0.06), new THREE.MeshStandardMaterial({map:stripe, roughness:0.8}), [x + (Ltank+2.4)/2 - 0.25, 0.002, z], [-Math.PI/2,0,0]); s.castShadow=false; scene.add(s); });

// skid: I-beam rails + cross members
function ibeam(len, h=0.08, b=0.06, tw=0.006, tf=0.009){
  const s = new THREE.Shape(); const hw=b/2, hh=h/2;
  s.moveTo(-hw,-hh); s.lineTo(hw,-hh); s.lineTo(hw,-hh+tf); s.lineTo(tw/2,-hh+tf); s.lineTo(tw/2,hh-tf); s.lineTo(hw,hh-tf);
  s.lineTo(hw,hh); s.lineTo(-hw,hh); s.lineTo(-hw,hh-tf); s.lineTo(-tw/2,hh-tf); s.lineTo(-tw/2,-hh+tf); s.lineTo(-hw,-hh+tf); s.closePath();
  const g = new THREE.ExtrudeGeometry(s, {depth:len, bevelEnabled:false}); g.rotateY(Math.PI/2); return g;
}
const skidX0 = -0.95, skidLen = Ltank + 1.55;
[-0.22, 0.22].forEach(z=>scene.add(mesh(ibeam(skidLen), M.paintFrame, [skidX0, 0.04, z])));
for (let k=0;k<6;k++) scene.add(mesh(new THREE.BoxGeometry(0.05, 0.05, 0.44), M.paintFrame, [skidX0 + 0.05 + k*(skidLen-0.1)/5, 0.045, 0]));
// leveling feet
[[skidX0+0.05,-0.22],[skidX0+0.05,0.22],[skidX0+skidLen-0.05,-0.22],[skidX0+skidLen-0.05,0.22]].forEach(([x,z])=>{ scene.add(cyl(0.022,0.012,M.rubber,[x,0.006,z])); });

// ------------------------------------------------------------------ run tank (lathe shells)
function tankProfile(r, n=48){ // points (radius, axial) along the axis for a capsule of outer radius r
  const pts = []; const L = V.L;
  for (let i=0;i<=n;i++){ const a = -Math.PI/2 + i/n*Math.PI/2; pts.push(new THREE.Vector2(Math.max(r*Math.cos(a), 1e-4), r*Math.sin(a))); }
  for (let i=0;i<=n;i++){ const a = i/n*Math.PI/2; pts.push(new THREE.Vector2(Math.max(r*Math.cos(a), 1e-4), L + r*Math.sin(a))); }
  return pts;
}
const cutPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);    // keeps z < 0 when cutaway is on
const tank = new THREE.Group();
const layers = [];
function shell(r, mat, name){
  const g = new THREE.LatheGeometry(tankProfile(r, 28), 96);
  const m = new THREE.Mesh(g, mat.clone()); m.castShadow = m.receiveShadow = true; m.name = name;
  m.material.side = THREE.DoubleSide; layers.push(m); tank.add(m); return m;
}
const linerMat = V.type4 ? M.hdpe : metalFor(V.material);
const rLiner = V.r + V.t;
shell(V.r, new THREE.MeshStandardMaterial({color:0x101214, roughness:1, side:THREE.BackSide}), 'inner');
shell(rLiner, linerMat, 'liner');
if (V.composite){
  const hoopMat = fiberMat(V.fiber); hoopMat.map = carbonTex(88); hoopMat.map.repeat.set(30, 1);
  shell(V.r + V.t + V.tc*V.hoop, hoopMat, 'hoop');
  shell(Ro, fiberMat(V.fiber), 'helical');
}
// stress colouring option: tint the outer shell by utilisation
const outer = layers[layers.length-1];
const outerMatOrig = outer.material;
const util = Math.min(V.util, 1.3);
const stressMat = new THREE.MeshPhysicalMaterial({color:new THREE.Color().setHSL(0.66 - 0.66*Math.min(util/1.2,1), 0.85, 0.5), roughness:0.5, side:THREE.DoubleSide});
tank.rotation.z = -Math.PI/2;              // lathe axis (y) -> x
tank.position.set(x0 + Ro, zc, 0);
scene.add(tank);
// polar bosses with hex nuts
[[x0 - 0.004, -1],[x0 + Ltank + 0.004, 1]].forEach(([x,s])=>{
  scene.add(cyl(0.22*V.r + 0.004, 0.03, M.stainless, [x + s*0.012, zc, 0], 'x'));
  scene.add(hexNut(0.016, 0.012, [x + s*0.03, zc, 0]));
});
// straps + saddles
[x0 + Ro + 0.18*V.L, x0 + Ro + 0.82*V.L].forEach(x=>{
  const strap = mesh(new THREE.TorusGeometry(Ro + 0.004, 0.004, 12, 96), M.stainless, [x, zc, 0], [0, Math.PI/2, 0]); scene.add(strap);
  scene.add(mesh(new THREE.TorusGeometry(Ro + 0.0015, 0.0035, 8, 96, Math.PI), M.rubber, [x, zc, 0], [Math.PI, Math.PI/2, 0]));
  scene.add(mesh(new THREE.BoxGeometry(0.05, zc - 0.55*Ro - 0.07, 1.6*Ro), M.paintYellow, [x, (zc - 0.55*Ro + 0.07)/2 + 0.0, 0]));
  scene.add(mesh(new THREE.BoxGeometry(0.07, 0.012, 1.9*Ro), M.paintFrame, [x, 0.088, 0]));
  [-1,1].forEach(s=>scene.add(cyl(0.006, 0.02, M.steel, [x, zc - 0.55*Ro + 0.004, s*0.85*Ro])));
});
// instrumentation on the tank: PT-101 transducer and TT-101 thermocouple
const xPT = x0 + Ro + 0.3*V.L, xTT = x0 + Ro + 0.7*V.L;
scene.add(cyl(0.008, 0.05, M.stainless, [xPT, zc + Ro + 0.025, 0]));
scene.add(hexNut(0.012, 0.01, [xPT, zc + Ro + 0.045, 0], 'y'));
scene.add(cyl(0.012, 0.06, M.stainless, [xPT, zc + Ro + 0.08, 0]));
scene.add(cyl(0.009, 0.02, M.black, [xPT, zc + Ro + 0.12, 0]));
scene.add(cyl(0.006, 0.05, M.stainless, [xTT, zc + Ro + 0.025, 0]));
scene.add(cyl(0.011, 0.025, M.brass, [xTT, zc + Ro + 0.06, 0]));
const tc = pipe([[xTT, zc+Ro+0.072, 0],[xTT+0.02, zc+Ro+0.1, -0.02],[xTT+0.05, zc+Ro*0.4, -Ro-0.03],[xTT+0.06, zc-Ro*0.5, -Ro-0.03],[xTT+0.07, 0.1, -0.2]], 0.0025, M.black); scene.add(tc);

// ------------------------------------------------------------------ compressor skid (C-101)
const xc = -0.62;
scene.add(mesh(new THREE.BoxGeometry(0.5, 0.03, 0.4), M.paintFrame, [xc, 0.1, 0]));
// TEFC motor: finned body, fan cowl, end bell, terminal box
const motor = new THREE.Group();
motor.add(cyl(0.075, 0.18, M.paintMotor, [0,0,0], 'x', 64));
for (let k=0;k<24;k++){ const a = k/24*Math.PI*2; const fin = mesh(new THREE.BoxGeometry(0.17, 0.012, 0.003), M.paintMotor, [0, 0.08*Math.sin(a), 0.08*Math.cos(a)], [a, 0, 0]); motor.add(fin); }
motor.add(cyl(0.083, 0.05, M.black, [-0.115,0,0], 'x', 64));
for (let k=0;k<10;k++) motor.add(mesh(new THREE.BoxGeometry(0.002, 0.12, 0.006), M.castIron, [-0.141, 0, -0.055 + k*0.012]));
motor.add(cyl(0.06, 0.02, M.paintMotor, [0.1,0,0], 'x', 48));
motor.add(mesh(new THREE.BoxGeometry(0.06, 0.04, 0.06), M.paintMotor, [0.0, 0.095, 0]));
[-1,1].forEach(s=>motor.add(mesh(new THREE.BoxGeometry(0.13, 0.025, 0.03), M.castIron, [0, -0.075, s*0.06])));
motor.position.set(xc - 0.13, 0.215, 0); scene.add(shade(motor));
// coupling guard
scene.add(mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.06, 32, 1, true, 0, Math.PI*1.2), M.paintYellow, [xc - 0.0, 0.215, 0], [0,0,Math.PI/2]));
// crankcase + finned stage cylinders
scene.add(mesh(new THREE.BoxGeometry(0.15, 0.1, 0.14), M.castIron, [xc + 0.11, 0.165, 0]));
const nst = Math.min(D.comp.stages, 6);
const rotor = new THREE.Group();
for (let i=0;i<nst;i++){
  const ang = (i - (nst-1)/2) * 0.42;
  const g = new THREE.Group();
  g.add(cyl(0.024 - i*0.002, 0.09, M.alu, [0, 0.045, 0], 'y', 32));
  for (let f=0; f<9; f++) g.add(cyl(0.036 - i*0.002, 0.003, M.alu, [0, 0.012 + f*0.009, 0], 'y', 32));
  g.add(cyl(0.03 - i*0.002, 0.012, M.castIron, [0, 0.096, 0], 'y', 32));
  g.position.set(xc + 0.11, 0.21, 0); g.rotation.x = ang; scene.add(shade(g));
}
// shaft (spins while charging)
const shaft = cyl(0.012, 0.09, M.polished, [xc + 0.0, 0.215, 0], 'x', 24); scene.add(shaft);
// intercooler coil (copper helix) and aftercooler radiator
if (D.comp.intercool){
  const pts = []; for (let k=0;k<=240;k++){ const a = k/240*Math.PI*10; pts.push(new THREE.Vector3(xc + 0.02 + k/240*0.2, 0.2 + 0.035*Math.sin(a), -0.15 + 0.035*Math.cos(a))); }
  scene.add(mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 240, 0.004, 8), M.copper));
}
if (D.comp.aftercool){
  const af = new THREE.Group();
  af.add(mesh(new THREE.BoxGeometry(0.16, 0.12, 0.02), M.black));
  for (let k=0;k<26;k++) af.add(mesh(new THREE.BoxGeometry(0.0012, 0.115, 0.03), M.alu, [-0.075 + k*0.006, 0, 0]));
  af.position.set(xc + 0.1, 0.24, 0.16); scene.add(shade(af));
}
// pressure gauge on the discharge, dial drawn from PT-101
function gaugeTex(p, pmax){
  return canvasTex(256,256,(g,w,h)=>{
    g.fillStyle='#f4f4ef'; g.beginPath(); g.arc(128,128,124,0,Math.PI*2); g.fill();
    const full = Math.max(50, Math.ceil(pmax*1.25/50)*50);
    g.strokeStyle='#111'; g.fillStyle='#111'; g.font='bold 16px Arial'; g.textAlign='center';
    for (let k=0;k<=10;k++){ const a = Math.PI*0.75 + k/10*Math.PI*1.5; g.lineWidth = 3;
      g.beginPath(); g.moveTo(128+100*Math.cos(a),128+100*Math.sin(a)); g.lineTo(128+115*Math.cos(a),128+115*Math.sin(a)); g.stroke();
      g.fillText(String(Math.round(full*k/10)), 128+82*Math.cos(a), 134+82*Math.sin(a)); }
    g.strokeStyle='#c00'; g.lineWidth=6; g.beginPath(); g.arc(128,128,108, Math.PI*0.75 + 0.8*Math.PI*1.5, Math.PI*2.25); g.stroke();
    g.font='14px Arial'; g.fillText('bar', 128, 190); g.fillText('PI-101', 128, 92);
    const a = Math.PI*0.75 + Math.min(p/full,1)*Math.PI*1.5; g.strokeStyle='#111'; g.lineWidth=4;
    g.beginPath(); g.moveTo(128,128); g.lineTo(128+95*Math.cos(a),128+95*Math.sin(a)); g.stroke();
    g.beginPath(); g.arc(128,128,9,0,Math.PI*2); g.fill(); });
}
const gauge = new THREE.Group();
gauge.add(cyl(0.045, 0.025, M.polished, [0,0,0], 'z', 48));
const face = mesh(new THREE.CircleGeometry(0.041, 48), new THREE.MeshStandardMaterial({map:gaugeTex(S.P, S.Pmax), roughness:0.4}), [0,0,0.0131]);
gauge.add(face); gauge.add(mesh(new THREE.CircleGeometry(0.042, 48), M.glass, [0,0,0.0135]));
gauge.add(cyl(0.006, 0.05, M.brass, [0,-0.06,0], 'y'));
gauge.position.set(-0.26, zc + 0.1, 0.03); scene.add(shade(gauge));

// ------------------------------------------------------------------ lines and valves
const flowMat = M.stainless.clone(); flowMat.emissive = new THREE.Color(0x38bdf8); flowMat.emissiveIntensity = 0.0;
const fillLine = pipe([[xc+0.11, 0.33, 0],[xc+0.11, 0.38, 0],[-0.26, 0.38, 0],[-0.26, zc, 0],[x0 - 0.03, zc, 0]], 0.006, S.charging ? flowMat : M.stainless);
scene.add(fillLine);
function ballValve(pos, open, tag){
  const g = new THREE.Group();
  g.add(cyl(0.022, 0.06, M.stainless, [0,0,0], 'x', 32));
  [-1,1].forEach(s=>g.add(hexNut(0.02, 0.012, [s*0.036,0,0])));
  g.add(cyl(0.008, 0.03, M.stainless, [0,0.03,0]));
  g.add(mesh(new THREE.BoxGeometry(0.09, 0.05, 0.05), M.alu, [0,0.07,0]));
  [-1,1].forEach(s=>g.add(mesh(new THREE.BoxGeometry(0.01, 0.054, 0.054), M.black, [s*0.05,0.07,0])));
  g.add(mesh(new THREE.SphereGeometry(0.014, 24, 12, 0, Math.PI*2, 0, Math.PI/2), open ? M.ledG : M.ledR, [0,0.095,0]));
  g.position.set(...pos); scene.add(shade(g));
  label(`${tag} <b>${open?'OPEN':'CLOSED'}</b>`, [pos[0], pos[1]+0.13, pos[2]+0.06], open?'ok':'bad');
}
ballValve([-0.26, 0.38, 0], S.charging, 'XV-101');
const xTankEnd = x0 + Ltank;
const xFrame = xTankEnd + 0.36;
const runLine = pipe([[xTankEnd + 0.03, zc, 0],[xFrame - 0.02, zc, 0]], 0.007, S.phase==='FIRE' ? flowMat : M.stainless);
scene.add(runLine);
ballValve([xTankEnd + 0.16, zc, 0], S.phase==='FIRE', 'XV-102');

// ------------------------------------------------------------------ thrust frame, load cell, nozzle
scene.add(mesh(new THREE.BoxGeometry(0.035, zc + 0.12, 0.34), M.paintFrame, [xFrame, (zc + 0.12)/2 + 0.08, 0]));
[-1,1].forEach(s=>{ const gs = new THREE.Shape(); gs.moveTo(0,0); gs.lineTo(0.16,0); gs.lineTo(0,0.22); gs.closePath();
  const gm = mesh(new THREE.ExtrudeGeometry(gs,{depth:0.012,bevelEnabled:false}), M.paintFrame, [xFrame - 0.017, 0.09, s*0.14 - 0.006], [0, Math.PI, 0]); scene.add(gm); });
const lc = new THREE.Group();
lc.add(cyl(0.028, 0.03, M.stainless, [0,0,0], 'x', 48));
lc.add(cyl(0.02, 0.012, M.polished, [0.021,0,0], 'x', 48));
lc.add(cyl(0.004, 0.02, M.black, [0, -0.03, 0]));
lc.position.set(xFrame + 0.035, zc, 0); scene.add(shade(lc));
const lcCable = pipe([[xFrame+0.035, zc-0.035, 0],[xFrame+0.037, zc-0.12, 0],[xFrame+0.04, 0.16, 0.01],[xFrame+0.045, 0.1, 0.08]], 0.0025, M.black); scene.add(lcCable);
// nozzle (true scale) on a bolted flange
const nx = D.nozzle.x, nr = D.nozzle.r;
const xn0 = xFrame + 0.062;
const flange = cyl(0.022, 0.008, M.stainless, [xn0 - 0.004, zc, 0], 'x', 48); scene.add(flange);
for (let k=0;k<6;k++){ const a=k/6*Math.PI*2; scene.add(hexNut(0.0028, 0.004, [xn0 + 0.002, zc + 0.016*Math.sin(a), 0.016*Math.cos(a)])); }
const wallT = Math.max(0.0015, 0.25*D.nozzle.dt);
const outerPts = nx.map((x,i)=>new THREE.Vector2(nr[i] + wallT, x));
const innerPts = nx.slice().reverse().map((x,i)=>new THREE.Vector2(nr[nr.length-1-i], x));
const nozGeo = new THREE.LatheGeometry(outerPts.concat(innerPts), 64);
const noz = mesh(nozGeo, M.polished.clone()); noz.material.side = THREE.DoubleSide;
noz.rotation.z = -Math.PI/2; noz.position.set(xn0, zc, 0); scene.add(noz);
const xExit = xn0 + nx[nx.length-1], rExit = nr[nr.length-1];

// ------------------------------------------------------------------ cold-gas plume
const plume = new THREE.Group(); scene.add(plume);
const plumeMat = new THREE.ShaderMaterial({
  transparent:true, depthWrite:false, blending:THREE.AdditiveBlending, side:THREE.DoubleSide,
  uniforms:{t:{value:0}, col:{value:new THREE.Color(0xcfe8ff)}, k:{value:0.9}},
  vertexShader:`varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main(){ vUv=uv; vN=normalize(normalMatrix*normal);
    vec4 mv=modelViewMatrix*vec4(position,1.0); vV=normalize(-mv.xyz); gl_Position=projectionMatrix*mv; }`,
  fragmentShader:`uniform float t; uniform vec3 col; uniform float k; varying vec2 vUv; varying vec3 vN; varying vec3 vV;
    float h(float n){return fract(sin(n)*43758.5453);} float nz(vec2 p){vec2 i=floor(p),f=fract(p); f=f*f*(3.0-2.0*f);
    float a=h(i.x+i.y*57.0),b=h(i.x+1.0+i.y*57.0),c=h(i.x+(i.y+1.0)*57.0),d=h(i.x+1.0+(i.y+1.0)*57.0); return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);}
    void main(){ float axial=vUv.y; float edge=pow(abs(dot(vN,vV)),1.6);
      float turb=nz(vec2(vUv.x*12.0, vUv.y*10.0 - t*9.0))*0.6+nz(vec2(vUv.x*30.0, vUv.y*25.0 - t*16.0))*0.4;
      float a=k*edge*(1.0-axial)*(0.55+0.6*turb)*smoothstep(0.0,0.06,axial+0.02);
      gl_FragColor=vec4(col*a, a); }`
});
const ringMat = new THREE.MeshBasicMaterial({color:0xe8f6ff, transparent:true, opacity:0.25, blending:THREE.AdditiveBlending, depthWrite:false});
if (S.phase === 'FIRE' && S.frac > 0.01){
  const reg = S.regime, Lp = rExit*(10 + 34*S.frac);
  const N = 60, pts = [];
  for (let i=0;i<=N;i++){ const s=i/N; let r;
    if (reg==='underexpanded') r = rExit*(1 + 1.1*Math.sin(Math.PI*Math.min(s*1.3,1)) + 0.5*s);
    else if (reg==='overexpanded') r = rExit*(1 - 0.35*Math.sin(Math.PI*Math.min(s*1.5,1)) + 1.3*s);
    else if (reg==='shock_in_nozzle' || reg==='subsonic') r = rExit*(1 + 2.4*s);
    else r = rExit*(1 + 0.9*s);
    pts.push(new THREE.Vector2(r, s*Lp)); }
  const pm = new THREE.Mesh(new THREE.LatheGeometry(pts, 64), plumeMat);
  pm.rotation.z = -Math.PI/2; pm.position.set(xExit, zc, 0); plume.add(pm);
  if (['underexpanded','overexpanded','ideal'].includes(reg)) for (let k=1;k<=4;k++){
    const xs = k*Lp/5.2, rr = rExit*(0.32 + 0.05*k);
    const d = mesh(new THREE.SphereGeometry(rr, 24, 12), ringMat, [xExit + xs, zc, 0]); d.scale.set(1.6, 1, 1); d.castShadow = false; plume.add(d); }
}

// ------------------------------------------------------------------ labels and HUD
const sfCls = V.sf >= V.sf_req ? 'ok' : (V.sf >= 1 ? 'warn' : 'bad');
label(`C-101 COMPRESSOR · ${D.comp.stages} STG <b>${S.charging ? S.power.toFixed(2)+' kW' : 'OFF'}</b>`, [xc - 0.12, 0.36, 0.1]);
label(`V-101 ${V.construction} · ${V.composite ? V.liner+' + '+V.fiber.split(' /')[0] : V.material} <b>SF ${V.sf>99?'>99':V.sf.toFixed(2)}</b>`, [x0 + Ltank/2, zc + Ro + 0.24, 0], sfCls);
label(`PT-101 <b>${S.P.toFixed(1)} bar</b>`, [xPT, zc + Ro + 0.16, 0]);
label(`TT-101 <b>${S.T.toFixed(0)} K</b>`, [xTT, zc + Ro + 0.11, 0]);
label(`LC-101 <b>${S.F.toFixed(1)} N</b>`, [xFrame + 0.04, zc - 0.11, 0]);
label(`N-101 · ε ${D.nozzle.eps.toFixed(1)}`, [xExit + 0.02, zc + 0.05, 0]);
document.getElementById('hud').innerHTML =
  `<div><span class="k">T+</span> ${S.t.toFixed(2)} s &nbsp; <span class="k">PHASE</span> ${S.phase}</div>`+
  `<div><span class="k">P</span> ${S.P.toFixed(1)} bar &nbsp; <span class="k">T</span> ${S.T.toFixed(0)} K</div>`+
  `<div><span class="k">F</span> ${S.F.toFixed(1)} N &nbsp; <span class="k">SF</span> ${V.sf>99?'>99':V.sf.toFixed(2)}</div>`+
  `<div><span class="k">NOZZLE</span> ${S.phase==='FIRE' ? S.regime.replace(/_/g,' ') : 'no flow'}</div>`;

// ------------------------------------------------------------------ views and controls
const views = {
  iso: {p:[x0 + Ltank*0.5 + 1.3, 1.05, 2.25], t:[x0 + Ltank*0.45, zc*0.75, 0]},
  tank:{p:[x0 + Ltank*0.5 + 0.15, zc + 0.35, 0.95], t:[x0 + Ltank*0.5, zc, 0]},
  comp:{p:[xc + 0.35, 0.55, 0.75], t:[xc, 0.22, 0]},
  noz: {p:[xExit + 0.07, zc + 0.05, 0.16], t:[xExit + 0.02, zc, 0]},
};
let goal = null;
function setView(k){ dirty = true; goal = {p:new THREE.Vector3(...views[k].p), t:new THREE.Vector3(...views[k].t)};
  document.querySelectorAll('#ui button[data-v]').forEach(b=>b.classList.toggle('on', b.dataset.v===k)); }
camera.position.set(...views.iso.p); controls.target.set(...views.iso.t);
document.querySelectorAll('#ui button[data-v]').forEach(b=>b.onclick=()=>setView(b.dataset.v));
let cut = false;
document.getElementById('cut').onclick = e => { cut = !cut; e.target.classList.toggle('on', cut);
  // section planes through the tank axis; inner layers are cut at progressively rotated angles,
  // so the cut steps down liner -> hoop plies -> helical plies like a sectioned part
  layers.forEach((m,i)=>{
    // remove a wedge (front-top quadrant); inner layers get a narrower wedge, so the section
    // steps down helical plies -> hoop plies -> liner like a machined cutaway
    const d = (layers.length-1-i)*0.22;
    const n1 = new THREE.Vector3(0, -Math.cos(d), Math.sin(d));
    const n2 = new THREE.Vector3(0, Math.sin(d), -Math.cos(d));
    const c = new THREE.Vector3(0, zc, 0);
    m.material.clippingPlanes = cut ? [new THREE.Plane(n1, -n1.dot(c)), new THREE.Plane(n2, -n2.dot(c))] : [];
    m.material.clipIntersection = true; m.material.needsUpdate = true; });
  if (cut) setView('tank'); dirty = true; };
let showLab = true;
document.getElementById('lab').onclick = e => { showLab = !showLab; e.target.classList.toggle('on', showLab); LABELS.forEach(l=>l.visible = showLab); dirty = true; };
document.getElementById('spin').onclick = e => { controls.autoRotate = !controls.autoRotate; controls.autoRotateSpeed = 0.6; e.target.classList.toggle('on', controls.autoRotate); };
new ResizeObserver(()=>{ camera.aspect = W()/H(); camera.updateProjectionMatrix(); renderer.setSize(W(), H()); labels.setSize(W(), H()); dirty = true; }).observe(wrap);

// ------------------------------------------------------------------ merge static parts
// Hundreds of small parts (fins, bolts, nuts, frame members) share a few materials. Merging
// them into one mesh per material cuts the draw calls per frame by roughly an order of magnitude.
(function mergeStatic(){
  const keep = new Set([shaft, face, noz, ...layers]);
  plume.traverse(o => keep.add(o));
  const groups = new Map(), victims = [];
  scene.updateMatrixWorld(true);
  scene.traverse(o => {
    if (!o.isMesh || keep.has(o) || o.material.transparent || (o.material.clippingPlanes || []).length) return;
    const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
    for (const name of Object.keys(g.attributes)) if (!['position','normal','uv'].includes(name)) g.deleteAttribute(name);
    if (!g.attributes.uv) return;
    g.clearGroups(); g.applyMatrix4(o.matrixWorld);
    if (!groups.has(o.material)) groups.set(o.material, []);
    groups.get(o.material).push(g); victims.push(o);
  });
  victims.forEach(o => o.parent.remove(o));
  groups.forEach((geos, mat) => { const merged = mergeGeometries(geos, false); if (!merged) return;
    const m = new THREE.Mesh(merged, mat); m.castShadow = m.receiveShadow = true; scene.add(m); });
  floor.castShadow = false;
})();

// ------------------------------------------------------------------ render on demand
// Static scenes are drawn only when the camera moves; animated ones (firing plume, spinning
// compressor) run at <= 30 fps, and nothing is drawn while the view is scrolled off screen.
const animated = (S.phase === 'FIRE' && S.frac > 0.01) || S.charging;
let dirty = true, visible = true, last = 0;
controls.addEventListener('change', () => { dirty = true; });
new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible) dirty = true; }).observe(wrap);
document.addEventListener('visibilitychange', () => { if (!document.hidden) dirty = true; });
const clock = new THREE.Clock();
function frame(now){
  requestAnimationFrame(frame);
  if (!visible || document.hidden) return;
  const moving = goal !== null || controls.autoRotate;
  if (!dirty && !moving && !(animated && now - last > 33)) { return; }
  if (animated && !moving && !dirty && now - last <= 33) return;
  last = now;
  const dt = Math.min(clock.getDelta(), 0.1), t = clock.elapsedTime;
  if (goal){ camera.position.lerp(goal.p, 0.16); controls.target.lerp(goal.t, 0.16); if (camera.position.distanceTo(goal.p) < 1e-3) goal = null; }
  plumeMat.uniforms.t.value = t;
  plume.children.forEach((c,i)=>{ if (i>0) c.material.opacity = 0.18 + 0.08*Math.sin(t*40 + i); });
  if (S.charging) shaft.rotation.x += dt*40;
  flowMat.emissiveIntensity = 0.25 + 0.2*Math.sin(t*6);
  controls.update();
  renderer.render(scene, camera); labels.render(scene, camera);
  dirty = false;
}
requestAnimationFrame(frame);
window.__ready = true;
</script>
<script>setTimeout(()=>{ if(!window.__ready){ const e=document.getElementById('err'); e.style.display='flex';
 e.textContent='The 3D renderer could not load (needs WebGL and access to cdn.jsdelivr.net).'; } }, 9000);</script>
</body></html>"""
