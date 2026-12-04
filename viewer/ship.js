// Local procedural interpretation of the WSBEV recording boat shown in the
// authors' fig/1.png and fig/2.png. Only the waterline footprint is registered
// to the phase-one rig. Freeboard, deck fittings and cabin are illustrative.
import * as THREE from './vendor/three.module.js';

const palettes = {
  keel: '#263d44', hull: '#355158', rubRail: '#28343a', stripe: '#56bcba',
  coaming: '#e0e1d9', deck: '#b6afa0', deckSeam: '#8c8e85', hatch: '#83948f',
  cabin: '#dddcd1', frames: '#304650', glass: '#416875', glassSky: '#80a6b2',
  roof: '#283b49', glazing: '#7097a8', steel: '#bbcac7', steelDark: '#687f82',
  canopy: '#d6dfe1', canopyStitch: '#a6b4b7', canopyInk: '#4a5d83',
  rubber: '#39474b', ring: '#e86835', ringBand: '#ede8d3', navRed: '#f1534a',
  navGreen: '#51ca99'
};

const v = (forward, port, height) => new THREE.Vector3(-port, height, -forward);

// Batch all surfaces of a material. The same model remains cheap to draw during
// orbit and orthographic wheel zoom, including the rails, bollards and fenders.
class Surfaces {
  constructor() {
    this.parts = new Map();
  }
  part(name) {
    if (!this.parts.has(name)) this.parts.set(name, {positions: [], normals: []});
    return this.parts.get(name);
  }
  triangle(name, a, b, c) {
    const batch = this.part(name);
    const normal = new THREE.Vector3().crossVectors(b.clone().sub(a), c.clone().sub(a)).normalize();
    for (const p of [a,b,c]) {
      batch.positions.push(p.x,p.y,p.z);
      batch.normals.push(normal.x,normal.y,normal.z);
    }
  }
  quad(name, a,b,c,d) {
    this.triangle(name,a,b,c);
    this.triangle(name,a,c,d);
  }
  geometry(name, geometry, pos, quaternion = new THREE.Quaternion()) {
    const verts = geometry.index ? geometry.toNonIndexed() : geometry;
    const transform = new THREE.Matrix4().compose(pos, quaternion, new THREE.Vector3(1,1,1));
    verts.applyMatrix4(transform);
    const batch = this.part(name);
    batch.positions.push(...verts.attributes.position.array);
    batch.normals.push(...verts.attributes.normal.array);
    verts.dispose();
    if (geometry !== verts) geometry.dispose();
  }
  finish() {
    const group = new THREE.Group();
    group.name = 'WSBEV recording vessel (schematic)';
    for (const [name,batch] of this.parts) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position',new THREE.Float32BufferAttribute(batch.positions,3));
      geo.setAttribute('normal',new THREE.Float32BufferAttribute(batch.normals,3));
      const metal = name === 'steel' || name === 'steelDark';
      const glass = ['glass','glassSky','glazing'].includes(name);
      const material = new THREE.MeshStandardMaterial({
        color:palettes[name], roughness:metal ? .38 : glass ? .28 : .69,
        metalness:metal ? .3 : glass ? .12 : .04,
        emissive:palettes[name], emissiveIntensity:glass ? .14 : .045
      });
      const mesh = new THREE.Mesh(geo,material);
      mesh.name = name;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    }
    return group;
  }
}

function fitRing(outline, forwardScale = 1, portScale = forwardScale, shift = 0) {
  return outline.map(([f,p]) => [f*forwardScale+shift,p*portScale]);
}

// Rings are convex and counter-clockwise when viewed from above.
function skin(mesh, material, lower, z0, upper, z1) {
  for (let i=0; i<lower.length; ++i) {
    const j=(i+1)%lower.length;
    mesh.quad(material, v(...lower[i],z0),v(...lower[j],z0),v(...upper[j],z1),v(...upper[i],z1));
  }
}
function lid(mesh,material,ring,z) {
  const mean=ring.reduce((sum,[f,p]) => [sum[0]+f/ring.length,sum[1]+p/ring.length],[0,0]);
  for (let i=0;i<ring.length;i++)
    mesh.triangle(material, v(...mean,z),v(...ring[i],z),v(...ring[(i+1)%ring.length],z));
}
function prism(mesh, name, ring, z0, z1, top=name) {
  skin(mesh,name,ring,z0,ring,z1);
  lid(mesh,top,ring,z1);
}

function box(mesh,material,f,p,z,len,beam,height) {
  mesh.geometry(material,new THREE.BoxGeometry(beam,height,len),v(f,p,z));
}
function pipe(mesh,material,a,b,r,segments=8) {
  const direction=b.clone().sub(a);
  const length=direction.length();
  const rot=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),direction.normalize());
  mesh.geometry(material,new THREE.CylinderGeometry(r,r,length,segments),
    a.clone().add(b).multiplyScalar(.5),rot);
}
function drum(mesh,material,f,p,z,low,high,h) {
  mesh.geometry(material,new THREE.CylinderGeometry(high,low,h,16),v(f,p,z+h/2));
}
function clippedRectangle(f,p,len,beam,cut) {
  const fore=f+len/2,aft=f-len/2,port=p+beam/2,stbd=p-beam/2;
  return [[fore,port-cut],[fore-cut,port],[aft+cut,port],[aft,port-cut],
    [aft,stbd+cut],[aft+cut,stbd],[fore-cut,stbd],[fore,stbd+cut]];
}
function interpolate(a,b,t) {
  return a.clone().lerp(b,t);
}

// A true sloped window band around an eight-sided pilothouse. Quarter panels
// and window highlights give strong orientation cues from behind and above.
function pilothouse(mesh) {
  const base=clippedRectangle(.03,0,2.29,1.94,.24);
  const sill=fitRing(base,.965,.987,-.025);
  const head=fitRing(base,.835,.9,-.07);
  const foot=fitRing(base,1.025,1.018,0);
  const roof=clippedRectangle(-.03,0,2.39,2.04,.27);
  prism(mesh,'steelDark',foot,.499,.56);
  skin(mesh,'cabin',base,.56,sill,.86);
  skin(mesh,'frames',sill,.86,head,1.46);
  for (let i=0;i<8;i++) {
    const j=(i+1)%8;
    const length=Math.hypot(sill[j][0]-sill[i][0],sill[j][1]-sill[i][1]);
    const panels=length>1.25 ? 2 : 1;
    const a=v(...sill[i],.86), b=v(...sill[j],.86);
    const c=v(...head[j],1.46), d=v(...head[i],1.46);
    const normal=new THREE.Vector3().crossVectors(b.clone().sub(a),d.clone().sub(a)).normalize();
    const point=(u,w,lift) => interpolate(interpolate(a,b,u),interpolate(d,c,u),w).addScaledVector(normal,lift);
    for (let k=0;k<panels;k++) {
      const inset=Math.min(.055,.032/length);
      const lo=k/panels+inset, hi=(k+1)/panels-inset;
      mesh.quad('glass',point(lo,.075,.003),point(hi,.075,.003),point(hi,.93,.003),point(lo,.93,.003));
      mesh.quad('glassSky',point(lo,.61,.006),point(hi,.80,.006),point(hi,.93,.006),point(lo,.93,.006));
    }
  }
  prism(mesh,'rubRail',roof,1.455,1.49);
  skin(mesh,'cabin',roof,1.49,fitRing(roof,.985,.983),1.545);
  lid(mesh,'roof',fitRing(roof,.985,.983),1.545);
  for (const side of [-1,1]) {
    const curb=clippedRectangle(-.13,side*.43,1.43,.765,.102);
    prism(mesh,'steelDark',curb,1.545,1.565);
    const pane=clippedRectangle(-.13,side*.43,1.36,.697,.082);
    prism(mesh,'glazing',pane,1.565,1.574);
    // Twin glazed skylights in the dark canopy are visible in the source photo.
    box(mesh,'glassSky',.025,side*.43,1.579, .032,.684,.01);
    box(mesh,'frames',-.44,side*.43,1.581, .018,.684,.011);
    // Short grab rails alongside the roof, with visible supports.
    const rp=side*.922;
    pipe(mesh,'steel',v(-.64,rp,1.60),v(.48,rp,1.60),.017);
    for (const f of [-.64,.48]) pipe(mesh,'steelDark',v(f,rp,1.545),v(f,rp,1.60),.018);
  }
  drum(mesh,'steelDark',.82,0,1.545,.148,.115,.058);
  drum(mesh,'coaming',.82,0,1.603,.11,.098,.094);
  drum(mesh,'rubber',.82,0,1.697,.075,.074,.014);
  for (const [s,color] of [[1,'navRed'],[-1,'navGreen']]) {
    box(mesh,'frames',.56,s*.92,1.562,.196,.11,.038);
    box(mesh,color,.56,s*.92,1.595,.14,.071,.035);
  }
}

function hullAndDeck(mesh,outline) {
  // The ring at z=0 and the rubbing strake above have exactly the supplied XY.
  // Height changes only. The overlying equipment is inset from this boundary.
  const chine=fitRing(outline,.97,.89);
  const keel=fitRing(outline,.85,.47);
  skin(mesh,'keel',keel,-.33,chine,-.16);
  skin(mesh,'hull',chine,-.16,outline,0);
  skin(mesh,'hull',outline,0,fitRing(outline,.995),.25);
  skin(mesh,'stripe',fitRing(outline,.995),.25,fitRing(outline,.994),.284);
  skin(mesh,'coaming',fitRing(outline,.994),.284,fitRing(outline,.99),.385);
  skin(mesh,'rubRail',fitRing(outline,.99),.385,outline,.40);
  skin(mesh,'rubRail',outline,.40,fitRing(outline,.997),.451);
  skin(mesh,'coaming',fitRing(outline,.997),.451,fitRing(outline,.967),.485);
  lid(mesh,'coaming',fitRing(outline,.967),.485);
  lid(mesh,'deck',fitRing(outline,.916,.902),.496);

  // Longitudinal non-slip strips along the exposed side decks.
  for (const side of [-1,1]) {
    for (const width of [1.09,1.19,1.29]) {
      box(mesh,'deckSeam',-.23,width*side,.498,2.68,.011,.004);
    }
  }
  const foredeck=clippedRectangle(1.60,0,.80,1.25,.16);
  prism(mesh,'coaming',foredeck,.496,.549);
  const forePanel=clippedRectangle(1.60,0,.70,1.15,.14);
  prism(mesh,'hatch',forePanel,.549,.576);
  box(mesh,'steel',1.48,0,.584,.034,.235,.016);
  // A working stern with a low bench, engine hatch and twin mooring cleats.
  const aft=clippedRectangle(-1.66,0,1.02,1.45,.10);
  prism(mesh,'coaming',aft,.496,.552);
  const hatch=clippedRectangle(-1.69,0,.83,1.30,.083);
  prism(mesh,'hatch',hatch,.552,.574);
  for (const f of [-1.88,-1.78,-1.68,-1.58,-1.48]) box(mesh,'steelDark',f,0,.579,.020,.98,.009);
  box(mesh,'coaming',-2.24,0,.60,.23,1.56,.20);
  box(mesh,'rubber',-2.24,0,.718,.24,1.52,.036);
  for (const [f,p] of [[1.83,.60],[1.83,-.60],[-2.12,1.09],[-2.12,-1.09]]) {
    box(mesh,'steelDark',f,p,.516,.255,.105,.035);
    for(const t of [-.062,.062]) drum(mesh,'steel',f+t,p,.532,.037,.043,.083);
    pipe(mesh,'steel',v(f-.16,p,.615),v(f+.16,p,.615),.026);
  }
  // Continuous upper rails follow the bow taper then stop at the stern gate.
  const railXY=fitRing(outline,.904,.924);
  const railHeight=(f) => .79+.065*Math.max(0,f/2.74);
  for(let i=0;i<railXY.length;i++){
    const [f,p]=railXY[i];
    if (i===6 || i===7) continue; // Clear central transom boarding area.
    pipe(mesh,'steelDark',v(f,p,.488),v(f,p,railHeight(f)),.018);
    const j=(i+1)%railXY.length;
    if (j===6 || j===7) continue;
    const [g,q]=railXY[j];
    pipe(mesh,'steel',v(f,p,railHeight(f)),v(g,q,railHeight(g)),.021);
    pipe(mesh,'steelDark',v(f,p,.658),v(g,q,.658),.011);
  }
  // A scale cue on the rear wall, assembled from colored sections of a torus.
  for(let i=0;i<8;i++){
    const begin=i*Math.PI/4, arc=Math.PI/4;
    const section=new THREE.TorusGeometry(.166,.045,8,8,arc);
    const orientation=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,0,1),begin);
    mesh.geometry(i%2===0?'ring':'ringBand',section,v(-1.103,.365,1.12),orientation);
  }
}

// The Pohang paper's Fig. 3 shows a roofed, open-sided passenger boat with
// an aft sliding camera mast. Register its schematic deck to the new footprint.
function pohangBoat(outline) {
  const mesh = new Surfaces();
  const xmin = Math.min(...outline.map(p => p[0])), xmax = Math.max(...outline.map(p => p[0]));
  const cx = (xmax + xmin) / 2;
  const f = t => cx + t * (xmax - xmin) / 7.9;
  const halfBeam = (Math.max(...outline.map(p => p[1])) - Math.min(...outline.map(p => p[1]))) / 2;
  const p = t => t * halfBeam / 1.3;
  const scaled = (k, w) => outline.map(([x,y]) => [cx+(x-cx)*k, y*w]);
  const underside = scaled(.96,.88);
  skin(mesh,"keel",underside,-.1,scaled(.99,.96),.17);
  skin(mesh,"coaming",scaled(.99,.96),.17,outline,.43);
  skin(mesh,"rubRail",outline,.43,outline,.50);
  lid(mesh,"deck",scaled(.997,.987),.50);
  for (const side of [-1,1]) {
    // Passage rails on the open aft and forward decks.
    for (const [start,end] of [[-3.36,-2.35],[2.32,3.24]]) {
      const y = p(side*1.03);
      for (const x of [start,end]) pipe(mesh,"steel",v(f(x),y,.5),v(f(x),y,1.02),.024);
      pipe(mesh,"steel",v(f(start),y,1.02),v(f(end),y,1.02),.024);
    }
    // Solid lower gunwale with open space between the uprights and the canopy.
    box(mesh,"coaming",f(-.05),p(side*1.17),.77,4.96,.075,.54);
    for (const x of [-2.26,2.29]) pipe(mesh,"steelDark",v(f(x),p(side*1.13),.95),v(f(x),p(side*1.13),2.14),.046);
    for (const [a,b] of [[-2.23,-1.39],[2.24,1.48]])
      pipe(mesh,"steel",v(f(a),p(side*1.13),1.02),v(f(b),p(side*1.13),2.15),.028);
    for (const x of [-1.72,-.35,1.02]) {
      box(mesh,"hatch",f(x),p(side*.65),.70,.43,.93,.33);
      box(mesh,"deck",f(x),p(side*.65),.89,.51,.97,.13);
      box(mesh,"coaming",f(x-.19),p(side*.65),1.13,.12,.95,.43);
    }
  }
  // The chosen daylight recording shows a pale fabric top with blue markings.
  const canopy = clippedRectangle(f(0),0,5.35,p(2.48),.22);
  prism(mesh,"frames",canopy,2.10,2.16);
  const ridge = clippedRectangle(f(0),0,5.0,p(2.12),.20);
  skin(mesh,"canopy",canopy,2.16,ridge,2.26);
  lid(mesh,"canopy",ridge,2.26);
  for (const x of [-1.76,0,1.76]) pipe(mesh,"canopyStitch",v(f(x),p(-1.02),2.265),v(f(x),p(1.02),2.265),.009);
  for (const x of [1.12,1.42,1.72]) {
    for (const side of [-1,1]) {
      const y = p(side*.94);
      const strip = [v(f(x),0,2.273),v(f(x+.10),0,2.273),
        v(f(x+.53),y,2.273),v(f(x+.43),y,2.273)];
      mesh.quad("canopyInk", ...(side > 0 ? strip : strip.reverse()));
    }
  }
  // Side-view arrangement follows the publication: aft camera above radar,
  // compact forward sensor crossbar. Sensor shapes and heights are indicative.
  drum(mesh,"steelDark",f(-2.95),0,.50,.09,.07,1.81);
  box(mesh,"coaming",f(-2.95),0,2.36,.57,.64,.16);
  pipe(mesh,"steel",v(f(-2.95),0,2.43),v(f(-2.95),0,2.75),.046);
  drum(mesh,"rubRail",f(-2.95),0,2.75,.104,.085,.14);
  for (const side of [-1,1]) pipe(mesh,"steel",v(f(2.46),p(side*.91),1.01),v(f(2.46),p(side*.91),2.32),.03);
  pipe(mesh,"steel",v(f(2.46),p(-.98),2.32),v(f(2.46),p(.98),2.32),.042);
  for (const y of [-.7,.7]) box(mesh,"steelDark",f(2.5),p(y),2.39,.15,.16,.14);
  drum(mesh,"coaming",f(2.52),0,2.36,.105,.095,.065);
  const group = mesh.finish();
  group.name = "Pohang research cruise boat (schematic)";
  return group;
}

export function createShip(manifest) {
  const cx=manifest.center_xy[0],cy=manifest.center_xy[1];
  const local=manifest.hull_xy.map(([f,p])=>[f-cx,p-cy]);
  if (manifest.clip) return pohangBoat(local);
  const fs=local.map(row=>row[0]),ps=local.map(row=>row[1]);
  const foreScale=(Math.max(...fs)-Math.min(...fs))/5.36922;
  const beamScale=(Math.max(...ps)-Math.min(...ps))/3.12;
  const normalized=local.map(([f,p])=>[f/foreScale,p/beamScale]);
  const mesh=new Surfaces();
  hullAndDeck(mesh,normalized);
  pilothouse(mesh);
  const group=mesh.finish();
  group.scale.set(beamScale,Math.min(foreScale,beamScale),foreScale);
  return group;
}
