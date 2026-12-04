import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { createShip } from "./ship.js";
import { createIntegratedView } from "./integrated.js";

export const PLAN_RADIUS = 6.8;
const { degToRad, radToDeg, clamp } = THREE.MathUtils;
const DIRECTIONS = { front: Math.PI, back: 0, left: -Math.PI / 2, right: Math.PI / 2 };
const GUIDE_COLORS = ["#ff6961", "#ffd258", "#84e3a0"];

function rise(x, z, bowl) {
  const beyondFlat = Math.max(0, Math.hypot(x, z) - bowl.flatRadiusM);
  return bowl.rimHeightM * (beyondFlat / (bowl.radiusM - bowl.flatRadiusM)) ** 2;
}

// In world space +X is starboard, -Z is bow. A JPEG's top-left is port/bow.
function discGeometry(radius, textureSpan, surfaceHeight) {
  const position = [], uv = [], indices = [];
  const spokes = 192, rings = Math.ceil(radius / .15);
  const add = (x, z) => {
    position.push(x, surfaceHeight(x, z), z);
    uv.push(.5 + x / textureSpan, .5 - z / textureSpan);
  };
  add(0, 0);
  for (let ring = 1; ring <= rings; ring++) {
    const r = radius * ring / rings;
    for (let s = 0; s < spokes; s++) {
      const angle = 2 * Math.PI * s / spokes;
      add(r * Math.sin(angle), r * Math.cos(angle));
      const i = 1 + (ring - 1) * spokes + s;
      const next = 1 + (ring - 1) * spokes + (s + 1) % spokes;
      if (ring === 1) indices.push(0, i, next);
      else indices.push(i - spokes, i, next, i - spokes, next, next - spokes);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(indices);
  return geo;
}

// This convex, schematic footprint is the one used by the first-stage mask.
// Sample each outward circular vertex arc and each straight offset segment.
// All samples carry their original boundary point and outward unit normal.
export function offsetSamples(hullXY) {
  const signedArea = hullXY.reduce((sum, [x,y], i) => {
    const next = hullXY[(i + 1) % hullXY.length];
    return sum + x * next[1] - y * next[0];
  }, 0);
  const h = signedArea < 0 ? [...hullXY].reverse() : hullXY;
  const normals = h.map(([x,y], i) => {
    const [nx, ny] = h[(i + 1) % h.length];
    const length = Math.hypot(nx - x, ny - y);
    if (length < 1e-8) throw new Error("船体轮廓含重复顶点");
    return [(ny - y) / length, (x - nx) / length];
  });
  const samples = [];
  for (let i = 0; i < h.length; i++) {
    const [x,y] = h[i], [x1,y1] = h[(i + 1) % h.length];
    const [ax,ay] = normals[(i + h.length - 1) % h.length];
    const [bx,by] = normals[i];
    const start = Math.atan2(ay, ax);
    const turn = Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
    if (turn < -1e-8) throw new Error("当前船体偏移算法需要凸轮廓");
    const steps = Math.max(1, Math.ceil(turn / degToRad(4)));
    for (let j = 0; j <= steps; j++) {
      const angle = start + turn * j / steps;
      samples.push([x, y, Math.cos(angle), Math.sin(angle)]);
    }
    const along = Math.ceil(Math.hypot(x1 - x, y1 - y) / .16);
    for (let j = 1; j < along; j++) samples.push([x + (x1-x)*j/along, y + (y1-y)*j/along, bx, by]);
  }
  return samples;
}

function makeGuide(samples, distance, center, surface, color) {
  const position = [], lateral = [], index = [];
  // The casing and centre stroke share one surface. A signed transverse
  // coordinate lets the fragment shader antialias both edges at any zoom.
  samples.forEach(([x, y, nx, ny], i) => {
    for (const offset of [-.105, .105]) {
      const radius = distance + offset;
      const wx = center[1] - (y + radius * ny);
      const wz = center[0] - (x + radius * nx);
      position.push(wx, surface(wx, wz) + .022, wz);
      lateral.push(offset);
    }
    const a = i * 2, b = (a + 2) % (samples.length * 2);
    index.push(a, a + 1, b + 1, a, b + 1, b);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute("lateral", new THREE.Float32BufferAttribute(lateral, 1));
  geometry.setIndex(index);
  const material = new THREE.ShaderMaterial({
    uniforms: { tint: {value: new THREE.Color(color)}, casing: {value: new THREE.Color("#293733")} },
    vertexShader: `
      attribute float lateral;
      varying float vOffset;
      void main() {
        vOffset = lateral;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform vec3 tint;
      uniform vec3 casing;
      varying float vOffset;
      void main() {
        float d = abs(vOffset);
        float aa = clamp(fwidth(vOffset) * .55, .001, .045);
        float core = 1. - smoothstep(.029 - aa, .029 + aa, d);
        float coverage = 1. - smoothstep(.045 - aa, .045 + aa, d);
        gl_FragColor = vec4(mix(casing, tint, core), coverage);
        #include <colorspace_fragment>
      }`,
    extensions: { derivatives: true },
    side: THREE.DoubleSide, transparent: true, depthWrite: false, toneMapped: false
  });
  return new THREE.Mesh(geometry, material);
}

function disposeGroup(group) {
  const geometries = new Set(), materials = new Set();
  group.traverse(node => {
    if (node.geometry) geometries.add(node.geometry);
    if (node.material) for (const mat of [node.material].flat()) materials.add(mat);
  });
  geometries.forEach(g => g.dispose());
  materials.forEach(m => m.dispose());
  group.removeFromParent();
  group.clear();
}

function lightShip(scene) {
  scene.add(new THREE.HemisphereLight(0xffffff, 0x859e9d, 1.9));
  const sun = new THREE.DirectionalLight(0xfff7e6, 2.25);
  sun.position.set(-4, 10, -5);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xd5eafa, .65);
  fill.position.set(4, 4, 3);
  scene.add(fill);
}

export function createViewer(container, { onChange = () => {} } = {}) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
  } catch {
    throw new Error("浏览器未能创建 WebGL 场景。请启用硬件加速后重新打开。");
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const canvas = renderer.domElement;
  canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:none;";
  canvas.setAttribute("aria-label", "船周实拍交互场景");
  container.appendChild(canvas);
  const scene = new THREE.Scene();
  lightShip(scene);
  const cameraTop = new THREE.OrthographicCamera(-10, 10, 10, -10, .05, 100);
  cameraTop.up.set(0, 0, -1);
  cameraTop.position.set(0, 18, 0);
  const camera3 = new THREE.PerspectiveCamera(43, 1, .05, 150);
  const topNav = new OrbitControls(cameraTop, canvas);
  topNav.enableRotate = false;
  topNav.minZoom = .83; topNav.maxZoom = 3.5;
  topNav.maxTargetRadius = PLAN_RADIUS - .8;
  topNav.mouseButtons.LEFT = THREE.MOUSE.PAN;
  topNav.touches.ONE = THREE.TOUCH.PAN;
  const orbit = new OrbitControls(camera3, canvas);
  orbit.enabled = false;
  orbit.enablePan = false;
  orbit.rotateSpeed = .7;
  orbit.zoomSpeed = .85;
  orbit.minPolarAngle = degToRad(9);
  orbit.maxPolarAngle = degToRad(66);
  orbit.minDistance = 5.8;
  orbit.maxDistance = 38;

  let mode = "top", frameId = null, guides = true, offsets = [1,2,3];
  let manifest, ship, water, bowl, flatGuides, bowlGuides, textures = [];
  let aspect = 1, renderRequest = 0, loading = 0, disposed = false;
  let panorama, panoYaw = 0, panoZoom = 1, transition = 0, integratedYaw = 0;
  const spherical = () => mode === "panorama" || mode === "integrated";
  const planRadius = () => manifest?.topRadiusM ?? PLAN_RADIUS;
  const planHeight = () => Math.max(18, planRadius() * 1.5);
  const activeCamera = () => mode === "top" ? cameraTop : camera3;
  const elevation = () => mode === "third" ? 26 : 48;
  // Fit the full bowl into both portrait and landscape viewports. Fit is
  // computed in the virtual camera, not from an aspect-stretched raster.
  function defaultDistance() {
    const r = manifest?.bowl.radiusM ?? 10;
    if (mode === "third") return (r * .95) / Math.min(1, Math.max(.68, aspect));
    const slope = Math.tan(degToRad(camera3.fov / 2));
    const pitch = degToRad(elevation());
    const targetY = overviewTargetY();
    let needed = 0;
    for (let i = 0; i < 180; i++) {
      const wx = r * Math.cos(i * Math.PI / 90);
      const wz = r * Math.sin(i * Math.PI / 90);
      const h = (manifest?.bowl.rimHeightM ?? 3.6) - targetY;
      const offset = wz * Math.cos(pitch) + h * Math.sin(pitch);
      needed = Math.max(needed, offset + Math.abs(wx) / (slope * aspect),
                        offset + Math.abs(-wz * Math.sin(pitch) + h * Math.cos(pitch)) / slope);
    }
    return needed * 1.08;
  }
  function overviewTargetY() {
    return (manifest?.bowl.rimHeightM ?? 3.6) * .51;
  }
  function state() {
    const heading = spherical() ? (radToDeg(panoYaw) + 360) % 360 :
                    mode === "top" ? 0 : (radToDeg(orbit.getAzimuthalAngle()) + 360) % 360;
    const direction = mode === "top" || spherical() ? null : Object.keys(DIRECTIONS).find(name => {
      const diff = heading - radToDeg(DIRECTIONS[name]);
      return Math.abs(((diff + 540) % 360) - 180) < 1.3;
    }) ?? null;
    return { mode, frameId, guides, offsets: [...offsets], heading, direction, transition,
             zoom: mode === "integrated" ? 1 + 3*transition : mode === "panorama" ? panoZoom : mode === "top" ? cameraTop.zoom : defaultDistance() / orbit.getDistance() };
  }
  function draw() {
    if (disposed || renderRequest) return;
    renderRequest = requestAnimationFrame(() => {
      renderRequest = 0;
      if (spherical()) panorama.render(mode === "integrated" ? transition : 1, panoYaw, panoZoom, aspect, guides);
      else renderer.render(scene, activeCamera());
      onChange(state());
    });
  }
  topNav.addEventListener("change", draw);
  orbit.addEventListener("change", draw);
  function resize() {
    const width = Math.max(1, container.clientWidth), height = Math.max(1, container.clientHeight);
    const previousDistance = defaultDistance();
    aspect = width / height;
    renderer.setSize(width, height, false);
    camera3.aspect = aspect;
    camera3.updateProjectionMatrix();
    const halfHeight = planRadius() * 1.05 / Math.min(aspect, 1);
    cameraTop.top = halfHeight; cameraTop.bottom = -halfHeight;
    cameraTop.left = -halfHeight * aspect; cameraTop.right = halfHeight * aspect;
    cameraTop.updateProjectionMatrix();
    if (mode === "overview" || mode === "third") {
      orbit.maxDistance = Math.max(38, defaultDistance() * 1.4);
      camera3.position.sub(orbit.target).multiplyScalar(defaultDistance() / previousDistance).add(orbit.target);
      orbit.update();
    }
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  function buildGuides() {
    if (!manifest) return;
    if (flatGuides) { disposeGroup(flatGuides); disposeGroup(bowlGuides); }
    flatGuides = new THREE.Group(); bowlGuides = new THREE.Group();
    const samples = offsetSamples(manifest.hull_xy);
    for (const [i, distance] of offsets.entries()) {
      for (const [group, surface] of [[flatGuides, () => 0], [bowlGuides, (x,z) => rise(x,z,manifest.bowl)]]) {
        group.add(makeGuide(samples, distance, manifest.center_xy, surface, GUIDE_COLORS[i]));
      }
    }
    scene.add(flatGuides, bowlGuides);
    panorama?.setOffsets(offsets);
    updateVisible();
  }
  function updateVisible() {
    if (!water) return;
    water.visible = mode === "top"; bowl.visible = !water.visible;
    flatGuides.visible = guides && water.visible;
    bowlGuides.visible = guides && bowl.visible;
    draw();
  }
  function initialize(data) {
    manifest = data;
    const mat = () => new THREE.MeshBasicMaterial({toneMapped: false});
    topNav.maxTargetRadius = planRadius() - .8;
    water = new THREE.Mesh(discGeometry(planRadius(), data.spanM, () => 0), mat());
    bowl = new THREE.Mesh(discGeometry(data.bowl.radiusM, data.bowl.radiusM * 2,
                          (x,z) => rise(x,z,data.bowl)), mat());
    ship = createShip(data);
    scene.add(water, bowl, ship);
    buildGuides();
    resize();
  }
  async function loadFrame(data, id, baseUrl = document.baseURI) {
    const entry = data.frames.find(frame => frame.id === id);
    if (!entry) throw new Error("所选帧不在实拍清单中");
    if (manifest && manifest !== data && JSON.stringify(manifest.hull_xy) !== JSON.stringify(data.hull_xy)) {
      throw new Error("所选帧的船体轮廓与当前场景不匹配");
    }
    const ticket = ++loading;
    const loader = new THREE.TextureLoader();
    const urls = [entry.plane, entry.bowl];
    const loaded = await Promise.allSettled(urls.map(path => loader.loadAsync(new URL(path, baseUrl).href)));
    const maps = loaded.filter(result => result.status === "fulfilled").map(result => result.value);
    if (ticket !== loading || disposed || loaded.some(result => result.status === "rejected")) {
      maps.forEach(map => map.dispose());
      if (ticket === loading && !disposed) throw new Error("环视纹理加载失败，请检查本地数据目录");
      return false;
    }
    for (const map of maps) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    }
    if (!manifest) initialize(data);
    [water.material.map, bowl.material.map] = maps;
    water.material.needsUpdate = bowl.material.needsUpdate = true;
    textures.forEach(map => map.dispose());
    textures = maps;
    frameId = id;
    draw();
    return true;
  }
  // Store crop transforms in each mesh's UVs. The two projections and the
  // panorama share a single decoder and GPU video texture at all times.
  function setAtlasUV(geometry, rect, size) {
    const [x, y, w, h] = rect;
    const uv = geometry.attributes.uv;
    for (let i = 0; i < uv.count; i++) {
      const u = (x + .5 + (w - 1) * uv.getX(i)) / size[0];
      const v = 1 - (y + .5 + (h - 1) * (1 - uv.getY(i))) / size[1];
      uv.setXY(i, u, v);
    }
    uv.needsUpdate = true;
  }
  function loadVideo(data, video) {
    initialize(data);
    const spec = data.clip;
    const texture = new THREE.VideoTexture(video);
    texture.needsUpdate = true;
    texture.colorSpace = THREE.SRGBColorSpace;
    textures = [texture];
    for (const [surface, tile] of [[water, spec.plane], [bowl, spec.bowl]]) {
      setAtlasUV(surface.geometry, tile, spec.size);
      surface.material.map = texture;
      surface.material.needsUpdate = true;
    }
    if (spec.panorama) {
      panorama = createIntegratedView(renderer, data, texture, ship, scene.children.filter(n => n.isLight), GUIDE_COLORS);
      panorama.setOffsets(offsets);
    }
    frameId = spec.id;
    draw();
  }
  function setTransition(value) {
    if (!Number.isFinite(value)) return;
    transition = clamp(value, 0, 1);
    draw();
  }
  function setPanoYaw(angle) {
    panoYaw = THREE.MathUtils.euclideanModulo(angle, 2 * Math.PI);
    if (mode === "integrated") integratedYaw = panoYaw;
    draw();
  }
  let panoPointer = null;
  canvas.addEventListener("pointerdown", e => {
    if (!spherical() || panoPointer || e.button !== 0) return;
    panoPointer = {id:e.pointerId, x:e.clientX};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", e => {
    if (!panoPointer || e.pointerId !== panoPointer.id || !spherical()) return;
    const scale = 1.5 / panoZoom / Math.max(1, canvas.clientHeight);
    setPanoYaw(panoYaw - (e.clientX - panoPointer.x) * scale);
    panoPointer.x = e.clientX;
  });
  const endPan = e => { if (panoPointer?.id === e.pointerId) panoPointer = null; };
  canvas.addEventListener("pointerup", endPan);
  canvas.addEventListener("pointercancel", endPan);
  canvas.addEventListener("wheel", e => {
    if (!spherical()) return;
    e.preventDefault();
    zoomBy(Math.exp(-clamp(e.deltaY, -200, 200) * .002));
  }, {passive:false});
  function setOrbitPose(azimuth) {
    const distance = defaultDistance(), pitch = degToRad(elevation());
    orbit.maxDistance = Math.max(38, distance * 1.4);
    orbit.target.set(0, mode === "third" ? .53 : overviewTargetY(), 0);
    camera3.position.set(Math.sin(azimuth)*Math.cos(pitch), Math.sin(pitch), Math.cos(azimuth)*Math.cos(pitch))
                    .multiplyScalar(distance).add(orbit.target);
    orbit.update();
  }
  function reset() {
    if (spherical()) {
      panoZoom = 1;
      if (mode === "integrated") transition = 0;
      setPanoYaw(mode === "integrated" ? 0 : Math.PI);
      return;
    }
    if (mode === "top") {
      cameraTop.zoom = 1;
      cameraTop.updateProjectionMatrix();
      cameraTop.position.set(0, planHeight(), 0);
      topNav.target.set(0, 0, 0);
      topNav.update();
    } else setOrbitPose(degToRad(mode === "third" ? 38 : 0));
    draw();
  }
  function setView(next) {
    const toPano = next === "integrated" || next === "panorama";
    if (!["top", "overview", "third", "panorama", "integrated"].includes(next) || (toPano && !panorama)) throw new RangeError("未知视角");
    const keepDirection = mode === "integrated" && next === "panorama";
    const heading = panoYaw;
    mode = next;
    topNav.enabled = next === "top"; orbit.enabled = next === "third" || next === "overview";
    updateVisible();
    if (mode === "integrated") {
      panoZoom = 1;
      setPanoYaw(integratedYaw);
    } else {
      reset();
      if (keepDirection) setPanoYaw(heading);
    }
  }
  function setGuides(value) {
    guides = Boolean(value);
    updateVisible();
  }
  function setOffsets(values) {
    if (values.length !== 3 || values.some((v,i) => !Number.isFinite(v) || v <= 0 ||
                                             v > planRadius() - 2.8 || (i > 0 && v <= values[i-1]))) {
      throw new RangeError("请为三条距离线指定依次递增、适合当前显示半径的正间距");
    }
    offsets = [...values];
    buildGuides();
  }
  function zoomBy(factor) {
    if (!(factor > 0 && Number.isFinite(factor))) return;
    if (mode === "integrated") {
      setTransition(transition + Math.log(factor) * .65);
      return;
    }
    if (mode === "panorama") {
      panoZoom = clamp(panoZoom * factor,.82,2.4);
      draw();
      return;
    }
    if (mode === "top") {
      cameraTop.zoom = clamp(cameraTop.zoom * factor, topNav.minZoom, topNav.maxZoom);
      cameraTop.updateProjectionMatrix();
      topNav.update();
    } else {
      const distance = clamp(orbit.getDistance() / factor, orbit.minDistance, orbit.maxDistance);
      camera3.position.sub(orbit.target).setLength(distance).add(orbit.target);
      orbit.update();
    }
    draw();
  }
  function focusSide(direction) {
    if (!(direction in DIRECTIONS)) return;
    if (mode !== "top") setView("top");
    const side = planRadius() * .40;
    const x = direction === "left" ? -side : direction === "right" ? side : 0;
    const z = direction === "front" ? -3.4 : direction === "back" ? 3.4 : 0;
    topNav.target.set(x, 0, z);
    cameraTop.position.set(x, planHeight(), z);
    cameraTop.zoom = 1.7;
    cameraTop.updateProjectionMatrix();
    topNav.update();
    draw();
  }
  function setDirection(direction) {
    if (mode === "top") return focusSide(direction);
    if (!(direction in DIRECTIONS)) return;
    if (spherical()) {
      setPanoYaw({front:0, back:Math.PI, right:Math.PI/2, left:-Math.PI/2}[direction]);
      return;
    }
    setOrbitPose(DIRECTIONS[direction]);
    draw();
  }
  resize();
  reset();
  return {
    loadFrame, loadVideo, redraw:draw, setView, setGuides, setOffsets, setDirection, setTransition, zoomBy, reset, focusSide,
    getState: state,
    dispose() {
      disposed = true; loading++;
      observer.disconnect(); cancelAnimationFrame(renderRequest);
      topNav.dispose(); orbit.dispose();
      panorama?.dispose();
      textures.forEach(map => map.dispose()); disposeGroup(scene);
      renderer.dispose(); canvas.remove();
    }
  };
}
