import * as THREE from "./vendor/three.module.js";

// Hull vertices use forward/port coordinates. Camera calibration and water
// normal use AHRS forward/starboard/down. Return a ray in the Three panorama
// axes (+X starboard, +Y up, -Z forward), with its origin at the optical rig.
export function panoramaWaterRay(reference, forward, port) {
  const [cx, cy, cz] = reference.opticalCenterFRD;
  const [gx, gy, gz] = reference.downNormalFRD;
  const stbd = -port;
  const down = reference.waterDownAtOriginM - (gx * forward + gy * stbd) / gz;
  return new THREE.Vector3(stbd - cy, cz - down, cx - forward).normalize();
}

// A periodic lower visible-water silhouette. Textures are centered on bins,
// while the calibration table is sampled on their boundaries. Taking the
// higher endpoint and rounding toward the horizon keeps both the GPU and MP4
// on the water side of the measured edge.
export function createWaterVisibilityTexture(reference) {
  const floor = reference.minVisibleElevationDeg;
  const values = Uint8Array.from(floor, (v,i) => {
    const elevation = Math.max(v, floor[(i+1) % floor.length], -45);
    return Math.floor(THREE.MathUtils.clamp(-elevation/90, 0, 1)*255);
  });
  const texture = new THREE.DataTexture(values, values.length, 1, THREE.RedFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

export function minWaterElevation(texture, yaw) {
  const values = texture.image.data;
  const at = THREE.MathUtils.euclideanModulo(yaw, 2*Math.PI)/(2*Math.PI)*values.length - .5;
  const a = Math.floor(at), b = (a+1) % values.length;
  const c = (a+values.length) % values.length;
  return -90/255 * THREE.MathUtils.lerp(values[c], values[b], at-a);
}

export const waterVisibilityGLSL = `
  uniform sampler2D waterVisibility;
  float waterFloorDeg(vec3 ray) {
    float u = fract(atan(ray.x,-ray.z) / 6.28318530718 + 1.);
    return texture2D(waterVisibility, vec2(u,.5)).r * -90.;
  }
  bool visibleWaterRay(vec3 ray) {
    float elevation = degrees(asin(clamp(normalize(ray).y, -1., 1.)));
    return elevation >= waterFloorDeg(ray) && elevation < 0.;
  }`;

function panoramaStroke(samples, offset, color, reference) {
  const visibility = createWaterVisibilityTexture(reference);
  const rays = samples.map(([x,y,nx,ny]) => panoramaWaterRay(reference, x + nx * offset, y + ny * offset));
  const positions = [], tangents = [], sides = [], clear = [], indices = [];
  for (let i = 0; i <= rays.length; i++) {
    const j = i % rays.length, p = rays[j];
    const tangent = rays[(j + 1) % rays.length].clone().sub(rays[(j + rays.length - 1) % rays.length]).normalize();
    for (const side of [-1, 1]) {
      positions.push(p.x, p.y, p.z);
      tangents.push(tangent.x, tangent.y, tangent.z);
      sides.push(side);
      clear.push(THREE.MathUtils.radToDeg(Math.asin(p.y)) - minWaterElevation(visibility, Math.atan2(p.x, -p.z)));
    }
    if (i < rays.length) {
      const k = 2 * i;
      indices.push(k, k + 1, k + 3, k, k + 3, k + 2);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("lineTangent", new THREE.Float32BufferAttribute(tangents, 3));
  geometry.setAttribute("side", new THREE.Float32BufferAttribute(sides, 1));
  geometry.setAttribute("visibilityMargin", new THREE.Float32BufferAttribute(clear, 1));
  geometry.setIndex(indices);

  const material = new THREE.ShaderMaterial({
    uniforms: {
      viewport: {value: new THREE.Vector2(1,1)},
      waterVisibility: {value:visibility},
      opacity: {value: 1},
      tint: {value: new THREE.Color(color)},
      casing: {value: new THREE.Color("#203130")}
    },
    vertexShader: `
      attribute vec3 lineTangent;
      attribute float side;
      uniform vec2 viewport;
      varying float vSide;
      varying vec3 vOpticalRay;
      void main() {
        vec4 p = projectionMatrix * modelViewMatrix * vec4(position * .97, 1.);
        vec4 delta = projectionMatrix * modelViewMatrix * vec4(lineTangent, 0.);
        vec2 d = (delta.xy * p.w - p.xy * delta.w) * viewport;
        vec2 n = vec2(-d.y, d.x) / max(length(d), .000001);
        // Width in CSS pixels, for both desktop and high-density displays.
        p.xy += n * side * 2.7 * 2. / viewport * p.w;
        gl_Position = p;
        vSide = side;
        // Reconstruct this widened edge's world ray, so even the outer
        // anti-aliased pixels stop at the boat mask when zoomed out.
        vec3 cameraRay = vec3(p.x/projectionMatrix[0][0], p.y/projectionMatrix[1][1], -p.w);
        vOpticalRay = (vec4(cameraRay,0.) * viewMatrix).xyz;
      }`,
    fragmentShader: `
      ${waterVisibilityGLSL}
      uniform vec3 tint, casing;
      uniform float opacity;
      varying float vSide;
      varying vec3 vOpticalRay;
      void main() {
        if (!visibleWaterRay(vOpticalRay)) discard;
        float d = abs(vSide) * 2.7;
        float aa = max(fwidth(vSide) * 1.35, .18);
        float core = 1. - smoothstep(1.35-aa, 1.35+aa, d);
        float edge = 1. - smoothstep(2.05-aa, 2.05+aa, d);
        gl_FragColor = vec4(mix(casing, tint, core), edge * opacity);
        #include <colorspace_fragment>
      }`,
    extensions: {derivatives:true},
    side: THREE.DoubleSide, transparent:true, toneMapped:false, depthWrite:false, depthTest:false,
    forceSinglePass:true
  });
  material.addEventListener("dispose", () => visibility.dispose());
  const mesh = new THREE.Mesh(geometry, material);
  mesh.renderOrder = 5;
  mesh.frustumCulled = false;
  mesh.onBeforeRender = renderer => renderer.getSize(material.uniforms.viewport.value);
  return mesh;
}

export function createPanoramaGuides(manifest, samples, offsets, colors) {
  const group = new THREE.Group();
  group.name = "Panorama water-plane warning lines";
  const reference = manifest.clip?.waterReference;
  if (!reference) return group;
  for (const [i, offset] of offsets.entries()) {
    group.add(panoramaStroke(samples, offset, colors[i], reference));
  }
  return group;
}
