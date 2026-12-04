import * as THREE from "./vendor/three.module.js";
import {createWaterVisibilityTexture, waterVisibilityGLSL} from "./panorama-guides.js";

const {clamp, degToRad, lerp, smoothstep} = THREE.MathUtils;

// Reproject the same decoded video throughout the approach. At the globe end
// the lens is stereographic and faces down; at the horizon end it is rectilinear.
const fragment = `
  uniform sampler2D atlas;
  uniform samplerCube vessel;
  uniform vec4 panoRect, planeRect;
  uniform vec3 eye, rig, normal;
  uniform float span, aspect, perspective, yaw, pitch, lens, surfaceWeight, boatWeight;
  uniform vec2 latitudes, hull[HULL_VERTEX_COUNT];
  uniform vec3 lineOffsets, lineColors[3], lineBorder;
  uniform bool showGuides;
  uniform float pixelRatio;
  ${waterVisibilityGLSL}
  varying vec2 screenXY;
  const float PI = 3.14159265359;
  vec3 source(vec2 uv, vec4 rect) {
    vec3 rgb = texture2D(atlas, rect.xy + clamp(uv, 0., 1.) * rect.zw).rgb;
    return mix(pow((rgb+.055)/1.055,vec3(2.4)),rgb/12.92,lessThanEqual(rgb,vec3(.04045)));
  }
  vec3 panorama(vec3 direction) {
    float longitude = atan(direction.x, -direction.z);
    float elevation = asin(clamp(direction.y, -1., 1.));
    // The five horizontal cameras record +45 degrees. Compress the outer sky
    // smoothly into the recorded upper band for the widest globe orientations.
    float knee = latitudes.y - .07;
    if (elevation > knee) elevation = latitudes.y - .07*exp(-(elevation-knee)/.07);
    vec2 uv = vec2(fract(longitude/(2.*PI)+.5), (elevation-latitudes.x)/(latitudes.y-latitudes.x));
    return source(uv, panoRect);
  }
  // Minimum horizontal distance to the published convex hull gives the
  // same round-corner offsets as the top view. Evaluate after inverse
  // projection so that lens blending never displaces a line onto the ship.
  float hullDistance(vec2 xy) {
    float distance2 = 1.e6;
    bool inside = true;
    vec2 a = hull[HULL_VERTEX_COUNT-1];
    for (int i=0; i<HULL_VERTEX_COUNT; i++) {
      vec2 b = hull[i], edge = b-a, v = xy-a;
      inside = inside && edge.x*v.y-edge.y*v.x >= 0.;
      vec2 nearest = v-edge*clamp(dot(v,edge)/dot(edge,edge),0.,1.);
      distance2 = min(distance2,dot(nearest,nearest));
      a = b;
    }
    return inside ? -sqrt(distance2) : sqrt(distance2);
  }
  vec3 waterLines(vec3 background, vec2 xy, float visibility) {
    float d = hullDistance(xy);
    float scale = clamp(length(vec2(dFdx(d),dFdy(d))) * pixelRatio, .001, .16);
    vec3 result = background;
    for (int i=0; i<3; i++) {
      float errorPx = abs(d-lineOffsets[i])/scale;
      float edge = 1.-smoothstep(1.55,2.55,errorPx);
      float ink = 1.-smoothstep(.85,1.85,errorPx);
      result = mix(result,mix(lineBorder,lineColors[i],ink),edge * visibility);
    }
    return result;
  }
  void main() {
    vec2 screen = screenXY * vec2(aspect, 1.);
    // The nearby bridge rises on the stern edge. Leave room for its railings.
    screen.y -= .15 * (1. - perspective);
    float r = length(screen);
    float planetAngle = 2.*atan(r*1.52/min(aspect,1.));
    float theta = mix(planetAngle, atan(r*lens), perspective);
    vec2 radial = screen / max(r,.00001) * sin(theta);
    float cy = cos(yaw), sy=sin(yaw), cp=cos(pitch), sp=sin(pitch);
    vec3 right = vec3(cy,0.,sy);
    vec3 front = vec3(sy*cp,sp,-cy*cp);
    vec3 up = vec3(-sy*sp,cp,cy*sp);
    vec3 ray = normalize(right*radial.x + up*radial.y + front*cos(theta));
    vec3 rgb = panorama(ray);
    vec4 model = vec4(0.);
    if (boatWeight > .0001) model = textureCube(vessel, ray);
    float denominator = dot(normal, ray);
    if (denominator < -.001) {
      vec3 hit = eye - ray*(dot(normal,eye)/denominator);
      vec3 optical = normalize(hit-rig);
      float elevation = asin(clamp(optical.y,-1.,1.));
      vec2 xy = vec2(hit.x, -hit.z);
      float table = 1.-smoothstep(span*.43, span*.49, length(xy));
      float belowBand = 1.-smoothstep(latitudes.x,latitudes.x+.028,elevation);
      // An obstructed optical sightline can extend beyond the finite chart.
      // Sample its softened edge along the same bearing, without stretching
      // an image of the real canopy over distant parts of the virtual water.
      float squareRadius = max(abs(xy.x),abs(xy.y));
      vec3 plane = source(.5 + xy/max(span,2.*squareRadius), planeRect);
      // The estimated fill and the optical foreground occupy the same screen
      // pixels during the approach. On a masked ray, first fade its chart
      // annotation, then reveal the real photographed equipment. Their
      // opacities have disjoint support even while the lens is moving.
      float elevationDeg = degrees(elevation);
      float obscuredDepth = waterFloorDeg(optical) - elevationDeg;
      bool observed = obscuredDepth <= 0. && elevationDeg < 0.;
      float chart = table*surfaceWeight;
      float planeMix = observed ? chart : smoothstep(0., .5, chart);
      float obscured = smoothstep(0., 1., obscuredDepth);
      planeMix = max(planeMix, obscured*smoothstep(0.,.5,surfaceWeight));
      planeMix = max(planeMix, table*belowBand);
      rgb = mix(panorama(optical),plane,planeMix);
      if (showGuides && model.a < .005 && abs(xy.x)<span*.49 && abs(xy.y)<span*.49) {
        float visibility = observed ? 1. : smoothstep(.5, 1., chart);
        rgb = waterLines(rgb,xy,visibility);
      }
    }
    if (boatWeight > .0001) {
      // Cube samples contain premultiplied radiance at the vessel silhouette.
      rgb = rgb*(1.-model.a*boatWeight) + model.rgb*boatWeight;
    }
    gl_FragColor = vec4(rgb,1.);
    #include <colorspace_fragment>
  }`;

function atlasRect(rect, size) {
  const [x,y,w,h] = rect;
  return new THREE.Vector4((x+.5)/size[0], 1-(y+h-.5)/size[1], (w-1)/size[0], (h-1)/size[1]);
}

// The stationary fabric roof is visible on camera 0 throughout this mast-high
// run. Its four inner fabric corners, measured in that upright 384 × 462 tile,
// give a projective texture for the schematic canopy during the virtual flight.
function applyRecordedCanopy(ship, clip, texture) {
  if (!clip.id.startsWith("pohang00") || clip.frameIds?.some(id => +id < 6000 || +id > 6149)) return null;
  const camera = clip.cameras.find(cam => cam.id === "camera0");
  const mesh = ship.getObjectByName("canopy");
  if (!camera || !mesh) return null;
  mesh.geometry.computeBoundingBox();
  const {min,max} = mesh.geometry.boundingBox;
  const material = new THREE.ShaderMaterial({
    uniforms:{
      video:{value:texture}, rect:{value:atlasRect(camera.rect,clip.size)},
      bounds:{value:new THREE.Vector4(min.x,min.z,max.x-min.x,max.z-min.z)}
    },
    vertexShader:`varying vec2 roof;
      uniform vec4 bounds;
      void main(){roof=(position.xz-bounds.xy)/bounds.zw; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec2 roof;
      uniform sampler2D video; uniform vec4 rect;
      void main() {
        vec2 point=clamp(roof,0.,1.);
        float farWidth=64., nearWidth=316.;
        float row=point.y/(nearWidth/farWidth + (1.-nearWidth/farWidth)*point.y);
        float x=mix(mix(168.,232.,point.x),mix(31.,347.,point.x),row)/384.;
        float y=1.-mix(266.,381.,row)/462.;
        vec3 rgb=texture2D(video,rect.xy+vec2(x,y)*rect.zw).rgb;
        rgb=mix(pow((rgb+.055)/1.055,vec3(2.4)),rgb/12.92,lessThanEqual(rgb,vec3(.04045)));
        gl_FragColor=vec4(rgb,1.);
        #include <colorspace_fragment>
      }`,
    toneMapped:false
  });
  mesh.material = material;
  for(const name of ["canopyStitch","canopyInk"]) {
    const prior=ship.getObjectByName(name);
    if (prior) prior.visible=false;
  }
  return material;
}

export function createIntegratedView(renderer, data, texture, ship, lights, colors) {
  const spec = data.clip, ref = spec.waterReference;
  if (!ref) throw new Error("这份旧版投影清单缺少水面和相机位置。请运行 python export_pohang.py 更新清单，再打开动态环视。");
  const [cf, cp] = data.center_xy, [rf,rs,rd] = ref.opticalCenterFRD;
  const [gx,gy,gz] = ref.downNormalFRD;
  const downAtCenter = ref.waterDownAtOriginM - (gx*cf - gy*cp)/gz;
  const rig = new THREE.Vector3(rs+cp,downAtCenter-rd,cf-rf);
  const normal = new THREE.Vector3(-gy,gz,gx).normalize();
  const highEye = new THREE.Vector3(0,5.4,0);
  const target = new THREE.WebGLCubeRenderTarget(512,{
    minFilter:THREE.LinearFilter, magFilter:THREE.LinearFilter,
    generateMipmaps:false, colorSpace:THREE.LinearSRGBColorSpace,
  });
  const cubeCamera = new THREE.CubeCamera(.055,40,target);
  const vesselScene = new THREE.Scene();
  lights.forEach(light => vesselScene.add(light.clone()));
  const ground = new THREE.Group();
  ground.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),normal);
  const vessel = ship.clone(true);
  const canopyMaterial = applyRecordedCanopy(vessel,spec,texture);
  ground.add(vessel);
  vesselScene.add(ground);
  const visibility = createWaterVisibilityTexture(ref);
  const hull = data.hull_xy.map(([forward, port]) => new THREE.Vector2(cp-port, forward-cf));
  const uniforms = {
    waterVisibility:{value:visibility}, hull:{value:hull}, lineOffsets:{value:new THREE.Vector3()},
    lineColors:{value:colors.map(color=>new THREE.Color(color))}, lineBorder:{value:new THREE.Color("#203130")},
    showGuides:{value:true}, pixelRatio:{value:renderer.getPixelRatio()},
    atlas:{value:texture}, vessel:{value:target.texture},
    panoRect:{value:atlasRect(spec.panorama,spec.size)}, planeRect:{value:atlasRect(spec.plane,spec.size)},
    latitudes:{value:new THREE.Vector2(...spec.panoramaElevationDeg.map(degToRad))},
    span:{value:data.spanM}, rig:{value:rig}, normal:{value:normal}, eye:{value:new THREE.Vector3()},
    aspect:{value:1}, perspective:{value:0}, yaw:{value:0}, pitch:{value:0}, lens:{value:1},
    surfaceWeight:{value:1}, boatWeight:{value:1}
  };
  const scene = new THREE.Scene();
  const camera = new THREE.Camera();
  const geometry = new THREE.PlaneGeometry(2,2);
  const material = new THREE.ShaderMaterial({uniforms,defines:{HULL_VERTEX_COUNT:hull.length},depthWrite:false,depthTest:false,toneMapped:false,
    vertexShader:`varying vec2 screenXY;
      void main(){screenXY=position.xy;gl_Position=vec4(position.xy,0.,1.);}`,
    fragmentShader:fragment
  });
  const screen = new THREE.Mesh(geometry,material);
  screen.frustumCulled=false;
  scene.add(screen);
  const eye = uniforms.eye.value, lastEye = new THREE.Vector3(Infinity,Infinity,Infinity);
  let roofFrame = -1;
  return {
    setOffsets(offsets) { uniforms.lineOffsets.value.fromArray(offsets); },
    render(progress,yaw,zoom,aspect,guides) {
      const p = clamp(progress,0,1);
      const travel = smoothstep(p,0,.83);
      eye.lerpVectors(highEye,rig,travel);
      // Keep the virtual eye above the canopy while it banks from nadir.
      // Settle onto the real mast before handing over to the optical view.
      eye.y += 1.45 * Math.sin(travel*Math.PI);
      eye.z += 1.35 * Math.sin(travel*Math.PI);
      const aft = (1-Math.cos(yaw))*.5;
      const lateral = Math.sin(yaw)**2;
      const vfov = degToRad(lerp(70,74,aft) + 2*lateral);
      const tilt = degToRad(lerp(-14,-28,aft) - 7*lateral);
      const pitch = lerp(-Math.PI/2,tilt,smoothstep(p,.03,1));
      const lens = Math.tan(vfov/2)/zoom;
      // The last part of the motion settles into the rectilinear mast view.
      uniforms.perspective.value = smoothstep(p,.015,.73);
      uniforms.pitch.value = pitch; uniforms.lens.value = lens;
      uniforms.yaw.value = yaw; uniforms.aspect.value = aspect;
      const handoff = smoothstep(p,.66,.83);
      uniforms.boatWeight.value = 1.-handoff;
      uniforms.surfaceWeight.value = 1.-smoothstep(p,.55,.83);
      uniforms.showGuides.value = guides;
      if (uniforms.boatWeight.value > 0 && (!lastEye.equals(eye) || (canopyMaterial && roofFrame!==texture.image.currentTime))) {
        cubeCamera.position.copy(eye);
        cubeCamera.update(renderer,vesselScene);
        lastEye.copy(eye);roofFrame=texture.image.currentTime;
      }
      renderer.render(scene,camera);
    },
    dispose() {
      target.dispose();geometry.dispose();material.dispose();visibility.dispose();canopyMaterial?.dispose();
      ground.clear();vesselScene.clear();
    }
  };
}
