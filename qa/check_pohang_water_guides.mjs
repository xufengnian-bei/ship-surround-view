// Validate the actual spherical guide vertices independently of the screen-space render.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {offsetSamples} from "../viewer/scene.js";
import {createPanoramaGuides} from "../viewer/panorama-guides.js";

const manifest = JSON.parse(await fs.readFile(new URL("../viewer/assets/pohang/manifest.json", import.meta.url)));
const reference = manifest.clip.waterReference;
const [xf, ys, zd] = reference.opticalCenterFRD, [a,b,c] = reference.downNormalFRD;
const hull = manifest.hull_xy, samples = offsetSamples(hull);
const colors = ["#ff6961", "#ffd258", "#84e3a0"];
const result = {frame_sequence:manifest.clip.id, max_offset_error_m:0, checked_vertices:0, centerline:[]};
for (const distances of [[.5,1,1.5], [1,2,3], [1.5,2.5,3.5], [3,6,9]]) {
  const group = createPanoramaGuides(manifest, samples, distances, colors);
  assert.equal(group.children.length, 3);
  for (const [i,mesh] of group.children.entries()) {
    const data = mesh.geometry.attributes, vertices = data.position;
    const cardinal = new Map();
    for (let j=0; j<vertices.count-2; j+=2) {
      // Invert the chart ray onto the exported water plane and measure the
      // shortest distance to the original polygon's finite straight edges.
      const ray = [-vertices.getZ(j), vertices.getX(j), -vertices.getY(j)];
      const k = (c*reference.waterDownAtOriginM-a*xf-b*ys-c*zd)/(a*ray[0]+b*ray[1]+c*ray[2]);
      assert.ok(k>0);
      const f=xf+k*ray[0], p=-(ys+k*ray[1]);
      const d = Math.min(...hull.map(([x1,y1],h) => {
        const [x2,y2] = hull[(h+1) % hull.length], dx=x2-x1,dy=y2-y1;
        const t = Math.min(1,Math.max(0,((f-x1)*dx+(p-y1)*dy)/(dx*dx+dy*dy)));
        return Math.hypot(f-x1-t*dx,p-y1-t*dy);
      }));
      result.max_offset_error_m = Math.max(result.max_offset_error_m, Math.abs(d-distances[i]));
      result.checked_vertices++;
      if (distances[0] !== 1) continue;
      const yaw=(Math.atan2(ray[1],ray[0])*180/Math.PI+360)%360;
      for (const [name,target] of Object.entries({bow:0,starboard:90,stern:180,port:270})) {
        const angleError = Math.abs((yaw-target+540)%360-180);
        if (angleError >= (cardinal.get(name)?.angleError ?? Infinity)) continue;
        cardinal.set(name,{angleError,elevation_deg:+(-Math.asin(ray[2])*180/Math.PI).toFixed(2),
          visible_in_source:data.visibilityMargin.getX(j)>0});
      }
    }
    if(cardinal.size) {
      const directions=Object.fromEntries([...cardinal].map(([name,{elevation_deg,visible_in_source}])=>
        [name,{elevation_deg,visible_in_source}]));
      result.centerline.push({offset_m:distances[i],directions});
    }
  }
}
assert.ok(result.max_offset_error_m<.00001);
assert.ok(result.centerline.every(line=>line.directions.bow.elevation_deg<0 && !line.directions.bow.visible_in_source));
assert.equal(result.centerline[0].directions.stern.visible_in_source,false);
assert.equal(result.centerline[2].directions.stern.visible_in_source,true);
await fs.writeFile(new URL("../results/pohang/qa/panorama-guide-check.json",import.meta.url),
  JSON.stringify(result,null,2)+"\n");
console.log(`Verified ${result.checked_vertices} view rays; maximum model-space error ${result.max_offset_error_m.toExponential(2)} m`);
