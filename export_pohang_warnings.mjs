// Render the current web player's water-plane rings onto the original 360°×90° clip.
// Node's standard library and the locally vendored Three.js are sufficient.
import {readFile, writeFile, mkdtemp, rm, rename, mkdir} from "node:fs/promises";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import path from "node:path";
import {offsetSamples} from "./viewer/scene.js";
import {createPanoramaGuides, minWaterElevation} from "./viewer/panorama-guides.js";

const root = path.dirname(fileURLToPath(import.meta.url));
const manifestFile = path.join(root,"viewer/assets/pohang/manifest.json");
const source = path.join(root,"results/pohang/pohang-panorama.mp4");
const output = path.join(root,"results/pohang/浦项运河全景警示线.mp4");
const clamp = (v,lo,hi) => Math.min(hi,Math.max(lo,v));
function smoothstep(lo,hi,v) {
  const t=clamp((v-lo)/(hi-lo),0,1);
  return t*t*(3-2*t);
}
function run(program,args) {
  const p=spawnSync(program,args,{cwd:root,stdio:"inherit"});
  if(p.error)throw p.error;
  if(p.status!==0)throw Error(program+" exited with "+p.status);
}
function strokeOverlay(clip, group) {
  const [, , width, height]=clip.panorama, [lo,hi]=clip.panoramaElevationDeg;
  const rgba=Buffer.alloc(width*height*4);
  const score=new Float32Array(width*height);
  const strokeScale=height/580;
  // Clip each pixel, including the casing. A centerline-only check could
  // leave a colored fringe on the canopy at a steep left or right edge.
  const floorMap=group.children[0].material.uniforms.waterVisibility.value;
  const lowest=Array.from({length:width}, (_,x)=>{
    const yaw=((x+.5)/width-.5)*2*Math.PI;
    return height*(hi-minWaterElevation(floorMap,yaw))/(hi-lo)-.5;
  });
  for(const mesh of group.children) {
    const {position}=mesh.geometry.attributes;
    const color=mesh.material.uniforms.tint.value, casing=mesh.material.uniforms.casing.value;
    const colors=Array.from({length:256},(_,i)=>{
      const c=casing.clone().lerp(color,i/255).convertLinearToSRGB();
      return [c.r,c.g,c.b].map(v=>Math.round(255*v));
    });
    const samples=[];
    for(let j=0;j<position.count;j+=2){
      const rayX=position.getX(j), rayY=position.getY(j), rayZ=position.getZ(j);
      samples.push({
        x:width*(.5+Math.atan2(rayX,-rayZ)/(2*Math.PI))-.5,
        y:height*(hi-Math.asin(rayY)*180/Math.PI)/(hi-lo)-.5
      });
    }
    for(let j=0;j+1<samples.length;j++) {
      const a=samples[j], b=samples[j+1];
      // Each segment takes the short way across the longitude seam.
      const dx=b.x-a.x-width*Math.round((b.x-a.x)/width),dy=b.y-a.y;
      const len2=dx*dx+dy*dy;
      if(len2<1e-10)continue;
      const reach=2.05*strokeScale+.65;
      const xmin=Math.floor(Math.min(a.x,a.x+dx)-reach), xmax=Math.ceil(Math.max(a.x,a.x+dx)+reach);
      const ymin=Math.max(0,Math.floor(Math.min(a.y,b.y)-reach));
      const ymax=Math.min(height-1,Math.ceil(Math.max(a.y,b.y)+reach));
      for(let y=ymin;y<=ymax;y++)for(let x=xmin;x<=xmax;x++){
        const column=((x%width)+width)%width;
        if (y>lowest[column] || hi-(y+.5)*(hi-lo)/height>=0) continue;
        const t=clamp(((x-a.x)*dx+(y-a.y)*dy)/len2,0,1);
        const d=Math.hypot(x-a.x-t*dx,y-a.y-t*dy);
        if(d>reach)continue;
        const core=1-smoothstep(1.35*strokeScale-.55,1.35*strokeScale+.55,d);
        const edge=1-smoothstep(2.05*strokeScale-.55,2.05*strokeScale+.55,d);
        const opacity=edge;
        const ix=y*width+column;
        const strength=opacity*(1+.15*core);
        if(strength<=score[ix])continue;
        score[ix]=strength;
        const offset=4*ix, rgb=colors[Math.round(core*255)];
        for(let c=0;c<3;c++)rgba[offset+c]=rgb[c];
        rgba[offset+3]=Math.round(255*opacity);
      }
    }
  }
  const header=`P7\nWIDTH ${width}\nHEIGHT ${height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n`;
  return Buffer.concat([Buffer.from(header),rgba]);
}

const manifest=JSON.parse(await readFile(manifestFile));
const {clip}=manifest;
if(!clip.waterReference || !clip.panorama)throw Error("The panorama and its water reference are required.");
const group=createPanoramaGuides(manifest,offsetSamples(manifest.hull_xy),[1,2,3],["#ff6961","#ffd258","#84e3a0"]);
await mkdir(path.dirname(output),{recursive:true});
const scratch=await mkdtemp(path.join(path.dirname(output),".pohang-warning-"));
try {
  const overlay=path.join(scratch,"water-guides.pam");
  const video=path.join(scratch,"warning.mp4");
  await writeFile(overlay,strokeOverlay(clip,group));
  run("ffmpeg",["-v","error","-y","-i",source,"-i",overlay,
    "-filter_complex","[0:v][1:v]overlay=eof_action=repeat","-an",
    "-map_metadata","0","-metadata","comment=Pohang Canal Dataset, Dongha Chung et al., CC BY-NC 4.0. Calibrated ship-relative schematic warning lines added.",
    "-c:v","libx264","-threads","6","-preset","fast","-crf","17","-bf","0","-g","15",
    "-fps_mode","passthrough","-enc_time_base","1:1000000","-video_track_timescale","1000000","-pix_fmt","yuv420p",video]);
  run("python",["-c",
    'import json, sys; from vessel_surround.video_clock import restore_capture_timing; clip=json.load(open(sys.argv[2]))["clip"]; restore_capture_timing(sys.argv[1],clip["timestamps"],clip["fps"])',
    video,manifestFile]);
  await rename(video,output);
  console.log(output);
} finally {
  await rm(scratch,{recursive:true,force:true});
}
