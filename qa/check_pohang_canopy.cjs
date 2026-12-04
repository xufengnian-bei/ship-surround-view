// Pixel-space hold-out regions traced on unmarked 737 x 508 browser views of
// the recording. Coordinates are independent of the renderer and its rig masks.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {PNG} = require('pngjs');

const regions = {
  front: {
    occluded: [
      [[32,501],[63,462],[100,426],[151,377],[204,326],[246,289],[276,267],[290,247],[326,237],[385,235],[422,244],[436,254],[441,268],[457,270],[491,299],[540,349],[583,392],[638,451],[688,502]]
    ],
    water: [
      [[7,275],[234,275],[205,304],[132,369],[66,432],[7,474]],
      [[474,250],[729,249],[729,465],[682,489],[630,427],[559,347]]
    ]
  },
  back: {
    occluded: [[[218,504],[315,443],[373,403],[392,384],[420,399],[460,433],[507,488],[515,504]]],
    water: [[[10,246],[723,246],[722,414],[542,473],[462,392],[405,359],[352,360],[277,417],[188,478],[11,457]]]
  },
  left: {
    occluded: [
      [[262,188],[402,190],[471,363],[381,353],[307,354],[269,363],[247,332]],
      [[508,355],[633,349],[730,349],[730,503],[572,440],[486,385],[490,367]],
      [[196,502],[280,381],[310,364],[392,364],[454,375],[642,495],[647,503]]
    ],
    water: [
      [[8,211],[193,213],[200,303],[230,364],[155,462],[9,449]],
      [[455,205],[729,215],[729,326],[486,335]]
    ]
  },
  right: {
    occluded: [
      [[271,357],[330,201],[416,200],[430,350],[395,355],[312,357],[280,364]],
      [[9,371],[149,370],[216,355],[221,357],[210,382],[147,418],[12,474]],
      [[95,501],[204,417],[258,380],[302,368],[420,367],[512,501]]
    ],
    water: [
      [[9,216],[301,221],[265,326],[211,340],[148,353],[9,349]],
      [[491,216],[729,212],[729,456],[533,462],[478,368]]
    ]
  }
};
function inside(x,y,polygon) {
  let hit=false;
  for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){
    const [u,v]=polygon[i], [s,t]=polygon[j];
    if ((v>y)!==(t>y) && x < u + (s-u)*(y-v)/(t-v)) hit=!hit;
  }
  return hit;
}
function buildMask(width,height,polygons) {
  const map=new Uint8Array(width*height);
  for(const p of polygons){
    const fromX=Math.min(...p.map(t=>t[0])), toX=Math.max(...p.map(t=>t[0]));
    const fromY=Math.min(...p.map(t=>t[1])), toY=Math.max(...p.map(t=>t[1]));
    for(let y=fromY;y<toY;y++)for(let x=fromX;x<toX;x++)if(inside(x+.5,y+.5,p))map[y*width+x]=1;
  }
  return map;
}
const cache=new Map();
function inspectUnmarked(onBuffer,offBuffer,dir) {
  const on=PNG.sync.read(onBuffer), off=PNG.sync.read(offBuffer);
  assert.ok(Math.abs(on.width-737)<=1 && Math.abs(on.height-508)<=1);
  assert.equal(on.width,off.width);assert.equal(on.height,off.height);
  const key=[dir,on.width,on.height].join(':');
  if(!cache.has(key)) {
    cache.set(key, {occluded:buildMask(on.width,on.height,regions[dir].occluded), water:buildMask(on.width,on.height,regions[dir].water)});
  }
  const {occluded,water}=cache.get(key);
  const hullColors={red:0,yellow:0,green:0}, waterColors={red:0,yellow:0,green:0};
  let hullChanged=0, waterChanged=0;
  for(let px=0;px<occluded.length;px++) {
    const i=px*4, r=on.data[i],g=on.data[i+1],b=on.data[i+2];
    const d=Math.max(Math.abs(r-off.data[i]),Math.abs(g-off.data[i+1]),Math.abs(b-off.data[i+2]));
    if(d===0)continue; // Count even a one-level channel change, including neutral stroke edging.
    if(occluded[px])hullChanged++;
    if(water[px])waterChanged++;
    const top=Math.max(r,g,b),chroma=top-Math.min(r,g,b);
    if(top<75 || chroma<24 || d<18)continue;
    const hue=((top===r?(g-b)/chroma:top===g?2+(b-r)/chroma:4+(r-g)/chroma)*60+360)%360;
    const tint=hue<23||hue>342?'red':hue>30&&hue<75?'yellow':hue>83&&hue<172?'green':null;
    if(!tint)continue;
    if(occluded[px])hullColors[tint]++;
    if(water[px])waterColors[tint]++;
  }
  return {occluded_region_pixels:occluded.reduce((a,b)=>a+b,0),changed_on_occluded:hullChanged,
    colors_on_occluded:hullColors,changed_on_visible_water:waterChanged,colors_on_visible_water:waterColors};
}
async function checkCanopy({page,canvas,seek,select,settle,out,clip}) {
  const presets=['1,2,3','3,6,9'];
  const evidence={viewport:[737,508],source:'hand-traced interior of canopy, equipment, unobserved foreground and confidently visible water on unmarked images',regions,frames:{}};
  const size=await page.addStyleTag({content:'#stage{width:737px;height:508px;max-width:737px}'});
  const guides=page.locator('#guide-switch');
  const indices=[0,Math.floor(clip.frameCount/2),clip.frameIds.indexOf('006084'),clip.frameCount-1];
  assert.ok(indices.every(i=>i>=0),'screenshot-matched source frame must be present');
  try {
    await select('panorama');
    for(const idx of indices){
      await seek(idx);
      const frame={};evidence.frames[clip.frameIds[idx]]=frame;
      for(const dir of Object.keys(regions)) {
        await page.locator('#presets [data-dir="'+dir+'"]').click();await settle(page);
        assert.equal(await guides.getAttribute('aria-checked'),'true');
        await guides.click();const off=await canvas();await guides.click();
        frame[dir]={};
        for(const preset of presets) {
          await page.selectOption('#offsets',preset);
          frame[dir][preset]=inspectUnmarked(await canvas(),off,dir);
        }
      }
    }
  } finally {
    await page.selectOption('#offsets','1,2,3');
    await size.evaluate(node=>node.remove());await settle(page);
  }
  const tallies=Object.fromEntries(presets.map(p=>[p,{red:0,yellow:0,green:0}]));
  for(const [id,views] of Object.entries(evidence.frames)){
    for(const [dir,levels] of Object.entries(views)){
      for(const [preset,m] of Object.entries(levels)){
        const label=id+' '+dir+' '+preset;
        assert.equal(m.changed_on_occluded,0,label+' changed covered pixels '+JSON.stringify(m));
        assert.ok(m.changed_on_visible_water>40,label+' guide should still reach water '+JSON.stringify(m));
        for(const c of Object.keys(tallies[preset]))tallies[preset][c]+=m.colors_on_visible_water[c];
      }
    }
    assert.ok(views.front['1,2,3'].colors_on_visible_water.green>25,'outer green on water at the bow '+id);
    for(const [c,count] of Object.entries(views.front['3,6,9'].colors_on_visible_water)){
      assert.ok(count>25,'wide '+c+' on water at the bow '+id+' count '+count);
    }
  }
  // The 1 m contour can be entirely occluded with this high aft camera.
  assert.ok(tallies['1,2,3'].yellow>40 && tallies['1,2,3'].green>40);
  evidence.total_visible_water_colors=tallies;
  await fs.mkdir(path.join(out,'qa'),{recursive:true});
  await fs.writeFile(path.join(out,'qa','visible-water-check.json'),JSON.stringify(evidence,null,2)+'\n');
  return tallies;
}
module.exports={inspectUnmarked,checkCanopy};
