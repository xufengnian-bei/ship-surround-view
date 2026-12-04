// Browser regression for the projection morph and scene-anchored warning lines.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { PNG } = require('pngjs');

function compareView(a, b) {
  const first = PNG.sync.read(a), second = PNG.sync.read(b);
  assert.equal(first.width, second.width); assert.equal(first.height, second.height);
  // The mode badge, compass and zoom buttons overlay the WebGL surface at its edges.
  let sum = 0, count = 0, changed = 0;
  for (let y = Math.floor(first.height*.12); y < first.height*.88; y += 2) {
    for (let x = 4; x < first.width-4; x += 2) {
      const k = 4*(y*first.width+x);
      const d = [0,1,2].map(i=>Math.abs(first.data[k+i]-second.data[k+i]));
      sum += (d[0]+d[1]+d[2])/3;
      changed += Number(Math.max(...d)>7);
      count++;
    }
  }
  return {mean_channel_error: +(sum/count).toFixed(3), changed_fraction: +(changed/count).toFixed(4)};
}

function warningPixels(withLines, withoutLines) {
  const on = PNG.sync.read(withLines), off = PNG.sync.read(withoutLines);
  assert.equal(on.width,off.width); assert.equal(on.height,off.height);
  const counts = {red:0,yellow:0,green:0};
  const pixels = new Set();
  const ySum = {red:0,yellow:0,green:0};
  for (let k = 0; k < on.data.length; k += 4) {
    const r = on.data[k], g = on.data[k+1], b = on.data[k+2];
    if (Math.max(Math.abs(r-off.data[k]),Math.abs(g-off.data[k+1]),Math.abs(b-off.data[k+2]))<18) continue;
    const max = Math.max(r,g,b), d = max-Math.min(r,g,b);
    if (max<75 || d<24) continue;
    const h = ((max===r ? (g-b)/d : max===g ? 2+(b-r)/d : 4+(r-g)/d)*60+360)%360;
    const color = h<23 || h>342 ? 'red' : h>30 && h<75 ? 'yellow' : h>83 && h<172 ? 'green' : '';
    if (color) { counts[color]++; pixels.add(k/4); ySum[color]+=Math.floor(k/(4*on.width)); }
  }
  const relativeY=Object.fromEntries(Object.keys(counts).map(c=>[c,+(ySum[c]/Math.max(1,counts[c])/on.height).toFixed(3)]));
  return {counts,pixels,relativeY};
}

// Two rectangles sit inside the hatched side lobes in the reported 39% view.
// Separate, hand-traced interior patches cover the model's roof and aft deck.
// The checks use the guide-off screenshot so line strokes cannot look like texture.
function inspectTransitionSurface(onBuffer, offBuffer) {
  const on = PNG.sync.read(onBuffer), off = PNG.sync.read(offBuffer);
  assert.equal(on.width,off.width); assert.equal(on.height,off.height);
  assert.ok(Math.abs(on.width-736)<=1 && Math.abs(on.height-510)<=1);
  const colors = warningPixels(onBuffer, offBuffer).counts;
  let hullArea=0, changedHull=0;
  for (const [left,top,right,bottom] of [[343,161,390,193],[336,208,400,264],[327,269,408,282],[338,294,396,325]]) {
    for (let y=top; y<bottom; y++) for (let x=left; x<right; x++) {
      const k=4*(on.width*y+x);
      hullArea++;
      if ([0,1,2].some(c=>on.data[k+c]!==off.data[k+c])) changedHull++;
    }
  }
  const luminance=(x,y)=>{
    const k=4*(off.width*y+x);
    return .2126*off.data[k]+.7152*off.data[k+1]+.0722*off.data[k+2];
  };
  const patchDetail=([left,top,right,bottom])=>{
    let sum=0, count=0;
    for(let y=top; y<bottom; y++) for(let x=left+1; x<right-1; x++) {
      sum+=Math.abs(luminance(x+1,y)-2*luminance(x,y)+luminance(x-1,y));
      count++;
    }
    return +(sum/count).toFixed(3);
  };
  return {guide_pixels:colors,hull_pixels:hullArea,changed_pixels_on_hull:changedHull,
    blind_patch_horizontal_second_difference:[[175,275,225,312],[466,276,537,297]].map(patchDetail),
    duplicate_canopy_patch_detail:patchDetail([342,88,395,103])};
}

async function saveFlightStrip(images, out) {
  const frames=images.map(img=>PNG.sync.read(img));
  const gap=8, height=frames[0].height;
  const strip=new PNG({width:frames.reduce((w,img)=>w+img.width,0)+gap*(frames.length-1),height});
  strip.data.fill(245);
  for(let i=3;i<strip.data.length;i+=4)strip.data[i]=255;
  let x=0;
  for(const frame of frames) {
    assert.equal(frame.height,height);
    PNG.bitblt(frame,strip,0,0,frame.width,height,x,0);
    x+=frame.width+gap;
  }
  await fs.writeFile(path.join(out,'综合视角推近对照.png'),PNG.sync.write(strip));
}

function maskOverlap(first, second) {
  let both = 0;
  for (const p of first) if (second.has(p)) both++;
  return both / (first.size+second.size-both);
}

async function checkFlight(ctx) {
  const {page, stage, seek, select, canvas, shot, settle, value, drag, out} = ctx;
  const integrated = page.getByRole('button',{name:'综合视角',exact:true});
  const mode = await integrated.getAttribute('data-view');
  assert.equal(await page.locator('.views button').first().getAttribute('data-view'), mode);
  assert.equal(await page.locator('#stage').getAttribute('data-view'),mode);
  const flight = page.locator('#flight-progress');
  assert.equal(await page.locator('#flight-toggle').count(),0,'camera must have no automatic push control');
  const guides = page.locator('#guide-switch'), v = page.locator('#atlas');
  const progress = async () => Number(await flight.inputValue());
  const set = async n => {
    await flight.evaluate((el,n)=>{el.value=String(n);el.dispatchEvent(new Event('input',{bubbles:true}));}, n);
    await settle(page);
    assert.equal(await progress(),n);
  };
  async function getWarnings() {
    assert.equal(await guides.getAttribute('aria-checked'),'true');
    const on = await canvas();
    await guides.click();
    const off = await canvas();
    await guides.click(); await settle(page);
    const result = warningPixels(on,off);
    return result;
  }
  const evidence = {mode, warnings:{}, transitions:{}};
  assert.equal(await progress(),0);
  assert.ok(await v.evaluate(el=>el.paused));
  await seek(45);
  const globe = await canvas();
  await shot('05-integrated');
  const globeGuides = await getWarnings();
  assert.ok(globeGuides.counts.green>22,'outer contour visible on water in globe');
  evidence.warnings.globe = globeGuides.counts;

  // Match the user-reported viewport and verify the specific red-ring/striping regression.
  const sampleSize=await page.addStyleTag({content:'#stage{width:736px!important;height:510px!important;max-width:736px!important}'});
  try {
    await seek(ctx.clip.frameIds.indexOf('006084')); await set(39);
    const on=await canvas(); await guides.click(); const off=await canvas(); await guides.click();
    const mid=inspectTransitionSurface(on,off);
    assert.ok(Object.values(mid.guide_pixels).every(n=>n>200),'each hull offset visible at 39%: '+JSON.stringify(mid));
    assert.equal(mid.changed_pixels_on_hull,0,'warning ink crossed the visible model');
    assert.ok(mid.blind_patch_horizontal_second_difference.every(v=>v<3.5),'visible hatch in the estimated area');
    assert.ok(mid.duplicate_canopy_patch_detail<3.5,'duplicate striped canopy ahead of the virtual boat');
    const legend=page.locator('#blind-legend');
    assert.ok(await legend.isVisible());
    await legend.locator('summary').click();
    assert.match(await legend.innerText(),/已观测[\s\S]*未观测/);
    assert.equal(await legend.locator('#coverage-mask').getAttribute('href'),ctx.clip.coverage.plane);
    await legend.locator('summary').click();
    evidence.warnings.integrated39=mid;
  } finally {
    await sampleSize.evaluate(el=>el.remove()); await seek(45); await set(0);
  }
  const samples = new Map([[0,globe]]);
  for (const stop of [25,36,50,75,95,99,100]) {
    await set(stop); samples.set(stop,await canvas());
    if(stop===36)await shot('06-transition');
  }
  const points = [...samples.keys()];
  for (let i=1;i<points.length;i++) {
    const a=points[i-1], b=points[i];
    evidence.transitions[a+'-'+b] = compareView(samples.get(a),samples.get(b));
  }
  assert.ok(compareView(samples.get(0),samples.get(50)).mean_channel_error>5);
  assert.ok(compareView(samples.get(50),samples.get(100)).mean_channel_error>5);
  assert.ok(evidence.transitions['99-100'].mean_channel_error<16,'large jump at end '+JSON.stringify(evidence.transitions));
  assert.equal(await value(),45);
  await select('panorama');
  const horizontal = await canvas();
  evidence.endpoint = compareView(samples.get(100),horizontal);
  assert.ok(evidence.endpoint.mean_channel_error<2,'integrated end and separately selected panorama must align: '+JSON.stringify(evidence.endpoint));

  await saveFlightStrip([globe,samples.get(36),horizontal],out);

  const masks = {};
  for(const dir of ['front','back','left','right']) {
    await page.locator('#presets [data-dir="'+dir+'"]').click(); await settle(page);
    const layer = await getWarnings();
    assert.ok(Object.values(layer.counts).some(n=>n>22),'water portions visible at '+dir);
    evidence.warnings[dir]={pixels:layer.counts,mean_y_from_top_fraction:layer.relativeY};
    masks[dir] = layer.pixels;
  }
  evidence.positionOverlapBowStarboard = +maskOverlap(masks.front,masks.right).toFixed(3);
  assert.ok(evidence.positionOverlapBowStarboard<.85,'guides stayed in fixed screen coordinates on rotation');
  await page.locator('#reset').click(); await settle(page);
  await page.locator('#presets [data-dir=front]').click();await settle(page);
  await shot('01-panorama');
  const defaults = await getWarnings();
  await page.selectOption('#offsets','0.5,1,1.5');
  const adjusted = await getWarnings();
  evidence.positionOverlapAfterOffsetChange = +maskOverlap(defaults.pixels,adjusted.pixels).toFixed(3);
  assert.ok(evidence.positionOverlapAfterOffsetChange<.85,'guide offsets should change projected positions');
  await page.selectOption('#offsets','1,2,3');

  await select(mode);
  await page.locator('#reset').click();await settle(page);
  assert.equal(await progress(),0);
  assert.ok(compareView(globe,await canvas()).mean_channel_error<2);
  await page.locator('#zoom-in').click();await settle(page);
  const buttonProgress=await progress();assert.ok(buttonProgress>0,'+ should move toward horizontal panorama');
  await page.locator('#zoom-out').click();await settle(page);
  assert.ok(await progress()<buttonProgress,'minus should return toward globe');
  await set(50);await flight.focus();await page.keyboard.press('ArrowRight');await settle(page);
  assert.equal(await progress(),51,'native keyboard slider step');
  await page.keyboard.press('Home');await settle(page);assert.equal(await progress(),0);
  await page.locator('#reset').click();await settle(page);
  await stage.hover();await page.mouse.wheel(0,-280);
  await page.waitForFunction(()=>+document.querySelector('#flight-progress').value>0);
  evidence.zoom_button_and_wheel=[buttonProgress,await progress()];
  await set(40);
  const beforeDrag=await canvas();await drag();
  assert.ok(compareView(beforeDrag,await canvas()).changed_fraction>.04,'manual yaw should move middle view');

  // Capture real source motion, while checking that no RAF ever moves the hand-set slider.
  await set(42);await seek(15);const before=await canvas();
  await page.locator('#play').click();
  const states=await page.evaluate(()=>new Promise((resolve,reject)=>{
    const percentages=new Set();const start=performance.now(), first=+document.querySelector('#timeline').value;
    const sample=()=>{
      percentages.add(+document.querySelector('#flight-progress').value);
      const now=+document.querySelector('#timeline').value;
      if(now>=first+75)resolve({sourceIndexStart:first,sourceIndexEnd:now,observedProgress:[...percentages]});
      else if(performance.now()-start>20000)reject(Error('source video stalled during hand-held camera test'));
      else requestAnimationFrame(sample);
    };sample();
  }));
  assert.deepEqual(states.observedProgress,[42]);
  await page.locator('#play').click();await settle(page);assert.equal(await progress(),42);
  const pausedIndex=await value();const after=await canvas();
  await page.waitForTimeout(300);assert.equal(await progress(),42);assert.equal(await value(),pausedIndex);
  assert.ok(compareView(before,after).changed_fraction>.025,'footage advances with fixed virtual camera');
  // A user can still move the lens while footage plays, then leave that exact position.
  await page.locator('#play').click();await set(61);
  await page.waitForFunction(i=>+document.querySelector('#timeline').value>i+3,pausedIndex);
  assert.equal(await progress(),61); await page.locator('#play').click();await settle(page);
  await seek(125);assert.equal(await progress(),61);
  await page.locator('#next').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value===126);
  assert.equal(await progress(),61);
  await page.locator('#prev').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value===125);
  assert.equal(await progress(),61);
  const heading=await page.locator('#needle').getAttribute('style');
  await select('top');await select(mode);assert.equal(await progress(),61,'return to hand-set camera');
  assert.equal(await page.locator('#needle').getAttribute('style'),heading);
  const preserved=await canvas();await select('panorama');await select(mode);
  assert.equal(await progress(),61);assert.equal(await page.locator('#needle').getAttribute('style'),heading);
  assert.ok(compareView(preserved,await canvas()).mean_channel_error<2);
  await seek(ctx.clip.frameCount-3);await page.locator('#play').click();
  await page.waitForFunction(()=>document.querySelector('#atlas').ended);
  assert.equal(await progress(),61);
  await page.locator('#play').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value<20);
  assert.equal(await progress(),61);
  await seek(ctx.clip.frameCount-3);await page.locator('#loop').click();await page.locator('#play').click();
  await page.waitForFunction(()=>+document.querySelector('#timeline').value<20);
  assert.equal(await progress(),61);await seek(45);await page.locator('#loop').click();
  evidence.manualPlayback=states;
  evidence.manualAfterSeekingReplayAndLoop=await progress();
  await page.locator('#reset').click();await settle(page);assert.equal(await progress(),0);
  return evidence;
}

module.exports = {checkFlight,compareView,warningPixels,inspectTransitionSurface};
