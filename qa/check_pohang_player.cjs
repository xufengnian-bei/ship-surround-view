// Exercise the local/standalone player using a fresh browser profile and real decoded video.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright-core');
const { PNG } = require('pngjs');
const {checkFlight,compareView,warningPixels} = require('./check_pohang_flight.cjs');

const {checkCanopy} = require('./check_pohang_canopy.cjs');

const root = path.resolve(__dirname, '..'), out = path.join(root, 'results/pohang');
const local = process.argv[2] || 'http://127.0.0.1:8765/';
const settle = p => p.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
function changed(a, b) {
  const x = PNG.sync.read(a), y = PNG.sync.read(b);
  assert.equal(x.width,y.width); assert.equal(x.height,y.height);
  let num = 0, count = 0;
  for (let i=0; i<x.data.length; i+=4*3) {
    const d = Math.max(...[0,1,2].map(c=>Math.abs(x.data[i+c]-y.data[i+c])));
    num += Number(d>7); count++;
  }
  return Number((num/count).toFixed(5));
}
async function test() {
  const {clip} = JSON.parse(await fs.readFile(path.join(root,'viewer/assets/pohang/manifest.json')));
  const b = await chromium.launch({executablePath:process.env.CHROMIUM_BIN || undefined,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader'], headless:true});
  const report = {engine:'Chromium '+await b.version(), frames:clip.frameCount, modes:{}, errors:[], offlineRequests:0};
  try {
    const page = await b.newPage({viewport:{width:1440,height:900}, deviceScaleFactor:1});
    page.on('pageerror',e=>report.errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')report.errors.push(m.text())});
    page.on('response',r=>{if(r.status()>=400)report.errors.push(r.status()+' '+r.url())});
    await page.route(/^https?:/, route=>new URL(route.request().url()).origin===new URL(local).origin ? route.continue():route.abort());
    const stage=page.locator('#scene canvas'), range=page.locator('#timeline'), v=page.locator('#atlas');
    const value=async()=>Number(await range.inputValue());
    async function ready() {
      await page.locator('#loading').waitFor({state:'hidden',timeout:25000});
      assert.equal(await page.locator('#camera-grid canvas').count(),5);
      assert.equal(Number(await range.getAttribute('max')),clip.frameCount-1);
      const span = Number(clip.timestamps.at(-1))-Number(clip.timestamps[0])+1/clip.fps;
      assert.ok(Math.abs(await v.evaluate(el=>el.duration)-span)<.001);
      await settle(page);
    }
    async function waitIndex(i) {
      await page.waitForFunction(stamp=>document.querySelector('#capture').title.includes(stamp) &&
        !document.querySelector('#atlas').seeking, clip.timestamps[i]);
      await settle(page);
      assert.equal(await value(),i);
    }
    async function seek(i) {
      await range.focus();
      // A range input's native event drives the same handler as mouse and touch scrubbing.
      await range.evaluate((el,n)=>{el.value=String(n);el.dispatchEvent(new Event('input',{bubbles:true}));},i);
      await waitIndex(i);
    }
    async function shot(name) {
      await page.mouse.move(0,0);await settle(page);
      await page.screenshot({path:path.join(out,name+'.png')});
    }
    async function canvas() {await settle(page);return stage.screenshot();}
    async function select(mode) {
      await page.locator('button[data-view="'+mode+'"]').click();
      await page.locator('#stage[data-view="'+mode+'"]').waitFor();
      await settle(page);
    }
    async function drag() {
      const r=await stage.boundingBox(), x=r.x+r.width*.53,y=r.y+r.height*.51;
      await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+80,y+25,{steps:7});
      await page.mouse.up();await settle(page);
    }

    await page.goto(local);await ready();await waitIndex(0);
    const context={page,stage,seek,select,canvas,shot,settle,value,drag,out,clip};
    report.integrated = await checkFlight(context);
    report.waterGuidePixels=await checkCanopy(context);
    const integrated = report.integrated.mode;
    const modes=['panorama','top','overview','third'];
    for(const [i,mode] of modes.entries()) {
      await select(mode);await page.locator('#reset').click();await settle(page);await seek(5);const early=await canvas();
      const firstCamera=page.locator('#camera-grid canvas').first(), raw=await firstCamera.screenshot();
      await seek(clip.frameCount-10);const later=await canvas();
      const sceneDelta=changed(early,later), rawDelta=changed(raw,await firstCamera.screenshot());
      assert.ok(sceneDelta>.025 && rawDelta>.02, mode+' should change with real camera footage');
      await seek(5);assert.ok(changed(early,await canvas())<.002,mode+' reseek should restore image');
      if(i)await shot(['','02-top','03-overview','04-third'][i]);
      await drag();assert.ok(changed(early,await canvas())>.012,mode+' should respond to drag');
      await page.locator('#reset').click(); await settle(page);
      assert.ok(changed(early,await canvas())<.002,mode+' reset');
      await page.locator('#zoom-in').click();await settle(page);assert.ok(parseFloat(await page.locator('#zoom-value').textContent())>1);
      await page.locator('#reset').click();
      report.modes[mode]={changed_scene_pixel_fraction:sceneDelta,changed_source_pixel_fraction:rawDelta};
    }
    await select('top');const top=await canvas();
    await page.locator('#guide-switch').click();assert.ok(changed(top,await canvas())>.001);
    await page.locator('#guide-switch').click();await page.selectOption('#offsets','0.5,1,1.5');
    assert.ok(changed(top,await canvas())>.001);
    await page.selectOption('#offsets','1,2,3');
    await page.locator('#preview-switch').click();assert.ok(await page.locator('#camera-content').isHidden());
    await page.locator('#preview-switch').click();
    for(let i=0;i<5;i++) {
      await page.locator('#camera-grid button').nth(i).click();
      assert.ok(await page.locator('#raw-dialog').isVisible());
      assert.ok((await page.locator('#raw-meta').textContent()).includes(clip.cameras[i].id));
      await page.keyboard.press('Escape');
    }
    // Seek each distinct acquisition time, including both ends and the short jittered intervals.
    for(let i=0;i<clip.frameCount;i++) {
      await range.evaluate((el,n)=>{el.value=String(n);el.dispatchEvent(new Event('input',{bubbles:true}));},i);
      await page.waitForFunction(t=>!document.querySelector('#atlas').seeking &&
        document.querySelector('#capture').title.includes(t),clip.timestamps[i],{polling:'raf'});
      assert.equal(await value(),i);
    }
    report.verified_source_times = clip.frameCount;
    await seek(50); await page.locator('#next').click();await waitIndex(51);
    await page.locator('#prev').click();await waitIndex(50);
    await range.focus();await page.keyboard.press('ArrowRight');await waitIndex(51);
    await page.selectOption('#speed','2'); assert.equal(await v.evaluate(el=>el.playbackRate),2);
    await page.locator('#play').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value>=57);
    await select('overview');assert.equal(await v.evaluate(el=>el.paused),false);
    await page.locator('#play').click();await settle(page);
    assert.equal(await v.evaluate(el=>el.paused),true);
    const paused=await v.evaluate(el=>el.currentTime);await page.waitForTimeout(300);
    assert.equal(await v.evaluate(el=>el.currentTime),paused);
    await seek(clip.frameCount-3);await page.locator('#play').click();
    await page.waitForFunction(()=>document.querySelector('#atlas').ended);
    await page.locator('#play').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value<12);
    await seek(clip.frameCount-3);await page.locator('#loop').click();await page.locator('#play').click();
    await page.waitForFunction(()=>+document.querySelector('#timeline').value<12);
    assert.equal(await v.evaluate(el=>el.paused),false);
    await seek(20);await page.locator('#loop').click();await select('panorama');
    await page.setViewportSize({width:390,height:844});await settle(page);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
    await page.locator('#play').click();await page.waitForFunction(()=>+document.querySelector('#timeline').value>21);
    await page.locator('#play').click();
    await select(integrated);
    await page.locator('#reset').click();await settle(page);
    const mobileStart=await canvas();
    await page.locator('#flight-progress').evaluate(el=>{el.value='50';el.dispatchEvent(new Event('input',{bubbles:true}));});
    await settle(page);
    assert.ok(compareView(mobileStart,await canvas()).mean_channel_error>4);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
    await page.setViewportSize({width:1440,height:900});
    await page.unrouteAll();
    await page.route(/^https?:/,route=>{report.offlineRequests++;return route.abort()});
    const portablePath=path.join(out,'浦项运河动态环视.html');
    const portable=await fs.readFile(portablePath);
    report.portable={bytes:portable.length,sha256:crypto.createHash('sha256').update(portable).digest('hex')};
    await page.goto(pathToFileURL(portablePath).href);await ready();
    assert.ok((await v.evaluate(el=>el.currentSrc)).startsWith('blob:'));
    await seek(40);await page.locator('#play').click();
    await page.waitForFunction(()=>+document.querySelector('#timeline').value>=44);
    await page.locator('#play').click();await select('third');await seek(clip.frameCount-1);
    await select(integrated);
    await page.locator('#reset').click();await settle(page);
    const offlineStart=await canvas(), flight=page.locator('#flight-progress');
    await flight.evaluate(el=>{el.value='100';el.dispatchEvent(new Event('input',{bubbles:true}));});
    await settle(page);const offlineEnd=await canvas();
    assert.ok(compareView(offlineStart,offlineEnd).changed_fraction>.08);
    await select('panorama');assert.ok(compareView(offlineEnd,await canvas()).mean_channel_error<2);
    const on=await canvas();await page.locator('#guide-switch').click();
    const visible=warningPixels(on,await canvas());assert.ok(visible.counts.green>22);
    assert.equal(report.offlineRequests,0);assert.deepEqual(report.errors,[]);
    report.verified=['Every selected source timestamp and the clip duration in the player',
      'Manual-only integrated lens holds across playback, pause, seek, replay, loop and view changes; hand adjustment and reset work',
      'Independently traced canopy and covered areas unchanged in 32 comparisons across four real frames, four directions and two distances while guides appear on water; offset changes reposition the guides',
      'At 39 percent, all three hull offsets appear with zero changes in sampled vessel pixels; both previously hatched side regions have low high-frequency detail',
      'Switch viewpoint during playback; compact phone layout; offline portable video seek and playback'];
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify(report,null,2)+'\n');
    console.log(report);
  } finally {await b.close();}
}
test().catch(e=>{console.error(e);process.exitCode=1;});
