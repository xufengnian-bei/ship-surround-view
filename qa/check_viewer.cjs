// Browser interaction regression for the WSBEV workbench. Requires playwright-core and pngjs.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { PNG } = require('pngjs');

const out = path.resolve(__dirname, '../results/phase2');
const url = process.argv[2] || 'http://127.0.0.1:8765/wsbev.html';
const pauseRender = page => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));

function sameScene(a,b) {
  assert.equal(a.width,b.width); assert.equal(a.height,b.height);
  let changed=0,total=0;
  for(let i=0;i<a.data.length;i+=4){
    const d=Math.max(...[0,1,2].map(k=>Math.abs(a.data[i+k]-b.data[i+k])));
    if(d>3)changed++;
    total+=d;
  }
  // Tolerate sub-pixel GPU rounding after rebuilding the same mesh.
  return changed/(a.width*a.height)<0.0003 && total/(a.width*a.height)<0.04;
}

async function run() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_BIN || undefined,
    headless: true,
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  });
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'wsbev-visual-check-'));
  const errors = [];
  try {
    await fs.mkdir(out, {recursive: true});
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, deviceScaleFactor: 1});
    const origins = new Set();
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', msg => { if (msg.type()==='error') errors.push(msg.text()); });
    page.on('response', r => { if (r.status() >= 400) errors.push(r.url() + ' ' + r.status()); });
    await page.route(/^https?:/, route => {
      const dest = new URL(route.request().url()).origin; origins.add(dest);
      return dest === new URL(url).origin ? route.continue() : route.abort();
    });
    await page.goto(url);
    const frame = page.getByLabel('选择实拍帧'), guides = page.getByRole('switch', {name:'船周距离线'});
    const sources = page.getByRole('switch', {name:'四路原图预览'});
    const btn = name => page.getByRole('button', {name, exact:true});
    const stage = page.locator('#scene canvas');
    const zoom = async () => Number.parseFloat(await page.locator('#zoom-value').textContent());
    const heading = async () => Number.parseFloat((await page.locator('#needle').getAttribute('style')).match(/rotate\(([^)]+)/)[1]);
    const ready = async () => {
      await page.locator('#loading').waitFor({state:'hidden'});
      await page.waitForFunction(() => [...document.querySelectorAll('#camera-grid img')].length === 4 &&
        [...document.querySelectorAll('#camera-grid img')].every(i => i.complete && i.naturalWidth === 640));
      await pauseRender(page);
    };
    const click = async name => { await btn(name).click(); await pauseRender(page); };
    const shot = async name => { await page.mouse.move(0,0); await pauseRender(page); await page.screenshot({path:path.join(out, name+'.png')}); };
    const canvasShot = async name => {
      await page.mouse.move(0,0); await pauseRender(page);
      const png=await stage.screenshot({path:path.join(tmp, name+'.png')});
      return PNG.sync.read(png);
    };
    const drag = async (dx,dy) => {
      const r=await stage.boundingBox(), x=r.x+r.width*.51, y=r.y+r.height*.58;
      await page.mouse.move(x,y); await page.mouse.down(); await page.mouse.move(x+dx,y+dy,{steps:12});
      await page.mouse.up(); await pauseRender(page);
    };
    const wheel = async amount => {
      const r=await stage.boundingBox();
      await page.mouse.move(r.x+r.width/2,r.y+r.height/2);
      await page.mouse.wheel(0,amount);
      await page.waitForFunction(() => Number.parseFloat(document.querySelector('#zoom-value').textContent)!==1);
      await pauseRender(page);
    };

    await ready();
    assert.equal(await frame.inputValue(), 'seq2_00001');
    await shot('01-top');
    const top = await canvasShot('top');
    await guides.click();await page.locator('#guide-switch[aria-checked=false]').waitFor();
    assert.ok(!sameScene(top,await canvasShot('top-no-guides')),'top-no-guides');
    await guides.click();assert.ok(sameScene(top,await canvasShot('top-with-guides')),'top-with-guides');
    await click('放大');assert.ok(await zoom()>1); await canvasShot('top-zoom');
    await click('恢复视角');assert.ok(sameScene(top,await canvasShot('top-reset')),'top-reset');
    await drag(74,37); assert.ok(!sameScene(top,await canvasShot('top-pan')),'top-pan');
    await click('恢复视角');
    for(const side of ['左舷作业侧','右舷作业侧']) {await click(side);assert.equal(await zoom(),1.7);await canvasShot(side);}
    await click('恢复视角');
    await page.getByLabel('调整距离线间距').selectOption('0.5,1,1.5');
    assert.ok(!sameScene(top,await canvasShot('top-other-offsets')),'top-other-offsets');
    await page.getByLabel('调整距离线间距').selectOption('1,2,3');
    assert.ok(sameScene(top,await canvasShot('top-default-offsets')),'top-default-offsets');
    await sources.click();assert.equal(await page.locator('#camera-content').isVisible(),false);
    await sources.click();assert.equal(await page.locator('#camera-content').isVisible(),true);
    for(const title of ['船艏','船艉','左舷','右舷']) {
      await click('查看'+title+'原图');assert.equal(await page.locator('#raw-title').textContent(),title+'原图');
      assert.deepEqual(await page.locator('#raw-full').evaluate(async img=>{await img.decode();return [img.naturalWidth,img.naturalHeight]}),[640,480]);
      await page.keyboard.press('Escape');
    }
    await guides.click();
    await click('3D 环视总览');await shot('02-overview');
    const overview=await canvasShot('overview');
    assert.equal(await heading(),0);
    await drag(145,48); assert.notEqual(await heading(),0);assert.ok(!sameScene(overview,await canvasShot('overview-drag')),'overview-drag');
    await click('恢复视角');assert.ok(sameScene(overview,await canvasShot('overview-reset')),'overview-reset');
    await wheel(-240);assert.ok(await zoom()>1);
    for(const [name,angle] of [['船艏',180],['船艉',0],['左舷',270],['右舷',90]]) {
      await click(name);assert.ok(Math.abs(await heading()-angle)<.01);
    }
    await click('第三视角');await shot('03-third');
    const third=await canvasShot('third');
    assert.ok(Math.abs(await heading()-38)<.01);
    await drag(-103,32);assert.ok(!sameScene(third,await canvasShot('third-drag')),'third-drag');assert.ok(Math.abs(await heading()-38)>5);
    await click('恢复视角');assert.ok(sameScene(third,await canvasShot('third-reset')),'third-reset');
    await wheel(-180);assert.ok(await zoom()>1);await click('恢复视角');
    await guides.click();assert.ok(!sameScene(third,await canvasShot('third-with-guides')),'third-with-guides');await guides.click();
    await frame.selectOption('seq2_00026');await ready();assert.ok(!sameScene(third,await canvasShot('third-retest')),'third-retest');
    await click('查看右舷原图');assert.match(await page.locator('#raw-meta').textContent(),/seq2_00026/);
    await click('关闭原图');
    for(const nm of ['3D 环视总览','二维靠泊鸟瞰']) {
      await click(nm);assert.equal(await frame.inputValue(),'seq2_00026');
    }
    await frame.selectOption('seq2_00001');await ready();await guides.click();
    assert.ok(sameScene(top,await canvasShot('top-repeat')),'top-repeat');
    await page.setViewportSize({width:390,height:844});await pauseRender(page);
    assert.equal(await page.evaluate(()=> document.documentElement.scrollWidth>innerWidth),false);
    await click('第三视角');await click('恢复视角');
    assert.ok(await stage.isVisible());await page.screenshot({path:path.join(tmp,'mobile.png')});

    // Also open the self-contained handoff using file://, with every HTTP request blocked.
    await page.setViewportSize({width:1440,height:900});
    await page.unrouteAll();
    let offlineRequests=0;
    await page.route(/^https?:/,r=>{offlineRequests++;return r.abort()});
    await page.goto(pathToFileURL(path.join(out,'船舶环视.html')).href);await ready();
    assert.ok(sameScene(top,await canvasShot('portable-top')),'portable-top');
    await guides.click();await click('第三视角');assert.ok(sameScene(third,await canvasShot('portable-third')),'portable-third');
    await frame.selectOption('seq2_00026');await ready();await click('3D 环视总览');
    assert.ok(await stage.isVisible());assert.equal(offlineRequests,0);
    assert.deepEqual(errors,[]);
    const result={
      engine:'Chromium '+await browser.version(), desktopViewport:[1440,900], narrowViewport:[390,844],
      frames:['seq2_00001','seq2_00026'], httpOrigins:[...origins], offlineRequests, errors,
      verified:[
        'Bow-up top camera, planar pan, 1.25x zoom, two working-side crops, reset',
        'High and low perspective drag, orbit, wheel zoom, front/stern/port/starboard presets, reset',
        'World-space guide visibility and offset selection; return to default reproduces image',
        'Four original cameras, preview switch, 640x480 viewer and return to selected frame',
        'View switches preserve frame; rotated-camera reset restores rendered image',
        'Portable file URL opens and switches frames with HTTP requests blocked'
      ],
      screenshots:['01-top.png','02-overview.png','03-third.png']
    };
    await fs.writeFile(path.join(out,'browser-check.json'), JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify({...result,diagnosticImages:tmp},null,2));
  } finally { await browser.close(); }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
