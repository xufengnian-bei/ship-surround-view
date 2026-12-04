// Compare fresh web and file launches at exactly the same camera and frame.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs/promises');
const crypto = require('node:crypto');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright-core');
const {PNG} = require('pngjs');

async function test() {
  const out = path.resolve(__dirname,'../results/pohang');
  const file = path.join(out,'浦项运河动态环视.html');
  const html = await fs.readFile(file);
  const report = {
    portable:{bytes:html.length,sha256:crypto.createHash('sha256').update(html).digest('hex')},
    source_vs_offline:{},network_attempts:0
  };
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_BIN,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1});
    const original = new Map();
    for(const offline of [false,true]) {
      if(offline)await page.route(/^https?:/,r=>{report.network_attempts++;return r.abort()});
      await page.goto(offline ? pathToFileURL(file).href : process.argv[2] || 'http://127.0.0.1:8765/');
      await page.locator('#loading').waitFor({state:'hidden'});
      for(const t of [0,36,39,100]) {
        await page.locator('#flight-progress').evaluate((el,n)=>{
          el.value=String(n);el.dispatchEvent(new Event('input',{bubbles:true}));
        },t);
        await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
        const image=PNG.sync.read(await page.locator('#scene canvas').screenshot());
        if(offline) {
          const reference=original.get(t);
          assert.equal(image.width,reference.width);assert.equal(image.height,reference.height);
          assert.ok(image.data.equals(reference.data),'web / file RGBA differs at '+t+'%');
          report.source_vs_offline[t]={mean_channel_error:0,changed_fraction:0};
        } else original.set(t,image);
      }
    }
    assert.equal(report.network_attempts,0);
    await fs.mkdir(path.join(out,'qa'),{recursive:true});
    await fs.writeFile(path.join(out,'qa','portable-view-check.json'),JSON.stringify(report,null,2)+'\n');
    console.log(report);
  } finally {await browser.close();}
}
test().catch(e=>{console.error(e);process.exitCode=1;});
