// Record the real moving scene at a fixed forward-facing camera position.
// Run against the served viewer. The player remains interactive in the HTML delivery.
const { chromium }=require('playwright-core');
const { spawn,execFileSync }=require('node:child_process');
const fs=require('node:fs/promises');
const os=require('node:os');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const settle=p=>p.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
async function record() {
  const {clip}=JSON.parse(await fs.readFile(path.join(root,'viewer/assets/pohang/manifest.json')));
  const tmp=await fs.mkdtemp(path.join(os.tmpdir(),'pohang-clip-'));
  const target=path.join(root,'results/pohang/船舶环视回放.mp4');
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_BIN||undefined,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  let encoder;
  try {
    const p=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1});
    await p.goto(process.argv[2] || 'http://127.0.0.1:8765/');
    await p.locator('#loading').waitFor({state:'hidden',timeout:30000});
    const stage=p.locator('#stage');
    // Retain the WebGL viewport, with its orientation/coverage legends; hide the mouse zoom buttons.
    await p.addStyleTag({content:'#stage .zoom{visibility:hidden} #stage{aspect-ratio:16/9;height:auto}'});
    const tempFile=path.join(tmp,'preview.mp4');
    encoder=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-vcodec','mjpeg','-framerate',
      String(clip.fps),'-i','-','-vf','scale=1280:720:flags=lanczos,setsar=1','-c:v','libx264',
      '-preset','fast','-crf','20','-bf','0','-g','15','-pix_fmt','yuv420p','-metadata',
      'comment=Pohang Canal Dataset, Dongha Chung et al., CC BY-NC 4.0. Rendered from synchronized onboard images.','-an',tempFile],
      {stdio:['pipe','inherit','inherit']});
    const done=new Promise((res,rej)=>{encoder.on('error',rej);encoder.on('close',n=>n===0?res():rej(Error('ffmpeg exit '+n)));});
    await p.locator('button[data-view="panorama"]').click();
    await p.locator('#presets [data-dir="front"]').click();
    for (const [index,stamp] of clip.timestamps.entries()) {
      await p.locator('#timeline').evaluate((el,n)=>{
        el.value=String(n);
        el.dispatchEvent(new Event('input',{bubbles:true}));
      },index);
      await p.waitForFunction(t=>!document.querySelector('#atlas').seeking &&
        document.querySelector('#capture').title.includes(t),stamp);
      await p.mouse.move(0,0);await settle(p);
      const img=await stage.screenshot({type:'jpeg',quality:94});
      if(!encoder.stdin.write(img))await new Promise(res=>encoder.stdin.once('drain',res));
    }
    encoder.stdin.end();await done;
    execFileSync('python',['-c','import json, sys; from vessel_surround.video_clock import restore_capture_timing; restore_capture_timing(sys.argv[1],json.load(open("viewer/assets/pohang/manifest.json"))["clip"]["timestamps"])',tempFile],{cwd:root});
    await fs.copyFile(tempFile,target);
    console.log(target);
  } finally {
    if(encoder && encoder.exitCode===null)encoder.kill();
    await browser.close();await fs.rm(tmp,{recursive:true,force:true});
  }
}
record().catch(e=>{console.error(e);process.exitCode=1});
