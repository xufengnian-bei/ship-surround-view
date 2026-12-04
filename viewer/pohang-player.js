import { createViewer } from "./scene.js";

const byId = id => document.getElementById(id);
const video = byId("atlas"), timeline = byId("timeline"), dialog = byId("raw-dialog");
const directions = {front:"船艏", right:"右舷", back:"船艉", left:"左舷"};
const modes = {integrated:"球形鸟瞰", panorama:"360° 水平全景", top:"正交俯视", overview:"高位环视", third:"艉侧透视"};
const guideColors = ["#e7554e","#d2a12a","#339b66"];
let clip, viewer, relativePTS, actualFrame = 0, shownTime = 0, activeMode;
let cameraFeeds = [], expandedCamera, offsetsKey, fileURL, pendingSeek;
const controlButtons = [...document.querySelectorAll("button[data-view]")];
const flightSlider = byId("flight-progress");
function showError(message) {
  const loading = byId("loading");
  loading.hidden = false;
  loading.textContent = message instanceof Error ? message.message : String(message);
  byId("play").disabled = true;
}
function clock(seconds) {
  const tenths = Math.round(Math.max(0, seconds) * 10);
  return String(Math.floor(tenths / 600)).padStart(2,"0") + ":" +
    String(Math.floor(tenths / 10) % 60).padStart(2,"0") + "." + tenths % 10;
}
function formatTimestamp(stamp) {
  const [whole, fraction = ""] = String(stamp).split(".");
  const date = new Date(Number(whole) * 1000);
  if (!Number.isFinite(date.valueOf())) return String(stamp);
  return date.toISOString().slice(0,19).replace("T"," ") + "." + fraction.padEnd(3,"0").slice(0,3) + " UTC";
}
// The encoded presentation timestamps follow the acquisition clock, including
// its jitter. Decode timestamps are millisecond-quantized during export.
function frameAtTime(seconds) {
  let lo = 0, hi = relativePTS.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (relativePTS[mid] <= seconds + .0011) lo = mid;
    else hi = mid;
  }
  return lo;
}
function setProgress(frame) {
  timeline.value = String(frame);
  const progress = frame / Math.max(1, clip.frameCount - 1) * 100;
  timeline.style.setProperty("--progress", progress + "%");
  timeline.setAttribute("aria-valuetext", "第 " + (frame + 1) + " 帧，" + clock(relativePTS[frame]));
}
function paintFeed(ctx, rect) {
  ctx.drawImage(video, ...rect, 0, 0, ctx.canvas.width, ctx.canvas.height);
}
function renderFrame(seconds) {
  if (!clip || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.seeking) return;
  actualFrame = frameAtTime(seconds);
  shownTime = seconds;
  if (pendingSeek != null && pendingSeek !== actualFrame) return;
  pendingSeek = null;
  if (!byId("camera-content").hidden) {
    for (const feed of cameraFeeds) paintFeed(feed.ctx, feed.camera.rect);
  }
  if (dialog.open && expandedCamera) {
    paintFeed(byId("raw-full").getContext("2d"),expandedCamera.rect);
    byId("raw-meta").textContent = expandedCamera.id + "  /  " + formatTimestamp(clip.timestamps[actualFrame]);
  }
  viewer.redraw();
  byId("elapsed").textContent = clock(video.ended ? video.duration : relativePTS[actualFrame]);
  byId("current-frame").textContent = "第 " + (actualFrame + 1) + " 帧";
  byId("current-frame").title = "原始帧 " + (clip.frameIds?.[actualFrame] ?? (actualFrame + 1));
  byId("total-frames").textContent = "/ " + clip.frameCount + (clip.frameIds ? " · " + clip.frameIds[actualFrame] : "");
  byId("capture").textContent = formatTimestamp(clip.timestamps[actualFrame]);
  byId("capture").title = "原始时间戳  " + clip.timestamps[actualFrame];
  setProgress(actualFrame);
  byId("prev").disabled = actualFrame === 0;
  byId("next").disabled = actualFrame === clip.frameCount - 1;
}
function setCameraTiles() {
  const grid = byId("camera-grid");
  for (const camera of clip.cameras) {
    const button = document.createElement("button");
    button.className = "feed";
    button.setAttribute("aria-label","展开" + camera.label + "相机");
    const preview = document.createElement("canvas");
    // The full cropped camera tile is preserved in the enlarged view.
    preview.width = Math.min(camera.rect[2], 244);
    preview.height = Math.round(preview.width * camera.rect[3] / camera.rect[2]);
    const wrap = document.createElement("span");
    const name = document.createElement("strong");
    name.textContent = camera.label;
    const id = document.createElement("small");
    id.textContent = camera.id.toUpperCase();
    wrap.append(name,id);
    const expand = document.createElement("i");
    expand.className = "ic"; expand.style.setProperty("--icon","url(ui/expand.svg)");
    button.append(preview,wrap,expand);
    button.onclick = () => {
      expandedCamera = camera;
      const full = byId("raw-full");
      full.width = camera.rect[2]; full.height = camera.rect[3];
      full.setAttribute("aria-label",camera.label + "同步画面");
      byId("raw-title").textContent = camera.label;
      dialog.showModal();
      renderFrame(shownTime);
    };
    grid.append(button);
    cameraFeeds.push({camera,ctx:preview.getContext("2d",{alpha:false})});
  }
}
function setPresets(mode) {
  const names = mode === "top" ? ["left","right"] : ["front","back","left","right"];
  byId("presets").replaceChildren(...names.map(dir => {
    const button = document.createElement("button");
    button.type = "button"; button.className = "preset"; button.dataset.dir = dir;
    button.textContent = directions[dir] + (mode === "top" ? "作业侧" : "");
    button.onclick = () => mode === "top" ? viewer.focusSide(dir) : viewer.setDirection(dir);
    return button;
  }));
}
function setCoverageMap(data, mode) {
  const key = byId("blind-legend");
  const bowl = mode === "overview" || mode === "third";
  const mask = clip.coverage?.[bowl ? "bowl" : "plane"];
  key.open = false;
  key.hidden = !mask;
  if (!mask) return;
  const radius = bowl ? data.bowl.radiusM : data.topRadiusM;
  const size = 200 * radius / data.spanM, inset = (100 - size) / 2;
  byId("coverage-map").setAttribute("viewBox", [inset,inset,size,size].join(" "));
  byId("coverage-title").textContent = (bowl ? "碗面覆盖" : "水面覆盖") + " · " + radius + " m";
  byId("coverage-mask").setAttribute("href", mask);
  const [forward,port] = data.center_xy;
  byId("coverage-hull").setAttribute("points", data.hull_xy.map(([x,y]) =>
    [50 - (y-port)*100/data.spanM, 50 - (x-forward)*100/data.spanM].join(",")
  ).join(" "));
}
function reflectScene(state, data) {
  if (activeMode !== state.mode) {
    activeMode = state.mode;
    const spherical = activeMode === "panorama";
    byId("stage").dataset.view = activeMode;
    byId("reference-card").hidden = false;
    byId("recording-card").hidden = !spherical;
    byId("flight-controls").hidden = activeMode !== "integrated";
    byId("occlusion-note").textContent = activeMode === "integrated" ? "俯视时显示船周轮廓，接近水平时按本船遮挡裁线。" :
      spherical ? "本船和设备挡住的线段已隐藏。" : "";
    setCoverageMap(data, activeMode);
    byId("projection").textContent = modes[activeMode];
    byId("gesture").textContent = activeMode === "integrated" ? "拖动转向 · 滚轮推近或拉远" : (spherical ? "拖动环视" : activeMode === "top" ? "拖动平移" : "拖动旋转") + " · 滚轮缩放";
    for (const btn of controlButtons) btn.setAttribute("aria-pressed",String(btn.dataset.view === activeMode));
    setPresets(activeMode);
  }
  const integrated = activeMode === "integrated";
  if (integrated && Number.isFinite(state.transition)) {
    const pct = Math.round(state.transition * 100);
    flightSlider.value = String(pct);
    flightSlider.setAttribute("aria-valuetext", pct === 0 ? "球形鸟瞰" : pct === 100 ? "水平全景" : "推近 " + pct + "%");
    byId("projection").textContent = pct === 0 ? "球形鸟瞰" : pct === 100 ? "水平全景" : "球形 → 水平";
  }
  const closest = ["front","right","back","left"][Math.round(state.heading / 90) % 4];
  const angularError = Math.abs((state.heading+45)%90-45);
  for (const btn of byId("presets").children) {
    const active = (integrated || activeMode === "panorama") ? angularError < 1.3 && closest === btn.dataset.dir : state.direction === btn.dataset.dir;
    if (activeMode !== "top") btn.setAttribute("aria-pressed",String(active));
  }
  byId("compass-label").textContent = (integrated || activeMode === "panorama") ? directions[closest] + "方向" : "艏向";
  byId("needle").style.transform = "rotate(" + ((integrated || activeMode === "panorama") ? -state.heading : state.heading) + "deg)";
  byId("zoom-value").textContent = integrated ? Math.round(state.transition * 100) + "%" : state.zoom.toFixed(1) + "×";
  const key = state.offsets.join(",");
  if (key !== offsetsKey) {
    byId("distances").replaceChildren(...state.offsets.map((v,i) => {
      const span = document.createElement("span"), line = document.createElement("i");
      line.style.backgroundColor = guideColors[i]; span.append(line,v + " m");
      return span;
    }));
    byId("offsets").value = key;
    offsetsKey = key;
  }
  byId("guide-switch").setAttribute("aria-checked", String(state.guides));
  byId("distances").classList.toggle("muted", !state.guides);
}
function seekFrame(n) {
  const index = Math.min(clip.frameCount-1, Math.max(0,n));
  video.pause();
  // Seek inside the desired presentation interval. Seeking to the exact start
  // is ambiguous in decoders that represent time on integer ticks.
  const end = index+1 < clip.frameCount ? relativePTS[index+1] : video.duration;
  const time = relativePTS[index] + Math.min(.01, Math.max(0,(end-relativePTS[index])/3));
  pendingSeek = index;
  setProgress(index);
  video.currentTime = time;
}
function playState() {
  const playing = !video.paused && !video.ended;
  const label = playing ? "暂停" : video.ended ? "重播" : "播放";
  byId("play-label").textContent = label;
  byId("play").setAttribute("aria-label",label);
  byId("play-icon").className = "symbol " + (playing ? "pause-symbol" : "play-symbol");
}
async function togglePlay() {
  if (!video.paused && !video.ended) { video.pause(); playState(); return; }
  if (video.ended) {
    pendingSeek = null;
    video.currentTime = 0;
  }
  try { await video.play(); } catch (error) { if (error.name !== "AbortError") showError("视频无法播放，请在支持 H.264 的浏览器打开。"); }
}
async function manifestData() {
  const embedded = byId("clip-manifest");
  if (embedded) return JSON.parse(embedded.textContent);
  if (location.protocol === "file:") throw new Error("请打开打包好的「浦项运河环视」单文件页面，或用本地服务打开此源码页面。");
  const response = await fetch("./assets/pohang/manifest.json");
  if (!response.ok) throw new Error("无法读取浦项运河片段，请检查 assets/pohang 目录。");
  return response.json();
}
async function start() {
  const data = await manifestData();
  clip = data.clip;
  relativePTS = clip.timestamps.map(stamp => Number(stamp) - Number(clip.timestamps[0]));
  if (relativePTS.length !== clip.frameCount || !relativePTS.length ||
      relativePTS.some((t,i)=>!Number.isFinite(t) || (i>0 && t<=relativePTS[i-1]))) throw new Error("视频与采集时间戳数量或顺序不一致。");
  const loaded = new Promise((resolve,reject) => {
    video.addEventListener("loadeddata",resolve,{once:true});
    video.addEventListener("error",()=>reject(new Error("无法解码实拍视频。请检查片段文件，并使用支持 H.264 的浏览器。")),{once:true});
  });
  // The local Python static server does not implement byte-range requests.
  // Give the decoder a seekable Blob for both the local and portable editions.
  const media = await fetch(clip.src);
  if (!media.ok) throw new Error("无法读取视频片段，请检查数据目录。");
  fileURL = URL.createObjectURL(await media.blob());
  video.src = fileURL;
  video.load();
  viewer = createViewer(byId("scene"), {onChange: state => reflectScene(state, data)});
  await loaded;
  if (video.videoWidth !== clip.size[0] || video.videoHeight !== clip.size[1]) throw new Error("视频尺寸与投影清单不一致。");
  viewer.loadVideo(data,video);
  viewer.setView(clip.panorama ? "integrated" : "overview");
  byId("clip-id").textContent = clip.id;
  byId("capture-rate").textContent = clip.fps + " Hz";
  byId("duration").textContent = clock(video.duration);
  timeline.max = String(clip.frameCount-1);
  byId("play").disabled = timeline.disabled = false;
  setCameraTiles();
  for (const btn of controlButtons) {
    if (["panorama","integrated"].includes(btn.dataset.view) && !clip.panorama) btn.hidden = true;
    btn.onclick = () => {
      if (viewer.getState().mode !== btn.dataset.view) viewer.setView(btn.dataset.view);
    };
  }
  flightSlider.disabled = !clip.panorama;
  flightSlider.oninput = () => viewer.setTransition(Number(flightSlider.value) / 100);
  byId("reset").onclick = () => viewer.reset();
  byId("zoom-in").onclick = () => viewer.zoomBy(1.25);
  byId("zoom-out").onclick = () => viewer.zoomBy(.8);
  const coverageKey = byId("blind-legend");
  document.addEventListener("pointerdown", e => {
    if (coverageKey.open && !coverageKey.contains(e.target)) coverageKey.open = false;
  });
  coverageKey.addEventListener("keydown", e => {
    if (e.key === "Escape" && coverageKey.open) {
      coverageKey.open = false;
      coverageKey.querySelector("summary").focus();
    }
  });
  byId("guide-switch").onclick = () => viewer.setGuides(!viewer.getState().guides);
  byId("offsets").onchange = e => viewer.setOffsets(e.target.value.split(",").map(Number));
  byId("preview-switch").onclick = e => {
    const content = byId("camera-content");
    content.hidden = !content.hidden;
    e.currentTarget.setAttribute("aria-checked",String(!content.hidden));
    if (!content.hidden) renderFrame(shownTime);
  };
  byId("raw-close").onclick = () => dialog.close();
  dialog.addEventListener("click",e=>{if(e.target === dialog) dialog.close();});
  dialog.addEventListener("close",()=>{expandedCamera=null;});
  byId("prev").onclick = () => seekFrame((pendingSeek ?? actualFrame)-1);
  byId("next").onclick = () => seekFrame((pendingSeek ?? actualFrame)+1);
  timeline.oninput = () => seekFrame(Number(timeline.value));
  byId("play").onclick = togglePlay;
  byId("loop").onclick = e => {
    video.loop = !video.loop;
    e.currentTarget.setAttribute("aria-pressed",String(video.loop));
  };
  byId("speed").onchange = e => {video.playbackRate = Number(e.target.value);};
  for (const event of ["play","pause","ended"]) video.addEventListener(event,playState);
  video.addEventListener("ended", () => renderFrame(video.duration));
  video.addEventListener("seeked",()=>renderFrame(video.currentTime));
  video.addEventListener("error",()=>showError("视频读取中断，请重新打开片段。"));
  if (typeof video.requestVideoFrameCallback === "function") {
    const frame = (_,metadata) => { renderFrame(metadata.mediaTime);video.requestVideoFrameCallback(frame); };
    video.requestVideoFrameCallback(frame);
  } else {
    const tick = () => { if (!video.paused) renderFrame(video.currentTime); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
  renderFrame(0);
  byId("loading").hidden = true;
  window.addEventListener("pagehide",e => { if (!e.persisted && fileURL) URL.revokeObjectURL(fileURL); },{once:true});
}
start().catch(showError);
