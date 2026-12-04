const get = id => document.getElementById(id);
const cameras = {front:"船艏", back:"船艉", left:"左舷", right:"右舷"};
const views = {top:"正交俯视", overview:"高位环视", third:"低位透视"};
const colors = ["#e7554e", "#d2a12a", "#339b66"];
const presets = get("presets");
const chooser = get("frame");
const dialog = get("raw-dialog");
let viewer, manifest, currentFrame, mode;
let offsetsKey = "";
const handleError = error => {
  get("loading").hidden = false;
  get("loading").textContent = error instanceof Error ? error.message : String(error);
};
function setCameraTiles(frame) {
  const tiles = Object.entries(cameras).map(([key, label]) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "camera-tile";
    tile.setAttribute("aria-label", "查看" + label + "原图");
    const img = new Image();
    img.src = frame.originals[key];
    img.alt = label + "相机画面";
    const caption = document.createElement("span");
    caption.textContent = label;
    const expand = document.createElement("i");
    expand.className = "ic"; expand.style.setProperty("--icon", "url(ui/expand.svg)");
    tile.append(img, caption, expand);
    tile.onclick = () => {
      get("raw-full").src = img.src;
      get("raw-full").alt = label + "实拍原图";
      get("raw-title").textContent = label + "原图";
      get("raw-meta").textContent = frame.id + "   /   640 × 480";
      dialog.showModal();
    };
    return tile;
  });
  get("camera-grid").replaceChildren(...tiles);
}
function setPresets(view) {
  const dirs = view === "top" ? ["left", "right"] : ["front", "back", "left", "right"];
  presets.replaceChildren(...dirs.map(dir => {
    const button = document.createElement("button");
    button.type = "button"; button.className = "preset"; button.dataset.dir = dir;
    button.textContent = cameras[dir] + (view === "top" ? "作业侧" : "");
    button.title = view === "top" ? "放大" + cameras[dir] + "作业区域" : "从" + cameras[dir] + "看向本船";
    button.onclick = () => view === "top" ? viewer.focusSide(dir) : viewer.setDirection(dir);
    return button;
  }));
}
function updateControls(s) {
  if (mode !== s.mode) {
    mode = s.mode;
    for (const btn of document.querySelectorAll("[data-view]")) btn.setAttribute("aria-pressed", String(btn.dataset.view === mode));
    get("gesture").textContent = mode === "top" ? "拖动平移 · 滚轮缩放" : "拖动旋转 · 滚轮缩放";
    get("projection").textContent = views[mode];
    setPresets(mode);
  }
  for (const btn of presets.children) {
    if (s.mode !== "top") btn.setAttribute("aria-pressed", String(btn.dataset.dir === s.direction));
  }
  const key = s.offsets.join(",");
  if (key !== offsetsKey) {
    get("distances").replaceChildren(...s.offsets.map((v, index) => {
      const item = document.createElement("span");
      const line = document.createElement("i"); line.style.background = colors[index];
      item.append(line, String(v) + " m");
      return item;
    }));
    offsetsKey = key;
    get("offsets").value = key;
  }
  get("guide-switch").setAttribute("aria-checked", String(s.guides));
  get("distances").classList.toggle("muted", !s.guides);
  get("needle").style.transform = "rotate(" + s.heading + "deg)";
  get("zoom-value").textContent = s.zoom.toFixed(1) + "×";
}
async function showFrame(id) {
  chooser.disabled = true;
  get("loading").hidden = false;
  get("loading").textContent = "正在加载实拍画面…";
  try {
    const frame = manifest.frames.find(f => f.id === id);
    if (!await viewer.loadFrame(manifest, id)) return;
    currentFrame = frame;
    setCameraTiles(frame);
    get("loading").hidden = true;
  } catch (error) {
    if (currentFrame) chooser.value = currentFrame.id;
    handleError(error);
  } finally {
    chooser.disabled = false;
  }
}
async function start() {
  const inline = document.getElementById("frame-manifest");
  const loadManifest = async () => {
    if (inline) return JSON.parse(inline.textContent);
    const response = await fetch("./assets/manifest.json");
    if (!response.ok) throw new Error("无法读取实拍数据清单");
    return response.json();
  };
  const [{createViewer}, data] = await Promise.all([import("./scene.js"), loadManifest()]);
  manifest = data;
  chooser.replaceChildren(...manifest.frames.map(f => new Option(f.id, f.id)));
  viewer = createViewer(get("scene"), {onChange:updateControls});
  await showFrame(chooser.value);
  chooser.onchange = () => showFrame(chooser.value);
  for (const btn of document.querySelectorAll("[data-view]")) btn.onclick = () => viewer.setView(btn.dataset.view);
  get("reset").onclick = () => viewer.reset();
  get("zoom-in").onclick = () => viewer.zoomBy(1.25);
  get("zoom-out").onclick = () => viewer.zoomBy(.8);
  get("guide-switch").onclick = () => viewer.setGuides(!viewer.getState().guides);
  get("offsets").onchange = event => viewer.setOffsets(event.target.value.split(",").map(Number));
  get("preview-switch").onclick = event => {
    const next = get("camera-content").hidden;
    event.currentTarget.setAttribute("aria-checked", String(next));
    get("camera-content").hidden = !next;
  };
  get("raw-close").onclick = () => dialog.close();
  dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
}
start().catch(handleError);
