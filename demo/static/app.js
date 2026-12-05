"use strict";
// DeltaSR live: capture -> 320x180 -> server (one recurrent model step) -> 1280x720 output.

const LW = 320, LH = 180, OW = 1280, OH = 720, TW = 80, TH = 45;
const ORANGE = [255, 118, 52];
const $ = (id) => document.getElementById(id);

const stage = $("stage"), video = $("video");
const cvA = $("cvA"), cvB = $("cvB"), cvOrig = $("cvOrig"), cvSpk = $("cvSpk");
const ctxB = cvB.getContext("2d"), ctxOrig = cvOrig.getContext("2d"), ctxSpk = cvSpk.getContext("2d");
const lr = document.createElement("canvas"); lr.width = LW; lr.height = LH;
const ctxLR = lr.getContext("2d", { willReadFrequently: true });
ctxLR.imageSmoothingEnabled = true; ctxLR.imageSmoothingQuality = "high";

const state = {
  ws: null, connected: false, source: null, kind: null, streaming: false,
  seq: 0, inflight: 0, pending: new Map(), everyFrame: false, view: "wipe", cmp: "bicubic",
  spikes: false, heat: new Float32Array(TW * TH), gHist: [], shown: [], denseG: 112, mode: "fast",
  lastSeq: -1, stepping: false, objectURL: null,
};

// ---------- bicubic (MATLAB, a = -0.5) / nearest upscale of the 180p input, in WebGL2 ----------
const gl = cvA.getContext("webgl2", { preserveDrawingBuffer: true, antialias: false });
let glProg, glTex, glMode;
(function initGL() {
  if (!gl) return;
  const vs = `#version 300 es
  void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
  const fs = `#version 300 es
  precision highp float;
  uniform sampler2D lr; uniform int mode; out vec4 o;
  float k(float x){ x = abs(x); return x < 1.0 ? (1.5*x - 2.5)*x*x + 1.0 : x < 2.0 ? ((-0.5*x + 2.5)*x - 4.0)*x + 2.0 : 0.0; }
  void main(){
    ivec2 size = textureSize(lr, 0);
    vec2 dst = vec2(gl_FragCoord.x - 0.5, ${OH}.0 - gl_FragCoord.y - 0.5);
    if (mode == 1) { o = vec4(texelFetch(lr, clamp(ivec2(floor((dst + 0.5) / 4.0)), ivec2(0), size - 1), 0).rgb, 1.0); return; }
    vec2 src = (dst + 0.5) / 4.0 - 0.5; vec2 f = floor(src); vec2 t = src - f; vec3 acc = vec3(0.0);
    for (int j = -1; j <= 2; j++) { float wy = k(t.y - float(j));
      for (int i = -1; i <= 2; i++) { ivec2 q = clamp(ivec2(f) + ivec2(i, j), ivec2(0), size - 1);
        acc += k(t.x - float(i)) * wy * texelFetch(lr, q, 0).rgb; } }
    o = vec4(clamp(acc, 0.0, 1.0), 1.0);
  }`;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s)); return s; };
  glProg = gl.createProgram();
  gl.attachShader(glProg, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(glProg, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(glProg); gl.useProgram(glProg);
  glMode = gl.getUniformLocation(glProg, "mode");
  glTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, glTex);
  for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, p, v);
  gl.viewport(0, 0, OW, OH);
})();

function drawInput(imageData) {
  if (!gl) return;
  gl.bindTexture(gl.TEXTURE_2D, glTex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, LW, LH, 0, gl.RGBA, gl.UNSIGNED_BYTE, imageData.data);
  gl.uniform1i(glMode, state.cmp === "nearest" ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ---------- source capture ----------
function sourceSize() { return [video.videoWidth, video.videoHeight]; }
function coverRect(w, h) {   // centre crop to 16:9
  const target = 16 / 9;
  if (w / h > target) { const cw = h * target; return [(w - cw) / 2, 0, cw, h]; }
  const ch = w / target; return [0, (h - ch) / 2, w, ch];
}
function drawCover(ctx, dw, dh) {
  const [w, h] = sourceSize(); if (!w || !h) return false;
  const [sx, sy, sw, sh] = coverRect(w, h);
  ctx.save();
  if (state.kind === "camera") { ctx.translate(dw, 0); ctx.scale(-1, 1); }
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, dw, dh);
  ctx.restore();
  return true;
}

function capture() {
  if (!drawCover(ctxLR, LW, LH)) return null;
  const img = ctxLR.getImageData(0, 0, LW, LH);
  const seq = ++state.seq;
  const entry = { img, t: performance.now() };
  if (state.cmp === "source") {
    const c = document.createElement("canvas"); c.width = OW; c.height = OH;
    drawCover(c.getContext("2d"), OW, OH); entry.orig = c;
  }
  state.pending.set(seq, entry);
  if (state.pending.size > 8) state.pending.delete(state.pending.keys().next().value);
  const buf = new Uint8Array(4 + img.data.length);
  new DataView(buf.buffer).setUint32(0, seq, true);
  buf.set(img.data, 4);
  return buf;
}

function sendFrame() {
  if (!state.connected || !state.streaming || video.readyState < 2) return false;
  const buf = capture(); if (!buf) return false;
  state.ws.send(buf); state.inflight++;
  return true;
}

function fill() {
  if (state.streaming && !state.everyFrame) {
    while (state.inflight < 2 && sendFrame()) { /* keep the CPU and GPU stages busy; the server drops stale frames */ }
  }
}
function pump() { fill(); requestAnimationFrame(pump); }

async function stepFile() {   // every-frame mode: advance the file by one frame per model step, one frame in flight
  if (!state.everyFrame || !state.streaming) return;
  if (state.stepping || state.inflight > 0) { state.stepAgain = true; return; }
  state.stepping = true;
  try {
    if (!video.paused) video.pause();
    let next = video.currentTime + 1 / 30;
    if (next >= video.duration - 0.001) next = 0;
    await new Promise((res) => {
      const done = () => { clearTimeout(timer); res(); };
      const timer = setTimeout(done, 500);
      video.addEventListener("seeked", done, { once: true });
      video.currentTime = next;
    });
    sendFrame();
  } finally {
    state.stepping = false;
    if (state.stepAgain && state.inflight === 0) { state.stepAgain = false; stepFile(); }
  }
}

// ---------- server ----------
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { state.ws = ws; state.connected = true; state.inflight = 0; };
  ws.onclose = (ev) => {
    state.connected = false;
    if (ev.reason === "replaced") {   // another page took the model over; resume on the next click
      state.replaced = true; $("device").textContent = "paused"; setStreaming(false);
      toast("Model in use by another tab"); return;
    }
    $("device").textContent = "offline"; setTimeout(connect, 1500);
  };
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onText(JSON.parse(ev.data)) : onFrame(ev.data));
}

function onText(msg) {
  if (msg.type === "hello") {
    $("device").textContent = msg.device;
    state.denseG = msg.dense_g; setTau(msg.tau, false); setMode(msg.mode, false);
    document.querySelector('#engine [data-mode="sparse"]').hidden = !msg.sparse;
  } else if (msg.type === "error") toast(msg.message);
  else if (msg.type === "mode") setMode(msg.mode, false);
}

async function onFrame(data) {
  state.inflight = Math.max(0, state.inflight - 1);
  const view = new DataView(data);
  fill();
  const n = view.getUint32(0, true);
  const stats = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, n)));
  const mask = new Uint8Array(data, 4 + n, TW * TH);
  const jpeg = new Blob([new Uint8Array(data, 4 + n + TW * TH)], { type: "image/jpeg" });
  if (stats.dropped) state.inflight = Math.max(0, state.inflight - stats.dropped);
  const bitmap = await createImageBitmap(jpeg);
  if (stats.seq < state.lastSeq) { bitmap.close(); return; }
  state.lastSeq = stats.seq;
  const entry = state.pending.get(stats.seq);
  for (const k of state.pending.keys()) if (k <= stats.seq) state.pending.delete(k);
  if (!state.streaming) { bitmap.close(); return; }
  ctxB.drawImage(bitmap, 0, 0); bitmap.close();
  if (entry) {
    drawInput(entry.img);
    if (entry.orig) ctxOrig.drawImage(entry.orig, 0, 0);
  }
  drawSpikes(mask);
  stage.classList.remove("waiting-out");
  report(stats, entry);
  window.lastStats = stats;
  if (state.everyFrame) stepFile(); else fill();
}

// ---------- spikes ----------
const spkImg = ctxSpk.createImageData(TW, TH);
function drawSpikes(mask) {
  const h = state.heat, d = spkImg.data;
  for (let i = 0; i < h.length; i++) {
    h[i] = Math.max(h[i] * 0.3, mask[i]);
    d[4 * i] = ORANGE[0]; d[4 * i + 1] = ORANGE[1]; d[4 * i + 2] = ORANGE[2];
    d[4 * i + 3] = Math.round(Math.min(0.62, h[i] * 0.62) * 255);
  }
  ctxSpk.putImageData(spkImg, 0, 0);
}

// ---------- readouts ----------
const spark = $("spark"), sctx = spark.getContext("2d");
function report(s, entry) {
  const now = performance.now();
  state.shown.push(now);
  while (state.shown.length && now - state.shown[0] > 2000) state.shown.shift();
  const fps = state.shown.length > 1 ? (state.shown.length - 1) / ((now - state.shown[0]) / 1000) : 0;
  $("sFps").textContent = fps ? fps.toFixed(1) : "–";
  $("sLat").textContent = entry ? Math.round(now - entry.t) : "–";
  $("sTiles").textContent = `${Math.round(s.active * 100)}%`;
  $("sG").textContent = s.g.toFixed(1);
  $("sGLabel").textContent = s.mode === "fast" ? "G / frame · tiles" : "G / frame · events";
  state.gHist.push(s.g); if (state.gHist.length > 120) state.gHist.shift();
  drawSpark();
}
function drawSpark() {
  const r = devicePixelRatio || 1, w = spark.clientWidth * r, h = spark.clientHeight * r;
  if (spark.width !== w) { spark.width = w; spark.height = h; }
  sctx.clearRect(0, 0, w, h);
  const top = Math.max(state.denseG, ...state.gHist), n = 120;
  sctx.beginPath();
  state.gHist.forEach((g, i) => {
    const x = (i + n - state.gHist.length) / (n - 1) * w, y = h - 2 * r - (g / top) * (h - 4 * r);
    i ? sctx.lineTo(x, y) : sctx.moveTo(x, y);
  });
  sctx.strokeStyle = `rgb(${ORANGE})`; sctx.lineWidth = 1.6 * r; sctx.lineJoin = "round"; sctx.stroke();
}
function clearReadouts() {
  for (const id of ["sG", "sTiles", "sFps", "sLat"]) $(id).textContent = "–";
  state.gHist = []; state.shown = []; drawSpark();
}

// ---------- controls ----------
function toast(text) {
  const t = $("toast"); t.textContent = text; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 4200);
}

function resetModel() {
  state.heat.fill(0); state.pending.clear(); state.lastSeq = -1; state.inflight = 0;
  if (state.connected) state.ws.send(JSON.stringify({ type: "reset" }));
  clearReadouts();
}

function setStreaming(on) {
  state.streaming = on && !!state.kind;
  $("downscale").classList.toggle("on", state.streaming);
  $("downscale").innerHTML = state.streaming ? "Original <span class=\"arrow\">↑</span>" : "Downscale <span class=\"arrow\">→ 180p</span>";
  stage.classList.toggle("raw", !state.streaming);
  if (state.streaming) {
    resetModel();
    stage.classList.add("waiting-out");
    ctxB.clearRect(0, 0, OW, OH);
    if (state.everyFrame) stepFile(); else if (state.kind === "file" && video.paused) video.play().catch(() => {});
  } else {
    stage.classList.remove("waiting-out");
    if (state.kind === "file" && video.paused) video.play().catch(() => {});
  }
  updateLabels();
}

function updateLabels() {
  const [w, h] = sourceSize();
  $("pillA").textContent = !state.streaming ? `Source ${h ? Math.round(Math.min(h, w * 9 / 16)) + "p" : ""}`
    : state.cmp === "source" ? "Source" : state.cmp === "nearest" ? "Input 180p · pixels" : "Input 180p · bicubic";
  $("pillB").innerHTML = `<i class="dot"></i>DeltaSR 720p`;
}

function stopSource() {
  setStreaming(false);
  if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
  if (state.objectURL) { URL.revokeObjectURL(state.objectURL); state.objectURL = null; }
  video.removeAttribute("src"); video.load();
}

async function useCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    stopSource();
    state.kind = "camera"; video.srcObject = stream; video.loop = false;
    await video.play();
    onSourceReady();
  } catch (e) { toast(`Camera unavailable: ${e.message || e.name}`); }
}

function useURL(url, kind = "file") {
  stopSource();
  state.kind = kind; video.srcObject = null; video.loop = true; video.src = url;
  video.addEventListener("loadeddata", () => { video.play().catch(() => {}); onSourceReady(); }, { once: true });
}
function useFile(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  useURL(url); state.objectURL = url;
}
video.addEventListener("error", () => { if (video.getAttribute("src")) toast("This video could not be decoded by the browser"); });

function onSourceReady() {
  document.body.classList.add("has-source");
  $("everyFrame").disabled = state.kind !== "file";
  if (state.kind !== "file") { state.everyFrame = false; $("everyFrame").classList.remove("on"); }
  $("downscale").disabled = false;
  setStreaming(true);
}

function pick(src) {
  if (src === "camera") useCamera();
  else if (src === "file") $("fileInput").click();
  else if (src === "url") { $("urlBox").classList.toggle("open"); $("urlInput").focus(); }
}
document.querySelectorAll("[data-src]").forEach((b) => b.addEventListener("click", () => pick(b.dataset.src)));
$("fileInput").addEventListener("change", (e) => { useFile(e.target.files[0]); e.target.value = ""; });
$("urlGo").addEventListener("click", loadURL);
$("urlInput").addEventListener("keydown", (e) => { if (e.key === "Enter") loadURL(); if (e.key === "Escape") $("urlBox").classList.remove("open"); });
function loadURL() {
  const u = $("urlInput").value.trim(); if (!u) return;
  $("urlBox").classList.remove("open");
  useURL(`/proxy?url=${encodeURIComponent(u)}`);
}

$("downscale").disabled = true;
$("downscale").addEventListener("click", () => {
  if (state.replaced) { state.replaced = false; connect(); }
  setStreaming(!state.streaming);
});

function setView(v) {
  state.view = v;
  stage.classList.toggle("view-wipe", v === "wipe"); stage.classList.toggle("view-side", v === "side");
  document.querySelectorAll("#view button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
}
document.querySelectorAll("#view button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

function setCompare(c) {
  state.cmp = c;
  stage.classList.toggle("cmp-source", c === "source");
  document.querySelectorAll("#compare button").forEach((b) => b.classList.toggle("on", b.dataset.cmp === c));
  updateLabels();
}
document.querySelectorAll("#compare button").forEach((b) => b.addEventListener("click", () => setCompare(b.dataset.cmp)));

function setSpikes(on) { state.spikes = on; stage.classList.toggle("spikes-on", on); $("spikes").classList.toggle("on", on); }
$("spikes").addEventListener("click", () => setSpikes(!state.spikes));

function setMode(mode, send = true) {
  state.mode = mode;
  document.querySelectorAll("#engine button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  if (send && state.connected) { state.ws.send(JSON.stringify({ type: "mode", value: mode })); resetModel(); }
}
document.querySelectorAll("#engine button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

$("everyFrame").disabled = true;
$("everyFrame").addEventListener("click", () => {
  state.everyFrame = !state.everyFrame; $("everyFrame").classList.toggle("on", state.everyFrame);
  if (state.everyFrame) stepFile(); else if (state.kind === "file") video.play().catch(() => {});
});

$("reset").addEventListener("click", resetModel);

let tauTimer = null;
function setTau(v, send = true) {
  const el = $("tau"); el.value = v;
  $("tauVal").textContent = Number(v).toFixed(1);
  el.style.setProperty("--fill", `${((v - 1) / 7) * 100}%`);
  if (send && state.connected) {
    clearTimeout(tauTimer);
    tauTimer = setTimeout(() => state.ws.send(JSON.stringify({ type: "tau", value: Number(v) })), 40);
  }
}
$("tau").addEventListener("input", (e) => setTau(e.target.value));

// wipe handle
let dragging = false;
function moveWipe(x) {
  const r = stage.getBoundingClientRect();
  const p = Math.min(100, Math.max(0, ((x - r.left) / r.width) * 100));
  stage.style.setProperty("--wipe", `${p}%`);
}
$("handle").addEventListener("pointerdown", (e) => { dragging = true; e.target.setPointerCapture?.(e.pointerId); });
stage.addEventListener("pointerdown", (e) => {
  if (state.view === "wipe" && state.streaming && !e.target.closest(".empty")) { dragging = true; moveWipe(e.clientX); }
});
window.addEventListener("pointermove", (e) => { if (dragging) moveWipe(e.clientX); });
window.addEventListener("pointerup", () => { dragging = false; });

// drag & drop
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; document.body.classList.add("dragging"); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
  const file = [...(e.dataTransfer?.files || [])].find((f) => f.type.startsWith("video/") || /\.(mp4|webm|mov|m4v|mkv)$/i.test(f.name));
  if (file) useFile(file);
  else { const u = e.dataTransfer?.getData("text/uri-list") || e.dataTransfer?.getData("text/plain"); if (u && /^https?:/.test(u)) useURL(`/proxy?url=${encodeURIComponent(u.trim())}`); }
});

// keys
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
  if (e.key === " ") { e.preventDefault(); if (state.kind) setStreaming(!state.streaming); }
  else if (e.key === "s") setSpikes(!state.spikes);
  else if (e.key === "r") resetModel();
  else if (e.key === "v") setView(state.view === "wipe" ? "side" : "wipe");
});

connect();
setTau(2, false);
requestAnimationFrame(pump);
