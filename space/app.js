// ==============================================================================
// app.js — Myanmar Phone Number ASR · static Hugging Face Space demo
//
//   mic / file -> 16 kHz mono float32 -> ONNX audio.int8 graph (WASM, in browser)
//   -> 21-token constrained CTC decoding -> Myanmar phone parser -> digits
//
// This is a faithful JavaScript port of predict_onnx.py (same allowed token ids,
// same token table, same tokens_to_digits() parser, same 09xxxxxxxxx validator).
// No server, no PyTorch: the model is fetched once from the HF model repo and
// cached by the browser; audio never leaves the device.
// ==============================================================================
"use strict";

const MODEL_URL =
  "https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/onnx/myanmar_phone_asr_v3.audio.int8.onnx";
const ORT_VERSION = "1.31.1";
const SAMPLE_RATE = 16000;
const MIN_SAMPLES = Math.round(0.3 * SAMPLE_RATE); // 4800
const BLANK_ID = 0;

// 21-token constrained CTC set (generated from base_model/vocab.json)
const ALLOWED_IDS = [0, 50, 238, 252, 351, 358, 361, 464, 611, 716, 788, 921, 1045, 1131, 1888, 1978, 2083, 2095, 2179, 2323, 2338];
const ID2TOKEN = {
  0: "<blank>", 50: "ကိုး", 238: "ခါ", 252: "ခု", 351: "ခြောက်", 358: "ခွင်", 361: "ခွန်",
  464: "ငါး", 611: "ဆယ်", 716: "ည", 788: "တစ်", 921: "ထောင်", 1045: "နစ်", 1131: "နှစ်",
  1888: "ရာ", 1978: "ရှစ်", 2083: "လုံး", 2095: "လေး", 2179: "ဝ", 2323: "သု", 2338: "သုံး",
};

// ------------------------------------------------------------------------------
// Myanmar phone-number parser (port of phone_rules.tokens_to_digits)
// ------------------------------------------------------------------------------
const DIGIT_SYLLABLES = {
  0: ["သု", "ည"], 1: ["တစ်"], 2: ["နှစ်"], 3: ["သုံး"], 4: ["လေး"],
  5: ["ငါး"], 6: ["ခြောက်"], 7: ["ခု", "နှစ်"], 8: ["ရှစ်"], 9: ["ကိုး"],
};
const SINGLE = {};
for (const [d, syls] of Object.entries(DIGIT_SYLLABLES)) {
  if (syls.length === 1) SINGLE[syls[0]] = String(d);
}
const MERGED = { "ခုနှစ်": 7, "ခွင်": 7, "ခွန်": 7, "ဝ": 0, "နစ်": 7 };
const PLACE = { "ဆယ်": "0", "ရာ": "00", "ထောင်": "000" };
const REPEAT = new Set(["လုံး", "ခါ"]);
const PHONE_RE = /^09\d{7,9}$/;

function tokensToDigits(tokens) {
  const out = [];
  const unknown = [];
  let i = 0;
  while (i < tokens.length) {
    const t = tokens[i];
    if (t === "သု" && i + 1 < tokens.length && tokens[i + 1] === "ည") {
      out.push("0"); i += 2; continue;
    }
    if (t === "ခု" && i + 1 < tokens.length && (tokens[i + 1] === "နှစ်" || tokens[i + 1] === "နစ်")) {
      out.push("7"); i += 2; continue;
    }
    if (Object.prototype.hasOwnProperty.call(MERGED, t)) {
      out.push(String(MERGED[t])); i += 1; continue;
    }
    if (Object.prototype.hasOwnProperty.call(SINGLE, t)) {
      out.push(SINGLE[t]); i += 1; continue;
    }
    if (Object.prototype.hasOwnProperty.call(PLACE, t) && out.length) {
      out.push(PLACE[t]); i += 1; continue;
    }
    if (REPEAT.has(t) && out.length >= 2) {
      const count = parseInt(out[out.length - 1], 10);
      const base = out[out.length - 2];
      if (count >= 1 && count <= 9) {
        out.splice(out.length - 2, 2, base.repeat(count));
        i += 1; continue;
      }
    }
    unknown.push(t);
    i += 1;
  }
  return { digits: out.join(""), unknown };
}

function validatePhone(digits) {
  if (!digits) return [false, "no_digits"];
  if (!/^\d+$/.test(digits)) return [false, "non_digit"];
  if (!digits.startsWith("09")) return [false, "missing_09_prefix"];
  if (digits.length < 9) return [false, "too_short"];
  if (digits.length > 11) return [false, "too_long"];
  if (!PHONE_RE.test(digits)) return [false, "bad_format"];
  return [true, "ok"];
}

// ------------------------------------------------------------------------------
// Constrained CTC decode (port of predict_onnx.decode_logits)
//   logits: Float32Array of shape [T, 2566]
// ------------------------------------------------------------------------------
function decodeLogits(data, T, V) {
  const tokens = [];
  const confs = [];
  let prev = -1;
  for (let t = 0; t < T; t++) {
    const base = t * V;
    let best = -Infinity;
    let bestK = 0;
    for (let k = 0; k < ALLOWED_IDS.length; k++) {
      const v = data[base + ALLOWED_IDS[k]];
      if (v > best) { best = v; bestK = k; }
    }
    let sum = 0;
    for (let k = 0; k < ALLOWED_IDS.length; k++) sum += Math.exp(data[base + ALLOWED_IDS[k]] - best);
    const p = 1 / sum;
    const id = ALLOWED_IDS[bestK];
    if (id !== prev && id !== BLANK_ID) {
      const tok = ID2TOKEN[id];
      if (tok) { tokens.push(tok); confs.push(p); }
    }
    prev = id;
  }
  const { digits, unknown } = tokensToDigits(tokens);
  const conf = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
  return { digits, tokens, unknown, conf };
}

// ------------------------------------------------------------------------------
// Audio -> 16 kHz mono float32 (browser decodes wav / mp3 / m4a / webm / ogg / flac)
// ------------------------------------------------------------------------------
async function decodeTo16k(arrayBuffer) {
  const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const off = new OAC(1, 1, SAMPLE_RATE);
  const buf = await off.decodeAudioData(arrayBuffer.slice(0));
  const n = buf.length;
  const out = new Float32Array(n);
  const ch = buf.numberOfChannels;
  for (let c = 0; c < ch; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < n; i++) out[i] += d[i] / ch;
  }
  return out;
}

// ------------------------------------------------------------------------------
// Model loading (once, with progress)
// ------------------------------------------------------------------------------
let session = null;
let modelPromise = null;

function setStatus(text, kind) {
  document.getElementById("statusText").textContent = text;
  document.getElementById("dot").className = "dot" + (kind ? " " + kind : "");
}

async function fetchModelBytes() {
  const resp = await fetch(MODEL_URL);
  if (!resp.ok) throw new Error("model download failed: HTTP " + resp.status);
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const ab = await resp.arrayBuffer();
    return new Uint8Array(ab);
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let got = 0;
  const bar = document.getElementById("loadBar");
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) {
      const pct = Math.min(100, (got / total) * 100);
      bar.style.width = pct.toFixed(0) + "%";
      setStatus(`Model ဖွင့်နေတယ်… ${(got / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`, "busy");
    } else {
      setStatus(`Model ဖွင့်နေတယ်… ${(got / 1048576).toFixed(1)} MB`, "busy");
    }
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return buf;
}

async function loadModel() {
  if (session) return session;
  if (modelPromise) return modelPromise;
  modelPromise = (async () => {
    if (typeof ort === "undefined") throw new Error("ONNX Runtime Web failed to load (CDN blocked?)");
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    const bytes = await fetchModelBytes();
    setStatus("Model ကို စတင်နေတယ်… / initializing…", "busy");
    const sess = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    session = sess;
    document.getElementById("loadBar").style.width = "100%";
    setStatus("အသင့်ဖြစ်ပါပြီ — ပြောကြည့်ပါ / Ready", "ok");
    enableControls(true);
    return session;
  })();
  try {
    return await modelPromise;
  } catch (e) {
    modelPromise = null;
    throw e;
  }
}

// ------------------------------------------------------------------------------
// Inference
// ------------------------------------------------------------------------------
function enableControls(on) {
  for (const id of ["recBtn", "fileInput"]) document.getElementById(id).disabled = !on;
  for (const b of document.querySelectorAll(".ex")) b.disabled = !on;
}

let busy = false;

async function runAudio(arrayBuffer, sourceLabel) {
  if (busy) return;
  busy = true;
  enableControls(false);
  const msgEl = document.getElementById("msg");
  try {
    msgEl.textContent = "အသံ ကို ဖတ်နေတယ်… / decoding audio…";
    msgEl.className = "msg";
    const wav = await decodeTo16k(arrayBuffer);
    const dur = wav.length / SAMPLE_RATE;
    if (wav.length < MIN_SAMPLES) {
      showResult({ status: "audio_too_short", duration_s: dur, source: sourceLabel });
      return;
    }
    const sess = await loadModel();
    const tensor = new ort.Tensor("float32", wav, [1, wav.length]);
    const t0 = performance.now();
    const out = await sess.run({ audio: tensor }, ["logits"]);
    const latency = performance.now() - t0;
    const logits = out.logits;
    const [, T, V] = logits.dims;
    const dec = decodeLogits(logits.data, T, V);
    const [valid, reason] = validatePhone(dec.digits);
    showResult({
      status: "ok", valid, reason, digits: dec.digits, tokens: dec.tokens, unknown: dec.unknown,
      conf: dec.conf, duration_s: dur, latency_ms: latency, source: sourceLabel,
    });
  } catch (e) {
    console.error(e);
    showError(e);
  } finally {
    busy = false;
    enableControls(!!session);
  }
}

function showError(e) {
  document.getElementById("phone").textContent = "—";
  const badge = document.getElementById("badge");
  badge.textContent = "error";
  badge.className = "badge err";
  const msg = document.getElementById("msg");
  msg.textContent = "❌ " + (e && e.message ? e.message : String(e));
  msg.className = "msg err";
  document.getElementById("details").style.display = "none";
  document.getElementById("confBar").style.width = "0%";
  document.getElementById("confText").textContent = "—";
}

function showResult(r) {
  const phoneEl = document.getElementById("phone");
  const badge = document.getElementById("badge");
  const msg = document.getElementById("msg");
  const confBar = document.getElementById("confBar");
  const confText = document.getElementById("confText");
  const details = document.getElementById("details");

  if (r.status === "audio_too_short") {
    phoneEl.textContent = "—";
    badge.textContent = "အသံ တိုလွန်းတယ်";
    badge.className = "badge warn";
    msg.textContent = "⚠️ အသံ တိုလွန်းပါတယ် — အနည်းဆုံး 0.3 စက္ကန့် လိုပါတယ်။";
    msg.className = "msg warn";
    confBar.style.width = "0%";
    confText.textContent = "—";
    details.style.display = "none";
    return;
  }

  const confPct = Math.max(0, Math.min(100, r.conf * 100));
  confBar.style.width = confPct.toFixed(1) + "%";
  confBar.style.background = r.valid ? "var(--ok)" : "var(--warn)";
  confText.textContent = confPct.toFixed(1) + "%";

  if (r.valid) {
    phoneEl.textContent = r.digits;
    badge.textContent = "✅ မှန်ကန်တယ် / valid";
    badge.className = "badge ok";
    msg.textContent = r.conf >= 0.85
      ? `confidence ${confPct.toFixed(1)}% · ${r.duration_s.toFixed(2)} s · ${r.latency_ms.toFixed(0)} ms (in-browser)`
      : `⚠️ confidence နည်းတယ် (${confPct.toFixed(1)}%) — ပြန်ပြောကြည့်ပါ။`;
    msg.className = r.conf >= 0.85 ? "msg ok" : "msg warn";
  } else {
    phoneEl.textContent = r.digits || "—";
    badge.textContent = "⚠️ ဖုန်းနံပါတ် အပြည့်အစုံ မမှန်ပါ";
    badge.className = "badge warn";
    msg.textContent = `09 နဲ့ စပြီး ဂဏန်း ၉–၁၁ လုံး ပြောပါ။ (reason: ${r.reason})`;
    msg.className = "msg warn";
  }

  document.getElementById("dRaw").textContent = r.digits || "—";
  document.getElementById("dSyl").textContent = r.tokens.join(" ") || "—";
  document.getElementById("dDur").textContent = r.duration_s.toFixed(2) + " s";
  document.getElementById("dLat").textContent = r.latency_ms.toFixed(0) + " ms";
  document.getElementById("dUnk").textContent = r.unknown.length ? r.unknown.join(" ") : "—";
  details.style.display = "grid";
}

// ------------------------------------------------------------------------------
// Microphone recording
// ------------------------------------------------------------------------------
let mediaRecorder = null;
let recChunks = [];
let recStream = null;
let recTimer = null;
let recStart = 0;

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError(new Error("microphone not available — use Upload instead"));
    return;
  }
  recStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
    ? "audio/webm;codecs=opus"
    : (MediaRecorder.isTypeSupported("audio/mp4") ? "audio/mp4" : "");
  mediaRecorder = new MediaRecorder(recStream, mime ? { mimeType: mime } : undefined);
  recChunks = [];
  mediaRecorder.ondataavailable = (e) => { if (e.data && e.data.size) recChunks.push(e.data); };
  mediaRecorder.onstop = async () => {
    if (recStream) recStream.getTracks().forEach((t) => t.stop());
    recStream = null;
    const blob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    const ab = await blob.arrayBuffer();
    runAudio(ab, "microphone");
  };
  mediaRecorder.start();
  recStart = performance.now();
  const btn = document.getElementById("recBtn");
  btn.textContent = "⏹️ Stop";
  btn.classList.add("on");
  document.getElementById("timer").textContent = "0.0 s";
  recTimer = setInterval(() => {
    document.getElementById("timer").textContent = ((performance.now() - recStart) / 1000).toFixed(1) + " s";
  }, 100);
}

function stopRecording() {
  if (recTimer) { clearInterval(recTimer); recTimer = null; }
  const btn = document.getElementById("recBtn");
  btn.textContent = "🎙️ Record";
  btn.classList.remove("on");
  document.getElementById("timer").textContent = "";
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
}

// ------------------------------------------------------------------------------
// Wiring
// ------------------------------------------------------------------------------
document.getElementById("recBtn").addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
    return;
  }
  try {
    await startRecording();
  } catch (e) {
    showError(e);
  }
});

document.getElementById("fileInput").addEventListener("change", async (ev) => {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  const ab = await f.arrayBuffer();
  ev.target.value = "";
  runAudio(ab, f.name);
});

for (const btn of document.querySelectorAll(".ex")) {
  btn.addEventListener("click", async () => {
    try {
      const resp = await fetch(btn.dataset.src);
      if (!resp.ok) throw new Error("example fetch failed: HTTP " + resp.status);
      runAudio(await resp.arrayBuffer(), btn.dataset.src);
    } catch (e) {
      showError(e);
    }
  });
}

// start loading the model immediately
loadModel().catch((e) => {
  console.error(e);
  setStatus("Model ဖွင့်လို့ မရပါ — " + (e && e.message ? e.message : e), "err");
  document.getElementById("loadBar").style.width = "0%";
});
