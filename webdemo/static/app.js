const elements = {
  runtimeBadge: document.querySelector("#runtimeBadge"),
  runtimeLabel: document.querySelector("#runtimeLabel"),
  clearBtn: document.querySelector("#clearBtn"),
  settingsBtn: document.querySelector("#settingsBtn"),
  voiceStage: document.querySelector("#voiceStage"),
  voiceCanvas: document.querySelector("#voiceCanvas"),
  stageKicker: document.querySelector("#stageKicker"),
  stageTitle: document.querySelector("#stageTitle"),
  stageDetail: document.querySelector("#stageDetail"),
  conversation: document.querySelector("#conversation"),
  transportMetric: document.querySelector("#transportMetric"),
  vadMetric: document.querySelector("#vadMetric"),
  latencyMetric: document.querySelector("#latencyMetric"),
  frameMetric: document.querySelector("#frameMetric"),
  callClock: document.querySelector("#callClock"),
  levelValue: document.querySelector("#levelValue"),
  levelBar: document.querySelector("#levelBar"),
  phaseAudio: document.querySelector("#phaseAudio"),
  phaseCodec: document.querySelector("#phaseCodec"),
  phaseTaste: document.querySelector("#phaseTaste"),
  audioPhaseDetail: document.querySelector("#audioPhaseDetail"),
  codecPhaseDetail: document.querySelector("#codecPhaseDetail"),
  tastePhaseDetail: document.querySelector("#tastePhaseDetail"),
  rawTrace: document.querySelector("#rawTrace"),
  muteBtn: document.querySelector("#muteBtn"),
  callBtn: document.querySelector("#callBtn"),
  interruptBtn: document.querySelector("#interruptBtn"),
  settingsDialog: document.querySelector("#settingsDialog"),
  vadThresholdInput: document.querySelector("#vadThresholdInput"),
  vadThresholdOutput: document.querySelector("#vadThresholdOutput"),
  vadSilenceInput: document.querySelector("#vadSilenceInput"),
  vadSilenceOutput: document.querySelector("#vadSilenceOutput"),
  maxTokensInput: document.querySelector("#maxTokensInput"),
  maxTokensOutput: document.querySelector("#maxTokensOutput"),
  fastLiveInput: document.querySelector("#fastLiveInput"),
  resetSettingsBtn: document.querySelector("#resetSettingsBtn"),
  applySettingsBtn: document.querySelector("#applySettingsBtn"),
  toast: document.querySelector("#toast"),
};

const TARGET_SAMPLE_RATE = 16_000;
const VAD_PROFILE_VERSION = 2;
const PCM_PACKET_MAGIC = [0x53, 0x54, 0x50, 0x43];
const PCM_PACKET_VERSION = 1;
const PCM_PACKET_HEADER_BYTES = 32;
const DEFAULT_SETTINGS = Object.freeze({
  vadThreshold: 0.025,
  vadSilenceMs: 700,
  maxNewTokens: 2048,
  fastLive: false,
  vadProfileVersion: VAD_PROFILE_VERSION,
});

const state = {
  config: null,
  socket: null,
  reconnectTimer: null,
  runtimeReady: false,
  transportReady: false,
  callActive: false,
  muted: false,
  processing: false,
  mediaStream: null,
  audioContext: null,
  captureSource: null,
  captureFilter: null,
  captureNode: null,
  silentGain: null,
  outputAnalyser: null,
  analyserData: null,
  pcmPlayerNode: null,
  pcmWorkletPromise: null,
  pcmPlaybackActive: false,
  pendingPcmChunks: new Map(),
  micLevel: 0,
  outputLevel: 0,
  callStartedAt: null,
  clockTimer: null,
  responses: new Map(),
  toolStatuses: new Map(),
  currentRequestId: null,
  playbackEpoch: 0,
  playbackSources: new Set(),
  pendingPlaybackCount: 0,
  nextPlaybackTime: 0,
  settings: { ...DEFAULT_SETTINGS },
};

function appBaseUrl() {
  return new URL("./", window.location.href);
}

function appUrl(path) {
  return new URL(String(path).replace(/^\//, ""), appBaseUrl()).toString();
}

function websocketUrl(path) {
  const url = new URL(String(path).replace(/^\//, ""), appBaseUrl());
  url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

function refreshIcons(root = document) {
  if (window.lucide) window.lucide.createIcons({ root });
}

function setButtonIcon(button, name) {
  const icon = document.createElement("i");
  icon.dataset.lucide = name;
  button.replaceChildren(icon);
  refreshIcons(button);
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => {
    elements.toast.classList.remove("visible");
  }, 2800);
}

function setStage(stageState, title, detail, kicker) {
  elements.voiceStage.dataset.state = stageState;
  elements.stageTitle.textContent = title;
  elements.stageDetail.textContent = detail;
  elements.stageKicker.textContent = kicker;
}

function setPhase(element, phaseState) {
  element.dataset.state = phaseState;
}

function resetPipeline() {
  setPhase(elements.phaseAudio, "idle");
  setPhase(elements.phaseCodec, "idle");
  setPhase(elements.phaseTaste, "idle");
  elements.audioPhaseDetail.textContent = "16 kHz PCM";
  elements.codecPhaseDetail.textContent = "等待 SAY";
  elements.tastePhaseDetail.textContent = "24 kHz waveform";
}

function updateControls() {
  const canCall = state.runtimeReady && state.transportReady;
  elements.callBtn.disabled = !canCall;
  elements.muteBtn.disabled = !state.callActive;
  elements.interruptBtn.disabled = !state.callActive || (!state.processing && !state.playbackSources.size);
  elements.clearBtn.disabled = !state.transportReady;
}

function setRuntimeStatus(runtime) {
  const runtimeState = runtime?.state || "loading";
  state.runtimeReady = Boolean(runtime?.ready);
  elements.runtimeBadge.className = `runtime-badge ${runtimeState === "ready" ? "ready" : runtimeState === "error" ? "error" : "loading"}`;
  elements.runtimeLabel.textContent = runtimeState === "ready"
    ? "模型就緒"
    : runtimeState === "error"
      ? "載入失敗"
      : runtime?.detail || "模型載入中";

  if (!state.callActive) {
    if (runtimeState === "ready") setStage("idle", "STITCH-S Live", "語音模型已就緒", "NATIVE AUDIO");
    else if (runtimeState === "error") setStage("error", "模型載入失敗", runtime?.error || "請檢查伺服器", "RUNTIME ERROR");
    else setStage("idle", "STITCH-S Live", runtime?.detail || "等待模型就緒", "LOADING");
  }
  updateControls();
}

async function pollRuntime() {
  try {
    const response = await fetch(appUrl("api/status"), { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    setRuntimeStatus(await response.json());
  } catch (error) {
    setRuntimeStatus({ state: "error", error: error.message, ready: false });
  }
}

function connectSocket() {
  if (state.socket && [WebSocket.OPEN, WebSocket.CONNECTING].includes(state.socket.readyState)) return;
  window.clearTimeout(state.reconnectTimer);
  const socket = new WebSocket(websocketUrl("ws/live"));
  socket.binaryType = "arraybuffer";
  state.socket = socket;
  elements.transportMetric.textContent = "連線中";

  socket.addEventListener("open", () => {
    state.transportReady = true;
    elements.transportMetric.textContent = "WebSocket";
    updateControls();
  });

  socket.addEventListener("message", (event) => {
    if (typeof event.data === "string") {
      handleServerEvent(JSON.parse(event.data));
      return;
    }
    if (event.data instanceof ArrayBuffer) {
      handlePcmPacket(event.data);
    }
  });

  socket.addEventListener("close", () => {
    if (state.socket === socket) state.socket = null;
    state.transportReady = false;
    elements.transportMetric.textContent = "已中斷";
    if (state.callActive) stopCall(false);
    updateControls();
    state.reconnectTimer = window.setTimeout(connectSocket, 1600);
  });

  socket.addEventListener("error", () => {
    elements.transportMetric.textContent = "錯誤";
  });
}

function sendJson(payload) {
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) return false;
  state.socket.send(JSON.stringify(payload));
  return true;
}

function sessionPayload() {
  return {
    type: "session.start",
    audio: {
      sampleRate: TARGET_SAMPLE_RATE,
      channels: 1,
      format: "s16le",
      vadThreshold: state.settings.vadThreshold,
      speechStartMs: 180,
      silenceMs: state.settings.vadSilenceMs,
      preRollMs: 240,
      minUtteranceMs: 360,
      maxUtteranceMs: 30_000,
    },
    settings: {
      maxNewTokens: state.settings.maxNewTokens,
      seed: 0,
      topK: 25,
      topP: 0.8,
      temperature: 1,
      maxUnitTextRatio: 15,
      silenceMs: 80,
      fastLive: state.settings.fastLive,
    },
  };
}

async function ensureAudioContext() {
  if (!state.audioContext || state.audioContext.state === "closed") {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    state.audioContext = new AudioContextClass({ latencyHint: "interactive" });
    state.outputAnalyser = state.audioContext.createAnalyser();
    state.outputAnalyser.fftSize = 512;
    state.outputAnalyser.smoothingTimeConstant = 0.72;
    state.outputAnalyser.connect(state.audioContext.destination);
    state.analyserData = new Float32Array(state.outputAnalyser.fftSize);
    state.pcmWorkletPromise = initializePcmWorklet(state.audioContext);
  }
  if (state.audioContext.state === "suspended") await state.audioContext.resume();
  await state.pcmWorkletPromise;
  return state.audioContext;
}

async function initializePcmWorklet(context) {
  if (!context.audioWorklet) {
    throw new Error("此瀏覽器不支援 AudioWorklet");
  }
  await context.audioWorklet.addModule(
    appUrl("static/pcm-player-worklet.js?v=3"),
  );
  if (context !== state.audioContext) return;
  const node = new AudioWorkletNode(context, "stitch-pcm-jitter-player", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    processorOptions: {
      prebufferMs: 80,
      startupDelayMs: 240,
    },
  });
  node.port.onmessage = (event) => {
    const message = event.data || {};
    if (message.type === "started") {
      state.pcmPlaybackActive = true;
    } else if (message.type === "drain") {
      state.pcmPlaybackActive = false;
      updatePlaybackIdleState();
    }
    updateControls();
  };
  node.connect(state.outputAnalyser);
  state.pcmPlayerNode = node;
}

function downsampleBuffer(buffer, inputRate, outputRate) {
  if (outputRate === inputRate) return new Float32Array(buffer);
  if (outputRate > inputRate) throw new Error("輸入取樣率低於 16 kHz");
  const ratio = inputRate / outputRate;
  const length = Math.max(1, Math.round(buffer.length / ratio));
  const output = new Float32Array(length);
  let inputOffset = 0;
  for (let outputOffset = 0; outputOffset < length; outputOffset += 1) {
    const nextOffset = Math.min(buffer.length, Math.round((outputOffset + 1) * ratio));
    let total = 0;
    let count = 0;
    for (; inputOffset < nextOffset; inputOffset += 1) {
      total += buffer[inputOffset];
      count += 1;
    }
    output[outputOffset] = count ? total / count : 0;
  }
  return output;
}

function floatToPcm16(samples) {
  const pcm = new DataView(new ArrayBuffer(samples.length * 2));
  for (let index = 0; index < samples.length; index += 1) {
    const value = Math.max(-1, Math.min(1, samples[index]));
    pcm.setInt16(index * 2, value < 0 ? value * 0x8000 : value * 0x7fff, true);
  }
  return pcm;
}

function updateMicLevel(samples) {
  let energy = 0;
  for (let index = 0; index < samples.length; index += 1) energy += samples[index] * samples[index];
  const rms = Math.sqrt(energy / Math.max(samples.length, 1));
  state.micLevel = state.micLevel * 0.74 + rms * 0.26;
  const db = 20 * Math.log10(Math.max(state.micLevel, 0.00001));
  const percent = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
  elements.levelBar.style.width = `${percent}%`;
  elements.levelValue.textContent = db <= -59 ? "-∞ dB" : `${db.toFixed(0)} dB`;
}

async function startCall() {
  if (!state.runtimeReady || !state.transportReady || state.callActive) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showToast("此瀏覽器或連線環境無法使用麥克風");
    return;
  }
  try {
    const context = await ensureAudioContext();
    const supported = navigator.mediaDevices.getSupportedConstraints?.() || {};
    const audioConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: false,
    };
    if (supported.voiceIsolation) audioConstraints.voiceIsolation = true;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: audioConstraints,
    });
    state.mediaStream = stream;
    state.captureSource = context.createMediaStreamSource(stream);
    state.captureFilter = context.createBiquadFilter();
    state.captureFilter.type = "highpass";
    state.captureFilter.frequency.value = 90;
    state.captureFilter.Q.value = Math.SQRT1_2;
    state.captureNode = context.createScriptProcessor(1024, 1, 1);
    state.silentGain = context.createGain();
    state.silentGain.gain.value = 0;
    state.captureSource.connect(state.captureFilter);
    state.captureFilter.connect(state.captureNode);
    state.captureNode.connect(state.silentGain);
    state.silentGain.connect(context.destination);

    state.captureNode.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      updateMicLevel(input);
      if (!state.callActive || state.muted) return;
      if (!state.socket || state.socket.readyState !== WebSocket.OPEN) return;
      if (state.socket.bufferedAmount > 512_000) return;
      const downsampled = downsampleBuffer(input, context.sampleRate, TARGET_SAMPLE_RATE);
      const pcm = floatToPcm16(downsampled);
      state.socket.send(pcm.buffer);
    };

    if (!sendJson(sessionPayload())) throw new Error("WebSocket 尚未連線");
    state.callActive = true;
    state.callStartedAt = Date.now();
    state.clockTimer = window.setInterval(updateCallClock, 500);
    setButtonIcon(elements.callBtn, "phone-off");
    elements.callBtn.classList.add("active");
    elements.callBtn.title = "結束通話";
    elements.callBtn.setAttribute("aria-label", "結束通話");
    setStage("listening", "正在聽", "可直接開始說話", "LIVE");
    elements.vadMetric.textContent = "監聽中";
    updateControls();
  } catch (error) {
    releaseCapture();
    showToast(`無法開始通話：${error.message}`);
  }
}

function releaseCapture() {
  if (state.captureNode) {
    state.captureNode.onaudioprocess = null;
    try { state.captureNode.disconnect(); } catch (_) { /* already disconnected */ }
  }
  if (state.captureSource) {
    try { state.captureSource.disconnect(); } catch (_) { /* already disconnected */ }
  }
  if (state.captureFilter) {
    try { state.captureFilter.disconnect(); } catch (_) { /* already disconnected */ }
  }
  if (state.silentGain) {
    try { state.silentGain.disconnect(); } catch (_) { /* already disconnected */ }
  }
  for (const track of state.mediaStream?.getTracks() || []) track.stop();
  state.captureNode = null;
  state.captureSource = null;
  state.captureFilter = null;
  state.silentGain = null;
  state.mediaStream = null;
  state.micLevel = 0;
  elements.levelBar.style.width = "0";
  elements.levelValue.textContent = "-∞ dB";
}

function releasePcmPlayer() {
  if (state.pcmPlayerNode) {
    state.pcmPlayerNode.port.onmessage = null;
    try { state.pcmPlayerNode.disconnect(); } catch (_) { /* already disconnected */ }
  }
  state.pcmPlayerNode = null;
  state.pcmWorkletPromise = null;
  state.pcmPlaybackActive = false;
  state.pendingPcmChunks.clear();
}

async function stopCall(notifyServer = true) {
  if (!state.callActive && !state.mediaStream) return;
  if (notifyServer) sendJson({ type: "session.stop" });
  state.callActive = false;
  state.processing = false;
  releaseCapture();
  interruptPlayback();
  window.clearInterval(state.clockTimer);
  state.clockTimer = null;
  state.callStartedAt = null;
  elements.callClock.textContent = "00:00";
  setButtonIcon(elements.callBtn, "mic");
  elements.callBtn.classList.remove("active");
  elements.callBtn.title = "開始通話";
  elements.callBtn.setAttribute("aria-label", "開始通話");
  elements.vadMetric.textContent = "待機";
  setStage("idle", "STITCH-S Live", state.runtimeReady ? "語音模型已就緒" : "等待模型就緒", "NATIVE AUDIO");
  resetPipeline();
  updateControls();
  if (state.audioContext && state.audioContext.state !== "closed") {
    await state.audioContext.close();
  }
  releasePcmPlayer();
  state.audioContext = null;
  state.outputAnalyser = null;
  state.analyserData = null;
}

function toggleMute() {
  if (!state.callActive) return;
  state.muted = !state.muted;
  for (const track of state.mediaStream?.getAudioTracks() || []) track.enabled = !state.muted;
  setButtonIcon(elements.muteBtn, state.muted ? "mic-off" : "mic");
  elements.muteBtn.classList.toggle("active", state.muted);
  elements.muteBtn.title = state.muted ? "取消靜音" : "靜音";
  elements.muteBtn.setAttribute("aria-label", elements.muteBtn.title);
  elements.vadMetric.textContent = state.muted ? "已靜音" : "監聽中";
}

function updateCallClock() {
  if (!state.callStartedAt) return;
  const seconds = Math.floor((Date.now() - state.callStartedAt) / 1000);
  const minutes = Math.floor(seconds / 60).toString().padStart(2, "0");
  const remainder = (seconds % 60).toString().padStart(2, "0");
  elements.callClock.textContent = `${minutes}:${remainder}`;
}

function removeEmptyState() {
  document.querySelector("#emptyState")?.remove();
}

function makeAudioButton(url, label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "audio-button";
  button.title = label;
  button.setAttribute("aria-label", label);
  const icon = document.createElement("i");
  icon.dataset.lucide = "play";
  button.append(icon);
  button.addEventListener("click", () => playStandalone(url));
  return button;
}

function appendMessage(role, bodyText = "", pending = false) {
  removeEmptyState();
  const item = document.createElement("li");
  item.className = `message ${role}`;
  const head = document.createElement("div");
  head.className = "message-head";
  const icon = document.createElement("i");
  icon.dataset.lucide = role === "user" ? "mic" : "audio-waveform";
  const label = document.createElement("span");
  label.textContent = role === "user" ? "你" : "STITCH-S";
  head.append(icon, label);
  const body = document.createElement("div");
  body.className = `message-body${pending ? " pending" : ""}`;
  body.textContent = bodyText;
  const meta = document.createElement("div");
  meta.className = "message-meta";
  item.append(head, body, meta);
  elements.conversation.append(item);
  refreshIcons(item);
  elements.conversation.scrollTop = elements.conversation.scrollHeight;
  return { item, body, meta };
}

function appendMeta(message, text) {
  const span = document.createElement("span");
  span.textContent = text;
  message.meta.append(span);
}

function toolSummary(toolCall) {
  const fn = toolCall?.function || {};
  let args = {};
  try { args = JSON.parse(fn.arguments || "{}"); } catch (_) { /* malformed args remain hidden */ }
  const target = args.location || args.query || args.domain || "";
  return target ? `${fn.name} · ${target}` : (fn.name || "tool");
}

function appendToolStatus(message, toolCall) {
  const status = document.createElement("span");
  status.className = "tool-status pending";
  status.dataset.toolCallId = toolCall.id;
  const icon = document.createElement("i");
  icon.dataset.lucide = "cloud-sun";
  const label = document.createElement("span");
  label.textContent = toolSummary(toolCall);
  status.append(icon, label);
  message.meta.append(status);
  state.toolStatuses.set(toolCall.id, status);
  refreshIcons(status);
}

function formatSeconds(value) {
  if (!Number.isFinite(value)) return "--";
  return `${value.toFixed(value < 10 ? 2 : 1)} s`;
}

function assistantAudioActive() {
  return state.pendingPlaybackCount > 0
    || state.playbackSources.size > 0
    || state.pcmPlaybackActive;
}

function pcmChunkKey(requestId, sequence) {
  return `${requestId}:${sequence}`;
}

function registerPcmChunk(message) {
  if (message.audioTransport !== "pcm_s16le_ws_v1") {
    throw new Error(`不支援的音訊傳輸格式：${message.audioTransport || "unknown"}`);
  }
  const key = pcmChunkKey(message.requestId, message.sequence);
  state.pendingPcmChunks.set(key, {
    epoch: state.playbackEpoch,
    message,
    receivedPackets: 0,
    receivedSamples: 0,
  });
  state.pendingPlaybackCount += 1;
  updateControls();
}

function parsePcmPacket(buffer) {
  if (buffer.byteLength < PCM_PACKET_HEADER_BYTES) {
    throw new Error("PCM packet header 不完整");
  }
  const bytes = new Uint8Array(buffer);
  for (let index = 0; index < PCM_PACKET_MAGIC.length; index += 1) {
    if (bytes[index] !== PCM_PACKET_MAGIC[index]) {
      throw new Error("PCM packet magic 不符");
    }
  }
  const view = new DataView(buffer);
  const version = view.getUint8(4);
  const channels = view.getUint8(5);
  const headerBytes = view.getUint16(6, true);
  const sampleRate = view.getUint32(8, true);
  const sequence = view.getUint32(12, true);
  const sampleCount = view.getUint32(16, true);
  if (version !== PCM_PACKET_VERSION || channels !== 1) {
    throw new Error(`不支援的 PCM packet v${version}/${channels}ch`);
  }
  if (headerBytes !== PCM_PACKET_HEADER_BYTES) {
    throw new Error(`PCM header size ${headerBytes} 不符`);
  }
  if (headerBytes + sampleCount * 2 !== buffer.byteLength) {
    throw new Error("PCM packet sample count 不符");
  }
  const requestId = String.fromCharCode(...bytes.subarray(20, 32));
  return { buffer, headerBytes, requestId, sampleRate, sampleCount, sequence };
}

function resamplePcm(samples, inputRate, outputRate) {
  if (inputRate === outputRate) return samples;
  const outputLength = Math.max(1, Math.round(samples.length * outputRate / inputRate));
  const output = new Float32Array(outputLength);
  const sourceStep = inputRate / outputRate;
  for (let index = 0; index < outputLength; index += 1) {
    const position = Math.min(samples.length - 1, index * sourceStep);
    const lower = Math.floor(position);
    const upper = Math.min(samples.length - 1, lower + 1);
    const mix = position - lower;
    output[index] = samples[lower] + (samples[upper] - samples[lower]) * mix;
  }
  return output;
}

function handlePcmPacket(buffer) {
  let packet;
  try {
    packet = parsePcmPacket(buffer);
  } catch (error) {
    showToast(`PCM 音訊錯誤：${error.message}`);
    return;
  }

  const key = pcmChunkKey(packet.requestId, packet.sequence);
  const pending = state.pendingPcmChunks.get(key);
  if (!pending) return;
  if (pending.epoch !== state.playbackEpoch || !state.callActive) {
    state.pendingPcmChunks.delete(key);
    state.pendingPlaybackCount = Math.max(0, state.pendingPlaybackCount - 1);
    updateControls();
    return;
  }
  const receivedSamples = pending.receivedSamples + packet.sampleCount;
  if (pending.message.sampleRate !== packet.sampleRate
    || receivedSamples > pending.message.pcmSamples) {
    state.pendingPcmChunks.delete(key);
    state.pendingPlaybackCount = Math.max(0, state.pendingPlaybackCount - 1);
    showToast("PCM metadata 與 binary packet 不一致");
    updateControls();
    return;
  }
  if (!state.audioContext || !state.pcmPlayerNode) {
    state.pendingPcmChunks.delete(key);
    state.pendingPlaybackCount = Math.max(0, state.pendingPlaybackCount - 1);
    showToast("AudioWorklet 尚未就緒");
    updateControls();
    return;
  }

  const pcm16 = new Int16Array(
    packet.buffer,
    packet.headerBytes,
    packet.sampleCount,
  );
  const normalized = new Float32Array(packet.sampleCount);
  for (let index = 0; index < pcm16.length; index += 1) {
    normalized[index] = pcm16[index] / 32768;
  }
  const playable = resamplePcm(
    normalized,
    packet.sampleRate,
    state.audioContext.sampleRate,
  );
  state.pcmPlaybackActive = true;
  state.pcmPlayerNode.port.postMessage(
    {
      type: "push",
      requestId: packet.requestId,
      sequence: packet.sequence,
      samples: playable,
    },
    [playable.buffer],
  );
  pending.receivedSamples = receivedSamples;
  pending.receivedPackets += 1;
  if (receivedSamples === pending.message.pcmSamples) {
    state.pendingPcmChunks.delete(key);
    state.pendingPlaybackCount = Math.max(0, state.pendingPlaybackCount - 1);
    if (pending.receivedPackets !== pending.message.pcmPacketCount) {
      showToast("PCM packet 數量與 metadata 不一致");
    }
  }
  updateControls();
}

function handleServerEvent(message) {
  switch (message.type) {
    case "session.ready":
      setRuntimeStatus(message.runtime);
      break;
    case "session.started":
      setRuntimeStatus(message.runtime);
      elements.transportMetric.textContent = "PCM stream";
      break;
    case "session.stopped":
      break;
    case "vad.speech.start":
      interruptPlayback();
      elements.vadMetric.textContent = "語音中";
      setStage("speech", "正在聽", "語音輸入中", "VOICE DETECTED");
      setPhase(elements.phaseAudio, "active");
      elements.audioPhaseDetail.textContent = `${message.rms} RMS`;
      break;
    case "vad.speech.end":
      elements.vadMetric.textContent = "已斷句";
      setStage("thinking", "正在回應", `${message.durationSeconds.toFixed(1)} 秒語音`, "GEMMA AUDIO");
      setPhase(elements.phaseAudio, "done");
      setPhase(elements.phaseCodec, "active");
      elements.codecPhaseDetail.textContent = "生成 interleaved code";
      break;
    case "input.committed": {
      const user = appendMessage("user", "語音輸入");
      user.meta.append(makeAudioButton(appUrl(message.audioUrl), "播放語音輸入"));
      appendMeta(user, formatSeconds(message.durationSeconds));
      if (message.queued) appendMeta(user, "等待 GPU");
      break;
    }
    case "response.start": {
      state.processing = true;
      state.currentRequestId = message.requestId;
      const assistant = appendMessage("assistant", "", true);
      state.responses.set(message.requestId, assistant);
      setStage("thinking", "正在回應", "Gemma 正在生成語音 token", "16× FSQ");
      updateControls();
      break;
    }
    case "llm.start":
      elements.codecPhaseDetail.textContent = `${message.promptTokens} prompt tokens`;
      if (message.phase > 0) {
        if (!assistantAudioActive()) {
          setStage("thinking", "整理工具結果", "Gemma 正在生成後續語音", "TOOL RESULT");
        }
        setPhase(elements.phaseCodec, "active");
      }
      break;
    case "response.text.delta": {
      const assistant = state.responses.get(message.requestId);
      if (assistant) {
        assistant.body.textContent += message.text;
        elements.conversation.scrollTop = elements.conversation.scrollHeight;
      }
      elements.frameMetric.textContent = `${message.frames} streamed`;
      break;
    }
    case "audio.chunk": {
      setPhase(elements.phaseCodec, "done");
      setPhase(elements.phaseTaste, "active");
      elements.codecPhaseDetail.textContent = `${message.frames} frames · chunk ${message.sequence}`;
      elements.tastePhaseDetail.textContent = `${message.durationSeconds.toFixed(2)} s audio`;
      if (message.sequence === 1) elements.latencyMetric.textContent = formatSeconds(message.latencySeconds);
      setStage("speaking", "正在說話", message.text.trim() || `語音段落 ${message.sequence}`, "TASTE-S");
      try {
        registerPcmChunk(message);
      } catch (error) {
        showToast(`音訊播放失敗：${error.message}`);
      }
      break;
    }
    case "llm.result":
      elements.frameMetric.textContent = `${message.validFrames} / ${message.invalidFrames} invalid`;
      elements.rawTrace.textContent = message.phase > 0
        ? `${elements.rawTrace.textContent}\n\n--- phase ${message.phase + 1} ---\n${message.rawOutput || ""}`
        : message.rawOutput || "尚無輸出";
      if (message.firstAudioSeconds != null) elements.latencyMetric.textContent = formatSeconds(message.firstAudioSeconds);
      break;
    case "tool.call": {
      const assistant = state.responses.get(message.requestId);
      if (assistant && message.toolCall) appendToolStatus(assistant, message.toolCall);
      const name = message.toolCall?.function?.name || "工具";
      if (!assistantAudioActive()) {
        setStage("thinking", `正在呼叫 ${name}`, toolSummary(message.toolCall), "FUNCTION CALL");
      }
      elements.codecPhaseDetail.textContent = `${name} arguments ready`;
      break;
    }
    case "tool.result": {
      const status = state.toolStatuses.get(message.toolCallId);
      if (status) {
        status.classList.remove("pending");
        status.classList.add(message.ok ? "done" : "error");
        const label = status.querySelector("span");
        if (label) label.textContent += message.ok ? " · 完成" : " · 失敗";
      }
      if (!assistantAudioActive()) {
        setStage(
          "thinking",
          message.ok ? "工具結果已回傳" : "工具執行失敗",
          message.ok ? "交回 Gemma 組織回覆" : "交回 Gemma 處理錯誤",
          "TOOL RESULT",
        );
      }
      break;
    }
    case "tool.loop.limit":
      showToast(`工具迴圈已達 ${message.maxToolRounds} 輪上限`);
      break;
    case "response.complete": {
      const assistant = state.responses.get(message.requestId);
      if (assistant) {
        if (!assistant.body.textContent && message.speechText) assistant.body.textContent = message.speechText;
        assistant.body.classList.remove("pending");
        if (message.cancelled) assistant.item.classList.add("interrupted");
        appendMeta(assistant, `${message.validFrames} frames`);
        appendMeta(assistant, `${message.tokensPerSecond.toFixed(1)} tok/s`);
        if (message.toolRounds) appendMeta(assistant, `${message.toolRounds} tool call${message.toolRounds > 1 ? "s" : ""}`);
        if (message.audioUrl) assistant.meta.prepend(makeAudioButton(appUrl(message.audioUrl), "播放完整回覆"));
      }
      state.processing = false;
      if (state.currentRequestId === message.requestId) state.currentRequestId = null;
      setPhase(elements.phaseTaste, message.audioChunks?.length ? "done" : "idle");
      elements.tastePhaseDetail.textContent = message.audioChunks?.length
        ? `${message.audioChunks.length} chunks · ${formatSeconds(message.audioDurationSeconds)}`
        : "未產生音訊";
      if (!assistantAudioActive() && state.callActive) {
        setStage("listening", "正在聽", "可繼續說話", "LIVE");
      }
      updateControls();
      break;
    }
    case "response.interrupted":
      interruptPlayback();
      if (state.currentRequestId) state.responses.get(state.currentRequestId)?.item.classList.add("interrupted");
      setStage("listening", "正在聽", "回覆已中止", "BARGE-IN");
      break;
    case "session.cleared":
      break;
    case "error":
      if (["invalid_pcm", "invalid_session", "invalid_json"].includes(message.code)) {
        showToast(message.message || "請確認輸入格式");
        break;
      }
      state.processing = false;
      setStage("error", "推論失敗", message.message || "未知錯誤", "ERROR");
      for (const phase of [elements.phaseAudio, elements.phaseCodec, elements.phaseTaste]) {
        if (phase.dataset.state === "active") phase.dataset.state = "error";
      }
      showToast(message.message || "未知錯誤");
      updateControls();
      break;
    default:
      break;
  }
}

async function decodeAudioUrl(url) {
  const context = await ensureAudioContext();
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`audio HTTP ${response.status}`);
  const bytes = await response.arrayBuffer();
  return context.decodeAudioData(bytes.slice(0));
}

function updatePlaybackIdleState() {
  if (assistantAudioActive()) return;
  if (state.processing) {
    setStage("thinking", "正在準備下一段", "Gemma 正在生成後續語音", "STREAMING");
  } else if (state.callActive) {
    setStage("listening", "正在聽", "可繼續說話", "LIVE");
    setPhase(elements.phaseTaste, "done");
  }
}

function scheduleBuffer(buffer, epoch, pauseSeconds = 0) {
  const context = state.audioContext;
  if (!context || epoch !== state.playbackEpoch) return;
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(state.outputAnalyser);
  const startAt = Math.max(context.currentTime + 0.045, state.nextPlaybackTime || 0);
  state.nextPlaybackTime = startAt + buffer.duration + pauseSeconds;
  state.playbackSources.add(source);
  source.onended = () => {
    state.playbackSources.delete(source);
    updatePlaybackIdleState();
    updateControls();
  };
  source.start(startAt);
  updateControls();
}

function interruptPlayback() {
  state.playbackEpoch += 1;
  state.pcmPlayerNode?.port.postMessage({ type: "reset" });
  state.pcmPlaybackActive = false;
  state.pendingPcmChunks.clear();
  for (const source of state.playbackSources) {
    try { source.stop(); } catch (_) { /* source already ended */ }
  }
  state.playbackSources.clear();
  state.pendingPlaybackCount = 0;
  state.nextPlaybackTime = state.audioContext?.currentTime || 0;
  updateControls();
}

async function playStandalone(url) {
  try {
    interruptPlayback();
    const epoch = state.playbackEpoch;
    const buffer = await decodeAudioUrl(url);
    scheduleBuffer(buffer, epoch);
  } catch (error) {
    showToast(`無法播放：${error.message}`);
  }
}

function cancelResponse() {
  interruptPlayback();
  sendJson({ type: "response.cancel" });
  if (state.currentRequestId) state.responses.get(state.currentRequestId)?.item.classList.add("interrupted");
  setStage("listening", "正在聽", "回覆已中止", "INTERRUPTED");
}

function clearConversation() {
  interruptPlayback();
  sendJson({ type: "session.clear" });
  state.responses.clear();
  state.toolStatuses.clear();
  state.currentRequestId = null;
  state.processing = false;
  elements.conversation.innerHTML = `
    <li id="emptyState" class="empty-state">
      <i data-lucide="messages-square"></i><span>新對話</span>
    </li>`;
  elements.rawTrace.textContent = "尚無輸出";
  elements.latencyMetric.textContent = "--";
  elements.frameMetric.textContent = "--";
  resetPipeline();
  if (state.callActive) setStage("listening", "正在聽", "可直接開始說話", "LIVE");
  refreshIcons(elements.conversation);
  updateControls();
}

function syncSettingsUi() {
  elements.vadThresholdInput.value = String(state.settings.vadThreshold);
  elements.vadThresholdOutput.textContent = formatVadThreshold(state.settings.vadThreshold);
  elements.vadSilenceInput.value = String(state.settings.vadSilenceMs);
  elements.vadSilenceOutput.textContent = `${state.settings.vadSilenceMs} ms`;
  elements.maxTokensInput.value = String(state.settings.maxNewTokens);
  elements.maxTokensOutput.textContent = String(state.settings.maxNewTokens);
  elements.fastLiveInput.checked = state.settings.fastLive;
}

function applySettings() {
  state.settings.vadThreshold = Number(elements.vadThresholdInput.value);
  state.settings.vadSilenceMs = Number(elements.vadSilenceInput.value);
  state.settings.maxNewTokens = Number(elements.maxTokensInput.value);
  state.settings.fastLive = elements.fastLiveInput.checked;
  state.settings.vadProfileVersion = VAD_PROFILE_VERSION;
  window.localStorage.setItem("stitch-s-live-settings", JSON.stringify(state.settings));
  if (state.callActive) sendJson(sessionPayload());
}

function loadSettings() {
  try {
    const stored = JSON.parse(window.localStorage.getItem("stitch-s-live-settings") || "null");
    if (stored && typeof stored === "object") {
      Object.assign(state.settings, stored);
      if (state.settings.maxNewTokens === 1024) state.settings.maxNewTokens = 2048;
      state.settings.maxNewTokens = Math.min(state.settings.maxNewTokens, 2048);
      if (stored.vadProfileVersion !== VAD_PROFILE_VERSION) {
        state.settings.vadThreshold = DEFAULT_SETTINGS.vadThreshold;
        state.settings.vadSilenceMs = DEFAULT_SETTINGS.vadSilenceMs;
      }
      state.settings.vadProfileVersion = VAD_PROFILE_VERSION;
      delete state.settings.liveChunkMaxFrames;
    }
  } catch (_) {
    window.localStorage.removeItem("stitch-s-live-settings");
  }
  syncSettingsUi();
}

function bindSettingsOutput(input, output, formatter = (value) => value) {
  input.addEventListener("input", () => { output.textContent = formatter(input.value); });
}

function formatVadThreshold(value) {
  const db = 20 * Math.log10(Math.max(Number(value), 0.00001));
  return `${db.toFixed(0)} dB`;
}

function drawVoiceCanvas() {
  const canvas = elements.voiceCanvas;
  const bounds = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(bounds.width * ratio));
  const height = Math.max(1, Math.round(bounds.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, bounds.width, bounds.height);

  if (
    state.outputAnalyser
    && (state.playbackSources.size || state.pcmPlaybackActive)
    && state.analyserData
  ) {
    state.outputAnalyser.getFloatTimeDomainData(state.analyserData);
    let energy = 0;
    for (const value of state.analyserData) energy += value * value;
    state.outputLevel = Math.sqrt(energy / state.analyserData.length);
  } else {
    state.outputLevel *= 0.82;
  }

  const stageState = elements.voiceStage.dataset.state;
  const rawLevel = stageState === "speaking" ? state.outputLevel : state.micLevel;
  const activity = Math.min(1, rawLevel * 13);
  const bars = Math.max(32, Math.min(72, Math.floor(bounds.width / 14)));
  const availableWidth = Math.min(bounds.width * 0.78, 780);
  const gap = 4;
  const barWidth = Math.max(2, (availableWidth - gap * (bars - 1)) / bars);
  const startX = (bounds.width - availableWidth) / 2;
  const centerY = bounds.height / 2;
  const time = performance.now() / 480;
  context.lineCap = "round";
  context.lineWidth = barWidth;
  context.strokeStyle = stageState === "thinking" ? "rgba(228,174,85,0.55)" : "rgba(71,209,170,0.55)";
  context.beginPath();
  for (let index = 0; index < bars; index += 1) {
    const normalized = index / Math.max(bars - 1, 1);
    const envelope = Math.sin(normalized * Math.PI);
    const idle = stageState === "thinking" ? (Math.sin(time + index * 0.31) + 1) * 3 : 2;
    const amplitude = idle + activity * envelope * bounds.height * (0.16 + 0.08 * Math.sin(time * 1.7 + index));
    const x = startX + index * (barWidth + gap) + barWidth / 2;
    const textClearance = Math.min(245, bounds.width * 0.29);
    if (Math.abs(x - bounds.width / 2) < textClearance) continue;
    context.moveTo(x, centerY - amplitude);
    context.lineTo(x, centerY + amplitude);
  }
  context.stroke();
  window.requestAnimationFrame(drawVoiceCanvas);
}

async function loadConfig() {
  const response = await fetch(appUrl("api/config"), { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  state.config = await response.json();
}

function bindEvents() {
  elements.callBtn.addEventListener("click", () => {
    if (state.callActive) stopCall(true);
    else startCall();
  });
  elements.muteBtn.addEventListener("click", toggleMute);
  elements.interruptBtn.addEventListener("click", cancelResponse);
  elements.clearBtn.addEventListener("click", clearConversation);
  elements.settingsBtn.addEventListener("click", () => {
    syncSettingsUi();
    elements.settingsDialog.showModal();
  });
  elements.resetSettingsBtn.addEventListener("click", () => {
    Object.assign(state.settings, DEFAULT_SETTINGS);
    syncSettingsUi();
  });
  elements.settingsDialog.addEventListener("close", applySettings);
  bindSettingsOutput(elements.vadThresholdInput, elements.vadThresholdOutput, formatVadThreshold);
  bindSettingsOutput(elements.vadSilenceInput, elements.vadSilenceOutput, (value) => `${value} ms`);
  bindSettingsOutput(elements.maxTokensInput, elements.maxTokensOutput);
  window.addEventListener("beforeunload", () => {
    if (state.callActive) sendJson({ type: "session.stop" });
    releaseCapture();
  });
}

async function initialize() {
  refreshIcons();
  loadSettings();
  bindEvents();
  resetPipeline();
  connectSocket();
  try {
    await loadConfig();
  } catch (error) {
    showToast(`設定載入失敗：${error.message}`);
  }
  await pollRuntime();
  window.setInterval(pollRuntime, 2000);
  window.requestAnimationFrame(drawVoiceCanvas);
}

initialize();
