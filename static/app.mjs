// Umvikana — the browser side of a LiveKit voice conversation.
//
// The page asks this server for a token (which also dispatches the agent into
// a fresh room), joins that room through the same-origin /lk proxy, publishes
// the microphone, and plays the agent back. Everything the agent says and
// hears arrives as LiveKit transcription streams; its state (listening,
// thinking, speaking) and current emotion arrive as participant attributes.
import { Room, RoomEvent, Track, ConnectionState, DisconnectReason } from './vendor/livekit-client.esm.mjs';
import { Scene } from './scene.mjs';

const $ = id => document.getElementById(id);
const el = {
  run: $('run'), runLabel: $('run-label'), hint: $('hint'), timer: $('timer'),
  phase: $('phase-label'), levelIn: $('level-in'), levelOut: $('level-out'),
  liveBadge: $('live-badge'), list: $('turn-list'), empty: $('empty'),
  notice: $('notice'), noticeText: $('notice-text'), retry: $('retry'),
  copy: $('copy'), clear: $('clear'),
  statTurns: $('stat-turns-value'), statLatency: $('stat-latency-value'),
  settings: $('settings'), microphone: $('microphone'), ttsProvider: $('tts-provider'),
  ttsVoice: $('tts-voice'), ttsVoiceHelp: $('tts-voice-help'), noise: $('noise'),
  motion: $('motion'), volume: $('volume'), announce: $('announcement'),
  emotionChip: $('emotion-chip'), muteChip: $('mute-chip'), modelsLine: $('models-line'),
  engines: { ears: $('engine-ears'), brain: $('engine-brain'), voice: $('engine-voice') },
  scene: $('scene'), sceneFallback: $('scene-fallback'),
};

const PHASE_TEXT = {
  idle: 'Ntibiratangira',
  connecting: 'Kwihuza…',
  queued: 'Imirongo yose irakoreshwa — tegereza gato…',
  waiting: 'Umvikana arimo kwinjira…',
  listening: 'Ndakumva — vuga',
  hearing: 'Arasobanukirwa ibyo wavuze…',
  thinking: 'Aratekereza…',
  speaking: 'Umvikana aravuga',
};
// LiveKit's fixed mood set (tts/_mood.py), named in Kinyarwanda.
const MOOD_RW = {
  excited: 'Yishimye cyane', happy: 'Yishimye', playful: 'Arasetsa', curious: 'Afite amatsiko',
  surprised: 'Atunguwe', hopeful: 'Afite icyizere', empathetic: 'Afite impuhwe',
  sad: 'Ababaye', angry: 'Arakaye', anxious: 'Ahangayitse', calm: 'Atuje',
};
const AGENT_JOIN_TIMEOUT = 30000;

const state = {
  room: null, running: false, phase: 'idle', startedAt: 0, timer: null,
  segments: new Map(), turns: [], latencies: [], userDoneAt: 0,
  audio: null, inputAnalyser: null, outputAnalyser: null, audioElements: new Set(),
  agentJoinTimer: null, muted: false, ttsCatalog: { gemini: [], local: [] },
};

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ------------------------------------------------------------- audio levels
function rms(analyser) {
  if (!analyser) return 0;
  const data = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(data);
  let sum = 0;
  for (const v of data) sum += v * v;
  return Math.min(1, Math.sqrt(sum / data.length) * 4);
}

function analyse(mediaStreamTrack) {
  if (!state.audio) return null;
  const source = state.audio.createMediaStreamSource(new MediaStream([mediaStreamTrack]));
  const analyser = state.audio.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);           // measured only; the <audio> element plays it
  return analyser;
}

// The 3D stage pulls both levels every frame.
const scene = Scene.create(el.scene, {
  reducedMotion,
  sampleOutput: () => {
    const input = state.muted ? 0 : rms(state.inputAnalyser);
    const output = rms(state.outputAnalyser);
    el.levelIn.style.width = `${Math.round(input * 100)}%`;
    el.levelOut.style.width = `${Math.round(output * 100)}%`;
    scene?.setLevels(input, undefined);
    return output;
  },
});
if (scene) scene.start();
else { el.scene.hidden = true; el.sceneFallback.hidden = false; }

// ------------------------------------------------------------------ helpers
const announce = message => { el.announce.textContent = message; };

function setPhase(phase, message) {
  state.phase = phase;
  const visual = { connecting: 'thinking', queued: 'thinking', waiting: 'thinking',
    hearing: 'thinking' }[phase] || phase;
  document.body.dataset.phase = visual;
  el.phase.textContent = message || PHASE_TEXT[phase] || '';
  scene?.setPhase(visual);
}

function showNotice(message, retry = false) {
  el.noticeText.textContent = message;
  el.notice.hidden = false;
  el.retry.hidden = !retry;
  announce(message);
}
const clearNotice = () => { el.notice.hidden = true; el.retry.hidden = true; };

function setRunning(running) {
  state.running = running;
  el.run.classList.toggle('active', running);
  el.runLabel.textContent = running ? 'Soza ikiganiro' : 'Tangira ikiganiro';
  el.run.setAttribute('aria-label', el.runLabel.textContent);
  el.liveBadge.textContent = running ? 'KIRAKOMEJE' : 'GUHAGARARA';
  el.liveBadge.classList.toggle('live', running);
  el.muteChip.disabled = !running;
  el.ttsProvider.disabled = running;
  el.ttsVoice.disabled = running;
}

function savedTtsChoice() {
  try { return JSON.parse(localStorage.getItem('umvikana-tts') || '{}'); }
  catch { return {}; }
}

function saveTtsChoice() {
  try {
    localStorage.setItem('umvikana-tts', JSON.stringify({
      provider: el.ttsProvider.value, voice: el.ttsVoice.value,
    }));
  } catch { /* preferences are optional */ }
}

function populateTtsVoices(preferredVoice = '') {
  const provider = el.ttsProvider.value;
  const voices = state.ttsCatalog[provider] || [];
  el.ttsVoice.replaceChildren();
  for (const voice of voices) el.ttsVoice.append(new Option(voice.label, voice.id));
  el.ttsVoice.disabled = state.running || !voices.length;
  el.ttsVoiceHelp.textContent = provider === 'local'
    ? (voices.length ? 'Amajwi ari muri kinya_tts_env/webapp/voices.' : 'Nta jwi rya local ryabonetse.')
    : 'Amajwi ya Gemini.';
  const wanted = voices.some(voice => voice.id === preferredVoice)
    ? preferredVoice : (voices[0]?.id || '');
  el.ttsVoice.value = wanted;
  saveTtsChoice();
}

async function loadTtsChoices() {
  try {
    const response = await fetch('/api/voices', { cache: 'no-store' });
    if (!response.ok) throw new Error('voice catalog unavailable');
    const body = await response.json();
    state.ttsCatalog = { gemini: body.gemini || [], local: body.local || [] };
    const saved = savedTtsChoice();
    const fallback = body.default?.provider || 'gemini';
    const provider = state.ttsCatalog[saved.provider]?.length
      ? saved.provider : (state.ttsCatalog[fallback]?.length ? fallback : 'gemini');
    el.ttsProvider.value = provider;
    populateTtsVoices(saved.voice || (provider === fallback ? body.default?.voice : ''));
  } catch {
    state.ttsCatalog.gemini = [{ id: 'Elio', label: 'Elio' }];
    populateTtsVoices('Elio');
  }
}

function tick() {
  const seconds = Math.floor((performance.now() - state.startedAt) / 1000);
  el.timer.textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function refreshStats() {
  el.statTurns.textContent = String(state.turns.filter(t => t.role === 'agent').length);
  const value = median(state.latencies);
  el.statLatency.textContent = value ? `${(value / 1000).toFixed(1)}s` : '—';
  const any = state.turns.length > 0;
  el.copy.disabled = !any;
  el.clear.disabled = !any;
  el.empty.hidden = any;
}

function showEmotion(mood, label) {
  el.emotionChip.textContent = `Amarangamutima: ${MOOD_RW[mood] || '—'}`;
  el.emotionChip.title = label ? `Uko ijwi ryasabwe kuvuga: ${label}` : 'Uko Umvikana ari kuvuga ubu';
}

// -------------------------------------------------------------- transcript
function turnFor(segmentId, role) {
  let turn = state.segments.get(segmentId);
  if (turn) return turn;
  const node = document.createElement('li');
  node.className = `turn ${role}`;
  node.innerHTML = `
    <div class="turn-head"><span class="turn-index"></span><span class="turn-meta"></span></div>
    <p class="heard" lang="rw"></p>`;
  node.querySelector('.turn-index').textContent = role === 'agent' ? 'UMVIKANA' : 'WOWE';
  el.list.append(node);
  turn = { role, node, text: '' };
  state.segments.set(segmentId, turn);
  state.turns.push(turn);
  refreshStats();
  node.scrollIntoView({ block: 'nearest', behavior: reducedMotion ? 'auto' : 'smooth' });
  return turn;
}

async function onTranscription(reader, participant) {
  const attributes = reader.info.attributes || {};
  const isAgent = participant.identity !== state.room?.localParticipant.identity;
  if (!isAgent) {
    // The caller's own words, as Whisper heard them. They are never shown:
    // speech-to-text can mishear or turn noise into words, and the agent deals
    // with that itself. Only the moment they arrive is used, for the reply timer.
    let heard = '';
    for await (const chunk of reader) heard = chunk;
    if (heard.trim()) state.userDoneAt = performance.now();
    return;
  }
  const segmentId = attributes['lk.segment_id'] || reader.info.id;
  const turn = turnFor(segmentId, 'agent');
  const text = turn.node.querySelector('.heard');
  turn.node.classList.add('playing');
  try {
    const expression = JSON.parse(attributes['lk.expression'] || 'null');
    if (expression) turn.node.querySelector('.turn-meta').textContent = MOOD_RW[expression.mood] || '';
  } catch { /* display only */ }
  for await (const chunk of reader) {
    // The reply streams in word by word as it is spoken.
    turn.text += chunk;
    text.textContent = turn.text;
  }
  turn.node.classList.remove('playing');
  announce(`Umvikana: ${turn.text}`);
}

// ------------------------------------------------------------------ agent
function onAgentAttributes(attributes) {
  const agentState = attributes['lk.agent.state'];
  if (agentState) {
    clearTimeout(state.agentJoinTimer);
    let phase = { initializing: 'waiting', listening: 'listening', thinking: 'thinking',
                  speaking: 'speaking' }[agentState];
    // Whisper takes seconds on the host CPU; while it works, say so.
    if (phase === 'listening' && attributes['umvikana.hearing']) phase = 'hearing';
    if (phase === 'speaking' && state.userDoneAt) {
      state.latencies.push(performance.now() - state.userDoneAt);
      state.userDoneAt = 0;
      refreshStats();
    }
    if (phase) setPhase(phase);
  }
  if ('umvikana.mood' in attributes) showEmotion(attributes['umvikana.mood'], attributes['umvikana.emotion']);
}

function onTrack(track, publication, participant) {
  if (track.kind !== Track.Kind.Audio || participant.isLocal) return;
  const element = track.attach();
  element.volume = Number(el.volume.value) / 100;
  element.hidden = true;
  document.body.append(element);
  state.audioElements.add(element);
  // The agent also publishes a quiet "thinking" track; only its voice drives the stage.
  if (publication.trackName !== 'background_audio') state.outputAnalyser = analyse(track.mediaStreamTrack);
}

function onTrackGone(track, publication) {
  for (const element of track.detach()) { element.remove(); state.audioElements.delete(element); }
  if (publication.trackName !== 'background_audio') state.outputAnalyser = null;
}

// ---------------------------------------------------------------- session
// How long a caller waits for a free line before giving up.
const LINE_WAIT_LIMIT = 5 * 60 * 1000;

// A token for a fresh room. When every line is busy the server says so and
// when to ask again: the caller waits here, like on hold, instead of failing.
// Resolves null if the caller stops waiting.
async function requestLine() {
  const since = performance.now();
  for (;;) {
    const response = await fetch('/api/token', {
      method: 'POST', cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tts_provider: el.ttsProvider.value,
        tts_voice: el.ttsVoice.value,
      }),
    });
    const grant = await response.json().catch(() => ({}));
    if (response.ok) return grant;
    if (!grant.busy) throw new Error(grant.detail || 'Ntibyakunze kubona uruhushya rwo kwinjira.');
    if (performance.now() - since > LINE_WAIT_LIMIT) {
      throw new Error('Imirongo yose iracyakoreshwa. Ongera ugerageze nyuma y\'akanya.');
    }
    setPhase('queued', grant.detail);
    const wait = Math.max(1, Number(grant.retry_after) || 4) * 1000;
    await new Promise(resolve => setTimeout(resolve, wait));
    if (!state.running) return null;
  }
}

async function start() {
  clearNotice();
  setRunning(true);
  setPhase('connecting');
  state.audio = new AudioContext();

  let grant;
  try {
    grant = await requestLine();
  } catch (error) {
    fail(error.message || 'Seriveri ntiboneka.');
    return;
  }
  if (!grant || !state.running) return;   // the caller stopped while waiting for a line
  if (grant.tts) {
    el.engines.voice.title = `${grant.tts.provider} · ${grant.tts.voice}`;
    el.modelsLine.textContent = `Ijwi: ${grant.tts.provider} · ${grant.tts.voice}`;
  }

  const noise = el.noise.checked;
  const room = new Room({
    adaptiveStream: true, dynacast: true,
    audioCaptureDefaults: {
      deviceId: el.microphone.value || undefined,
      echoCancellation: noise, noiseSuppression: noise, autoGainControl: true,
    },
  });
  state.room = room;
  room
    .on(RoomEvent.TrackSubscribed, onTrack)
    .on(RoomEvent.TrackUnsubscribed, onTrackGone)
    .on(RoomEvent.ParticipantAttributesChanged, (_changed, participant) => {
      if (!participant.isLocal) onAgentAttributes(participant.attributes);
    })
    .on(RoomEvent.ParticipantConnected, participant => onAgentAttributes(participant.attributes))
    .on(RoomEvent.ParticipantDisconnected, () => {
      if (state.running) finish('Umvikana yavuye mu kiganiro.');
    })
    .on(RoomEvent.Disconnected, reason => {
      if (state.running) finish(reason === DisconnectReason.CLIENT_INITIATED
        ? undefined : 'Ikiganiro cyahagaze.');
    });
  room.registerTextStreamHandler('lk.transcription', (reader, participant) => {
    onTranscription(reader, participant).catch(error => console.warn('transcript', error));
  });

  try {
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    await room.connect(`${scheme}://${location.host}${grant.path}`, grant.token);
    await room.localParticipant.setMicrophoneEnabled(true);
    await room.startAudio();
  } catch (error) {
    const denied = error?.name === 'NotAllowedError';
    fail(denied ? 'Mikoro ntiyemewe. Emerera uru rubuga gukoresha mikoro, hanyuma wongere.'
      : `Ntibyakunze kwihuza: ${error.message || error}`);
    return;
  }

  const mic = room.localParticipant.getTrackPublication(Track.Source.Microphone)?.track;
  if (mic) state.inputAnalyser = analyse(mic.mediaStreamTrack);
  state.muted = false;
  paintMute();

  state.startedAt = performance.now();
  tick();
  state.timer = setInterval(tick, 1000);
  setPhase('waiting');
  for (const participant of room.remoteParticipants.values()) onAgentAttributes(participant.attributes);
  state.agentJoinTimer = setTimeout(() => {
    if (state.phase === 'waiting') {
      showNotice('Umvikana ntiyaje. Reba ko agent.py ikora (var/agent.log).', true);
    }
  }, AGENT_JOIN_TIMEOUT);
  el.hint.textContent = 'Vuga mu Kinyarwanda. Iyo uceceka gato, Umvikana arakusubiza. Ushobora no kumuca mu ijambo.';
  populateDevices();
}

function fail(message) {
  showNotice(message, true);
  finish();
}

function finish(message) {
  clearInterval(state.timer);
  clearTimeout(state.agentJoinTimer);
  const room = state.room;
  state.room = null;
  setRunning(false);
  room?.disconnect();
  for (const element of state.audioElements) element.remove();
  state.audioElements.clear();
  state.inputAnalyser = state.outputAnalyser = null;
  state.audio?.close().catch(() => {});
  state.audio = null;
  el.levelIn.style.width = el.levelOut.style.width = '0%';
  showEmotion('', '');
  setPhase('idle', message);
}

async function stop() {
  finish('Ikiganiro cyarangiye');
}

// ------------------------------------------------------------------ health
function paintEngine(node, status) {
  node.dataset.status = status;
  node.querySelector('.engine-state').textContent =
    { ready: 'birakora', loading: '…', error: 'ntibikora' }[status] || status;
}

async function pollHealth() {
  try {
    const health = await (await fetch('/api/health', { cache: 'no-store' })).json();
    const ready = health.status === 'ready';
    for (const node of Object.values(el.engines)) paintEngine(node, ready ? 'ready' : 'error');
    el.engines.brain.title = health.models.llm;
    el.engines.voice.title = `${health.models.tts} · ${health.models.voice}`;
    el.run.disabled = !ready && !state.running;
    if (!ready && !state.running) showNotice(health.problem || 'Seriveri ntiriteguye.');
    else if (/Missing|not reachable|not found|ntiboneka|ntiriteguye/.test(el.noticeText.textContent)) clearNotice();
  } catch {
    for (const node of Object.values(el.engines)) paintEngine(node, 'error');
    el.run.disabled = !state.running;
    if (!state.running) showNotice('Seriveri ntiboneka. Iracyakora?');
  }
}

async function populateDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices())
    .filter(d => d.kind === 'audioinput' && d.label);
  if (!devices.length) return;
  const current = el.microphone.value;
  el.microphone.innerHTML = '<option value="">Iyisanzwe</option>';
  for (const device of devices) el.microphone.append(new Option(device.label, device.deviceId));
  el.microphone.value = current;
}

function paintMute() {
  el.muteChip.textContent = state.muted ? 'Mikoro irafunze' : 'Mikoro irafunguye';
  el.muteChip.dataset.on = String(!state.muted);
  el.muteChip.setAttribute('aria-pressed', String(!state.muted));
}

// ------------------------------------------------------------------ wiring
el.run.addEventListener('click', () => (state.running ? stop() : start()));
el.retry.addEventListener('click', () => { clearNotice(); pollHealth(); });
el.muteChip.addEventListener('click', async () => {
  if (!state.room) return;
  state.muted = !state.muted;
  await state.room.localParticipant.setMicrophoneEnabled(!state.muted);
  paintMute();
});
el.copy.addEventListener('click', async () => {
  const text = state.turns.filter(t => t.text.trim()).map(t => t.text.trim()).join('\n');
  try { await navigator.clipboard.writeText(text); announce('Ikiganiro cyakoporowe'); }
  catch { showNotice('Mushakisha yanze gukoporora. Hitamo inyandiko ubwawe.'); }
});
el.clear.addEventListener('click', () => {
  state.segments.clear(); state.turns = []; state.latencies = [];
  el.list.innerHTML = '';
  refreshStats();
  announce('Ikiganiro cyasibwe');
});
el.volume.addEventListener('input', () => {
  for (const element of state.audioElements) element.volume = Number(el.volume.value) / 100;
});
el.motion.addEventListener('change', () => {
  if (!scene) return;
  if (el.motion.checked) scene.start(); else scene.stop();
});
$('settings-open').addEventListener('click', () => el.settings.showModal());
for (const button of document.querySelectorAll('[data-close]')) button.addEventListener('click', () => el.settings.close());
el.ttsProvider.addEventListener('change', () => populateTtsVoices());
el.ttsVoice.addEventListener('change', saveTtsChoice);

// Stop rendering when the tab is hidden; a background tab should not spin a GPU.
document.addEventListener('visibilitychange', () => {
  if (!scene || !el.motion.checked) return;
  if (document.hidden) scene.stop(); else scene.start();
});
addEventListener('pagehide', () => { state.room?.disconnect(); scene?.destroy(); });

// Exposed for the browser check (tests/browser_check.cjs); not an API.
window.umvikana = { state, ConnectionState };

// ------------------------------------------------------------------ start
setPhase('idle');
setRunning(false);
showEmotion('', '');
loadTtsChoices();
pollHealth();
setInterval(pollHealth, 5000);
refreshStats();
