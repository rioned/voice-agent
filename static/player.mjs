import { pcmToAudioBuffer } from './audio-core.mjs';

const TAIL_MS = 350;   // let a room's reverb die before the microphone reopens

/**
 * Plays relayed turns back to back, and reports when the speakers are live.
 *
 * That report is what makes the loop safe: while this is speaking, the
 * microphone is muted, so the app cannot hear its own voice and relay it again.
 */
export class Player {
  constructor({ onSpeaking, onTurn }) {
    this.onSpeaking = onSpeaking;
    this.onTurn = onTurn;
    this.queue = [];
    this.playing = false;
    this.speaking = false;
    this.volume = 1;
    this.tailTimer = null;
    this.sources = new Set();
  }

  async context() {
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioContext({ latencyHint: 'playback' });
      this.gain = this.ctx.createGain();
      this.gain.gain.value = this.volume;
      // Tapped after the gain so the visualizer shows what is actually audible.
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.6;
      this.samples = new Uint8Array(this.analyser.fftSize);
      this.gain.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') await this.ctx.resume();
    return this.ctx;
  }

  /** Live RMS of the audio leaving the speakers, 0..1. Cheap enough per frame. */
  level() {
    if (!this.analyser || !this.speaking) return 0;
    this.analyser.getByteTimeDomainData(this.samples);
    let sum = 0;
    for (const sample of this.samples) {
      const centred = (sample - 128) / 128;
      sum += centred * centred;
    }
    return Math.min(1, Math.sqrt(sum / this.samples.length) * 2.2);
  }

  setVolume(value) {
    this.volume = Math.max(0, Math.min(1, value));
    if (this.gain) this.gain.gain.value = this.volume;
  }

  /** Queue one relayed turn. `bytes` is mono PCM16 at `sampleRate`. */
  async enqueue(turn) {
    this.queue.push(turn);
    if (!this.playing) await this.drain();
  }

  async drain() {
    this.playing = true;
    try {
      while (this.queue.length) {
        const turn = this.queue.shift();
        const ctx = await this.context();
        clearTimeout(this.tailTimer);
        this.setSpeaking(true);
        this.onTurn?.(turn, 'start');
        await this.play(ctx, turn);
        this.onTurn?.(turn, 'end');
      }
    } finally {
      this.playing = false;
      // Hold the microphone shut a moment longer than the audio itself.
      this.tailTimer = setTimeout(() => this.setSpeaking(false), TAIL_MS);
    }
  }

  play(ctx, turn) {
    return new Promise(resolve => {
      const source = ctx.createBufferSource();
      source.buffer = pcmToAudioBuffer(ctx, turn.bytes, turn.sampleRate);
      source.connect(this.gain);
      this.sources.add(source);
      source.onended = () => { this.sources.delete(source); resolve(); };
      source.start();
    });
  }

  setSpeaking(value) {
    if (this.speaking === value) return;
    this.speaking = value;
    this.onSpeaking(value);
  }

  /** Drop everything queued and stop mid-sentence. */
  stop() {
    this.queue = [];
    for (const source of this.sources) { try { source.stop(); } catch { /* already ended */ } }
    this.sources.clear();
    clearTimeout(this.tailTimer);
    this.setSpeaking(false);
  }

  async close() {
    this.stop();
    if (this.ctx && this.ctx.state !== 'closed') await this.ctx.close().catch(() => {});
  }
}
