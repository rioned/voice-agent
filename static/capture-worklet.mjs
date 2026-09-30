import { PCMResampler } from './audio-core.mjs';

/** Captures microphone audio off the main thread and posts 100 ms PCM16 chunks.
 *
 * While muted it keeps measuring input level (so the meter still moves and the
 * speaker can see the app is alive) but emits no audio at all.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.stopped = false;
    this.muted = false;
    this.level = 0;
    this.resampler = new PCMResampler(sampleRate, buffer => {
      if (this.muted) return;
      this.port.postMessage({ type: 'audio', buffer, level: this.level }, [buffer]);
    });
    this.port.onmessage = event => {
      const { type } = event.data;
      if (type === 'mute') {
        this.muted = Boolean(event.data.value);
        if (this.muted) this.resampler.reset();
      } else if (type === 'flush' && !this.stopped) {
        this.stopped = true;
        this.resampler.flush();
        // Shares the audio port, so every earlier chunk is delivered first.
        this.port.postMessage({ type: 'flushed' });
      }
    };
  }

  process(inputs) {
    if (this.stopped) return false;
    const channels = inputs[0];
    if (!channels?.length) return true;
    const mono = new Float32Array(channels[0].length);
    let sum = 0;
    for (let i = 0; i < mono.length; i++) {
      for (const channel of channels) mono[i] += channel[i] / channels.length;
      sum += mono[i] * mono[i];
    }
    this.level = Math.min(1, Math.sqrt(sum / mono.length));
    this.resampler.push(mono);
    if (this.muted) this.port.postMessage({ type: 'level', level: this.level });
    return true;
  }
}

registerProcessor('pcm-capture', CaptureProcessor);
