/** Streaming resampler: any capture rate in, 16 kHz mono PCM16 out.
 *
 * Averages the input area covered by each output sample and carries the
 * fractional remainder across render blocks, so block boundaries do not click.
 */
export class PCMResampler {
  constructor(inputRate, onChunk, outputRate = 16000, chunkSamples = 1600) {
    this.ratio = inputRate / outputRate;
    this.onChunk = onChunk;
    this.chunkSamples = chunkSamples;
    this.reset();
  }

  reset() {
    this.buffer = new ArrayBuffer(this.chunkSamples * 2);
    this.view = new DataView(this.buffer);
    this.count = 0;
    this.area = 0;
    this.weight = 0;
  }

  push(samples) {
    for (const raw of samples) {
      const sample = Number.isFinite(raw) ? raw : 0;
      let remaining = 1;
      while (remaining > 1e-9) {
        const take = Math.min(remaining, this.ratio - this.weight);
        this.area += sample * take;
        this.weight += take;
        remaining -= take;
        if (this.weight >= this.ratio - 1e-9) {
          this.write(this.area / this.ratio);
          this.area = 0;
          this.weight = 0;
        }
      }
    }
  }

  write(value) {
    const clipped = Math.max(-1, Math.min(1, value));
    this.view.setInt16(this.count * 2, Math.round(clipped * (clipped < 0 ? 32768 : 32767)), true);
    if (++this.count === this.chunkSamples) this.emit();
  }

  emit() {
    if (!this.count) return;
    const chunk = this.buffer.slice(0, this.count * 2);
    this.buffer = new ArrayBuffer(this.chunkSamples * 2);
    this.view = new DataView(this.buffer);
    this.count = 0;
    this.onChunk(chunk);
  }

  flush() {
    if (this.weight > 1e-9) this.write(this.area / this.weight);
    this.area = 0;
    this.weight = 0;
    this.emit();
  }
}

/** PCM16 bytes -> a playable mono AudioBuffer at the given rate. */
export function pcmToAudioBuffer(context, bytes, sampleRate) {
  const pcm = new Int16Array(bytes);
  const buffer = context.createBuffer(1, pcm.length, sampleRate);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;
  return buffer;
}

/** PCM16 bytes -> a downloadable 16-bit mono WAV blob. */
export function pcmToWav(bytes, sampleRate) {
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const text = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
  text(0, 'RIFF');
  view.setUint32(4, 36 + bytes.byteLength, true);
  text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, bytes.byteLength, true);
  return new Blob([header, bytes], { type: 'audio/wav' });
}
