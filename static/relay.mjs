const BUFFER_LIMIT = 256 * 1024;

/**
 * One live relay session: owns the microphone, the socket, and the framing.
 *
 * Audio leaves the browser as 16 kHz PCM16 and comes back as spoken PCM16. A
 * `speech` header always arrives immediately before the binary frame it
 * describes, so the two are paired here and handed up as one turn.
 */
export class Relay {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.closed = false;
    this.stopping = false;
    this.muted = false;
    this.expecting = null;
  }

  async start({ deviceId = '', options = {} } = {}) {
    try {
      if (!isSecureContext) throw new Error('Microphone access needs HTTPS or localhost. Open this page on 127.0.0.1.');
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) throw new Error('This browser cannot capture audio. Use a recent Chrome, Edge, Firefox, or Safari.');
      this.callbacks.state('starting', 'Allow microphone access');
      this.context = new AudioContext({ latencyHint: 'interactive' });
      const resumed = this.context.resume();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          // The relay plays audio into the same room it is listening to.
          // These three are the browser's own defence against that loop.
          echoCancellation: true, noiseSuppression: true, autoGainControl: true,
          ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
        }, video: false,
      });
      if (this.closed) { stream.getTracks().forEach(t => t.stop()); return; }
      this.stream = stream;
      await resumed;
      await this.context.audioWorklet.addModule(new URL('./capture-worklet.mjs', import.meta.url));
      if (this.closed) return;

      this.node = new AudioWorkletNode(this.context, 'pcm-capture', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
      this.node.onprocessorerror = () => this.fail(new Error('Audio capture stopped unexpectedly. Start again.'));
      this.node.port.onmessage = event => this.handleAudio(event.data);

      this.callbacks.state('starting', 'Connecting to the relay');
      await this.connect(options);
      if (this.closed) return;

      this.source = this.context.createMediaStreamSource(stream);
      this.sink = this.context.createGain();
      this.sink.gain.value = 0;               // capture graph must not feed the speakers
      this.source.connect(this.node).connect(this.sink).connect(this.context.destination);
      stream.getTracks().forEach(track => track.addEventListener('ended', () => {
        if (!this.closed && !this.stopping) this.fail(new Error('The microphone disconnected.'));
      }));
      this.callbacks.state('recording', 'Listening — speak Kinyarwanda');
    } catch (error) {
      if (!this.closed) this.fail(error);
    }
  }

  connect(options) {
    return new Promise((resolve, reject) => {
      this.rejectConnection = reject;
      this.socket = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/api/relay`);
      this.socket.binaryType = 'arraybuffer';
      this.connectTimer = setTimeout(() => this.fail(new Error('The relay did not become ready. Both models may still be loading.')), 30000);
      this.socket.addEventListener('open', () => {
        if (!this.closed) this.socket.send(JSON.stringify({ type: 'start', ...options }));
      });
      this.socket.addEventListener('message', event => {
        if (this.closed) return;
        if (typeof event.data !== 'string') { this.handleBinary(event.data); return; }
        let message;
        try { message = JSON.parse(event.data); } catch { this.fail(new Error('The relay sent an unreadable response.')); return; }
        this.handleMessage(message, resolve);
      });
      this.socket.addEventListener('error', () => this.fail(new Error('The relay connection failed. Is the server still running?')));
      this.socket.addEventListener('close', () => {
        if (!this.closed) this.fail(new Error('Connection lost. Your transcript is still here.'));
      });
    });
  }

  handleMessage(message, resolve) {
    switch (message.type) {
      case 'ready':
        if (message.sample_rate !== 16000) { this.fail(new Error('The relay asked for an unsupported audio format.')); return; }
        clearTimeout(this.connectTimer);
        this.rejectConnection = null;
        this.callbacks.ready?.(message);
        resolve();
        return;
      case 'speech':
        this.expecting = message;     // its PCM frame is the very next message
        return;
      case 'partial':
      case 'final':
      case 'skipped':
      case 'dropped':
        this.callbacks.turn(message);
        return;
      case 'status':
        if (!this.stopping) this.callbacks.state('recording', message.message, message.state);
        return;
      case 'error':
        this.fail(new Error(message.message || 'The relay failed.'));
        return;
      case 'stopped':
        if (!this.stopping) { this.fail(new Error('The relay ended unexpectedly. Your transcript is still here.')); return; }
        this.closed = true;
        this.release();
        this.callbacks.state('idle', this.stopReason || 'Session finished');
        return;
      default:
    }
  }

  handleBinary(payload) {
    const header = this.expecting;
    this.expecting = null;
    if (!header) { this.fail(new Error('The relay sent audio out of order.')); return; }
    if (payload.byteLength !== header.nbytes) { this.fail(new Error('A spoken turn arrived incomplete.')); return; }
    this.callbacks.speech({ ...header, bytes: payload });
  }

  handleAudio(message) {
    if (this.closed) return;
    if (message.type === 'flushed') { this.flushResolve?.(); return; }
    if (message.type === 'level') { this.callbacks.level(message.level); return; }
    if (message.type !== 'audio') return;
    this.callbacks.level(message.level);
    if (this.socket?.readyState !== WebSocket.OPEN) { this.fail(new Error('Connection lost; audio was not sent.')); return; }
    if (this.socket.bufferedAmount + message.buffer.byteLength > BUFFER_LIMIT) {
      this.fail(new Error('The connection cannot keep up with the microphone. Session stopped.'));
      return;
    }
    try { this.socket.send(message.buffer); } catch (error) { this.fail(error); }
  }

  /** Close the microphone while the relay speaks, and tell the server too. */
  setMuted(value) {
    if (this.closed || this.muted === value) return;
    this.muted = value;
    this.node?.port.postMessage({ type: 'mute', value });
    this.send({ type: 'gate', active: value });
  }

  send(message) {
    if (this.closed || this.socket?.readyState !== WebSocket.OPEN) return;
    try { this.socket.send(JSON.stringify(message)); } catch { /* reported by the close handler */ }
  }

  async stop(reason = '') {
    if (this.closed || this.stopping) return;
    this.stopping = true;
    this.stopReason = reason;
    this.stream?.getTracks().forEach(track => track.stop());   // release the mic first
    this.callbacks.state('finishing', 'Finishing the last turn');
    try {
      await new Promise((resolve, reject) => {
        this.flushResolve = resolve;
        this.flushReject = reject;
        this.flushTimer = setTimeout(() => reject(new Error('The last audio could not be flushed.')), 3000);
        this.node.port.postMessage({ type: 'flush' });
      });
      clearTimeout(this.flushTimer);
      if (this.closed) return;
      this.releaseAudio();
      if (this.socket?.readyState !== WebSocket.OPEN) throw new Error('Connection lost while finishing.');
      this.socket.send(JSON.stringify({ type: 'stop' }));
      this.finishTimer = setTimeout(() => this.fail(new Error('The relay took too long to finish the last turn.')), 180000);
    } catch (error) { this.fail(error); }
  }

  fail(error) {
    if (this.closed) return;
    this.closed = true;
    this.rejectConnection?.(error);
    this.flushReject?.(error);
    this.release();
    this.callbacks.error(error);
  }

  releaseAudio() {
    this.stream?.getTracks().forEach(track => track.stop());
    this.source?.disconnect();
    this.node?.disconnect();
    this.sink?.disconnect();
    if (this.context && this.context.state !== 'closed') this.context.close().catch(() => {});
    this.callbacks.level(0);
  }

  release() {
    [this.connectTimer, this.flushTimer, this.finishTimer].forEach(clearTimeout);
    this.releaseAudio();
    this.node?.port.close();
    if (this.socket && this.socket.readyState < 2) this.socket.close();
  }
}
