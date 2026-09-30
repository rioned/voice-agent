"""The agent's ears: Whisper-Small-Kinyarwanda as a LiveKit STT, on this CPU.

This is the only model that runs locally. It is a batch recogniser; LiveKit's
VAD (Silero) cuts the caller's audio into utterances and hands each one here,
so the rest of the agent sees an ordinary streaming STT.

Many callers, one Whisper. The model is loaded once, in LiveKit's shared
inference process (WhisperRunner), and every call's agent process sends it
audio. That process decodes one utterance at a time, first come first served:
on this CPU two concurrent decodes would each be slower than doing them in
turn, and N private copies would cost N x ~1 GB of memory and fight over the
same cores. The LLM and the voice run remotely, so the shared queue is the
only part of a call that waits on another caller.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectOptions, stt
from livekit.agents.inference_runner import _InferenceRunner
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer

log = logging.getLogger('umvikana.stt')

SAMPLE_RATE = 16000

# Whisper fills silence with stock phrases it saw in training. A turn that is
# only one of these means "the model heard nothing", not "the caller said this";
# answering it would have the agent talking to an empty room.
HALLUCINATIONS = {
    'amen', 'thank you', 'thanks for watching', 'subscribe', 'you', 'bye',
    'thank you for watching', 'please subscribe', 'ok', 'okay', 'oh',
    'murakoze', 'murakoze cyane', 'murakoze kureba',
}
PUNCTUATION = re.compile(r'^[\W_]+$', re.UNICODE)


def is_speech(text: str) -> bool:
    """Is this transcript worth answering? Empty, punctuation-only and stock
    filler are all Whisper hearing nothing."""
    cleaned = text.strip()
    if not cleaned or PUNCTUATION.match(cleaned):
        return False
    return cleaned.strip(' .,!?;:\'"').lower() not in HALLUCINATIONS


def transcript_confidence(segments) -> float:
    """How sure Whisper was, 0..1, from its own per-segment scores.

    exp(avg_logprob) is the geometric-mean token probability; it is weighted by
    each segment's length and scaled down by the chance the segment was not
    speech at all. Noise that Whisper turns into words scores low on both.
    """
    total = weight = 0.0
    for segment in segments:
        length = max(1, len(segment.text.strip()))
        probability = math.exp(max(-5.0, float(segment.avg_logprob)))
        probability *= 1.0 - float(getattr(segment, 'no_speech_prob', 0.0) or 0.0)
        total += probability * length
        weight += length
    return round(total / weight, 3) if weight else 0.0


def load_whisper(settings):
    """Load the checkpoint once per process (LiveKit's prewarm calls this)."""
    from faster_whisper import WhisperModel
    from faster_whisper.vad import get_vad_model

    model = WhisperModel(settings.asr_model, device='cpu',
                         compute_type=settings.asr_compute_type,
                         cpu_threads=settings.asr_threads,
                         num_workers=1, local_files_only=True)
    get_vad_model()  # bundled Silero ONNX; never downloaded at runtime
    return model


def decode(whisper, audio: np.ndarray, beam_size: int) -> tuple[str, float]:
    """Transcribe one utterance; returns (text, confidence 0..1)."""
    # This checkpoint was fine-tuned with the Swahili language token standing
    # in for Kinyarwanda. Passing 'rw' or autodetecting breaks that contract.
    segments, _ = whisper.transcribe(
        audio, language='sw', task='transcribe',
        beam_size=beam_size, best_of=1, temperature=0,
        condition_on_previous_text=False, without_timestamps=True,
        vad_filter=True,
        vad_parameters={'min_speech_duration_ms': 150, 'min_silence_duration_ms': 400,
                        'speech_pad_ms': 200, 'threshold': 0.4},
        no_speech_threshold=0.6, log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4, max_new_tokens=160)
    segments = [s for s in segments if s.text.strip()]
    text = ' '.join(s.text.strip() for s in segments).strip()
    return text, transcript_confidence(segments)


class WhisperRunner(_InferenceRunner):
    """The one Whisper every call shares, in LiveKit's inference process.

    Request: the utterance as int16 mono 16 kHz PCM. Reply: JSON with the text,
    its confidence, and how long the decode itself took (the rest of a caller's
    wait is queueing behind other callers)."""

    INFERENCE_METHOD = 'umvikana_whisper'

    def initialize(self) -> None:
        from config import Settings
        settings = Settings()
        self._beam_size = settings.asr_beam_size
        self._whisper = load_whisper(settings)
        log.info('shared whisper ready (%s, %d threads)', settings.asr_model, settings.asr_threads)

    def run(self, data: bytes) -> bytes:
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        started = time.perf_counter()
        text, confidence = decode(self._whisper, audio, self._beam_size)
        return json.dumps({'text': text, 'confidence': confidence,
                           'decode_ms': round((time.perf_counter() - started) * 1000)}).encode()


def to_mono_16k(buffer: AudioBuffer) -> np.ndarray:
    """LiveKit frames (any rate, any channel count) -> float32 mono at 16 kHz."""
    frame = rtc.combine_audio_frames(buffer)
    pcm = np.frombuffer(frame.data, dtype=np.int16)
    if frame.num_channels > 1:
        pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
        frame = rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, len(pcm))
    if frame.sample_rate != SAMPLE_RATE:
        resampler = rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE,
                                       quality=rtc.AudioResamplerQuality.HIGH)
        frames = resampler.push(frame) + resampler.flush()
        pcm = (np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in frames])
               if frames else np.empty(0, dtype=np.int16))
    return pcm.astype(np.float32) / 32768.0


class KinyarwandaSTT(stt.STT):
    """Batch STT over the local Whisper-Small-Kinyarwanda checkpoint."""

    def __init__(self, *, model=None, executor=None, beam_size: int = 3,
                 model_name: str = 'whisper-small-rw-int8',
                 on_decoding: Callable[[bool], None] | None = None):
        """`executor` is the job's shared inference executor (the live agent);
        `model` a Whisper loaded in this process (tests, tools)."""
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        if (model is None) == (executor is None):
            raise ValueError('give KinyarwandaSTT exactly one of model or executor')
        self._whisper = model
        self._shared = executor
        # Told True/False around each decode: on this CPU a decode takes ~5 s, and
        # the caller should see that they were heard rather than a silent wait.
        self._on_decoding = on_decoding
        self._beam_size = beam_size
        self._model_name = model_name
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='whisper')
        self._lock = asyncio.Lock()

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return 'local'

    def decode(self, audio: np.ndarray) -> tuple[str, float]:
        """Transcribe one utterance on this process's own model."""
        return decode(self._whisper, audio, self._beam_size)

    async def _recognize_impl(self, buffer: AudioBuffer, *,
                              language: NotGivenOr[str] = NOT_GIVEN,
                              conn_options: APIConnectOptions) -> stt.SpeechEvent:
        audio = to_mono_16k(buffer)
        text, confidence = '', 0.0
        if audio.size >= SAMPLE_RATE // 5:        # under 200 ms is a click, not a word
            loop = asyncio.get_running_loop()
            started = loop.time()
            self._signal(True)
            try:
                if self._shared is not None:
                    text, confidence, decode_ms = await self._decode_shared(audio)
                else:
                    async with self._lock:
                        text, confidence = await loop.run_in_executor(
                            self._executor, self.decode, audio)
                    decode_ms = None
            finally:
                self._signal(False)
            waited = (loop.time() - started) * 1000
            log.info('heard %.1fs in %.0f ms (decode %s ms, queued %s ms, confidence %.2f): %r',
                     audio.size / SAMPLE_RATE, waited, decode_ms,
                     None if decode_ms is None else max(0, round(waited - decode_ms)),
                     confidence, text)
        if not is_speech(text):
            text = ''                              # an empty final is ignored by the session
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language='rw', text=text, confidence=confidence,
                                         end_time=audio.size / SAMPLE_RATE)])

    async def _decode_shared(self, audio: np.ndarray) -> tuple[str, float, int]:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        reply = await self._shared.do_inference(WhisperRunner.INFERENCE_METHOD, pcm)
        result = json.loads(reply or b'{}')
        return (str(result.get('text', '')), float(result.get('confidence', 0.0)),
                int(result.get('decode_ms', 0)))

    def _signal(self, decoding: bool) -> None:
        if self._on_decoding is None:
            return
        try:
            self._on_decoding(decoding)
        except Exception:                          # display only; never break hearing
            log.debug('decoding callback failed', exc_info=True)

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        await super().aclose()
