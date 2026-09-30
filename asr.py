"""Kinyarwanda transcription, in-process.

This runs on the transcription project's interpreter, so faster-whisper is
already importable and its CTranslate2 checkpoint is read straight from that
project's models/ directory. One model, one worker thread, one bounded queue:
a second concurrent decode on this CPU would make both slower, not faster.
"""
from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger(__name__)

# Whisper fills silence with stock phrases it saw in training. Relaying those
# would have the app talking to itself, so a turn matching one is dropped.
HALLUCINATIONS = {
    'amen', 'thank you', 'thanks for watching', 'subscribe', 'you', 'bye',
    'thank you for watching', 'please subscribe', 'ok', 'okay', 'oh',
    'murakoze', 'murakoze cyane',
}
PUNCTUATION = re.compile(r'^[\W_]+$', re.UNICODE)


class BusyError(Exception):
    pass


def is_speakable(text: str) -> bool:
    """Is this worth sending to the voice? Empty, punctuation-only and stock
    filler all mean 'the model heard nothing', not 'say this'."""
    cleaned = text.strip()
    if not cleaned or PUNCTUATION.match(cleaned):
        return False
    return cleaned.strip(' .,!?;:\'"').lower() not in HALLUCINATIONS


class Transcriber:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.status = 'loading'
        self.error: str | None = None
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='asr')

    def load(self) -> None:
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_vad_model

        self.model = WhisperModel(self.settings.asr_model, device='cpu',
                                  compute_type=self.settings.asr_compute_type,
                                  cpu_threads=self.settings.asr_threads,
                                  num_workers=1, local_files_only=True)
        get_vad_model()  # bundled Silero ONNX; never downloaded at runtime

    async def initialize(self) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(self.executor, self.load)
            self.status = 'ready'
            log.info('transcriber ready (%s)', self.settings.asr_model)
        except Exception:
            log.exception('transcriber failed to load')
            self.status = 'error'
            self.error = ('Transcription model could not load. Check ASR_MODEL and that '
                          'the transcription project is still installed.')

    def decode(self, audio, final: bool) -> str:
        # This checkpoint was fine-tuned with the Swahili language token standing
        # in for Kinyarwanda. Passing 'rw' or autodetecting breaks that contract.
        segments, _ = self.model.transcribe(
            audio, language='sw', task='transcribe',
            beam_size=3 if final else 1, best_of=1, temperature=0,
            condition_on_previous_text=False, without_timestamps=True,
            vad_filter=True,
            vad_parameters={'min_speech_duration_ms': 150, 'min_silence_duration_ms': 400,
                            'speech_pad_ms': 200, 'threshold': 0.4},
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4, max_new_tokens=160)
        return ' '.join(s.text.strip() for s in segments if s.text.strip()).strip()

    async def transcribe(self, audio, final: bool) -> str:
        if self.status != 'ready':
            raise BusyError('Transcription model is not ready yet.')
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait((future, audio, final))
        except asyncio.QueueFull:
            raise BusyError('Transcription queue is full; this CPU cannot keep up.') from None
        return await future

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            future, audio, final = await self.queue.get()
            try:
                if future.cancelled():
                    continue
                text = await loop.run_in_executor(self.executor, self.decode, audio, final)
                if not future.done():
                    future.set_result(text)
            except asyncio.CancelledError:
                if not future.done():
                    future.cancel()
                raise
            except Exception:
                log.exception('decode failed')
                if not future.done():
                    future.set_exception(RuntimeError('Transcription failed for that turn.'))
            finally:
                self.queue.task_done()

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
