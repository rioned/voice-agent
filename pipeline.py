"""One live relay session: microphone in, Kinyarwanda speech back out.

A turn moves through three stages, in order, per session:

    segmenter  ->  transcriber  ->  voice  ->  browser playback

Both models are CPU-bound and shared, so a session never runs two turns at
once. When speech arrives faster than the pipeline drains, the oldest waiting
turn is dropped and the browser is told: silently queueing minutes of backlog
would be worse than admitting the machine cannot keep up.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from contextlib import suppress
from time import monotonic

import numpy as np
from fastapi import WebSocketDisconnect

from asr import BusyError, is_speakable
from streaming import FRAME, SAMPLE_RATE, Segmenter, decode_pcm
from tts_bridge import SynthesisError

log = logging.getLogger(__name__)

VOICE_LIMITS = {'speed': (0.5, 1.8), 'expressiveness': (0.1, 1.3), 'rhythm': (0.1, 1.5)}


class RelaySession:
    def __init__(self, ws, transcriber, voice, settings, options):
        self.ws = ws
        self.transcriber = transcriber
        self.voice = voice
        self.settings = settings
        self.options = options              # voice name/path + synthesis knobs
        self.segmenter = Segmenter()
        self.pending: deque = deque()
        self.changed = asyncio.Event()
        self.partial = None
        self.last_partial = 0
        self.stopping = False
        self.gated = False                  # browser is playing our own voice
        self.total_samples = 0
        self.dropped = 0
        self.remainder = np.empty(0, dtype=np.float32)

    # -- inbound ----------------------------------------------------------
    def enqueue(self, utterance) -> None:
        if utterance is None:
            return
        while len(self.pending) >= self.settings.max_pending:
            self.pending.popleft()
            self.dropped += 1
        self.pending.append(utterance)
        if self.partial and self.partial.segment_id == utterance.segment_id:
            self.partial = None
        self.changed.set()

    def audio(self, data: bytes) -> None:
        audio = decode_pcm(data)
        self.total_samples += len(audio)
        if self.total_samples > self.settings.max_session_seconds * SAMPLE_RATE:
            raise ValueError('Session length limit reached. Start a new one to continue.')
        if self.gated:
            # Our own voice is in the room. Do not transcribe it back.
            return
        self.remainder = np.concatenate((self.remainder, audio))
        while len(self.remainder) >= FRAME:
            frame, self.remainder = self.remainder[:FRAME], self.remainder[FRAME:]
            for utterance in self.segmenter.feed(frame):
                self.enqueue(utterance)
        if self.segmenter.clock - self.last_partial >= self.settings.partial_seconds * SAMPLE_RATE:
            self.partial = self.segmenter.snapshot()
            self.last_partial = self.segmenter.clock
            if self.partial:
                self.changed.set()

    def control(self, raw: str) -> bool:
        """Handle one control frame. Returns True when the session should stop."""
        if len(raw) > 1024:
            raise ValueError('Control message is too large.')
        message = json.loads(raw)
        if not isinstance(message, dict):
            raise ValueError('Expected a control object.')
        kind = message.get('type')

        if kind == 'gate':
            # The browser tells us when it starts and stops playing our audio.
            active = bool(message.get('active'))
            if active and not self.gated:
                self.segmenter.discard()
                self.remainder = np.empty(0, dtype=np.float32)
                self.partial = None
            self.gated = active
            if not active:
                self.last_partial = self.segmenter.clock
            return False

        if kind == 'config':
            for key, (low, high) in VOICE_LIMITS.items():
                if key in message:
                    value = float(message[key])
                    if not low <= value <= high:
                        raise ValueError(f'{key} must be between {low} and {high}.')
                    self.options[key] = value
            if 'voice' in message:
                name = str(message['voice'])
                path = self.options['voices'].get(name)
                if path is None:
                    raise ValueError(f'Unknown voice {name!r}.')
                self.options['voice'], self.options['voice_path'] = name, str(path)
            return False

        if kind == 'stop':
            if len(self.remainder) and not self.gated:
                for utterance in self.segmenter.feed(self.remainder):
                    self.enqueue(utterance)
            self.remainder = np.empty(0, dtype=np.float32)
            self.enqueue(self.segmenter.flush())
            self.partial = None
            self.stopping = True
            self.changed.set()
            return True

        raise ValueError('Expected PCM audio or a known control message.')

    async def receive(self) -> None:
        while True:
            event = await asyncio.wait_for(self.ws.receive(), timeout=60)
            if event['type'] == 'websocket.disconnect':
                raise WebSocketDisconnect(event.get('code', 1000))
            if event.get('bytes') is not None:
                self.audio(event['bytes'])
            elif event.get('text') is not None:
                if self.control(event['text']):
                    return

    # -- outbound ---------------------------------------------------------
    async def status(self, state: str, message: str) -> None:
        await self.ws.send_json({'type': 'status', 'state': state, 'message': message})

    async def relay(self, utterance) -> None:
        """One complete turn: transcribe it, then say it back."""
        turn_started = monotonic()
        await self.status('transcribing', 'Transcribing your words…')

        started = monotonic()
        text = await self.transcriber.transcribe(utterance.audio, final=True)
        asr_ms = round((monotonic() - started) * 1000)

        await self.ws.send_json({
            'type': 'final', 'segment_id': utterance.segment_id, 'text': text,
            'start': round(utterance.start, 2), 'end': round(utterance.end, 2),
            'seconds': round(utterance.seconds, 2), 'asr_ms': asr_ms})

        if not is_speakable(text):
            await self.ws.send_json({'type': 'skipped', 'segment_id': utterance.segment_id,
                                     'reason': 'No Kinyarwanda speech was recognised in that turn.'})
            return

        await self.status('speaking', 'Speaking it back…')
        try:
            speech = await self.voice.speak(
                text, self.options['voice_path'], self.options['speed'],
                self.options['expressiveness'], self.options['rhythm'])
        except SynthesisError as exc:
            await self.ws.send_json({'type': 'skipped', 'segment_id': utterance.segment_id,
                                     'reason': str(exc)})
            return

        # Header first, then the raw PCM16 frame it describes.
        await self.ws.send_json({
            'type': 'speech', 'segment_id': utterance.segment_id, 'text': text,
            'sample_rate': speech.sample_rate, 'nbytes': len(speech.pcm),
            'seconds': speech.seconds, 'voice': self.options['voice'],
            'asr_ms': asr_ms, 'tts_ms': speech.synth_ms,
            'total_ms': round((monotonic() - turn_started) * 1000)})
        await self.ws.send_bytes(speech.pcm)

    async def process(self) -> None:
        while True:
            await self.changed.wait()
            self.changed.clear()
            while self.pending or self.partial:
                if self.dropped:
                    await self.ws.send_json({'type': 'dropped', 'count': self.dropped})
                    self.dropped = 0
                if self.pending:
                    await self.relay(self.pending.popleft())
                    continue
                # Display-only draft: never spoken, so a half-finished sentence
                # is not relayed and then contradicted by the final text.
                draft, self.partial = self.partial, None
                text = await self.transcriber.transcribe(draft.audio, final=False)
                if text.strip():
                    await self.ws.send_json({'type': 'partial', 'segment_id': draft.segment_id,
                                             'text': text})
            if self.stopping:
                await self.ws.send_json({'type': 'stopped'})
                return
            await self.status('listening', 'Listening — speak Kinyarwanda')

    async def run(self) -> None:
        receiver = asyncio.create_task(self.receive())
        worker = asyncio.create_task(self.process())
        try:
            done, _ = await asyncio.wait([receiver, worker], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if receiver in done and self.stopping:
                await worker      # let every queued turn finish being spoken
        finally:
            for task in (receiver, worker):
                if not task.done():
                    task.cancel()
            with suppress(BusyError):
                await asyncio.gather(receiver, worker, return_exceptions=True)
