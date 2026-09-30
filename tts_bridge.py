"""Supervises the synthesis sidecar and speaks to it over its line protocol.

The voice runs in another virtualenv, so it is another process. This module owns
that process: starting it, serializing requests onto it, timing it out, and
restarting it if it dies. Requests are serialized because the checkpoint is one
CPU-bound model; overlapping calls would only make each turn slower.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from config import ROOT

log = logging.getLogger(__name__)
WORKER = ROOT / 'workers/tts_worker.py'


class SynthesisError(Exception):
    pass


@dataclass
class Speech:
    pcm: bytes                 # mono PCM16, little endian
    sample_rate: int
    seconds: float
    synth_ms: int


class TTSBridge:
    def __init__(self, settings):
        self.settings = settings
        self.status = 'loading'
        self.error: str | None = None
        self.sample_rate = 0
        self.load_seconds = 0.0
        self.process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()      # one synthesis at a time
        self._counter = 0

    # -- process lifecycle ------------------------------------------------
    async def start(self) -> None:
        if not Path(self.settings.tts_local_python).exists():
            self.status, self.error = 'error', (
                f'TTS interpreter not found at {self.settings.tts_local_python}. '
                'Set TTS_LOCAL_PYTHON to the synthesis project virtualenv.')
            return
        if not Path(self.settings.tts_local_model).exists():
            self.status, self.error = 'error', (
                f'TTS checkpoint not found at {self.settings.tts_local_model}. '
                'Set TTS_LOCAL_MODEL.')
            return

        env = dict(os.environ,
                   OMP_NUM_THREADS=str(self.settings.tts_local_threads),
                   MKL_NUM_THREADS=str(self.settings.tts_local_threads),
                   PYTHONUNBUFFERED='1')
        try:
            self.process = await asyncio.create_subprocess_exec(
                self.settings.tts_local_python, str(WORKER), self.settings.tts_local_model,
                self.settings.tts_local_config, str(ROOT / 'var'),
                str(self.settings.tts_local_threads),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=None, env=env, cwd=str(ROOT),
                limit=4 * 1024 * 1024)
        except OSError as exc:
            self.status, self.error = 'error', f'Could not start the voice: {exc}'
            return

        try:
            message = await asyncio.wait_for(
                self._read_message(), self.settings.tts_local_load_timeout)
        except (TimeoutError, asyncio.TimeoutError):
            self.status, self.error = 'error', 'The voice took too long to load.'
            await self.stop()
            return
        except SynthesisError as exc:
            self.status, self.error = 'error', str(exc)
            await self.stop()
            return

        if message.get('type') != 'ready':
            self.status = 'error'
            self.error = message.get('message', 'The voice failed to load.')
            await self.stop()
            return
        self.sample_rate = int(message['sample_rate'])
        self.load_seconds = float(message.get('load_seconds', 0))
        self.status = 'ready'
        log.info('voice ready in %.1fs at %d Hz', self.load_seconds, self.sample_rate)

    async def stop(self) -> None:
        process, self.process = self.process, None
        if process is None or process.returncode is not None:
            return
        try:
            if process.stdin and not process.stdin.is_closing():
                process.stdin.write(b'{"type":"shutdown"}\n')
                await process.stdin.drain()
                process.stdin.close()
            await asyncio.wait_for(process.wait(), 5)
        except (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError, RuntimeError):
            with_suppress = getattr(process, 'kill', None)
            if with_suppress:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await asyncio.gather(process.wait(), return_exceptions=True)

    # -- protocol ---------------------------------------------------------
    async def _read_message(self) -> dict:
        assert self.process and self.process.stdout
        line = await self.process.stdout.readline()
        if not line:
            code = self.process.returncode
            raise SynthesisError(f'The voice process exited (code {code}). See the server log.')
        try:
            return json.loads(line)
        except ValueError:
            raise SynthesisError('The voice sent an unreadable frame.') from None

    async def speak(self, text: str, voice_path: str, speed: float = 1.0,
                    expressiveness: float = 0.667, rhythm: float = 0.8) -> Speech:
        if self.status != 'ready' or self.process is None:
            raise SynthesisError(self.error or 'The voice is not ready yet.')
        text = text.strip()[:self.settings.max_speak_chars]
        if not text:
            raise SynthesisError('Nothing to say.')

        async with self._lock:
            if self.process is None or self.process.returncode is not None:
                raise SynthesisError('The voice process is gone; restart the server.')
            self._counter += 1
            request = {'type': 'speak', 'id': self._counter, 'text': text,
                       'voice_path': voice_path, 'speed': speed,
                       'expressiveness': expressiveness, 'rhythm': rhythm}
            try:
                self.process.stdin.write(json.dumps(request).encode('utf-8') + b'\n')
                await self.process.stdin.drain()
            except (ConnectionError, OSError, RuntimeError) as exc:
                self.status, self.error = 'error', 'The voice process stopped accepting work.'
                raise SynthesisError(self.error) from exc

            try:
                message = await asyncio.wait_for(
                    self._read_message(), self.settings.tts_local_timeout)
            except (TimeoutError, asyncio.TimeoutError):
                # A wedged worker cannot be trusted to answer the next request.
                self.status, self.error = 'error', 'The voice timed out and was stopped.'
                await self.stop()
                raise SynthesisError('The voice took too long on that turn.') from None
            except SynthesisError:
                self.status, self.error = 'error', 'The voice process exited.'
                raise

            if message.get('type') == 'failed':
                raise SynthesisError(message.get('message', 'Synthesis failed.'))
            if message.get('type') != 'audio':
                raise SynthesisError('The voice sent an unexpected frame.')

            nbytes = int(message['nbytes'])
            if not 0 < nbytes <= 64 * 1024 * 1024:
                raise SynthesisError('The voice returned an implausible amount of audio.')
            try:
                pcm = await asyncio.wait_for(
                    self.process.stdout.readexactly(nbytes), self.settings.tts_local_timeout)
            except asyncio.IncompleteReadError as exc:
                raise SynthesisError('The voice was cut off mid-audio.') from exc
            return Speech(pcm, int(message['sample_rate']),
                          float(message.get('seconds', 0)), int(message.get('synth_ms', 0)))


async def main() -> int:
    """Smoke test: python tts_bridge.py "text" [voice]"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    from config import Settings, list_voices

    settings = Settings()
    voices = list_voices(settings)
    if not voices:
        print('No reference voices found.', file=sys.stderr)
        return 2
    name = sys.argv[2] if len(sys.argv) > 2 else next(iter(voices))
    text = sys.argv[1] if len(sys.argv) > 1 else 'Muraho, murakaza neza.'

    bridge = TTSBridge(settings)
    await bridge.start()
    if bridge.status != 'ready':
        print(f'voice failed: {bridge.error}', file=sys.stderr)
        return 1
    try:
        speech = await bridge.speak(text, str(voices[name]))
        print(f'ok: {speech.seconds:.2f}s of audio at {speech.sample_rate} Hz '
              f'in {speech.synth_ms} ms ({len(speech.pcm)} bytes) using {name}')
    finally:
        await bridge.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
