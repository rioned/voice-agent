"""LiveKit TTS adapter for the shared YourTTS service."""
from __future__ import annotations

import asyncio
import io
import re
import wave

import aiohttp
from livekit.agents import (APIConnectOptions, APIConnectionError, APIStatusError,
                            APITimeoutError, tts, utils)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

LOCAL_SAMPLE_RATE = 16000
NUM_CHANNELS = 1
_EXPR_TAG = re.compile(r'<expr\b[^>]*?/\s*>', re.IGNORECASE)
_PROSODY_TAG = re.compile(r'</?prosody\b[^>]*>', re.IGNORECASE)
_NATIVE_TAG = re.compile(
    r'<(?:breath|heavy breath|exhales|pant|sigh|laugh|chuckle|giggle|snicker|cackle|'
    r'gasp|cough|sneeze|throat-clearing|snort|sob|cry|whimper|groan|yawn|tsk|argh|'
    r'short pause|long pause)>', re.IGNORECASE)


def clean_text(text: str) -> str:
    """Remove Gemini/LiveKit delivery markup before local synthesis."""
    text = _EXPR_TAG.sub(' ', text)
    text = _PROSODY_TAG.sub('', text)
    text = _NATIVE_TAG.sub(' ', text)
    return ' '.join(text.split()).strip()


def _wav_to_pcm16(payload: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(payload), 'rb') as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != 'NONE':
            raise ValueError('Local TTS returned audio that is not mono PCM16 WAV.')
        return wav.readframes(wav.getnframes()), wav.getframerate()


class LocalTTS(tts.TTS):
    """Non-streaming TTS client backed by one shared local model service.

    The service owns the YourTTS checkpoint and serializes model inference. Agent
    sessions therefore remain isolated while multiple callers share one model
    instead of loading one copy per LiveKit worker process.
    """

    def __init__(self, *, settings, voice: str | None = None,
                 voice_path: str | None = None,
                 http_session: aiohttp.ClientSession | None = None) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=LOCAL_SAMPLE_RATE, num_channels=NUM_CHANNELS)
        self._settings = settings
        self._voice = voice or (voice_path.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                                if voice_path else '')
        self._session = http_session
        self._owns_session = False

    @property
    def model(self) -> str:
        return 'kinyarwanda-yourtts-local'

    @property
    def provider(self) -> str:
        return 'local'

    def _http(self) -> aiohttp.ClientSession:
        if self._session is not None:
            return self._session
        try:
            self._session = utils.http_context.http_session()
        except RuntimeError:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    def synthesize(self, text: str, *,
                   conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> LocalChunkedStream:
        return LocalChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        if self._owns_session and self._session is not None:
            await self._session.close()
            self._session = None


class LocalChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: LocalTTS, input_text: str,
                 conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: LocalTTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        text = clean_text(self._input_text)
        if not text:
            return
        pcm, sample_rate = await self._request(text)
        output_emitter.initialize(
            request_id=utils.shortuuid(), sample_rate=sample_rate,
            num_channels=NUM_CHANNELS, mime_type='audio/pcm')
        output_emitter.push(pcm)
        output_emitter.flush()

    async def _request(self, text: str) -> tuple[bytes, int]:
        options = self._conn_options
        # The shared service may still be loading its checkpoint, or may be
        # finishing another user's request. Keep this call bounded but long
        # enough for the documented local-model startup time.
        deadline = asyncio.get_running_loop().time() + max(
            30.0, self._tts._settings.tts_local_load_timeout,
            options.timeout * 3)
        body = {
            'text': text[:self._tts._settings.max_speak_chars],
            'voice': self._tts._voice,
            'speed': 1.0,
            'expressiveness': 0.667,
            'rhythm_variation': 0.8,
            'match_voice': False,
            'emotion': 'neutral',
            'emotion_intensity': 0.0,
        }
        timeout = aiohttp.ClientTimeout(total=max(10.0, options.timeout))
        while True:
            if asyncio.get_running_loop().time() >= deadline:
                raise APITimeoutError() from None
            try:
                async with self._tts._http().post(
                    f'{self._tts._settings.tts_local_url}/api/speak',
                    json=body, timeout=timeout) as response:
                    if response.status == 200:
                        try:
                            return _wav_to_pcm16(await response.read())
                        except (ValueError, wave.Error) as exc:
                            raise APIStatusError(
                                'local tts: invalid audio', status_code=500,
                                body=str(exc), retryable=False) from exc
                    detail = (await response.text())[:500]
                    if response.status not in (429, 503):
                        raise APIStatusError(
                            'local tts: request failed', status_code=response.status,
                            body=detail, retryable=False)
                    retry_after = response.headers.get('Retry-After', '0.25')
                    try:
                        delay = max(0.05, min(2.0, float(retry_after)))
                    except ValueError:
                        delay = 0.25
            except asyncio.TimeoutError:
                raise APITimeoutError() from None
            except aiohttp.ClientError as exc:
                if asyncio.get_running_loop().time() >= deadline:
                    raise APIConnectionError(f'local tts: {exc}') from exc
                delay = 0.25
            await asyncio.sleep(delay)