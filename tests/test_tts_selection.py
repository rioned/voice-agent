from __future__ import annotations

import sys
import asyncio
import io
import wave
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from fastapi.testclient import TestClient
from livekit import api

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings, list_local_voices, select_tts  # noqa: E402
from local_tts import clean_text  # noqa: E402
from server import create_app  # noqa: E402


def test_local_voice_catalog_uses_the_configured_reference_directory(tmp_path):
    (tmp_path / 'Umutoni.wav').write_bytes(b'RIFF')
    (tmp_path / 'Aline.wav').write_bytes(b'RIFF')
    (tmp_path / 'ignore.mp3').write_bytes(b'')
    settings = Settings(tts_local_voice_dir=tmp_path)

    voices = list_local_voices(settings)

    assert list(voices) == ['Aline', 'Umutoni']
    assert voices['Aline'] == tmp_path / 'Aline.wav'


def test_local_selection_requires_a_reference_voice():
    voices_dir = Path('/tmp/kinya-selection-voices')
    settings = Settings(tts_local_voice_dir=voices_dir)
    voices_dir.mkdir(exist_ok=True)
    try:
        (voices_dir / 'Muhire.wav').write_bytes(b'RIFF')
        assert select_tts(settings, 'local', 'Muhire') == {
            'provider': 'local', 'voice': 'Muhire'}
        with pytest.raises(ValueError, match='Unknown local voice'):
            select_tts(settings, 'local', 'Nobody')
    finally:
        (voices_dir / 'Muhire.wav').unlink(missing_ok=True)
        voices_dir.rmdir()


def test_gemini_selection_accepts_a_supported_gemini_voice():
    settings = Settings()
    assert select_tts(settings, 'gemini', 'Elio') == {
        'provider': 'gemini', 'voice': 'Elio'}


def test_local_tts_removes_expressive_markup_before_synthesis():
    text = '<expr type="expression" label="Warm"/> Muraho! <laugh> <expr type="break" label="short"/> Ni meza.'
    assert clean_text(text) == 'Muraho! Ni meza.'


class _Rooms:
    async def list_rooms(self, _request):
        return api.ListRoomsResponse(rooms=[])


class _LiveKit:
    def __init__(self):
        self.room = _Rooms()

    async def aclose(self):
        pass


def _settings(voices):
    settings = Settings(tts_local_voice_dir=voices)
    settings.openrouter_api_key = 'test-key'
    settings.livekit_api_key = 'APItest'
    settings.livekit_api_secret = 'secret-' + 'x' * 32
    return settings


def test_voice_endpoint_exposes_gemini_and_local_choices(tmp_path):
    (tmp_path / 'Aline.wav').write_bytes(b'RIFF')
    with TestClient(create_app(_settings(tmp_path), livekit_api=_LiveKit())) as client:
        body = client.get('/api/voices').json()

    assert body['local'] == [{'id': 'Aline', 'label': 'Aline'}]
    assert any(voice['id'] == 'Elio' for voice in body['gemini'])


def test_token_carries_the_callers_tts_choice_to_the_agent(tmp_path):
    (tmp_path / 'Aline.wav').write_bytes(b'RIFF')
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, livekit_api=_LiveKit())) as client:
        response = client.post('/api/token', json={
            'tts_provider': 'local', 'tts_voice': 'Aline'})

    assert response.status_code == 200
    claims = api.TokenVerifier(settings.livekit_api_key, settings.livekit_api_secret).verify(
        response.json()['token'])
    assert claims.room_config.metadata == '{"provider": "local", "voice": "Aline"}'


def test_agent_builds_the_selected_local_engine_from_room_metadata(tmp_path):
    (tmp_path / 'Aline.wav').write_bytes(b'RIFF')
    import agent

    settings = _settings(tmp_path)
    choice = agent.room_tts_choice('{"provider":"local","voice":"Aline"}', settings)
    engine = agent.make_tts(choice, settings, lambda _label: None)

    assert choice == {'provider': 'local', 'voice': 'Aline'}
    assert engine.provider == 'local'
    assert engine._voice == 'Aline'


def test_local_tts_retries_shared_service_when_another_user_is_speaking(tmp_path):
    from livekit.agents.types import APIConnectOptions
    from local_tts import LocalTTS

    (tmp_path / 'Aline.wav').write_bytes(b'RIFF')

    async def exercise():
        calls = []

        async def speak(request):
            calls.append(await request.json())
            if len(calls) == 1:
                return web.Response(status=429, headers={'Retry-After': '0'})
            audio = io.BytesIO()
            with wave.open(audio, 'wb') as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b'\x01\x00' * 160)
            return web.Response(body=audio.getvalue(), content_type='audio/wav')

        app = web.Application()
        app.router.add_post('/api/speak', speak)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        session = aiohttp.ClientSession()
        try:
            settings = Settings(tts_local_voice_dir=tmp_path,
                                tts_local_url=f'http://127.0.0.1:{port}')
            engine = LocalTTS(settings=settings, voice='Aline', http_session=session)
            frame = await engine.synthesize(
                '<expr type="expression" label="Warm"/> Muraho.',
                conn_options=APIConnectOptions(max_retry=0, timeout=2)).collect()
            return calls, frame
        finally:
            await session.close()
            await runner.cleanup()

    calls, frame = asyncio.run(exercise())
    assert len(calls) == 2
    assert calls[-1]['voice'] == 'Aline'
    assert calls[-1]['match_voice'] is False
    assert frame.sample_rate == 16000 and frame.samples_per_channel >= 160
