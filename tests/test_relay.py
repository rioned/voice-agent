"""Backend tests. Fakes stand in for both models so these stay fast and offline;
the real checkpoints are exercised by tests/live_check.py.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr import is_speakable                                   # noqa: E402
from config import Settings                                    # noqa: E402
from server import create_app                                  # noqa: E402
from streaming import SAMPLE_RATE, Segmenter, decode_pcm       # noqa: E402
from tts_bridge import Speech, SynthesisError                  # noqa: E402


# ----------------------------------------------------------------- fakes
class FakeTranscriber:
    status, error = 'ready', None

    def __init__(self, text='muraho neza'):
        self.text = text
        self.calls = []

    async def transcribe(self, audio, final):
        self.calls.append((len(audio), final))
        return self.text


class FakeVoice:
    status, error, sample_rate, load_seconds = 'ready', None, 16000, 0.1

    def __init__(self, fail=False):
        self.fail = fail
        self.spoken = []

    async def speak(self, text, voice_path, speed=1.0, expressiveness=0.667, rhythm=0.8):
        if self.fail:
            raise SynthesisError('voice exploded')
        self.spoken.append((text, voice_path, speed))
        return Speech(b'\x01\x00' * 800, 16000, 0.05, 12)

    async def stop(self):
        pass


@pytest.fixture
def voices(tmp_path):
    directory = tmp_path / 'voices'
    directory.mkdir()
    (directory / 'Aline.wav').write_bytes(b'RIFF')
    (directory / 'Muhire.wav').write_bytes(b'RIFF')
    return directory


@pytest.fixture
def settings(voices):
    return Settings(voice_dirs=(voices,))


def tone(seconds, amplitude=0.3, rate=SAMPLE_RATE):
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    return (np.sin(2 * np.pi * 180 * t) * amplitude).astype(np.float32)


def pcm(samples):
    return (np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()


def send_audio(ws, samples, frame=1600):
    """Send audio the way the capture worklet does: 100 ms frames."""
    for i in range(0, len(samples), frame):
        ws.send_bytes(pcm(samples[i:i + frame]))


def drain(ws):
    """Collect messages until the session ends. Returns (kinds, payloads, audio)."""
    kinds, payloads, audio = [], [], []
    while True:
        message = ws.receive()
        if message.get('bytes') is not None:
            audio.append(message['bytes'])
            continue
        if message['type'] == 'websocket.close' or message.get('text') is None:
            break
        payload = json.loads(message['text'])
        kinds.append(payload['type'])
        payloads.append(payload)
        if payload['type'] in ('stopped', 'error'):
            break
    return kinds, payloads, audio


# ------------------------------------------------------------- unit: audio
def test_decode_pcm_roundtrip():
    samples = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    assert np.allclose(decode_pcm(pcm(samples)), samples, atol=1e-3)


@pytest.mark.parametrize('payload', [b'', b'\x00', b'\x00' * 40000])
def test_decode_pcm_rejects_bad_frames(payload):
    with pytest.raises(ValueError):
        decode_pcm(payload)


def test_segmenter_emits_one_turn_per_pause():
    segmenter = Segmenter(silence_seconds=0.3)
    speech, silence = tone(1.0), np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    emitted = []
    for block in (speech, silence, speech, silence):
        for i in range(0, len(block), 1600):
            emitted += segmenter.feed(block[i:i + 1600])
    assert len(emitted) == 2
    assert [u.segment_id for u in emitted] == [0, 1]
    assert all(u.seconds >= 0.9 for u in emitted)


def test_segmenter_caps_a_monologue():
    segmenter = Segmenter(max_seconds=2.0)
    speech = tone(5.0)
    emitted = []
    for i in range(0, len(speech), 1600):
        emitted += segmenter.feed(speech[i:i + 1600])
    assert len(emitted) >= 2
    assert all(u.seconds <= 2.2 for u in emitted)


def test_segmenter_ignores_silence_and_discards_on_demand():
    segmenter = Segmenter()
    quiet = np.zeros(1600, dtype=np.float32)
    assert segmenter.feed(quiet) == []
    for i in range(5):
        segmenter.feed(tone(0.1))
    segmenter.discard()
    assert segmenter.snapshot() is None


@pytest.mark.parametrize('text,expected', [
    ('muraho neza', True), ('', False), ('   ', False), ('...', False),
    ('!?', False), ('Thank you.', False), ('murakoze', False), ('Amen', False),
    ('murakoze cyane kubwibi', True),
])
def test_is_speakable(text, expected):
    assert is_speakable(text) is expected


# ------------------------------------------------------------- unit: http
def test_health_reports_both_engines(settings):
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        body = client.get('/api/health').json()
    assert body['status'] == 'ready'
    assert body['transcriber']['status'] == 'ready'
    assert body['voice']['status'] == 'ready'


def test_health_is_not_ready_when_voice_is_down(settings):
    voice = FakeVoice()
    voice.status, voice.error = 'error', 'no checkpoint'
    app = create_app(settings, FakeTranscriber(), voice)
    with TestClient(app) as client:
        body = client.get('/api/health').json()
    assert body['status'] == 'error'
    assert body['voice']['error'] == 'no checkpoint'


def test_voices_are_listed_and_previewable(settings):
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        body = client.get('/api/voices').json()
        assert [v['id'] for v in body['voices']] == ['Aline', 'Muhire']
        assert client.get('/api/voices/Aline/sample').status_code == 200
        assert client.get('/api/voices/Nobody/sample').status_code == 404


def test_security_headers_are_set(settings):
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        headers = client.get('/api/health').headers
    assert headers['x-frame-options'] == 'DENY'
    assert "default-src 'self'" in headers['content-security-policy']
    assert headers['cache-control'] == 'no-store'


# --------------------------------------------------------- integration: ws
def relay_session(client, voice_name='Aline', **start):
    context = client.websocket_connect('/api/relay')
    ws = context.__enter__()
    ws.send_json({'type': 'start', 'voice': voice_name, **start})
    return context, ws, ws.receive_json()


def test_full_turn_is_transcribed_then_spoken(settings):
    transcriber, voice = FakeTranscriber('muraho neza'), FakeVoice()
    app = create_app(settings, transcriber, voice)
    with TestClient(app) as client:
        context, ws, ready = relay_session(client)
        assert ready['type'] == 'ready'
        assert ready['sample_rate'] == SAMPLE_RATE
        assert ready['voice'] == 'Aline'

        send_audio(ws, tone(1.2))
        send_audio(ws, np.zeros(int(0.8 * SAMPLE_RATE), dtype=np.float32))
        ws.send_text(json.dumps({'type': 'stop'}))
        kinds, payloads, audio = drain(ws)
        context.__exit__(None, None, None)

    assert 'final' in kinds and 'speech' in kinds and kinds[-1] == 'stopped'
    header = next(p for p in payloads if p['type'] == 'speech')
    assert header['text'] == 'muraho neza'
    assert header['sample_rate'] == 16000
    assert len(audio) == 1 and len(audio[0]) == header['nbytes']
    assert voice.spoken and voice.spoken[0][0] == 'muraho neza'


def test_unspeakable_text_is_not_sent_to_the_voice(settings):
    voice = FakeVoice()
    app = create_app(settings, FakeTranscriber('Thank you.'), voice)
    with TestClient(app) as client:
        context, ws, _ = relay_session(client)
        send_audio(ws, tone(1.2))
        ws.send_text(json.dumps({'type': 'stop'}))
        kinds, _, audio = drain(ws)
        context.__exit__(None, None, None)
    assert 'skipped' in kinds and 'speech' not in kinds
    assert audio == [] and voice.spoken == []


def test_synthesis_failure_degrades_to_a_skip(settings):
    app = create_app(settings, FakeTranscriber(), FakeVoice(fail=True))
    with TestClient(app) as client:
        context, ws, _ = relay_session(client)
        send_audio(ws, tone(1.2))
        ws.send_text(json.dumps({'type': 'stop'}))
        kinds, payloads, audio = drain(ws)
        context.__exit__(None, None, None)
    assert [p['reason'] for p in payloads if p['type'] == 'skipped'] == ['voice exploded']
    assert 'speech' not in kinds and audio == []


def test_gate_suppresses_audio_while_the_relay_speaks(settings):
    transcriber = FakeTranscriber()
    app = create_app(settings, transcriber, FakeVoice())
    with TestClient(app) as client:
        context, ws, _ = relay_session(client)
        ws.send_text(json.dumps({'type': 'gate', 'active': True}))
        send_audio(ws, tone(1.5))             # our own voice, through the speakers
        ws.send_text(json.dumps({'type': 'gate', 'active': False}))
        ws.send_text(json.dumps({'type': 'stop'}))
        kinds, _, audio = drain(ws)
        context.__exit__(None, None, None)
    assert transcriber.calls == []            # nothing gated reached the model
    assert 'speech' not in kinds and audio == []


def test_voice_and_knobs_can_change_mid_session(settings, voices):
    voice = FakeVoice()
    app = create_app(settings, FakeTranscriber(), voice)
    with TestClient(app) as client:
        context, ws, _ = relay_session(client)
        ws.send_text(json.dumps({'type': 'config', 'voice': 'Muhire', 'speed': 1.4}))
        send_audio(ws, tone(1.2))
        ws.send_text(json.dumps({'type': 'stop'}))
        drain(ws)
        context.__exit__(None, None, None)
    assert voice.spoken[0][1].endswith('Muhire.wav')
    assert voice.spoken[0][2] == 1.4


@pytest.mark.parametrize('message', [
    {'type': 'start', 'voice': 'Nobody'},
    {'type': 'start', 'speed': 9.0},
    {'type': 'hello'},
])
def test_bad_start_messages_are_refused(settings, message):
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        with client.websocket_connect('/api/relay') as ws:
            ws.send_json(message)
            assert ws.receive_json()['type'] == 'error'


def test_session_refused_while_a_model_is_loading(settings):
    transcriber = FakeTranscriber()
    transcriber.status = 'loading'
    app = create_app(settings, transcriber, FakeVoice())
    with TestClient(app) as client:
        with client.websocket_connect('/api/relay') as ws:
            payload = ws.receive_json()
    assert payload['type'] == 'error' and 'loading' in payload['message']


def test_backlog_drops_oldest_turns(settings):
    """A slow CPU must lose old audio loudly, not queue minutes of it silently."""
    from pipeline import RelaySession

    class Sink:
        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

    session = RelaySession(Sink(), FakeTranscriber(), FakeVoice(), settings,
                           {'voices': {}, 'voice': 'Aline', 'voice_path': '/x.wav',
                            'speed': 1.0, 'expressiveness': 0.667, 'rhythm': 0.8})
    for i in range(settings.max_pending + 3):
        session.enqueue(type('U', (), {'segment_id': i, 'audio': np.zeros(10)})())
    assert len(session.pending) == settings.max_pending
    assert session.dropped == 3
    assert session.pending[0].segment_id == 3          # oldest went first


# ------------------------------------------------- reaching it over the LAN
@pytest.fixture
def certs(tmp_path):
    directory = tmp_path / 'certs'
    directory.mkdir()
    (directory / 'lan-ca.crt').write_text('-----BEGIN CERTIFICATE-----\nnot a real one\n')
    return directory


def test_setup_page_is_served(settings):
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        response = client.get('/setup')
    assert response.status_code == 200
    assert 'Install the certificate' in response.text


def test_ca_download_offers_the_certificate(voices, certs):
    settings = Settings(voice_dirs=(voices,), certs_dir=certs)
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        response = client.get('/api/ca.crt')
        health = client.get('/api/health').json()
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('application/x-x509-ca-cert')
    assert 'umvikana-lan-ca.crt' in response.headers['content-disposition']
    assert health['lan'] == {'certificate': True, 'passcode': False}


def test_ca_download_is_absent_until_certificates_exist(voices, tmp_path):
    # Pointed at an empty directory on purpose: this must not pass or fail
    # depending on whether certificates happen to exist on the machine.
    settings = Settings(voice_dirs=(voices,), certs_dir=tmp_path / 'nothing-here')
    app = create_app(settings, FakeTranscriber(), FakeVoice())
    with TestClient(app) as client:
        assert client.get('/api/ca.crt').status_code == 404
        assert client.get('/api/health').json()['lan']['certificate'] is False


def locked_app(voices, certs):
    settings = Settings(voice_dirs=(voices,), certs_dir=certs, token='hunter2')
    return create_app(settings, FakeTranscriber(), FakeVoice())


def test_passcode_blocks_everything_except_the_certificate(voices, certs):
    with TestClient(locked_app(voices, certs)) as client:
        assert client.get('/').status_code == 401
        assert client.get('/api/health').status_code == 401
        # A device cannot authenticate before it trusts the connection, so the
        # certificate download stays reachable.
        assert client.get('/api/ca.crt').status_code == 200


def test_passcode_in_the_url_is_traded_for_a_cookie(voices, certs):
    with TestClient(locked_app(voices, certs)) as client:
        response = client.get('/?key=hunter2', follow_redirects=False)
        assert response.status_code == 303
        assert response.headers['location'].endswith('/')      # key dropped again
        assert 'key' not in response.headers['location']
        assert response.cookies['umvikana_key'] == 'hunter2'
        assert client.get('/').status_code == 200               # cookie now carried


def test_wrong_passcode_is_refused(voices, certs):
    with TestClient(locked_app(voices, certs)) as client:
        assert client.get('/?key=wrong').status_code == 401


def test_websocket_requires_the_passcode_too(voices, certs):
    app = locked_app(voices, certs)
    with TestClient(app) as client:
        with pytest.raises(Exception):
            with client.websocket_connect('/api/relay'):
                pass
        client.cookies.set('umvikana_key', 'hunter2')
        with client.websocket_connect('/api/relay') as ws:
            ws.send_json({'type': 'start', 'voice': 'Aline'})
            assert ws.receive_json()['type'] == 'ready'
