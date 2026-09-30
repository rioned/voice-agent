"""Fast tests: no network, no LiveKit server, no Whisper checkpoint.

The voice is tested against a local fake of OpenRouter's /audio/speech; the web
server against a fake LiveKit API; the ears against a fake Whisper model.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import aiohttp
import jwt as _unused  # noqa: F401  (pyjwt ships with livekit-api; fail early if missing)
import numpy as np
import pytest
from aiohttp import web
from fastapi.testclient import TestClient
from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kinya_stt  # noqa: E402
import openrouter_tts  # noqa: E402
from config import Settings  # noqa: E402

NO_RETRY = APIConnectOptions(max_retry=0, timeout=5)


def settings(**overrides) -> Settings:
    base = Settings()
    base.openrouter_api_key = 'sk-test'
    base.livekit_api_key = 'APItest'
    base.livekit_api_secret = 'secret-' + 'x' * 32
    base.token = ''
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


# ------------------------------------------------------------------ ears
@pytest.mark.parametrize('text, expected', [
    ('Muraho, nashakaga kubaza amasaha.', True),
    ('', False), ('  ... ', False), ('Murakoze.', False), ('Thank you', False),
    ('Murakoze cyane, ndashaka kwishyura.', True),
])
def test_is_speech(text, expected):
    assert kinya_stt.is_speech(text) is expected


def test_to_mono_16k_downmixes_and_resamples():
    seconds, rate = 1.0, 48000
    t = np.arange(int(rate * seconds)) / rate
    tone = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
    stereo = np.stack([tone, tone], axis=1).reshape(-1)
    frame = rtc.AudioFrame(stereo.tobytes(), rate, 2, len(tone))
    audio = kinya_stt.to_mono_16k([frame])
    assert audio.dtype == np.float32
    assert abs(len(audio) - 16000) < 400
    assert 0.15 < np.abs(audio).max() < 0.3


class FakeWhisper:
    def __init__(self, text, avg_logprob=-0.1, no_speech_prob=0.02):
        self.text, self.calls = text, []
        self.scores = {'avg_logprob': avg_logprob, 'no_speech_prob': no_speech_prob}

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([type('Segment', (), {'text': self.text, **self.scores})()]), None


def frames(seconds=1.0, rate=16000):
    pcm = (np.random.default_rng(0).standard_normal(int(rate * seconds)) * 3000).astype(np.int16)
    return [rtc.AudioFrame(pcm.tobytes(), rate, 1, len(pcm))]


def test_stt_decodes_as_swahili_token_and_reports_kinyarwanda():
    signals = []
    fake = FakeWhisper(' Muraho, nitwa Kalisa. ')
    stt = kinya_stt.KinyarwandaSTT(model=fake, beam_size=2, on_decoding=signals.append)
    event = asyncio.run(stt.recognize(frames(), conn_options=NO_RETRY))
    assert event.alternatives[0].text == 'Muraho, nitwa Kalisa.'
    assert event.alternatives[0].language == 'rw'
    # The checkpoint was fine-tuned with the Swahili token standing in for Kinyarwanda.
    assert fake.calls[0]['language'] == 'sw' and fake.calls[0]['beam_size'] == 2
    assert signals == [True, False]


def test_stt_drops_filler_and_clicks():
    stt = kinya_stt.KinyarwandaSTT(model=FakeWhisper('Murakoze.'))
    assert asyncio.run(stt.recognize(frames(), conn_options=NO_RETRY)).alternatives[0].text == ''
    fake = FakeWhisper('Muraho')
    stt = kinya_stt.KinyarwandaSTT(model=fake)
    assert asyncio.run(stt.recognize(frames(0.1), conn_options=NO_RETRY)).alternatives[0].text == ''
    assert fake.calls == []                   # a 100 ms click never reaches Whisper


class SharedWhisper:
    """LiveKit's inference process, in miniature: one model, one decode at a
    time, first come first served, for every call's STT."""

    def __init__(self, text='Muraho neza.'):
        self.runner = kinya_stt.WhisperRunner()
        self.runner._whisper, self.runner._beam_size = FakeWhisper(text), 3
        self.busy = self.most_at_once = 0
        self.lock = asyncio.Lock()

    async def do_inference(self, method, data):
        assert method == kinya_stt.WhisperRunner.INFERENCE_METHOD
        async with self.lock:
            self.busy += 1
            self.most_at_once = max(self.most_at_once, self.busy)
            await asyncio.sleep(0.01)
            try:
                return self.runner.run(data)
            finally:
                self.busy -= 1


def test_many_calls_share_one_whisper():
    shared = SharedWhisper('Ndashaka kwishyura fagitire.')
    calls = [kinya_stt.KinyarwandaSTT(executor=shared) for _ in range(5)]

    async def everyone_speaks():
        return await asyncio.gather(*(stt.recognize(frames(), conn_options=NO_RETRY)
                                      for stt in calls))

    events = asyncio.run(everyone_speaks())
    assert [e.alternatives[0].text for e in events] == ['Ndashaka kwishyura fagitire.'] * 5
    assert all(e.alternatives[0].confidence > 0.8 for e in events)
    assert len(shared.runner._whisper.calls) == 5 and shared.most_at_once == 1


def test_whisper_runner_round_trip():
    runner = kinya_stt.WhisperRunner()
    runner._whisper, runner._beam_size = FakeWhisper(' Yego, ni byo. '), 2
    pcm = (np.random.default_rng(1).standard_normal(16000) * 3000).astype(np.int16)
    reply = json.loads(runner.run(pcm.tobytes()))
    assert reply['text'] == 'Yego, ni byo.' and 0 < reply['confidence'] <= 1
    assert runner._whisper.calls[0]['language'] == 'sw' and runner._whisper.calls[0]['beam_size'] == 2


def test_stt_needs_exactly_one_whisper():
    with pytest.raises(ValueError):
        kinya_stt.KinyarwandaSTT()
    with pytest.raises(ValueError):
        kinya_stt.KinyarwandaSTT(model=FakeWhisper('x'), executor=SharedWhisper())


# ----------------------------------------------------------------- voice
MARKED = ('<expr type="expression" label="Warm, Welcoming"/> Muraho Kalisa! '
          '<expr type="expression" label="Sincere, Subdued"/> Mbabarira cyane, '
          'nta makuru mfite kuri ibyo ubu. <expr type="sound" label="sigh"/>')


def make_tts(**kwargs) -> openrouter_tts.TTS:
    return openrouter_tts.TTS(api_key='sk-test', style='Native Kinyarwanda speaker', **kwargs)


def test_spans_carry_one_emotion_each_and_lower_sounds():
    spans = make_tts().spans(MARKED)
    assert [s.label for s in spans] == ['Warm, Welcoming', 'Sincere, Subdued']
    assert spans[0].style == 'Native Kinyarwanda speaker, Warm, Welcoming'
    assert spans[0].text == 'Muraho Kalisa!'
    # The sound becomes Gemini's own inline tag, in the words; no <expr> survives.
    assert spans[1].text.endswith('<sigh>')
    assert all('<expr' not in s.text for s in spans)


def test_text_without_markup_is_one_span_in_the_persona_style():
    [span] = make_tts().spans('Muraho neza.')
    assert (span.text, span.style, span.label) == ('Muraho neza.', 'Native Kinyarwanda speaker', '')


def test_clauses_are_short_but_not_fragments():
    text = ('Muraho neza, ndi Umvikana, umukozi wa serivisi z abakiriya. Turafunguye kuva saa '
            'mbiri za mu gitondo, kandi twishimiye kugufasha. Yego!')
    pieces = openrouter_tts.clauses(text)
    assert ' '.join(pieces) == text
    assert all(len(p) >= openrouter_tts.MIN_CLAUSE // 2 for p in pieces)
    assert len(pieces) >= 3
    assert openrouter_tts.clauses('Yego.') == ['Yego.']


def test_extended_voices_are_accepted_but_nonsense_names_are_not():
    assert make_tts(voice='Elio')._opts.voice == 'Elio'
    assert make_tts()._opts.voice == 'Elio'                      # the default
    for bad in ('', 'Elio; rm', '../x'):
        with pytest.raises(ValueError):
            make_tts(voice=bad)


def test_default_persona_style_is_podcast_in_kinyarwanda():
    style = Settings().tts_style
    assert style.startswith('Podcast') and 'Kinyarwanda' in style


class FakeOpenRouter:
    """A local /audio/speech: one PCM sample per request, valued by request order."""

    def __init__(self, status=200, delays=None):
        self.requests, self.status, self.delays = [], status, delays or {}

    async def handle(self, request):
        body = await request.json()
        self.requests.append((request.headers.get('Authorization'), body))
        if self.status != 200:
            return web.json_response({'error': {'message': 'bad'}}, status=self.status)
        marker = len(self.requests)
        await asyncio.sleep(self.delays.get(body['input'], 0))
        return web.Response(body=np.full(2400, marker, dtype='<i2').tobytes(),
                            headers={'Content-Type': 'audio/pcm;rate=24000;channels=1'})


async def synthesize(text, server: FakeOpenRouter, **kwargs):
    app = web.Application()
    app.router.add_post('/api/v1/audio/speech', server.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as http:
            tts = make_tts(base_url=f'http://127.0.0.1:{port}/api/v1', http_session=http, **kwargs)
            pcm = []
            async with tts.synthesize(text, conn_options=NO_RETRY) as stream:
                async for event in stream:
                    pcm.append(np.frombuffer(event.frame.data, dtype='<i2'))
            return np.concatenate(pcm) if pcm else np.empty(0, np.int16)
    finally:
        await runner.cleanup()


def test_synthesis_sends_style_as_instructions_and_keeps_order():
    styles = []
    # The first clause is slowest: parallel requests must still play in text order.
    first = 'Muraho Kalisa!'
    server = FakeOpenRouter(delays={first: 0.3})
    pcm = asyncio.run(synthesize(MARKED, server, on_style=styles.append))
    bodies = [body for _, body in server.requests]
    assert server.requests[0][0] == 'Bearer sk-test'
    assert {b['model'] for b in bodies} == {'google/gemini-3.8-flash-lite-tts'}
    assert all(b['response_format'] == 'pcm' and b['voice'] == 'Elio' for b in bodies)
    by_text = {b['input']: b['instructions'] for b in bodies}
    assert by_text[first] == 'Native Kinyarwanda speaker, Warm, Welcoming'
    assert all('Sincere, Subdued' in style for text, style in by_text.items() if text != first)
    assert styles == ['Warm, Welcoming', 'Sincere, Subdued']
    # Audio comes back in the order the text was written, not the order requests finished.
    runs = pcm[np.r_[True, np.diff(pcm) != 0]]
    order = [int(v) for v in runs if v]          # 0 is the emitter's frame padding
    expected = [1 + [b['input'] for b in bodies].index(t)
                for t in [p for s in make_tts().spans(MARKED) for p in openrouter_tts.clauses(s.text)]]
    assert order == expected


def test_synthesis_error_is_an_api_status_error():
    with pytest.raises(APIStatusError) as caught:
        asyncio.run(synthesize('Muraho.', FakeOpenRouter(status=400)))
    assert caught.value.status_code == 400 and caught.value.retryable is False


# --------------------------------------------------------------- the agent
def test_instructions_are_kinyarwanda_and_skip_template_comments(tmp_path, monkeypatch):
    import agent
    (tmp_path / 'amabwiriza.md').write_text('Uri Umvikana.', encoding='utf-8')
    (tmp_path / 'ubumenyi.md').write_text('<!-- urugero -->\nAmasaha: saa mbiri.', encoding='utf-8')
    monkeypatch.setattr(agent.settings, 'prompts_dir', tmp_path)
    text = agent.build_instructions()
    assert text.startswith('Uri Umvikana.')
    assert 'Amasaha: saa mbiri.' in text and 'urugero' not in text
    (tmp_path / 'ubumenyi.md').write_text('<!-- only a template -->', encoding='utf-8')
    assert "Nta makuru yihariye" in agent.build_instructions()


def test_shipped_prompts_exist_and_demand_kinyarwanda():
    import agent
    assert 'Kinyarwanda gusa' in agent.read_prompt('amabwiriza.md')
    assert agent.read_prompt('indamukanyo.md')
    assert agent.read_prompt('ubumenyi.md') == ''      # the template is all comment


# ------------------------------------------------------------ web server
class FakeRooms:
    def __init__(self, busy=0):
        self.busy = busy

    async def list_rooms(self, _request):
        from livekit import api
        rooms = [api.Room(name=f'umvikana-{i}', num_participants=2) for i in range(self.busy)]
        rooms.append(api.Room(name='someone-else', num_participants=5))
        return api.ListRoomsResponse(rooms=rooms)


class FakeLiveKit:
    def __init__(self, busy=0):
        self.room = FakeRooms(busy)

    async def aclose(self):
        pass


def client(busy=0, **overrides) -> TestClient:
    import server
    return TestClient(server.create_app(settings(**overrides), livekit_api=FakeLiveKit(busy)))


def test_token_dispatches_the_agent_into_a_fresh_room():
    from livekit import api
    s = settings()
    with client() as c:
        response = c.post('/api/token')
    assert response.status_code == 200
    grant = response.json()
    assert grant['path'] == '/lk' and grant['room'].startswith('umvikana-')
    claims = api.TokenVerifier(s.livekit_api_key, s.livekit_api_secret).verify(grant['token'])
    assert claims.video.room == grant['room'] and claims.video.room_join
    assert claims.video.can_publish and claims.video.can_subscribe
    assert [a.agent_name for a in claims.room_config.agents] == ['umvikana']


def test_token_refused_when_every_line_is_busy():
    with client(busy=2, max_sessions=2) as c:
        response = c.post('/api/token')
    assert response.status_code == 503
    busy = response.json()
    assert 'Imirongo yose' in busy['detail']
    # The page waits on hold and asks again, rather than failing the caller.
    assert busy['busy'] is True and busy['retry_after'] > 0
    assert response.headers['retry-after'] == str(busy['retry_after'])


def test_many_callers_at_once_get_exactly_the_free_lines():
    """Callers pressing start together: every free line is handed out once,
    never twice, even though the rooms do not exist until they join."""
    import httpx
    import server

    class SlowRooms(FakeRooms):
        async def list_rooms(self, request):
            await asyncio.sleep(0.02)            # LiveKit answers while others ask
            return await super().list_rooms(request)

    livekit = FakeLiveKit(busy=1)
    livekit.room = SlowRooms(1)
    app = server.create_app(settings(max_sessions=4), livekit_api=livekit)

    async def callers(n):
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url='http://t') as http:
                return await asyncio.gather(*(http.post('/api/token') for _ in range(n)))

    replies = asyncio.run(callers(8))
    granted = [r.json()['room'] for r in replies if r.status_code == 200]
    assert len(granted) == 3 and len(set(granted)) == 3     # 4 lines, 1 already in use
    assert all(r.json().get('busy') for r in replies if r.status_code != 200)


def test_a_joined_room_is_counted_once_not_twice():
    import server
    livekit = FakeLiveKit()
    with TestClient(server.create_app(settings(max_sessions=2), livekit_api=livekit)) as c:
        first = c.post('/api/token').json()['room']
        # The caller joins: the reservation turns into a live room.
        livekit.room.list_rooms = _rooms_named(first)
        assert c.post('/api/token').status_code == 200      # line 2 of 2
        assert c.post('/api/token').status_code == 503
        assert c.get('/api/health').json()['sessions_in_use'] == 2


def _rooms_named(*names):
    async def list_rooms(_request):
        from livekit import api
        return api.ListRoomsResponse(rooms=[api.Room(name=n, num_participants=2) for n in names])
    return list_rooms


def test_token_refused_without_openrouter_key():
    with client(openrouter_api_key='') as c:
        assert c.post('/api/token').status_code == 503


def test_page_is_kinyarwanda_with_a_strict_csp():
    with client() as c:
        page = c.get('/')
    assert page.status_code == 200 and '<html lang="rw">' in page.text
    assert 'Tangira ikiganiro' in page.text
    csp = page.headers['content-security-policy']
    assert "script-src 'self'" in csp and "connect-src 'self'" in csp
    assert c.get('/static/vendor/livekit-client.esm.mjs').status_code == 200


def test_passcode_gate_covers_pages_tokens_and_signaling():
    with client(token='ijambo') as c:
        assert c.get('/').status_code == 401
        assert c.post('/api/token').status_code == 401
        assert c.get('/lk/rtc/validate').status_code == 401
        entered = c.get('/?key=ijambo', follow_redirects=False)
        assert entered.status_code == 303 and 'key=' not in entered.headers['location']
        assert c.get('/').status_code == 200          # the cookie now carries it


def test_signaling_proxy_refuses_other_origins():
    from starlette.websockets import WebSocketDisconnect
    with client() as c:
        with pytest.raises(WebSocketDisconnect) as closed:
            with c.websocket_connect('/lk/rtc', headers={'origin': 'https://evil.example'}):
                pass
    assert closed.value.code == 1008


def test_health_names_the_three_models():
    with client() as c:
        health = c.get('/api/health').json()
    assert health['models']['llm'] == 'openai/gpt-6-luna'
    assert health['models']['tts'] == 'google/gemini-3.8-flash-lite-tts'
    assert 'Whisper' in health['models']['stt']


# ------------------------------------------------------- human sounds
def test_every_sound_in_the_vocabulary_is_lowered_to_its_gemini_tag():
    assert len(openrouter_tts.ALL_SOUNDS) == 22            # + 2 pause lengths = 24 tags
    for label in openrouter_tts.ALL_SOUNDS:
        lowered = openrouter_tts.lower_sounds(f'Yego. <expr type="sound" label="{label}"/> Reka.')
        assert lowered == f'Yego. <{label}> Reka.', label


@pytest.mark.parametrize('label, tag', [
    ('long', 'long pause'), ('short', 'short pause'), ('300ms', 'short pause'),
    ('1.5s', 'long pause'), ('1200ms', 'long pause'), ('', 'short pause'),
])
def test_breaks_become_short_or_long_pauses(label, tag):
    assert openrouter_tts.lower_sounds(f'A <expr type="break" label="{label}"/> B') == f'A <{tag}> B'


def test_sound_aliases_and_unknown_sounds():
    lower = openrouter_tts.lower_sounds
    assert lower('<expr type="sound" label="Clears Throat"/>') == '<throat-clearing>'
    assert lower('<expr type="sound" label="laughing"/>') == '<laugh>'
    assert lower('A <expr type="sound" label="dances"/> B') == 'A B'     # dropped, words kept
    # the delivery marker is not a sound: it is left for the style channel
    marker = '<expr type="expression" label="Warm"/>'
    assert lower(marker) == marker


def test_the_llm_is_taught_all_24_tags_and_the_every_reply_rule():
    text = make_tts().markup.llm_instructions()
    for label in [*openrouter_tts.ALL_SOUNDS, 'short', 'long']:
        assert label in text, label
    assert 'every reply carries at least one sound or pause' in text


def test_full_vocabulary_survives_the_framework_lowering():
    spans = make_tts().spans('<expr type="expression" label="Wry"/> <expr type="sound" label="snicker"/> '
                             'Yego. <expr type="break" label="long"/> Reka ndebe.')
    assert spans[0].text == '<snicker> Yego. <long pause> Reka ndebe.'


def test_raw_tags_never_reach_the_transcript():
    assert openrouter_tts.strip_native_sounds('Muraho <laugh> neza <heavy breath> cyane.') == 'Muraho neza cyane.'
    assert openrouter_tts.strip_native_sounds('a < b') == 'a < b'


def test_transcription_node_strips_raw_tags_split_across_chunks():
    import agent

    async def chunks():
        for piece in ['Muraho ', '<hea', 'vy breath> neza', ' <snick', 'er>', ' cyane.']:
            yield piece

    async def collect():
        out = []
        async for piece in agent.Umukozi().transcription_node(chunks(), None):
            out.append(piece)
        return ''.join(out)

    assert asyncio.run(collect()) == 'Muraho neza cyane.'


def test_a_bare_sound_rides_with_the_words_next_to_it():
    spans = make_tts().spans('<expr type="expression" label="Warm"/> Muraho. <expr type="sound" label="chuckle"/> '
                             '<expr type="expression" label="Curious"/> Nagufasha iki? <expr type="break" label="short"/>')
    assert [(s.text, s.label) for s in spans] == [
        ('Muraho. <chuckle>', 'Warm'), ('Nagufasha iki? <short pause>', 'Curious')] or \
        [(s.text, s.label) for s in spans] == [
        ('Muraho.', 'Warm'), ('<chuckle> Nagufasha iki? <short pause>', 'Curious')]
    [only] = make_tts().spans('<expr type="sound" label="laugh"/>')
    assert only.text == '<laugh>'


def test_sound_split_off_by_the_sentence_tokenizer_joins_the_next_emotion():
    # LiveKit hands the TTS one sentence at a time; a sound written after the
    # previous sentence arrives at the head of the next, before its marker.
    [span] = make_tts().spans('<expr type="sound" label="chuckle"/> '
                              '<expr type="expression" label="Gently curious"/> Nakugirira iki?')
    assert (span.text, span.label) == ('<chuckle> Nakugirira iki?', 'Gently curious')


def test_a_bare_pause_is_local_silence_not_a_request():
    server = FakeOpenRouter()
    pcm = asyncio.run(synthesize('<expr type="break" label="long"/>', server))
    assert server.requests == []
    assert len(pcm) >= int(24000 * 1.2) and not pcm.any()



# ------------------------------------------------ noisy speech-to-text
def segment(text, avg_logprob, no_speech_prob=0.0):
    return type('Segment', (), {'text': text, 'avg_logprob': avg_logprob,
                                'no_speech_prob': no_speech_prob})()


def test_confidence_comes_from_whispers_own_scores():
    confident = kinya_stt.transcript_confidence([segment('muraho neza', -0.1)])
    unsure = kinya_stt.transcript_confidence([segment('muraho neza', -0.9)])
    maybe_silence = kinya_stt.transcript_confidence([segment('muraho neza', -0.1, 0.7)])
    assert confident > 0.85 and unsure < 0.45 and maybe_silence < 0.3
    assert kinya_stt.transcript_confidence([]) == 0.0


def test_stt_reports_its_confidence():
    stt = kinya_stt.KinyarwandaSTT(model=FakeWhisper('Muraho neza.', avg_logprob=-0.8))
    event = asyncio.run(stt.recognize(frames(), conn_options=NO_RETRY))
    assert 0.4 < event.alternatives[0].confidence < 0.5


def test_unsure_words_reach_the_llm_flagged_and_sure_ones_untouched():
    import agent
    from livekit.agents.llm import ChatContext, ChatMessage
    umukozi = agent.Umukozi()
    unsure = ChatMessage(role='user', content=['inka mu kirere'], transcript_confidence=0.41)
    asyncio.run(umukozi.on_user_turn_completed(ChatContext(), unsure))
    assert unsure.text_content.startswith('inka mu kirere')
    assert 'ntiyumvikanye neza' in unsure.text_content and '41%' in unsure.text_content
    sure = ChatMessage(role='user', content=['Muraho neza'], transcript_confidence=0.9)
    asyncio.run(umukozi.on_user_turn_completed(ChatContext(), sure))
    assert sure.text_content == 'Muraho neza'


def test_prompt_teaches_distrust_of_the_transcript_and_polite_repeats():
    import agent
    text = agent.read_prompt('amabwiriza.md')
    assert 'ntubyizere buhumyi' in text and 'Wasubiramo?' in text
    assert "Ntuzigere uhindura ingingo y'ikiganiro" in text


def test_ikiganiro_is_for_replies_only():
    page = (ROOT / 'static/index.html').read_text(encoding='utf-8')
    assert 'Ibisubizo bya Umvikana' in page
    app = (ROOT / 'static/app.mjs').read_text(encoding='utf-8')
    assert "turnFor(segmentId, 'agent')" in app and "'user')" not in app



# ------------------------------------------------------------ web search
def test_web_search_uses_the_cheap_engine_and_returns_speakable_text():
    import web_search
    seen = []

    async def handle(request):
        seen.append(await request.json())
        return web.json_response({'choices': [{'message': {
            'content': 'BNR: **1 USD = 1,468.65 Frw** ([bnr.rw](https://www.bnr.rw/)).',
            'annotations': [{'type': 'url_citation', 'url_citation': {'url': 'https://www.bnr.rw/x'}}]}}]})

    async def run():
        app = web.Application()
        app.router.add_post('/v1/chat/completions', handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            return await web_search.search_web('idolari uyu munsi', api_key='k', model='m',
                                               base_url=f'http://127.0.0.1:{port}/v1')
        finally:
            await runner.cleanup()

    answer = asyncio.run(run())
    assert seen[0]['plugins'] == [{'id': 'web', 'engine': 'exa', 'max_results': 2}]
    assert 'http' not in answer.split('(Sources')[0] and '**' not in answer
    assert answer.startswith('BNR: 1 USD = 1,468.65 Frw') and 'bnr.rw' in answer


def test_the_agent_has_a_search_tool_and_knows_the_date():
    import agent
    names = [getattr(t, 'id', '') for t in agent.Umukozi().tools]
    assert 'shakisha_kuri_interineti' in names and 'bika_ubutumwa' in names
    assert '# Itariki' in agent.build_instructions()
