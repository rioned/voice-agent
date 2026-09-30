"""The real conversation, end to end, with no browser and no microphone.

Needs ./run.sh running. By default it calls in over the LAN address, exactly
as another PC would (HTTPS/WSS, verified against this machine's local CA).
UMVIKANA_URL overrides it (e.g. http://127.0.0.1:8600 for ./run.sh --local).

A scripted caller:

  1. asks the web server for a token (which dispatches the agent into a room),
  2. joins through the web server's /lk proxy, exactly as the page does,
  3. waits for Umvikana's greeting,
  4. speaks Kinyarwanda into the room (synthesized with a *different* Gemini
     voice, so the caller is not the agent talking to itself),
  5. records the reply, and checks it: a transcript arrived, audio arrived, it
     carried an emotion, and local Whisper hears Kinyarwanda words in the audio.

Everything lands in var/live-check/ so it can be listened to.

    .venv/bin/python tests/live_check.py
    .venv/bin/python tests/live_check.py "Muraho, ndashaka kumenya igiciro cya serivisi."
"""
from __future__ import annotations

import asyncio
import json
import os
import ssl
import subprocess
import sys
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from livekit import rtc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import Settings  # noqa: E402
from kinya_stt import is_speech, load_whisper  # noqa: E402


def lan_url() -> str:
    try:
        address = subprocess.run(['hostname', '-I'], capture_output=True, text=True,
                                 timeout=5).stdout.split()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        address = '127.0.0.1'
    return f'https://{address}:8600'


WEB = os.getenv('UMVIKANA_URL', '').rstrip('/') or lan_url()
CA = ROOT / 'certs/lan-ca.crt'
TLS = None
if WEB.startswith('https') and CA.is_file():
    # Trust this machine's local CA *in addition to* the public roots (OpenRouter
    # still needs those). The LiveKit SDK (Rust) reads SSL_CERT_FILE.
    import certifi
    bundle = ROOT / 'var/test-ca-bundle.pem'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_text(Path(certifi.where()).read_text() + '\n' + CA.read_text())
    os.environ['SSL_CERT_FILE'] = str(bundle)
    TLS = ssl.create_default_context(cafile=str(bundle))
OUT = ROOT / 'var/live-check'
RATE = 48000
CALLER_LINES = [
    "Muraho! Nitwa Kalisa. Nashakaga kubaza amasaha mukoreraho.",
]


async def caller_speech(settings: Settings, http: aiohttp.ClientSession, text: str) -> np.ndarray:
    """The caller's line as 48 kHz int16, spoken by another Gemini voice."""
    async with http.post(f'{settings.openrouter_base_url}/audio/speech',
                         headers={'Authorization': f'Bearer {settings.openrouter_api_key}'},
                         json={'model': settings.tts_model, 'input': text, 'voice': 'Puck',
                               'response_format': 'pcm'}) as response:
        response.raise_for_status()
        pcm24 = np.frombuffer(await response.read(), dtype='<i2').astype(np.float32)
    x = np.arange(0, len(pcm24), 24000 / RATE)
    return np.interp(x, np.arange(len(pcm24)), pcm24).astype(np.int16)


def save_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.astype('<i2').tobytes())


async def main() -> int:
    settings = Settings()
    lines = sys.argv[1:] or CALLER_LINES
    room = rtc.Room()
    transcripts: list[dict] = []
    agent_audio: list[np.ndarray] = []
    agent_states: list[tuple[float, str]] = []
    emotions: list[str] = []
    turn = {'n': 0, 'spoke_at': 0.0}
    audio_rate = {'rate': RATE}

    async def record(track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=RATE, num_channels=1)
        async for event in stream:
            agent_audio.append(np.frombuffer(event.frame.data, dtype=np.int16).copy())

    @room.on('track_subscribed')
    def _track(track, publication, participant):
        # The agent's voice only; 'background_audio' is its thinking sound.
        if track.kind == rtc.TrackKind.KIND_AUDIO and publication.name != 'background_audio':
            asyncio.ensure_future(record(track))

    @room.on('participant_attributes_changed')
    def _attrs(changed, participant):
        if 'lk.agent.state' in changed:
            agent_states.append((time.monotonic(), changed['lk.agent.state']))
        if changed.get('umvikana.emotion'):
            emotions.append(f"{changed['umvikana.emotion']} -> {changed.get('umvikana.mood', '')}")

    async def on_text(reader: rtc.TextStreamReader, identity: str) -> None:
        text = await reader.read_all()
        attrs = reader.info.attributes or {}
        segment = attrs.get('lk.segment_id') or reader.info.stream_id
        entry = {'who': 'agent' if identity != room.local_participant.identity else 'caller',
                 'text': text, 'turn': turn['n'], 'segment': segment,
                 'expression': attrs.get('lk.expression')}
        # A caller segment is published as interim, then final, under one id.
        for index, seen in enumerate(transcripts):
            if seen['segment'] == segment:
                transcripts[index] = entry
                return
        transcripts.append(entry)

    room.register_text_stream_handler(
        'lk.transcription', lambda reader, identity: asyncio.ensure_future(on_text(reader, identity)))

    async def wait_state(target: str, after: float, timeout: float) -> float:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for at, value in agent_states:
                if at > after and value == target:
                    return at
            await asyncio.sleep(0.05)
        raise TimeoutError(f'agent never reached {target!r}; states: {[s for _, s in agent_states]}')

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=TLS or True)) as http:
        async with http.post(f'{WEB}/api/token') as response:
            grant = await response.json()
            assert response.status == 200, grant
        print(f"room {grant['room']}: joining through {WEB}{grant['path']}")
        speech = [await caller_speech(settings, http, line) for line in lines]

        started = time.monotonic()
        await room.connect(WEB.replace('http', 'ws', 1) + grant['path'], grant['token'])
        source = rtc.AudioSource(RATE, 1)
        track = rtc.LocalAudioTrack.create_audio_track('mikoro', source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))

        spoke = await wait_state('speaking', started, 60)
        print(f'greeting started {spoke - started:.1f}s after joining')
        await wait_state('listening', spoke, 60)

        frame = RATE // 100                         # 10 ms frames, in real time
        for index, pcm in enumerate(speech, start=1):
            await asyncio.sleep(0.8)
            turn['n'] = index
            padded = np.concatenate([pcm, np.zeros(RATE * 2, dtype=np.int16)])
            for start in range(0, len(padded) - frame + 1, frame):
                chunk = padded[start:start + frame]
                if start == len(pcm) - len(pcm) % frame:
                    turn['spoke_at'] = time.monotonic()
                await source.capture_frame(rtc.AudioFrame(chunk.tobytes(), RATE, 1, frame))
            if not turn['spoke_at']:
                turn['spoke_at'] = time.monotonic()
            replied = await wait_state('speaking', turn['spoke_at'] - 2, 90)
            print(f'turn {index}: agent speaking {replied - turn["spoke_at"]:.1f}s after the caller stopped')
            await wait_state('listening', replied, 90)

        await asyncio.sleep(1.0)
        await room.disconnect()

    OUT.mkdir(parents=True, exist_ok=True)
    audio = np.concatenate(agent_audio) if agent_audio else np.empty(0, np.int16)
    save_wav(OUT / 'agent.wav', audio, audio_rate['rate'])
    for index, pcm in enumerate(speech, start=1):
        save_wav(OUT / f'caller-{index}.wav', pcm, RATE)
    (OUT / 'transcript.json').write_text(json.dumps(
        {'transcripts': transcripts, 'emotions': emotions}, ensure_ascii=False, indent=2))

    print('\n--- conversation ---')
    for item in transcripts:
        mood = f"  [{json.loads(item['expression'])['mood']}]" if item['expression'] else ''
        print(f"{item['who']:>6}: {item['text']}{mood}")
    print('\n--- emotions performed ---')
    for emotion in emotions:
        print('  ', emotion)

    # Does the audio really contain Kinyarwanda speech? Ask the local ears.
    whisper = load_whisper(settings)
    voiced = audio[np.abs(audio) > 0]
    pcm16k = np.interp(np.arange(0, len(audio), RATE / 16000), np.arange(len(audio)),
                       audio.astype(np.float32)).astype(np.float32) / 32768.0
    segments, _ = whisper.transcribe(pcm16k, language='sw', beam_size=3, without_timestamps=True)
    heard = ' '.join(s.text.strip() for s in segments)
    print(f'\n--- Whisper, listening to the agent audio ({len(audio) / RATE:.1f}s) ---\n{heard}')

    problems = []
    if not any(t['who'] == 'caller' and is_speech(t['text']) for t in transcripts):
        problems.append('the caller was never transcribed')
    if sum(t['who'] == 'agent' for t in transcripts) < 2:
        problems.append('no reply after the greeting')
    if not emotions:
        problems.append('no emotion was performed')
    if voiced.size < RATE * 2 or not is_speech(heard):
        problems.append('agent audio did not contain speech')
    print('\nRESULT:', 'PASS' if not problems else 'FAIL — ' + '; '.join(problems))
    print(f'Recordings: {OUT}')
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
