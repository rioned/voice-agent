"""Several callers at the same time, end to end, with no browser.

Needs ./run.sh running (UMVIKANA_URL as in live_check.py). It starts N scripted
callers at once, each in its own conversation, each saying something different:

  1. every caller gets a line (a token) and is greeted by its own agent;
  2. they all speak at the same moment, so their utterances queue on the one
     shared Whisper;
  3. each caller must be heard as *itself* (its own words, never another
     caller's) and get a spoken reply;
  4. with --overflow, one caller more than MAX_SESSIONS is put on hold (the
     server says "busy") and gets a line as soon as a first caller hangs up.

    .venv/bin/python tests/multi_caller_check.py            # 3 callers
    .venv/bin/python tests/multi_caller_check.py 4 --overflow
"""
from __future__ import annotations

import asyncio
import sys
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from livekit import rtc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_check import OUT as SINGLE_OUT, RATE, TLS, WEB, Settings, caller_speech, save_wav  # noqa: E402

OUT = SINGLE_OUT.parent / 'multi-check'
# Each caller says something only it says, so a transcript that turns up in
# the wrong conversation is caught. `key` must survive Whisper's spelling.
CALLERS = [
    {'line': 'Muraho! Nitwa Kalisa. Nashakaga kubaza amasaha mukoreraho.', 'key': 'kalisa'},
    {'line': 'Muraho neza. Ndi Uwase, ndashaka kumenya igiciro cya serivisi yanyu.', 'key': 'giciro'},
    {'line': 'Mwiriwe! Nitwa Mugisha. Mfite ikibazo cya fagitire yanjye.', 'key': 'fagitire'},
    {'line': 'Bite! Nitwa Keza, ndashaka kuvugana n\'umukozi wanyu.', 'key': 'umukozi'},
    {'line': 'Muraho! Ndi Habimana, nashakaga kubaza aho mukorera.', 'key': 'habimana'},
]


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as source:
        return np.frombuffer(source.readframes(source.getnframes()), dtype=np.int16)


async def speech_for(settings: Settings, http: aiohttp.ClientSession, index: int) -> np.ndarray:
    """The caller's line, synthesized once and then reused from var/."""
    path = OUT / f'caller-{index}.wav'
    if not path.is_file():
        save_wav(path, await caller_speech(settings, http, CALLERS[index]['line']), RATE)
    return load_wav(path)


async def get_line(http: aiohttp.ClientSession, name: str, patience: float = 180) -> tuple[dict, float]:
    """A token, waiting on hold like the page does. Returns (grant, seconds held)."""
    started = time.monotonic()
    while True:
        async with http.post(f'{WEB}/api/token') as response:
            grant = await response.json()
        if response.status == 200:
            return grant, time.monotonic() - started
        if not grant.get('busy') or time.monotonic() - started > patience:
            raise RuntimeError(f'{name}: no line: {grant}')
        print(f'{name}: all lines busy ({grant["in_use"]}/{grant["max_sessions"]}); on hold')
        await asyncio.sleep(grant['retry_after'])


class Caller:
    def __init__(self, index: int, speech: np.ndarray):
        self.index, self.speech = index, speech
        self.name = f'caller-{index + 1}'
        self.key = CALLERS[index]['key']
        self.room = rtc.Room()
        self.states: list[tuple[float, str]] = []
        self.heard: dict[str, str] = {}          # caller segments, as the agent heard them
        self.said: dict[str, str] = {}           # agent segments
        self.audio_frames = 0
        self.greeted_after = self.replied_after = self.held = None
        self.room_name = ''

        @self.room.on('track_subscribed')
        def _track(track, publication, participant):
            if track.kind == rtc.TrackKind.KIND_AUDIO and publication.name != 'background_audio':
                asyncio.ensure_future(self._count_audio(track))

        @self.room.on('participant_attributes_changed')
        def _attrs(changed, participant):
            if 'lk.agent.state' in changed:
                self.states.append((time.monotonic(), changed['lk.agent.state']))

        self.room.register_text_stream_handler(
            'lk.transcription', lambda reader, identity: asyncio.ensure_future(self._text(reader, identity)))

    async def _count_audio(self, track):
        async for event in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
            if np.abs(np.frombuffer(event.frame.data, dtype=np.int16)).max(initial=0) > 200:
                self.audio_frames += 1

    async def _text(self, reader, identity):
        text = await reader.read_all()
        segment = (reader.info.attributes or {}).get('lk.segment_id') or reader.info.stream_id
        mine = identity == self.room.local_participant.identity
        (self.heard if mine else self.said)[segment] = text

    async def wait_state(self, target: str, after: float, timeout: float) -> float:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for at, value in self.states:
                if at > after and value == target:
                    return at
            await asyncio.sleep(0.05)
        raise TimeoutError(f'{self.name}: agent never reached {target!r}; '
                           f'states: {[s for _, s in self.states]}')

    async def join(self, http: aiohttp.ClientSession) -> None:
        grant, self.held = await get_line(http, self.name)
        self.room_name = grant['room']
        started = time.monotonic()
        await self.room.connect(WEB.replace('http', 'ws', 1) + grant['path'], grant['token'])
        self.source = rtc.AudioSource(RATE, 1)
        track = rtc.LocalAudioTrack.create_audio_track('mikoro', self.source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        spoke = await self.wait_state('speaking', started, 90)
        self.greeted_after = spoke - started
        await self.wait_state('listening', spoke, 90)
        print(f'{self.name}: in {self.room_name}, greeted {self.greeted_after:.1f}s after joining')

    async def speak(self) -> None:
        frame = RATE // 100
        padded = np.concatenate([self.speech, np.zeros(RATE * 2, dtype=np.int16)])
        stopped = None
        for start in range(0, len(padded) - frame + 1, frame):
            if stopped is None and start >= len(self.speech):
                stopped = time.monotonic()
            await self.source.capture_frame(
                rtc.AudioFrame(padded[start:start + frame].tobytes(), RATE, 1, frame))
        replied = await self.wait_state('speaking', stopped - 2, 180)
        self.replied_after = replied - stopped
        await self.wait_state('listening', replied, 120)
        print(f'{self.name}: answered {self.replied_after:.1f}s after it stopped speaking')

    async def hang_up(self) -> None:
        await self.room.disconnect()


async def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    count = int(args[0]) if args else 3
    overflow = '--overflow' in sys.argv
    if not 1 <= count <= len(CALLERS) - (1 if overflow else 0):
        raise SystemExit(f'1-{len(CALLERS) - overflow} callers')
    settings = Settings()
    OUT.mkdir(parents=True, exist_ok=True)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=TLS or True)) as http:
        async with http.get(f'{WEB}/api/health') as response:
            health = await response.json()
        print(f"server: {health['status']}, {health.get('sessions_in_use')} of "
              f"{health['max_sessions']} lines in use")
        total = count + (1 if overflow else 0)
        speech = [await speech_for(settings, http, i) for i in range(total)]
        callers = [Caller(i, speech[i]) for i in range(count)]

        started = time.monotonic()
        await asyncio.gather(*(c.join(http) for c in callers))
        print(f'all {count} callers in their own conversations after {time.monotonic() - started:.1f}s')

        extra = None
        if overflow:
            # Every line is taken now: this caller must be told to wait.
            async with http.post(f'{WEB}/api/token') as response:
                busy = await response.json()
            assert response.status == 503 and busy.get('busy'), f'expected busy, got {busy}'
            print(f'caller-{total}: told all {busy["in_use"]} lines are busy, as it should be')
            extra = Caller(count, speech[count])
            joining = asyncio.ensure_future(extra.join(http))

        # Everyone speaks at the same instant: the utterances queue on one Whisper.
        await asyncio.gather(*(c.speak() for c in callers))

        if extra is not None:
            await callers[0].hang_up()                    # a line frees up
            await joining
            await extra.speak()
            callers.append(extra)
        await asyncio.gather(*(c.hang_up() for c in callers), return_exceptions=True)

    print('\n--- per caller ---')
    problems, rooms = [], set()
    for caller in callers:
        heard = ' | '.join(caller.heard.values())
        said = ' | '.join(caller.said.values())
        print(f'{caller.name} ({caller.room_name}) held {caller.held:.1f}s, greeted '
              f'{caller.greeted_after:.1f}s, answered {caller.replied_after:.1f}s')
        print(f'   heard: {heard}')
        print(f'   agent: {said[:220]}')
        rooms.add(caller.room_name)
        if caller.key not in heard.lower():
            problems.append(f'{caller.name} was not heard as itself ({heard!r})')
        for other in callers:
            if other is not caller and other.key in heard.lower() and other.key not in caller.key:
                problems.append(f"{caller.name} heard {other.name}'s words")
        if len(caller.said) < 2:
            problems.append(f'{caller.name} got no reply after the greeting')
        if caller.audio_frames < 100:
            problems.append(f'{caller.name} got no agent audio')
    if len(rooms) != len(callers):
        problems.append('two callers shared a room')
    if overflow and callers[-1].held < 1:
        problems.append('the extra caller was never put on hold')
    print('\nRESULT:', 'PASS' if not problems else 'FAIL — ' + '; '.join(problems))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
