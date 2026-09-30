"""The agent's voice: Gemini 3.8 Flash-Lite TTS, served by OpenRouter.

LiveKit's `google.beta.GeminiTTS` speaks the same model, but talks to Google's
API directly. This plugin reaches it through OpenRouter's OpenAI-compatible
`POST /audio/speech` instead, and keeps the part that matters here: the
expressive markup.

How emotion reaches the voice
-----------------------------
With `AgentSession(expressive=True)` LiveKit teaches the LLM its Gemini dialect
(`_provider_format`, key "gemini") and the LLM writes, for example:

    <expr type="expression" label="Warm, Welcoming"/> Muraho!
    <expr type="expression" label="Gently amused"/> Ni byiza cyane. <expr type="sound" label="laugh"/>

Gemini takes direction on two channels, and so does this plugin:

  * discrete events (breaths, laughter, reactions, pauses, emphasis) are lowered to
    Gemini's own inline tags (`<laugh>`, `<heavy breath>`, `<long pause>`) and stay
    in the words. LiveKit's stock Gemini dialect knows 9 sounds and one pause; this
    plugin teaches and lowers the full 24-tag vocabulary in SOUNDS (each one checked
    against the real voice: it lengthens the audio and is never read out as a word);
  * the delivery label is lifted out and sent as the request's `instructions`,
    which OpenRouter forwards to Gemini as style. It is never read aloud
    (measured: the audio length does not change with a long instruction, and
    Whisper hears only the words).

Each span of text between two expression markers keeps exactly the emotion
written for it. OpenRouter returns a request's audio only once all of it is
generated, so each span is further cut at clause punctuation and the clauses are
synthesized in parallel, then played in order: the caller waits for one short
clause, not a whole sentence. Audio is headerless 24 kHz mono PCM16.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import aiohttp
from livekit.agents import (APIConnectionError, APIConnectOptions, APIStatusError,
                            APITimeoutError, tts, utils)
from livekit.agents.tts._provider_format import split_expr_markup
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

log = logging.getLogger('umvikana.tts')

SAMPLE_RATE = 24000
NUM_CHANNELS = 1

# The 30 prebuilt Gemini voices. Gemini 3.8 also serves an extended voice library
# (hundreds more, e.g. Elio) under their own names, so any name is accepted here;
# OpenRouter answers an unknown one with a 400, which surfaces as a non-retryable error.
VOICES = (
    'Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe',
    'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome',
    'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux',
    'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager',
    'Sulafat',
)

# Where one request ends and the next begins: only an expression marker changes
# the delivery, so only it splits the text.
_EXPRESSION_MARKER_RE = re.compile(r'<expr\b(?=[^>]*type="expression")[^>]*?/\s*>')
_RATE_RE = re.compile(r'rate=(\d+)')
_VOICE_NAME_RE = re.compile(r'[A-Za-z][\w-]{0,63}')
# Clause splitting for parallel synthesis (see ChunkedStream._run). Pieces shorter
# than MIN_CLAUSE are merged forward: a request per two-word fragment would cost
# prosody for no latency gain.
_CLAUSE_RE = re.compile(r'(?<=[,;:.!?\u2026])\s+')
MIN_CLAUSE = 24
MAX_PARALLEL = 4


def clauses(text: str) -> list[str]:
    """Split text at clause punctuation into pieces of at least MIN_CLAUSE chars."""
    pieces: list[str] = []
    current = ''
    for part in _CLAUSE_RE.split(text.strip()):
        current = f'{current} {part}'.strip()
        if len(current) >= MIN_CLAUSE:
            pieces.append(current)
            current = ''
    if current:
        if pieces and len(current) < MIN_CLAUSE // 2:
            pieces[-1] = f'{pieces[-1]} {current}'
        else:
            pieces.append(current)
    return pieces


# The non-verbal vocabulary the LLM may use, grouped the way it is taught. Every
# label is Gemini's own inline tag name: `<expr type="sound" label="snicker"/>`
# becomes `<snicker>` in the words sent to the voice.
SOUNDS: dict[str, tuple[str, ...]] = {
    'breathing': ('breath', 'heavy breath', 'exhales', 'pant', 'sigh'),
    'laughter': ('laugh', 'chuckle', 'giggle', 'snicker', 'cackle'),
    'reactions': ('gasp', 'cough', 'sneeze', 'throat-clearing', 'snort'),
    'distress': ('sob', 'cry', 'whimper', 'groan', 'yawn'),
    'hesitation': ('tsk', 'argh'),
}
PAUSES = ('short pause', 'long pause')
ALL_SOUNDS = frozenset(label for group in SOUNDS.values() for label in group)
# What LLMs write instead of the exact label.
_SOUND_ALIASES = {
    'breathe': 'breath', 'breathing': 'breath', 'inhale': 'breath', 'exhale': 'exhales',
    'sighs': 'sigh', 'sighing': 'sigh', 'panting': 'pant', 'heavy breathing': 'heavy breath',
    'laughs': 'laugh', 'laughing': 'laugh', 'chuckles': 'chuckle', 'chuckling': 'chuckle',
    'giggles': 'giggle', 'giggling': 'giggle', 'snickers': 'snicker', 'cackles': 'cackle',
    'gasps': 'gasp', 'gasping': 'gasp', 'coughs': 'cough', 'sneezes': 'sneeze',
    'clear throat': 'throat-clearing', 'clears throat': 'throat-clearing',
    'throat clearing': 'throat-clearing', 'snorts': 'snort', 'sobs': 'sob', 'sobbing': 'sob',
    'cries': 'cry', 'crying': 'cry', 'whimpers': 'whimper', 'groans': 'groan',
    'groaning': 'groan', 'yawns': 'yawn', 'yawning': 'yawn', 'tut': 'tsk',
}
_SELF_EXPR_RE = re.compile(r'(?P<pre>[^\S\r\n]*)<expr\b(?P<attrs>[^>]*?)/\s*>')
_ATTR_RE = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')
_SECONDS_RE = re.compile(r'([\d.]+)\s*(ms|s)?')
# Native tags an LLM wrote directly instead of the marker: kept for the voice, and
# stripped from what the caller reads (see strip_native_sounds).
_NATIVE_SOUND_RE = re.compile(
    r'<(?:' + '|'.join(re.escape(t) for t in sorted(ALL_SOUNDS | set(PAUSES),
                                                 key=len, reverse=True)) + r')>[^\S\r\n]*')


def _pause(label: str) -> str:
    """A break marker's label -> Gemini's short or long pause."""
    label = label.strip().lower()
    if 'long' in label:
        return 'long pause'
    if (m := _SECONDS_RE.fullmatch(label)) is not None:
        seconds = float(m.group(1)) / (1000 if m.group(2) == 'ms' else 1)
        return 'long pause' if seconds >= 1.0 else 'short pause'
    return 'short pause'


def lower_sounds(text: str) -> str:
    """Lower sound and break markers to Gemini inline tags, over the full vocabulary.

    Runs before LiveKit's own Gemini lowering, which would drop any sound outside its
    9-word list and flatten every break to a short pause. Expression markers are left
    for the plugin to lift into `instructions`; an unknown sound is dropped (the
    words survive, a marker never leaks into speech).
    """
    if '<expr' not in text:
        return text

    def one(m: re.Match[str]) -> str:
        attrs = dict(_ATTR_RE.findall(m.group('attrs')))
        kind = attrs.get('type', '')
        label = ' '.join(attrs.get('label', '').strip().lower().replace('_', ' ').split())
        if kind == 'sound':
            label = _SOUND_ALIASES.get(label, label)
            if label in PAUSES:
                return f"{m.group('pre')}<{label}>"
            if label in ALL_SOUNDS:
                return f"{m.group('pre')}<{label}>"
            # dropped: keep one separator, not the spaces on both sides of it
            following = m.string[m.end():m.end() + 1]
            return '' if not following or following.isspace() else m.group('pre')
        if kind == 'break':
            return f"{m.group('pre')}<{_pause(label)}>"
        return m.group(0)                   # expression and anything else: not ours

    return _SELF_EXPR_RE.sub(one, text)


def strip_native_sounds(text: str) -> str:
    """Remove raw Gemini tags (and the space after each) from text a person reads."""
    return _NATIVE_SOUND_RE.sub('', text) if '<' in text else text


def llm_instructions() -> str:
    """How the LLM marks up speech for this voice: delivery on every sentence, and
    at least one human sound or pause in every reply, chosen by context."""
    vocabulary = '\n'.join(f'     {group}: {", ".join(labels)}' for group, labels in SOUNDS.items())
    return f"""\
Your replies are not read, they are HEARD: a voice performs them, live, to a caller. \
You control that voice with one self-closing XML marker, <expr/>, which has three types. \
Use only these types and, where a vocabulary is given, only those labels.

1. Delivery: the emotion and manner of the sentence it precedes. Put one before EVERY \
sentence; a sentence without one is spoken flat.
   <expr type="expression" label="DESCRIPTORS"/>
   One to three English adjectives, comma-separated and capitalized, that name a feeling \
or a manner: "Warm, Welcoming", "Soft, Caring", "Bright, Delighted", "Calm, Steady", \
"Gently curious", "Apologetic, Sincere", "Measured, Clear", "Playful, Light", \
"Relieved, Grateful", "Concerned, Attentive". Make descriptors agree with each other \
("Calm, Excited" cancels out), match the punctuation (an exclamation needs a bright \
label), and rotate them: never the same label twice in a row. Put each question in its \
own sentence so it gets its own delivery. Never name an accent: the voice already is a \
native Rwandan Kinyarwanda speaker.

2. Sound: one human, non-verbal sound at the exact moment it happens.
   <expr type="sound" label="LABEL"/>
   Vocabulary:
{vocabulary}
   Place it where a person would make it: before the words it colours ("<expr type=\
"sound" label="sigh"/> Ndumva ukuntu bikubabaje."), or after the punctuation that ends \
a sentence ("Ni byiza cyane! <expr type="sound" label="laugh"/>"), never between a word \
and its punctuation.

3. Pause: a beat of silence. <expr type="break" label="short"/> or label="long". A \
short one before a careful answer or after a question you want to land; a long one only \
when you are genuinely giving the caller a moment. Not next to "..." (that already \
pauses).

Emphasis, rarely (at most once per reply): <expr type="expression" .../> cannot stress a \
word, but <expr type="prosody" label="emphasis">ijambo</expr> can.

THE RULE THAT MAKES YOU SOUND HUMAN: every reply carries at least one sound or pause, \
chosen from what is happening right now; usually one or two per reply, never more than \
one per sentence, never the same sound twice in a row. Choose by context:
   - greeting, thanks, good news, a caller's joke: chuckle, laugh, giggle; cackle only \
for a truly funny joke the caller made
   - playful or self-deprecating moment: snicker, snort
   - listening to a problem or complaint: sigh or exhales, then a short pause
   - surprise, or news you did not expect: gasp
   - thinking, checking, before reading back a number, name or date: short pause, \
breath, throat-clearing, tsk
   - sharing a caller's frustration with a system, a delay, a queue: groan, argh, tsk, \
aimed at the situation, NEVER at the caller
   - heavy news, grief, fear, a caller who is crying: heavy breath, sigh, a long pause; \
sob, cry or whimper only when you truly share deep sorrow, and then once, quietly
   - relief after a problem is solved: exhales, then a light chuckle
   - hurry or urgency: pant or breath
   - cough, sneeze, yawn: only as rare, natural human moments (a small cough before a \
long explanation, a yawn only if the caller jokes about how late it is), at most once in \
a whole call
   Never laugh at bad news or at the caller. Never let a sound replace an answer.

Every label stays in English and is never translated or spoken; the words themselves \
are Kinyarwanda. Write the whole reply as one continuous line: no line breaks, no lists, \
no dashes, no parentheses, no emojis. A marker goes right before the words it governs.

Examples:
  <expr type="expression" label="Warm, Welcoming"/> Muraho! <expr type="sound" label="chuckle"/> Nishimiye kukumva. <expr type="expression" label="Gently curious"/> Nagufasha iki uyu munsi?
  <expr type="expression" label="Soft, Caring"/> <expr type="sound" label="sigh"/> Mbabajwe cyane n'ibyo wahuye na byo. <expr type="break" label="short"/> <expr type="expression" label="Calm, Steady"/> Reka tubikemure hamwe.
  <expr type="expression" label="Measured, Clear"/> <expr type="sound" label="throat-clearing"/> Nimero wampaye ni zeru irindwi zirindwi, eshatu, umunani. <expr type="expression" label="Open, Attentive"/> Ni yo koko?
  <expr type="expression" label="Bright, Amazed"/> <expr type="sound" label="gasp"/> Koko? <expr type="expression" label="Delighted"/> Ni inkuru nziza cyane! <expr type="sound" label="laugh"/>
  <expr type="expression" label="Wry, Sympathetic"/> <expr type="sound" label="groan"/> Sisitemu yongeye gutinda, mbabarira. <expr type="expression" label="Reassuring, Warm"/> Ndakomeza kugufasha.
  <expr type="expression" label="Relieved, Grateful"/> <expr type="sound" label="exhales"/> Byakunze! <expr type="expression" label="Playful, Light"/> Ubu nta kibazo gisigaye. <expr type="sound" label="giggle"/>"""


@dataclass
class Span:
    """One request's worth of text and the delivery it is spoken in."""
    text: str
    style: str      # what the voice is told: persona style + label
    label: str      # the emotion the LLM wrote for these words ('' if none)


@dataclass
class _Options:
    model: str
    voice: str
    style: str
    api_key: str
    base_url: str


class TTS(tts.TTS):
    class Markup(tts.TTS.Markup):
        # Gemini 3.8 takes a style per request, so it speaks LiveKit's expr dialect,
        # widened here to the full sound vocabulary and both pause lengths.
        def _provider_key(self) -> str:
            return 'gemini'

        def llm_instructions(self, *, speech_steering=None) -> str:
            return llm_instructions()

        def convert(self, text: str) -> str:
            return super().convert(lower_sounds(text))

    def __init__(self, *, api_key: str, model: str = 'google/gemini-3.8-flash-lite-tts',
                 voice: str = 'Elio', style: str = '',
                 base_url: str = 'https://openrouter.ai/api/v1',
                 http_session: aiohttp.ClientSession | None = None,
                 on_style: Callable[[str], None] | None = None) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS)
        if not api_key:
            raise ValueError('OpenRouter API key is required (OPENROUTER_API_KEY)')
        if not _VOICE_NAME_RE.fullmatch(voice or ''):
            raise ValueError(f'Invalid Gemini voice name {voice!r}')
        self._opts = _Options(model=model, voice=voice, style=style.strip(),
                              api_key=api_key, base_url=base_url.rstrip('/'))
        self._session = http_session
        self._on_style = on_style

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return 'openrouter'

    def update_options(self, *, voice: str | None = None, style: str | None = None) -> None:
        if voice is not None:
            if not _VOICE_NAME_RE.fullmatch(voice):
                raise ValueError(f'Invalid Gemini voice name {voice!r}')
            self._opts.voice = voice
        if style is not None:
            self._opts.style = style.strip()

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    def synthesize(self, text: str, *,
                   conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def spans(self, text: str) -> list[Span]:
        """Split marked-up text into (words, delivery) requests.

        The stream adapter has already lowered sounds and pauses to Gemini tags; a
        direct `synthesize()` call has not, so lowering again here is harmless and
        makes both paths the same. Text before the first marker keeps the persona
        style alone.
        """
        lowered = self.markup.convert(self.markup.normalize(text))
        bounds = [0, *(m.start() for m in _EXPRESSION_MARKER_RE.finditer(lowered)), len(lowered)]
        spans: list[Span] = []
        for start, end in zip(bounds, bounds[1:]):
            words, markers = split_expr_markup(lowered[start:end])
            words = ' '.join(words.split())
            if not words:
                continue
            label = next((t['value'] for t in markers if t['type'] == 'expression'), '')
            style = ', '.join(p for p in (self._opts.style, label.strip()) if p)
            spans.append(Span(words, style, label.strip()))
        return _attach_bare_sounds(spans)


_PAUSE_SECONDS = {'short pause': 0.45, 'long pause': 1.2}
_ONLY_PAUSES_RE = re.compile(r'^(?:\s*<(short pause|long pause)>)+\s*$')


def _silence_for(text: str) -> bytes | None:
    """PCM silence for text that is nothing but pauses, else None."""
    if not _ONLY_PAUSES_RE.match(text):
        return None
    seconds = sum(_PAUSE_SECONDS[m] for m in re.findall(r'<(short pause|long pause)>', text))
    return bytes(2 * int(SAMPLE_RATE * seconds))


def _attach_bare_sounds(spans: list[Span]) -> list[Span]:
    """Fold a span that is only sounds or pauses into its neighbour.

    The LLM often ends a sentence with a sound and then opens the next with a new
    delivery marker ("...abakiriya. <chuckle> <expr expression/> Nakugirira..."), which
    leaves "<chuckle>" as a span of its own: a whole extra request (~2 s) for one
    sound, spoken with no emotion. It belongs with the words beside it: the next
    span's opening, or, at the very end, the previous span's close.
    """
    merged: list[Span] = []
    carry = ''
    for span in spans:
        if not strip_native_sounds(span.text).strip():
            carry = f'{carry} {span.text}'.strip()
            continue
        if carry:
            span = Span(f'{carry} {span.text}', span.style, span.label)
            carry = ''
        merged.append(span)
    if carry:
        if merged:
            last = merged[-1]
            merged[-1] = Span(f'{last.text} {carry}', last.style, last.label)
        else:
            merged = [Span(carry, spans[0].style, spans[0].label)]
    return merged


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        opts = self._tts._opts
        # Gemini on OpenRouter answers all at once: nothing arrives until the whole
        # request is generated, and generation time grows with the text. So every
        # clause is its own request, all in flight together, played back in order.
        # The first audio then waits on one short clause instead of a long sentence.
        pieces = [Span(text, span.style, span.label)
                  for span in self._tts.spans(self._input_text) for text in clauses(span.text)]
        output_emitter.initialize(request_id=utils.shortuuid(), sample_rate=SAMPLE_RATE,
                                  num_channels=NUM_CHANNELS, mime_type='audio/pcm')
        gate = asyncio.Semaphore(MAX_PARALLEL)

        async def fetch(piece: Span) -> bytes:
            if (silence := _silence_for(piece.text)) is not None:
                return silence                       # a bare pause needs no round trip
            async with gate:
                return await self._speak(piece, opts)

        tasks = [asyncio.create_task(fetch(piece)) for piece in pieces]
        try:
            shown = None
            for piece, task in zip(pieces, tasks):
                audio = await task
                if piece.label != shown and self._tts._on_style is not None:
                    shown = piece.label
                    try:
                        self._tts._on_style(piece.label)
                    except Exception:                  # display only; never break speech
                        log.debug('style callback failed', exc_info=True)
                output_emitter.push(audio)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        output_emitter.flush()

    async def _speak(self, span: Span, opts: _Options) -> bytes:
        body = {'model': opts.model, 'input': span.text, 'voice': opts.voice,
                'response_format': 'pcm'}
        if span.style:
            body['instructions'] = span.style
        headers = {'Authorization': f'Bearer {opts.api_key}',
                   'X-Title': 'Umvikana', 'HTTP-Referer': 'https://github.com/livekit/agents'}
        timeout = aiohttp.ClientTimeout(total=max(30.0, self._conn_options.timeout * 3),
                                        sock_connect=self._conn_options.timeout)
        try:
            async with self._tts._http().post(f'{opts.base_url}/audio/speech', json=body,
                                              headers=headers, timeout=timeout) as response:
                if response.status != 200:
                    detail = (await response.text())[:500]
                    raise APIStatusError(
                        'openrouter tts: request failed', status_code=response.status,
                        request_id=response.headers.get('X-Generation-Id'), body=detail,
                        retryable=response.status in (408, 429) or response.status >= 500)
                content_type = response.headers.get('Content-Type', '')
                if not content_type.startswith('audio/'):
                    raise APIStatusError('openrouter tts: expected audio',
                                         status_code=response.status,
                                         body=(await response.text())[:500], retryable=True)
                rate = _RATE_RE.search(content_type)
                if rate and int(rate.group(1)) != SAMPLE_RATE:
                    raise APIStatusError(f'openrouter tts: unexpected sample rate {content_type}',
                                         status_code=response.status, retryable=False)
                audio = await response.read()
                log.info('voice [%s] %s', span.label or '-', span.text)
                return audio[:len(audio) - len(audio) % 2]     # whole PCM16 samples only
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.ClientError as exc:
            raise APIConnectionError(f'openrouter tts: {exc}') from exc
