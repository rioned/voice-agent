"""Settings for Umvikana, the Kinyarwanda conversational service agent.

Three models make one conversation:

    ears   Whisper-Small-Kinyarwanda   runs HERE, on this CPU (the only local model)
    brain  openai/gpt-6-luna           served by OpenRouter
    voice  google/gemini-3.8-flash-lite-tts   served by OpenRouter

LiveKit carries the audio between the browser and the agent. Secrets live in
`.env` next to this file (never in source); see `.env.example`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env', override=False)

# The transcription project. Read-only: nothing here ever writes into it.
ASR_PROJECT = Path(os.getenv('ASR_PROJECT', '/home/kali/Whisper-Small-Kinyarwanda/webapp'))
LOCAL_TTS_PROJECT = Path(os.getenv('TTS_LOCAL_PROJECT', '/home/kali/kinya_tts_env'))
LOCAL_TTS_VOICES = LOCAL_TTS_PROJECT / 'webapp/voices'
LOCAL_TTS_MODEL_DIR = Path(os.getenv(
    'TTS_LOCAL_MODEL_DIR', '/home/kali/models/KinyarwandaTTS_female_voice'))

# These are the voices exposed by the Gemini/OpenRouter TTS endpoint. The local
# engine's voices are discovered from LOCAL_TTS_VOICES below.
GEMINI_VOICES = (
    'Elio', 'Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede',
    'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba',
    'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar',
    'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi',
    'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat')
_VOICE_NAME = re.compile(r'^[A-Za-z][\w-]{0,63}$')


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f'{name} must be an integer') from None


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f'{name} must be a number') from None


def _str(name: str, default: str = '') -> str:
    return os.getenv(name, default).strip()


@dataclass
class Settings:
    # --- ears: the one local model ----------------------------------------
    asr_model: str = field(default_factory=lambda: _str(
        'ASR_MODEL', str(ASR_PROJECT / 'models/whisper-small-rw-int8')))
    asr_compute_type: str = field(default_factory=lambda: _str('ASR_COMPUTE_TYPE', 'int8'))
    # Whisper is the only model on this CPU. It gets every core but one: the
    # agent's VAD and media stack need the last one, and measured on this 4-core
    # box, 3 threads decode a turn faster inside the live agent than 4 do.
    asr_threads: int = field(default_factory=lambda: _int(
        'ASR_THREADS', max(1, (os.cpu_count() or 4) - 1)))
    asr_beam_size: int = field(default_factory=lambda: _int('ASR_BEAM_SIZE', 3))
    # Below this Whisper confidence (0..1) a transcript reaches the LLM flagged as
    # possibly misheard. Measured: clean speech 0.8-0.9, a lone "Yego." 0.68,
    # speech in another language 0.46; pure noise is already dropped as empty.
    asr_low_confidence: float = field(default_factory=lambda: _float('ASR_LOW_CONFIDENCE', 0.55))

    # --- brain and voice: OpenRouter --------------------------------------
    openrouter_api_key: str = field(default_factory=lambda: _str('OPENROUTER_API_KEY'))
    openrouter_base_url: str = field(default_factory=lambda: _str(
        'OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1'))
    llm_model: str = field(default_factory=lambda: _str('LLM_MODEL', 'openai/gpt-6-luna'))
    llm_temperature: float = field(default_factory=lambda: _float('LLM_TEMPERATURE', 0.7))
    # gpt-6-luna reasons before answering by default: 150-250 hidden tokens and
    # 5-10 s before the first word. A service call cannot wait that long.
    llm_reasoning_effort: str = field(default_factory=lambda: _str('LLM_REASONING_EFFORT', 'low'))
    tts_provider: str = field(default_factory=lambda: _str('TTS_PROVIDER', 'gemini').lower())
    tts_model: str = field(default_factory=lambda: _str(
        'TTS_MODEL', 'google/gemini-3.8-flash-lite-tts'))
    # Elio, from Gemini's extended voice library.
    tts_voice: str = field(default_factory=lambda: _str('TTS_VOICE', 'Elio'))
    # Persona-level delivery, prefixed to every per-sentence emotion the LLM picks:
    # a podcast host's easy, conversational voice, anchored to native Kinyarwanda
    # so the style never pulls the pronunciation toward another language.
    tts_style: str = field(default_factory=lambda: _str(
        'TTS_STYLE', 'Podcast, native Kinyarwanda speaker from Rwanda'))
    # The local YourTTS checkpoint lives in a separate virtualenv. It reads the
    # reference recordings directly; no recording is copied into this project.
    tts_local_python: str = field(default_factory=lambda: _str(
        'TTS_LOCAL_PYTHON', str(LOCAL_TTS_PROJECT / 'bin/python')))
    tts_local_model: str = field(default_factory=lambda: _str(
        'TTS_LOCAL_MODEL', str(LOCAL_TTS_MODEL_DIR / 'model.pth')))
    tts_local_config: str = field(default_factory=lambda: _str(
        'TTS_LOCAL_CONFIG', str(LOCAL_TTS_MODEL_DIR / 'config.local.json')))
    tts_local_voice_dir: Path = field(default_factory=lambda: Path(_str(
        'TTS_LOCAL_VOICE_DIR', str(LOCAL_TTS_VOICES))))
    tts_local_url: str = field(default_factory=lambda: _str(
        'TTS_LOCAL_URL', 'http://127.0.0.1:8765').rstrip('/'))
    tts_local_threads: int = field(default_factory=lambda: _int('TTS_LOCAL_THREADS', 2))
    tts_local_load_timeout: float = field(default_factory=lambda: _float(
        'TTS_LOCAL_LOAD_TIMEOUT', 180.0))
    tts_local_timeout: float = field(default_factory=lambda: _float(
        'TTS_LOCAL_TIMEOUT', 90.0))
    max_speak_chars: int = field(default_factory=lambda: _int('MAX_SPEAK_CHARS', 2000))

    # Live web search (OpenRouter's web plugin, Exa engine) when a caller asks for
    # outside information: ~5-8 s and ~US$0.007 per search.
    web_search: bool = field(default_factory=lambda: _str('WEB_SEARCH', '1') not in ('0', 'false', 'no', ''))
    search_model: str = field(default_factory=lambda: _str('SEARCH_MODEL', 'openai/gpt-6-luna'))
    # Exa results per search. Exa is priced per search (~US$0.007), not per result.
    search_results: int = field(default_factory=lambda: _int('SEARCH_RESULTS', 2))

    # A soft keyboard sound while the agent is thinking, so a pause reads as work.
    thinking_sound: bool = field(default_factory=lambda: _str('THINKING_SOUND', '1') not in ('0', 'false', 'no', ''))

    # --- LiveKit -----------------------------------------------------------
    # Where the agent and this web server reach LiveKit. Browsers never use this
    # address: they connect back through the web server's own origin (/lk).
    livekit_url: str = field(default_factory=lambda: _str('LIVEKIT_URL', 'ws://127.0.0.1:7890'))
    livekit_api_key: str = field(default_factory=lambda: _str('LIVEKIT_API_KEY'))
    livekit_api_secret: str = field(default_factory=lambda: _str('LIVEKIT_API_SECRET'))
    agent_name: str = field(default_factory=lambda: _str('AGENT_NAME', 'umvikana'))
    room_prefix: str = 'umvikana-'

    # --- the agent's words -------------------------------------------------
    prompts_dir: Path = field(default_factory=lambda: Path(_str('PROMPTS_DIR', str(ROOT / 'prompts'))))
    messages_file: Path = field(default_factory=lambda: ROOT / 'var/messages.jsonl')

    # --- reaching it from other devices ------------------------------------
    certs_dir: Path = field(default_factory=lambda: ROOT / 'certs')
    # Optional shared passcode. Empty (the default) means anyone who can reach
    # the port can use it, which is fine on a trusted home network and not fine
    # on a shared one.
    token: str = field(default_factory=lambda: _str('RELAY_TOKEN'))

    # --- limits ------------------------------------------------------------
    # Simultaneous calls. They share one Whisper (decoding in turn) and each has
    # its own light process; the LLM and voice are remote. A caller speaks only
    # part of the time, so one Whisper keeps up with several: measured, a
    # 5-6 s utterance decodes in 3-5 s on a 2-vCPU server, 7-10 s on a 2015
    # laptop. Beyond MAX_SESSIONS the page waits for a free line.
    max_sessions: int = field(default_factory=lambda: _int('MAX_SESSIONS', 4))
    max_session_seconds: int = field(default_factory=lambda: _int('MAX_SESSION_SECONDS', 900))

    def __post_init__(self) -> None:
        if not 1 <= self.max_sessions <= 32:
            raise ValueError('MAX_SESSIONS must be 1-32; every session transcribes on this CPU')
        if self.asr_threads < 1:
            raise ValueError('ASR_THREADS must be >= 1')
        if not 1 <= self.asr_beam_size <= 8:
            raise ValueError('ASR_BEAM_SIZE must be 1-8')
        if self.tts_provider not in ('gemini', 'local'):
            raise ValueError('TTS_PROVIDER must be gemini or local')
        if self.tts_local_threads < 1:
            raise ValueError('TTS_LOCAL_THREADS must be >= 1')

    @property
    def livekit_http_url(self) -> str:
        """The same server as livekit_url, for its HTTP (twirp) API."""
        return self.livekit_url.replace('wss://', 'https://', 1).replace('ws://', 'http://', 1)

    def missing(self) -> list[str]:
        """Settings without which a conversation cannot happen, by env name."""
        needed = {'OPENROUTER_API_KEY': self.openrouter_api_key,
                  'LIVEKIT_API_KEY': self.livekit_api_key,
                  'LIVEKIT_API_SECRET': self.livekit_api_secret}
        return [name for name, value in needed.items() if not value]


def ca_certificate(settings: Settings) -> Path | None:
    """The CA a device must install before it will trust this server."""
    for name in ('lan-ca.crt', 'rootCA.crt'):
        candidate = settings.certs_dir / name
        if candidate.is_file():
            return candidate
    return None


def list_local_voices(settings: Settings) -> dict[str, Path]:
    """Return the current reference recordings, sorted by filename."""
    directory = settings.tts_local_voice_dir
    if not directory.is_dir():
        return {}
    return {path.stem: path for path in sorted(directory.glob('*.wav')) if path.is_file()}


def list_voices(settings: Settings) -> dict[str, Path]:
    """Backward-compatible name used by the local TTS smoke-test CLI."""
    return list_local_voices(settings)


def select_tts(settings: Settings, provider: str | None, voice: str | None) -> dict[str, str]:
    """Validate one caller's TTS choice before a LiveKit room is created."""
    selected_provider = str(provider or settings.tts_provider).strip().lower()
    if selected_provider not in ('gemini', 'local'):
        raise ValueError('TTS provider must be gemini or local.')

    selected_voice = str(voice or '').strip()
    if selected_provider == 'local':
        voices = list_local_voices(settings)
        if not selected_voice:
            selected_voice = next(iter(voices), '')
        if selected_voice not in voices:
            raise ValueError(f'Unknown local voice {selected_voice!r}.')
    else:
        if not selected_voice:
            selected_voice = settings.tts_voice
        if selected_voice not in GEMINI_VOICES or not _VOICE_NAME.fullmatch(selected_voice):
            raise ValueError(f'Unknown Gemini voice {selected_voice!r}.')

    return {'provider': selected_provider, 'voice': selected_voice}
