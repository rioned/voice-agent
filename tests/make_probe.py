"""Build var/browser-probe.wav: the fake microphone for tests/browser_check.cjs.

Silence while Umvikana greets the caller, then one Kinyarwanda question spoken
by a different Gemini voice (so the caller is not the agent's own voice), then
silence while it answers.

    .venv/bin/python tests/make_probe.py ["Kinyarwanda question"]
"""
from __future__ import annotations

import sys
import urllib.request
import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import Settings  # noqa: E402

LINE = sys.argv[1] if len(sys.argv) > 1 else 'Muraho! Nitwa Kalisa. Nashakaga kubaza uko nabona serivisi zanyu.'
LEAD, TAIL, RATE = 16.0, 25.0, 24000

settings = Settings()
request = urllib.request.Request(
    f'{settings.openrouter_base_url}/audio/speech',
    json.dumps({'model': settings.tts_model, 'input': LINE, 'voice': 'Puck',
                'response_format': 'pcm'}).encode(),
    {'Authorization': f'Bearer {settings.openrouter_api_key}', 'Content-Type': 'application/json'})
speech = np.frombuffer(urllib.request.urlopen(request, timeout=60).read(), dtype='<i2')
pcm = np.concatenate([np.zeros(int(LEAD * RATE), np.int16), speech, np.zeros(int(TAIL * RATE), np.int16)])
out = ROOT / 'var/browser-probe.wav'
out.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(out), 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(RATE)
    wav.writeframes(pcm.tobytes())
print(f'{out}: {len(pcm) / RATE:.1f}s, question at {LEAD:.0f}s: {LINE}')
