"""Turn a live PCM stream into bounded utterances. Audio never touches disk.

Same sample-clocked approach as the transcription project, retuned for relaying:
a speech-to-speech loop wants short turns, because nothing can be spoken back
until the turn closes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
FRAME = 1600                      # 100 ms at 16 kHz
MAX_PAYLOAD = 32000               # bytes; one second of PCM16 per websocket frame


def decode_pcm(payload: bytes) -> np.ndarray:
    if not payload or len(payload) > MAX_PAYLOAD or len(payload) % 2:
        raise ValueError('Audio must be 1-16000 samples of mono PCM16 at 16 kHz.')
    return np.frombuffer(payload, dtype='<i2').astype(np.float32) / 32768.0


@dataclass
class Utterance:
    segment_id: int
    audio: np.ndarray
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE


class Segmenter:
    """Energy-gated turn detection.

    `threshold` is RMS over a 100 ms frame. `silence_seconds` closes a turn;
    `max_seconds` caps one so a monologue still gets relayed in pieces.
    """

    def __init__(self, threshold: float = 0.006, silence_seconds: float = 0.6,
                 max_seconds: float = 9.0, min_voiced_seconds: float = 0.35):
        self.threshold = threshold
        self.silence_samples = int(silence_seconds * SAMPLE_RATE)
        self.max_samples = int(max_seconds * SAMPLE_RATE)
        self.min_voiced = int(min_voiced_seconds * SAMPLE_RATE)
        self.preroll: deque[np.ndarray] = deque(maxlen=3)   # keep the attack of a word
        self.chunks: list[np.ndarray] = []
        self.length = self.silent = self.voiced = self.clock = 0
        self.start_sample = 0
        self.segment_id = 0

    def feed(self, audio: np.ndarray) -> list[Utterance]:
        self.clock += len(audio)
        speech = float(np.sqrt(np.mean(audio * audio))) >= self.threshold
        if not self.chunks:
            if not speech:
                self.preroll.append(audio.copy())
                return []
            self.chunks = list(self.preroll)
            self.length = sum(map(len, self.chunks))
            self.preroll.clear()
            self.start_sample = self.clock - len(audio) - self.length
        self.chunks.append(audio.copy())
        self.length += len(audio)
        self.voiced += len(audio) if speech else 0
        self.silent = 0 if speech else self.silent + len(audio)
        if self.silent >= self.silence_samples or self.length >= self.max_samples:
            utterance = self.flush()
            return [utterance] if utterance else []
        return []

    def snapshot(self) -> Utterance | None:
        if self.voiced < self.min_voiced:
            return None
        return Utterance(self.segment_id, np.concatenate(self.chunks),
                         self.start_sample / SAMPLE_RATE, self.clock / SAMPLE_RATE)

    def flush(self) -> Utterance | None:
        utterance = self.snapshot()
        if utterance:
            self.segment_id += 1
        self.chunks = []
        self.length = self.silent = self.voiced = 0
        self.preroll.clear()
        return utterance

    def discard(self) -> None:
        """Drop the in-flight turn without emitting it.

        Used when the relay starts speaking: whatever the microphone heard
        during our own playback is not the speaker's next turn.
        """
        self.chunks = []
        self.length = self.silent = self.voiced = 0
        self.preroll.clear()
