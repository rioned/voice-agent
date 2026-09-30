"""Kinyarwanda speech synthesis, isolated in the TTS project's interpreter.

Coqui TTS and faster-whisper live in two different virtualenvs, so they cannot
share a process. This worker is spawned by the relay with that project's python,
loads the checkpoint once, and answers one synthesis request at a time over a
line protocol on stdin/stdout.

Protocol (parent -> here, one JSON object per line):
    {"type":"speak","id":1,"text":"...","voice_path":"/x.wav",
     "speed":1.0,"expressiveness":0.667,"rhythm":0.8}
    {"type":"shutdown"}

(here -> parent, one JSON object per line; `audio` is followed immediately by
exactly `nbytes` raw bytes of mono PCM16):
    {"type":"ready","sample_rate":16000,"load_seconds":41.2}
    {"type":"audio","id":1,"sample_rate":16000,"nbytes":N,"seconds":1.9,"synth_ms":2100}
    {"type":"failed","id":1,"message":"..."}
    {"type":"fatal","message":"..."}

Nothing in the TTS project is imported, written, or modified: only its
interpreter, its checkpoint, and its reference recordings are read.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

# The model stack prints banners and progress to stdout. Reserve the real stdout
# for the protocol on a private descriptor, then point stdout at stderr so any
# library chatter is logged instead of corrupting a frame.
PROTOCOL = os.fdopen(os.dup(1), 'wb', buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr


def emit(message: dict, payload: bytes = b'') -> None:
    PROTOCOL.write(json.dumps(message).encode('utf-8') + b'\n')
    if payload:
        PROTOCOL.write(payload)


def log(*parts) -> None:
    print('[tts-worker]', *parts, file=sys.stderr, flush=True)


def configure_reference_conditioning(model) -> None:
    """Make an explicit reference recording win over Coqui's preset shortcuts.

    Instance-local, exactly as the TTS project does it: no library patch, no
    speaker-table edit, no weight change. A checkpoint that cannot do reference
    conditioning fails here rather than silently synthesizing a preset voice.
    """
    from types import MethodType

    import torch

    manager = model.speaker_manager
    if not model.args.use_d_vector_file or manager is None or manager.encoder is None:
        raise RuntimeError('This checkpoint has no initialized reference speaker encoder')
    original = model._get_speaker_id_or_dvector

    def resolve(self, speaker, speaker_wav=None, voice_dir=None):
        if speaker_wav is None:
            return original(speaker, speaker_wav, voice_dir)
        with torch.inference_mode():
            vector = torch.as_tensor(
                manager.compute_embedding_from_clip(speaker_wav),
                dtype=torch.float32, device=self.device,
            ).reshape(1, -1)
        if (vector.shape[1] != self.args.d_vector_dim
                or not torch.isfinite(vector).all() or vector.norm() == 0):
            raise RuntimeError('Reference encoder returned an invalid speaker embedding')
        return None, vector

    model._get_speaker_id_or_dvector = MethodType(resolve, model)


def resolve_config(config_path: Path, model_dir: Path, fallback_dir: Path) -> Path:
    """Use the project's patched config when it exists; otherwise write our own.

    The checkpoint's shipped config.json carries absolute container paths from
    training. The TTS project rewrites them into config.local.json next to the
    weights. If that file is absent we build an equivalent inside *this*
    project's var/ rather than writing into the model directory.
    """
    if config_path.is_file():
        return config_path
    source = model_dir / 'config.json'
    if not source.is_file():
        raise FileNotFoundError(f'No TTS config at {config_path} or {source}')
    cfg = json.loads(source.read_text())
    speakers = str(model_dir / 'speakers.pth')
    cfg['speakers_file'] = speakers
    cfg['d_vector_file'] = [speakers]
    args = cfg.setdefault('model_args', {})
    args['speakers_file'] = speakers
    args['d_vector_file'] = [speakers]
    args['speaker_encoder_model_path'] = str(model_dir / 'SE_checkpoint.pth.tar')
    args['speaker_encoder_config_path'] = str(model_dir / 'config_se.json')
    fallback_dir.mkdir(parents=True, exist_ok=True)
    generated = fallback_dir / 'tts-config.local.json'
    generated.write_text(json.dumps(cfg, indent=4))
    log('wrote local config', generated)
    return generated


def main() -> int:
    model_path = Path(sys.argv[1])
    config_path = Path(sys.argv[2])
    fallback_dir = Path(sys.argv[3])
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2

    try:
        import numpy as np
        import torch

        torch.set_num_threads(max(1, threads))
        config = resolve_config(config_path, model_path.parent, fallback_dir)

        started = time.time()
        log('loading checkpoint...')
        from TTS.api import TTS

        tts = TTS(model_path=str(model_path), config_path=str(config), progress_bar=False)
        tts.to('cpu')
        model = tts.synthesizer.tts_model
        configure_reference_conditioning(model)
        sample_rate = int(tts.synthesizer.output_sample_rate)
        emit({'type': 'ready', 'sample_rate': sample_rate,
              'load_seconds': round(time.time() - started, 1)})
        log(f'ready in {time.time() - started:.1f}s at {sample_rate} Hz')
    except Exception as exc:
        traceback.print_exc()
        emit({'type': 'fatal', 'message': f'{type(exc).__name__}: {exc}'})
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            emit({'type': 'fatal', 'message': 'Malformed request line'})
            return 1
        if request.get('type') == 'shutdown':
            log('shutting down')
            return 0
        if request.get('type') != 'speak':
            emit({'type': 'failed', 'id': request.get('id'), 'message': 'Unknown request'})
            continue

        request_id = request.get('id')
        try:
            started = time.time()
            # length_scale is the inverse of speed: >1 slower, <1 faster.
            model.length_scale = 1.0 / float(request.get('speed', 1.0))
            model.inference_noise_scale = float(request.get('expressiveness', 0.667))
            model.inference_noise_scale_dp = float(request.get('rhythm', 0.8))
            wav = tts.tts(text=request['text'], speaker_wav=request['voice_path'])

            audio = np.asarray(wav, dtype='float32').reshape(-1)
            if audio.size == 0 or not np.isfinite(audio).all():
                raise ValueError('Model returned empty or non-finite audio')
            peak = float(np.max(np.abs(audio)))
            if peak > 1.0:                      # keep a hot clip from clipping on playback
                audio = audio / peak
            pcm = (audio * 32767.0).astype('<i2').tobytes()
            emit({'type': 'audio', 'id': request_id, 'sample_rate': sample_rate,
                  'nbytes': len(pcm), 'seconds': round(audio.size / sample_rate, 2),
                  'synth_ms': round((time.time() - started) * 1000)}, pcm)
        except Exception as exc:
            traceback.print_exc()
            emit({'type': 'failed', 'id': request_id, 'message': f'{type(exc).__name__}: {exc}'})
    return 0


if __name__ == '__main__':
    sys.exit(main())
