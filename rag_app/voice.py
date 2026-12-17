"""Local voice-input transcription for Hindi and English questions."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def transcribe_audio(model: Any, audio_bytes: bytes, language: str | None = None) -> str:
    """Transcribe browser-recorded audio locally without retaining the audio file."""
    if not audio_bytes:
        return ""
    with TemporaryDirectory(prefix="rag-audio-") as directory:
        audio_path = Path(directory) / "question.wav"
        audio_path.write_bytes(audio_bytes)
        segments, _ = model.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
