from __future__ import annotations

import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from faster_whisper.audio import decode_audio

from rag_app.voice import transcribe_audio


class FakeWhisper:
    def __init__(self) -> None:
        self.audio_path: Path | None = None
        self.language: str | None = None
        self.task: str | None = None
        self.audio_bytes: bytes | None = None

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[list[Any], None]:
        self.audio_path = Path(audio_path)
        self.language = kwargs["language"]
        self.task = kwargs["task"]
        self.audio_bytes = self.audio_path.read_bytes()
        return [
            SimpleNamespace(text=" Namaste"),
            SimpleNamespace(text=" what is deep learning? "),
        ], None


class VoiceTranscriptionTests(unittest.TestCase):
    def test_transcription_uses_temp_audio_and_keeps_mixed_language_text(self) -> None:
        model = FakeWhisper()

        transcript = transcribe_audio(model, b"fake wav data", language=None)

        self.assertEqual(transcript, "Namaste what is deep learning?")
        self.assertIsNone(model.language)
        self.assertEqual(model.task, "transcribe")
        self.assertEqual(model.audio_bytes, b"fake wav data")
        audio_path = model.audio_path
        self.assertIsNotNone(audio_path)
        if audio_path is not None:
            self.assertFalse(audio_path.exists())

    def test_empty_audio_returns_empty_text_without_calling_model(self) -> None:
        model = FakeWhisper()

        self.assertEqual(transcribe_audio(model, b""), "")
        self.assertIsNone(model.audio_path)

    def test_selected_hindi_and_english_languages_reach_whisper(self) -> None:
        for language in ("hi", "en"):
            with self.subTest(language=language):
                model = FakeWhisper()

                transcribe_audio(model, b"fake wav data", language=language)

                self.assertEqual(model.language, language)

    def test_faster_whisper_decoder_accepts_wav_input(self) -> None:
        with TemporaryDirectory() as directory:
            audio_path = Path(directory) / "silence.wav"
            with wave.open(str(audio_path), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(16000)
                audio_file.writeframes(b"\0\0" * 1600)

            decoded = decode_audio(str(audio_path), sampling_rate=16000)

        self.assertGreater(len(decoded), 0)


if __name__ == "__main__":
    unittest.main()
