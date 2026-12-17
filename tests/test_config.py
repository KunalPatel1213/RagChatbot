from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from rag_app.config import Settings


class SettingsTests(unittest.TestCase):
    def test_defaults_use_available_groq_model_and_smaller_chunks(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.groq_model, "openai/gpt-oss-20b")
        self.assertEqual(settings.chunk_size, 500)
        self.assertEqual(settings.chunk_overlap, 80)
        self.assertEqual(settings.history_turns, 10)
        self.assertEqual(settings.whisper_model, "small")


if __name__ == "__main__":
    unittest.main()
