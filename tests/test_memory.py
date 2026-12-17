from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_app.memory import ChatMemory


class ChatMemoryTests(unittest.TestCase):
    def test_chat_history_and_source_metadata_survive_reopening(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            memory = ChatMemory(database)
            chat_id = memory.create_chat()
            memory.add_message(chat_id, "user", "What is deep learning?")
            memory.add_message(
                chat_id,
                "assistant",
                "It uses layered neural networks.",
                sources=[{"source": "deep-learning.pdf", "page": 2}],
            )

            reopened = ChatMemory(database)
            history = reopened.get_recent_history(chat_id, turns=1)
            messages = reopened.get_messages(chat_id)

            self.assertEqual(
                history,
                [
                    ("user", "What is deep learning?"),
                    ("assistant", "It uses layered neural networks."),
                ],
            )
            self.assertEqual(messages[1].sources, [{"source": "deep-learning.pdf", "page": 2}])
            self.assertEqual(reopened.list_chats()[0].title, "What is deep learning?")

            reopened.clear_all()
            self.assertEqual(reopened.list_chats(), [])


if __name__ == "__main__":
    unittest.main()
