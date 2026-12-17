from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.documents import Document

from rag_app.assistant import RAGAssistant
from rag_app.config import Settings


class FakeStore:
    def __init__(self, matches: list[tuple[Document, float]]) -> None:
        self.matches = matches
        self.last_query: str | None = None

    def similarity_search_with_relevance_scores(
        self,
        question: str,
        k: int,
    ) -> list[tuple[Document, float]]:
        self.last_query = question
        return self.matches[:k]


class FakeLLM:
    def __init__(self) -> None:
        self.messages: list[Any] | None = None

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        self.messages = messages
        return SimpleNamespace(content="The document says RAG retrieves relevant context.")


def test_settings() -> Settings:
    return Settings(
        documents_dir=Path("."),
        chroma_dir=Path("data/chroma"),
        collection_name="test",
        embedding_model="unused-in-test",
        embedding_device="cpu",
        groq_model="unused-in-test",
        chunk_size=100,
        chunk_overlap=10,
        top_k=2,
        score_threshold=0.2,
        memory_db_path=Path("data/chat_memory.sqlite3"),
        history_turns=10,
        whisper_model="small",
    )


class AssistantTests(unittest.TestCase):
    def test_answer_uses_system_and_human_messages_with_retrieved_context(self) -> None:
        document = Document(
            page_content="RAG retrieves relevant context.",
            metadata={"source": "notes.pdf", "page": 2},
        )
        llm = FakeLLM()
        assistant = RAGAssistant(FakeStore([(document, 0.8)]), llm, test_settings())

        result = assistant.answer("What does RAG do?")

        self.assertIn("retrieves relevant context", result.text)
        self.assertEqual(result.sources, [document])
        self.assertEqual(llm.messages[0].type, "system")
        self.assertEqual(llm.messages[1].type, "human")
        self.assertIn("notes.pdf, page 2", llm.messages[1].content)

    def test_answer_does_not_call_model_when_retrieval_is_below_threshold(self) -> None:
        document = Document(page_content="Unrelated text.", metadata={"source": "notes.pdf"})
        llm = FakeLLM()
        assistant = RAGAssistant(FakeStore([(document, 0.1)]), llm, test_settings())

        result = assistant.answer("What does RAG do?")

        self.assertEqual(result.sources, [])
        self.assertIn("couldn't find", result.text)
        self.assertIsNone(llm.messages)

    def test_no_context_response_matches_hindi_question_language(self) -> None:
        assistant = RAGAssistant(FakeStore([]), FakeLLM(), test_settings())

        devanagari = assistant.answer("मुझे इसका जवाब बताइए?")
        romanized = assistant.answer("Iska jawab batao")
        english = assistant.answer("Can you explain this?")

        self.assertIn("पर्याप्त जानकारी नहीं मिली", devanagari.text)
        self.assertIn("kaafi jaankari nahi mili", romanized.text)
        self.assertIn("couldn't find enough relevant information", english.text)

    def test_answer_uses_previous_turns_to_resolve_follow_up_questions(self) -> None:
        document = Document(
            page_content="Deep learning uses layered neural networks.",
            metadata={"source": "deep-learning.pdf", "page": 2},
        )
        store = FakeStore([(document, 0.8)])
        llm = FakeLLM()
        assistant = RAGAssistant(store, llm, test_settings())

        assistant.answer(
            "What are its advantages?",
            history=[
                ("user", "What is deep learning?"),
                ("assistant", "It uses layered neural networks."),
            ],
        )

        self.assertIn("What is deep learning?", store.last_query)
        self.assertEqual(llm.messages[1].type, "human")
        self.assertEqual(llm.messages[2].type, "ai")
        self.assertEqual(llm.messages[3].type, "human")


if __name__ == "__main__":
    unittest.main()
