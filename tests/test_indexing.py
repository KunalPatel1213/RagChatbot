from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag_app.config import Settings
from rag_app.indexing import sync_index


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text) or 1), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text) or 1), 1.0]


class FakeStore:
    def __init__(self) -> None:
        self.documents: dict[str, list[Any]] = {}

    def get(self, where: dict[str, str]) -> dict[str, list[str]]:
        source = where["source"]
        return {"ids": [f"{source}:{index}" for index in range(len(self.documents.get(source, [])))]}

    def delete(self, ids: list[str]) -> None:
        source = ids[0].split(":", 1)[0]
        self.documents.pop(source, None)

    def add_documents(self, documents: list[Any]) -> None:
        source = str(documents[0].metadata["source"])
        self.documents[source] = documents


def test_settings(documents_dir: Path, chroma_dir: Path) -> Settings:
    return Settings(
        documents_dir=documents_dir,
        chroma_dir=chroma_dir,
        collection_name="test",
        embedding_model="unused-in-test",
        embedding_device="cpu",
        groq_model="unused-in-test",
        chunk_size=100,
        chunk_overlap=10,
        top_k=2,
        score_threshold=0.1,
        memory_db_path=chroma_dir.parent / "chat_memory.sqlite3",
        history_turns=10,
        whisper_model="small",
    )


class IncrementalIndexTests(unittest.TestCase):
    def test_sync_indexes_new_changed_and_deleted_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents_dir = root / "documents"
            chroma_dir = root / "chroma"
            documents_dir.mkdir()
            source = documents_dir / "notes.csv"
            source.write_text("title,detail\nfirst,original content\n", encoding="utf-8")
            settings = test_settings(documents_dir, chroma_dir)
            store = FakeStore()

            self.assertEqual(sync_index(store, settings), (1, 0))
            self.assertIn("notes.csv", store.documents)
            self.assertEqual(sync_index(store, settings), (0, 0))

            source.write_text("title,detail\nfirst,updated content with more words\n", encoding="utf-8")
            self.assertEqual(sync_index(store, settings), (1, 0))
            self.assertIn("updated content", store.documents["notes.csv"][0].page_content)

            smaller_chunks = replace(settings, chunk_size=16, chunk_overlap=3)
            self.assertEqual(sync_index(store, smaller_chunks), (1, 0))
            self.assertGreater(len(store.documents["notes.csv"]), 1)

            source.unlink()
            self.assertEqual(sync_index(store, smaller_chunks), (0, 1))
            self.assertNotIn("notes.csv", store.documents)

    def test_sync_works_with_chroma(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents_dir = root / "documents"
            chroma_dir = root / "chroma"
            documents_dir.mkdir()
            source = documents_dir / "notes.csv"
            source.write_text("title,detail\nfirst,original content\n", encoding="utf-8")
            store = Chroma(
                collection_name="test_documents",
                embedding_function=FakeEmbeddings(),
            )

            self.assertEqual(sync_index(store, test_settings(documents_dir, chroma_dir)), (1, 0))
            stored = store.get(where={"source": "notes.csv"})
            self.assertEqual(len(stored["ids"]), 1)
            self.assertIn("original content", stored["documents"][0])

            source.write_text("title,detail\nfirst,updated content\n", encoding="utf-8")
            self.assertEqual(sync_index(store, test_settings(documents_dir, chroma_dir)), (1, 0))
            stored = store.get(where={"source": "notes.csv"})
            self.assertEqual(len(stored["ids"]), 1)
            self.assertIn("updated content", stored["documents"][0])
            self.assertNotIn("original content", stored["documents"][0])


if __name__ == "__main__":
    unittest.main()
