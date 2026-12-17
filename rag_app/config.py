"""Environment-backed settings for the RAG application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _configured_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    path = Path(value).expanduser() if value else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    documents_dir: Path
    chroma_dir: Path
    collection_name: str
    embedding_model: str
    embedding_device: str
    groq_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    score_threshold: float
    memory_db_path: Path
    history_turns: int
    whisper_model: str

    @classmethod
    def from_env(cls) -> "Settings":
        chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "500"))
        chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "80"))
        top_k = int(os.getenv("RAG_TOP_K", "5"))
        score_threshold = float(os.getenv("RAG_SCORE_THRESHOLD", "0.15"))
        history_turns = int(os.getenv("RAG_HISTORY_TURNS", "10"))

        if chunk_size <= 0:
            raise ValueError("RAG_CHUNK_SIZE must be greater than zero.")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be at least zero and smaller than RAG_CHUNK_SIZE.")
        if top_k <= 0:
            raise ValueError("RAG_TOP_K must be greater than zero.")
        if not 0 <= score_threshold <= 1:
            raise ValueError("RAG_SCORE_THRESHOLD must be between zero and one.")
        if history_turns <= 0:
            raise ValueError("RAG_HISTORY_TURNS must be greater than zero.")

        return cls(
            documents_dir=_configured_path("RAG_DOCUMENTS_DIR", PROJECT_ROOT),
            chroma_dir=_configured_path("RAG_CHROMA_DIR", PROJECT_ROOT / "data" / "chroma"),
            collection_name=os.getenv("RAG_COLLECTION_NAME", "project_documents"),
            embedding_model=os.getenv(
                "RAG_EMBEDDING_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            embedding_device=os.getenv("RAG_EMBEDDING_DEVICE", "cpu"),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            score_threshold=score_threshold,
            memory_db_path=_configured_path(
                "RAG_MEMORY_DB",
                PROJECT_ROOT / "data" / "chat_memory.sqlite3",
            ),
            history_turns=history_turns,
            whisper_model=os.getenv("RAG_WHISPER_MODEL", "small"),
        )

