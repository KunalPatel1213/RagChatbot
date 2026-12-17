"""Persistent Chroma index creation and incremental document synchronization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_app.config import Settings
from rag_app.documents import discover_files, load_document, split_documents


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Adapt a local Sentence Transformers model to LangChain's embeddings API."""

    def __init__(self, model_name: str, device: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return vector.tolist()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_for(path: Path, documents_dir: Path) -> str:
    return path.relative_to(documents_dir).as_posix()


def _delete_source(store: Any, source: str) -> None:
    existing = store.get(where={"source": source})
    ids = existing.get("ids", [])
    if ids:
        store.delete(ids=ids)


def _write_manifest(path: Path, settings: Settings, files: dict[str, str]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    manifest = {
        "version": 1,
        "chunking": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "files": files,
    }
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def sync_index(store: Any, settings: Settings) -> tuple[int, int]:
    """Index changed files and remove deleted files; return (indexed, removed) counts."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.chroma_dir / "ingestion_manifest.json"
    previous: dict[str, str] = {}
    rebuild_for_chunking = True
    if manifest_path.exists():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid ingestion manifest: {manifest_path}")
        if "files" in loaded:
            files = loaded["files"]
            chunking = loaded.get("chunking")
            if (
                not isinstance(files, dict)
                or not all(isinstance(key, str) and isinstance(value, str) for key, value in files.items())
                or not isinstance(chunking, dict)
            ):
                raise ValueError(f"Invalid ingestion manifest: {manifest_path}")
            previous = files
            rebuild_for_chunking = chunking != {
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            }
        elif all(isinstance(key, str) and isinstance(value, str) for key, value in loaded.items()):
            previous = loaded
        else:
            raise ValueError(f"Invalid ingestion manifest: {manifest_path}")

    files = discover_files(settings.documents_dir, settings.chroma_dir)
    current = {_source_for(path, settings.documents_dir): _file_digest(path) for path in files}
    changed = [
        path
        for path in files
        if rebuild_for_chunking
        or previous.get(_source_for(path, settings.documents_dir))
        != current[_source_for(path, settings.documents_dir)]
    ]

    prepared: list[tuple[str, list[Document]]] = []
    for path in changed:
        source = _source_for(path, settings.documents_dir)
        loaded_documents = load_document(path, source)
        chunks = split_documents(loaded_documents, settings.chunk_size, settings.chunk_overlap)
        prepared.append((source, chunks))

    for source, chunks in prepared:
        _delete_source(store, source)
        if chunks:
            store.add_documents(chunks)

    removed_sources = sorted(previous.keys() - current.keys())
    for source in removed_sources:
        _delete_source(store, source)

    _write_manifest(manifest_path, settings, current)
    return len(prepared), len(removed_sources)


def create_vector_store(settings: Settings, rebuild: bool = False) -> Chroma:
    """Open the configured persistent Chroma collection."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    embeddings = LocalSentenceTransformerEmbeddings(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
    )
    store = Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_dir),
        embedding_function=embeddings,
    )
    if rebuild:
        store.delete_collection()
        store = Chroma(
            collection_name=settings.collection_name,
            persist_directory=str(settings.chroma_dir),
            embedding_function=embeddings,
        )
        manifest_path = settings.chroma_dir / "ingestion_manifest.json"
        if manifest_path.exists():
            manifest_path.unlink()
    return store

