"""Readers and text chunking for supported local document formats."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xlsm", ".csv"}
IGNORED_DIRECTORIES = {".git", ".venv", "venv", "__pycache__", "node_modules"}


def discover_files(documents_dir: Path, excluded_dir: Path) -> list[Path]:
    """Find supported documents, excluding the vector-store directory."""
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")

    paths: list[Path] = []
    excluded_dir = excluded_dir.resolve()
    for path in documents_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if any(part.lower() in IGNORED_DIRECTORIES for part in path.relative_to(documents_dir).parts):
            continue
        try:
            path.resolve().relative_to(excluded_dir)
        except ValueError:
            paths.append(path.resolve())
    return sorted(paths)


def _metadata(source: str, file_type: str, **extra: str | int) -> dict[str, str | int]:
    return {"source": source, "file_type": file_type, **extra}


def _read_pdf(path: Path, source: str) -> list[Document]:
    reader = PdfReader(str(path))
    documents = [
        Document(
            page_content=text.strip(),
            metadata=_metadata(source, "pdf", page=page_number),
        )
        for page_number, page in enumerate(reader.pages, start=1)
        if (text := (page.extract_text() or "").strip())
    ]
    if not documents:
        raise ValueError(f"No extractable text found in PDF: {path}")
    return documents


def _read_word(path: Path, source: str) -> list[Document]:
    word_file = WordDocument(str(path))
    sections = [paragraph.text.strip() for paragraph in word_file.paragraphs if paragraph.text.strip()]
    for table_number, table in enumerate(word_file.tables, start=1):
        for row in table.rows:
            values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(values):
                sections.append(f"Table {table_number}: " + " | ".join(values))
    text = "\n".join(sections)
    if not text:
        raise ValueError(f"No extractable text found in Word document: {path}")
    return [Document(page_content=text, metadata=_metadata(source, "docx"))]


def _read_workbook(path: Path, source: str) -> list[Document]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    documents: list[Document] = []
    try:
        for sheet in workbook.worksheets:
            rows = sheet.iter_rows(values_only=True)
            headers: list[str] | None = None
            for row_number, row in enumerate(rows, start=1):
                values = list(row)
                if headers is None:
                    headers = [
                        str(value).strip() if value is not None and str(value).strip() else f"Column {index + 1}"
                        for index, value in enumerate(values)
                    ]
                    continue
                cells = [
                    f"{headers[index]}: {value}"
                    for index, value in enumerate(values)
                    if value is not None and index < len(headers)
                ]
                if cells:
                    documents.append(
                        Document(
                            page_content=" | ".join(cells),
                            metadata=_metadata(source, path.suffix.lower().lstrip("."), sheet=sheet.title, row=row_number),
                        )
                    )
    finally:
        workbook.close()
    if not documents:
        raise ValueError(f"No data rows found in spreadsheet: {path}")
    return documents


def _read_csv(path: Path, source: str) -> list[Document]:
    documents: list[Document] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        headers: list[str] | None = None
        for row_number, row in enumerate(rows, start=1):
            if headers is None:
                headers = [
                    value.strip() if value.strip() else f"Column {index + 1}"
                    for index, value in enumerate(row)
                ]
                continue
            cells = [
                f"{headers[index]}: {value}"
                for index, value in enumerate(row)
                if value.strip() and index < len(headers)
            ]
            if cells:
                documents.append(
                    Document(
                        page_content=" | ".join(cells),
                        metadata=_metadata(source, "csv", row=row_number),
                    )
                )
    if not documents:
        raise ValueError(f"No data rows found in CSV file: {path}")
    return documents


def load_document(path: Path, source: str) -> list[Document]:
    """Load one supported file into source-attributed LangChain documents."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path, source)
    if suffix == ".docx":
        return _read_word(path, source)
    if suffix in {".xlsx", ".xlsm"}:
        return _read_workbook(path, source)
    if suffix == ".csv":
        return _read_csv(path, source)
    raise ValueError(f"Unsupported document format: {path.suffix}")


def split_documents(
    documents: Iterable[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split loaded documents while retaining their page, sheet, and row metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))

