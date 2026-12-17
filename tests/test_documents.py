from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from docx import Document as WordDocument
from langchain_core.documents import Document
from openpyxl import Workbook

from rag_app.documents import load_document, split_documents


class DocumentReaderTests(unittest.TestCase):
    @patch("rag_app.documents.PdfReader")
    def test_pdf_reader_retains_page_number_and_skips_blank_pages(self, reader_class: Mock) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.pdf"
            path.touch()
            reader_class.return_value.pages = [
                Mock(extract_text=Mock(return_value="First page content")),
                Mock(extract_text=Mock(return_value=None)),
            ]

            loaded = load_document(path, "notes.pdf")

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].page_content, "First page content")
            self.assertEqual(loaded[0].metadata["page"], 1)

    def test_word_reader_extracts_paragraphs_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.docx"
            document = WordDocument()
            document.add_paragraph("Project overview")
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Name"
            table.cell(0, 1).text = "RAG"
            document.save(path)

            loaded = load_document(path, "notes.docx")

            self.assertIn("Project overview", loaded[0].page_content)
            self.assertIn("Name | RAG", loaded[0].page_content)
            self.assertEqual(loaded[0].metadata["source"], "notes.docx")

    def test_excel_reader_labels_cells_and_tracks_sheet_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sales.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Orders"
            sheet.append(["Product", "Units"])
            sheet.append(["Keyboard", 3])
            workbook.save(path)

            loaded = load_document(path, "sales.xlsx")

            self.assertEqual(loaded[0].page_content, "Product: Keyboard | Units: 3")
            self.assertEqual(loaded[0].metadata["sheet"], "Orders")
            self.assertEqual(loaded[0].metadata["row"], 2)

    def test_csv_reader_labels_columns_and_tracks_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sales.csv"
            path.write_text("Product,Units\nKeyboard,3\n", encoding="utf-8")

            loaded = load_document(path, "sales.csv")

            self.assertEqual(loaded[0].page_content, "Product: Keyboard | Units: 3")
            self.assertEqual(loaded[0].metadata["row"], 2)

    def test_chunking_preserves_source_metadata(self) -> None:
        source = Document(
            page_content="alpha beta gamma delta epsilon",
            metadata={"source": "notes.pdf", "page": 4},
        )

        chunks = split_documents([source], chunk_size=12, chunk_overlap=2)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.metadata["source"] == "notes.pdf" for chunk in chunks))
        self.assertTrue(all(chunk.metadata["page"] == 4 for chunk in chunks))
        self.assertTrue(all("start_index" in chunk.metadata for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
