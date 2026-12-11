from __future__ import annotations

import base64
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook

from account_store import AccountStore
from app import ChatService
from document_reader import extract_document_text


def make_docx() -> bytes:
    content = io.BytesIO()
    document = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/'
        b'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
        b'Local document sample'
        b'</w:t></w:r></w:p></w:body></w:document>'
    )
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("word/document.xml", document)
    return content.getvalue()


def make_xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["product", "revenue"])
    sheet.append(["book", 10])
    sheet.append(["pen", 30])
    content = io.BytesIO()
    workbook.save(content)
    return content.getvalue()


def make_pdf() -> bytes:
    stream = b"BT /F1 12 Tf 72 720 Td (PDF sample text) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(pdf)


class DocumentReaderTests(unittest.TestCase):
    def test_extracts_supported_document_formats(self) -> None:
        workbook = make_xlsx()
        documents = {
            "notes.txt": b"plain text evidence",
            "notes.md": b"markdown evidence",
            "sales.csv": b"product,revenue\nbook,10\npen,30\n",
            "sales.xlsx": workbook,
            "report.pdf": make_pdf(),
            "report.docx": make_docx(),
        }

        for filename, content in documents.items():
            with self.subTest(filename=filename):
                result = extract_document_text(filename, content)
                self.assertTrue(result.strip())

        csv_summary = extract_document_text("sales.csv", documents["sales.csv"])
        self.assertIn("average 20", csv_summary)
        self.assertIn("Rows: 2", csv_summary)
        self.assertIn("book,10", csv_summary)
        excel_summary = extract_document_text("sales.xlsx", workbook)
        self.assertIn("average 20", excel_summary)
        self.assertIn("worksheet Sales", excel_summary)

    def test_rejects_unsupported_and_malformed_files(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            extract_document_text("program.exe", b"no")
        with self.assertRaisesRegex(ValueError, "must be UTF-8"):
            extract_document_text("notes.txt", b"\xff")
        with self.assertRaisesRegex(ValueError, "not a valid Office"):
            extract_document_text("broken.xlsx", b"not a zip file")

    def test_uploads_are_indexed_with_computed_data_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(
                knowledge_dir=knowledge_dir,
                top_k=3,
                ollama_model="qwen2.5:0.5b",
                ollama_url="http://127.0.0.1:11434",
            )
            csv_content = b"product,revenue\nbook,10\npen,30\n"
            uploaded = service.add_uploaded_files(
                [
                    {
                        "name": "sales.csv",
                        "content": base64.b64encode(csv_content).decode("ascii"),
                    }
                ]
            )
            self.assertEqual(uploaded, ["sales.csv"])
            self.assertEqual(service.list_uploaded_files(), ["sales.csv"])

            captured: dict[str, object] = {}

            class Answerer:
                model = "qwen2.5:0.5b"

                def answer(self, question, passages, web_results, history):
                    captured["passages"] = passages
                    return "Average revenue is 20.", ["uploads/sales.csv"]

            service.answerer = Answerer()
            result = service.answer(
                {
                    "message": "What is the average revenue?",
                    "history": [],
                    "web_search": False,
                }
            )
            passages = captured["passages"]
            self.assertTrue(passages)
            self.assertTrue(any("average 20" in item.text for item in passages))
            self.assertEqual(result["answer"], "Average revenue is 20.")
            self.assertEqual(
                result["sources"],
                [{"label": "uploads/sales.csv", "kind": "file", "url": None}],
            )

    def test_uploaded_documents_are_private_to_their_account(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(knowledge_dir, 3, "qwen2.5:0.5b", "http://localhost")
            _, first_token = service.account_store.create_account("first_user", "first")
            _, second_token = service.account_store.create_account("second_user", "second")
            first_account_id = service.account_store.authenticate_account(first_token)[0]
            second_account_id = service.account_store.authenticate_account(second_token)[0]
            service.add_uploaded_files(
                [
                    {
                        "name": "private.txt",
                        "content": base64.b64encode(
                            b"The privateword belongs only to the first user."
                        ).decode("ascii"),
                    }
                ],
                first_account_id,
            )
            self.assertEqual(service.list_uploaded_files(first_account_id), ["private.txt"])
            self.assertEqual(service.list_uploaded_files(second_account_id), [])

            captured: dict[str, object] = {}

            class Answerer:
                model = "qwen2.5:0.5b"

                def answer(self, question, passages, web_results, history):
                    captured["sources"] = [passage.source for passage in passages]
                    return "Done.", captured["sources"]

            service.answerer = Answerer()
            service.answer(
                {"message": "What is the privateword?", "web_search": False},
                first_account_id,
            )
            self.assertIn("uploads/private.txt", captured["sources"])

            service.answer(
                {"message": "What is the privateword?", "web_search": False},
                second_account_id,
            )
            self.assertEqual(captured["sources"], [])

    def test_legacy_uploads_move_to_first_account_on_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            uploads_dir = knowledge_dir / "uploads"
            uploads_dir.mkdir(parents=True)
            (uploads_dir / "legacy.txt").write_text(
                "Only the original account should see legacyword.",
                encoding="utf-8",
            )
            database_path = knowledge_dir / ".hathes.sqlite3"
            AccountStore(database_path).create_account("first_user", "password")
            service = ChatService(
                knowledge_dir,
                3,
                "qwen2.5:0.5b",
                "http://localhost",
                database_path,
            )

            self.assertEqual(service.list_uploaded_files(1), ["legacy.txt"])
            self.assertEqual(service.list_uploaded_files(2), [])
            self.assertIn(
                "uploads/legacy.txt",
                [
                    passage.source
                    for passage in service._refresh_account_knowledge_base(1).search(
                        "legacyword"
                    )
                ],
            )
            self.assertEqual(
                service._refresh_account_knowledge_base(2).search("legacyword"),
                [],
            )

    def test_later_upload_is_searchable_by_a_single_word(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(knowledge_dir, 3, "qwen2.5:0.5b", "http://localhost")
            service.add_uploaded_files(
                [
                    {
                        "name": "first.txt",
                        "content": base64.b64encode(
                            b"First document contains firstunicorn."
                        ).decode("ascii"),
                    }
                ]
            )
            service.answerer = type(
                "Answerer",
                (),
                {
                    "model": "qwen2.5:0.5b",
                    "answer": lambda _self, _question, passages, _web, _history: (
                        "Found the second document.",
                        [passage.source for passage in passages],
                    ),
                },
            )()
            service.add_uploaded_files(
                [
                    {
                        "name": "second.txt",
                        "content": base64.b64encode(
                            b"Second document contains secondunicorn."
                        ).decode("ascii"),
                    }
                ]
            )

            with patch(
                "app.lookup_word",
                side_effect=AssertionError("Uploaded content should be searched first."),
            ):
                result = service.answer(
                    {
                        "message": "secondunicorn",
                        "history": [],
                        "web_search": False,
                    }
                )

            self.assertEqual(result["answer"], "Found the second document.")
            self.assertEqual(
                result["sources"],
                [{"label": "uploads/second.txt", "kind": "file", "url": None}],
            )
            self.assertEqual(
                service.list_uploaded_files(),
                ["first.txt", "second.txt"],
            )

    def test_rejects_path_traversal_and_bad_base64_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(knowledge_dir, 3, "qwen2.5:0.5b", "http://localhost")
            with self.assertRaisesRegex(ValueError, "invalid encoded"):
                service.add_uploaded_files(
                    [{"name": "notes.txt", "content": "not-base64!"}]
                )
            with self.assertRaisesRegex(ValueError, "selected more than once"):
                service.add_uploaded_files(
                    [
                        {
                            "name": "notes.txt",
                            "content": base64.b64encode(b"one").decode("ascii"),
                        },
                        {
                            "name": "folder/notes.txt",
                            "content": base64.b64encode(b"two").decode("ascii"),
                        },
                    ]
                )


if __name__ == "__main__":
    unittest.main()
