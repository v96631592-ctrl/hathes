"""Extract searchable text and summaries from supported local documents."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from defusedxml import ElementTree
from openpyxl.utils.exceptions import InvalidFileException
from pypdf import PdfReader
from pypdf.errors import PdfReadError


SUPPORTED_EXTENSIONS = frozenset(
    {".txt", ".md", ".csv", ".xlsx", ".pdf", ".docx"}
)
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_EXTRACTED_CHARACTERS = 1_000_000
MAX_DATA_ROWS = 100_000
MAX_DATA_COLUMNS = 200
MAX_PDF_PAGES = 500
MAX_ARCHIVE_ENTRIES = 2_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_DATA_ROWS_IN_EACH_TEXT_BLOCK = 20


def _validate_archive_size(content: bytes, filename: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as error:
        raise ValueError(f"{filename} is not a valid Office document archive.") from error
    if len(entries) > MAX_ARCHIVE_ENTRIES:
        raise ValueError(f"{filename} contains too many internal files.")
    if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise ValueError(f"{filename} expands beyond the allowed size.")


def _format_value(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _summarize_frame(frame: pd.DataFrame, title: str) -> str:
    if len(frame.index) > MAX_DATA_ROWS:
        raise ValueError(f"{title} contains more than {MAX_DATA_ROWS:,} rows.")
    if len(frame.columns) > MAX_DATA_COLUMNS:
        raise ValueError(
            f"{title} contains more than {MAX_DATA_COLUMNS} columns."
        )

    column_names = [str(column) for column in frame.columns]
    parts = [
        f"Data analysis for {title}.",
        f"Rows: {len(frame.index)}. Columns: {len(column_names)}.",
        "Column names: " + ", ".join(column_names) + ".",
    ]
    for column in frame.columns:
        series = frame[column]
        missing_count = int(series.isna().sum())
        description = (
            f"Column {column}: {missing_count} missing values out of "
            f"{len(frame.index)}."
        )
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                description += (
                    f" Numeric summary: minimum {_format_value(numeric.min())},"
                    f" maximum {_format_value(numeric.max())},"
                    f" average {_format_value(numeric.mean())},"
                    f" median {_format_value(numeric.median())},"
                    f" sum {_format_value(numeric.sum())}."
                )
        else:
            common_values = series.dropna().astype(str).value_counts().head(5)
            if not common_values.empty:
                description += " Most common values: " + ", ".join(
                    f"{value} ({count})"
                    for value, count in common_values.items()
                ) + "."
        parts.append(description)

    if not frame.empty:
        parts.append("Dataset rows, with headers:")
        csv_text = frame.to_csv(index=False, lineterminator="\n")
        lines = csv_text.splitlines()
        header = lines[0]
        data_lines = lines[1:]
        for start in range(0, len(data_lines), MAX_DATA_ROWS_IN_EACH_TEXT_BLOCK):
            block = "\n".join(
                [header, *data_lines[start : start + MAX_DATA_ROWS_IN_EACH_TEXT_BLOCK]]
            )
            parts.append(
                f"Rows {start + 1} through "
                f"{min(start + MAX_DATA_ROWS_IN_EACH_TEXT_BLOCK, len(data_lines))} "
                f"of {title}:\n{block}"
            )
    return "\n\n".join(parts)


def _read_csv(content: bytes, filename: str) -> str:
    try:
        frame = pd.read_csv(io.BytesIO(content), nrows=MAX_DATA_ROWS + 1)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not read CSV file {filename}: {error}") from error
    return _summarize_frame(frame, filename)


def _read_xlsx(content: bytes, filename: str) -> str:
    _validate_archive_size(content, filename)
    try:
        sheets = pd.read_excel(
            io.BytesIO(content),
            sheet_name=None,
            engine="openpyxl",
            nrows=MAX_DATA_ROWS + 1,
        )
    except (ValueError, InvalidFileException, zipfile.BadZipFile) as error:
        raise ValueError(f"Could not read Excel file {filename}: {error}") from error
    if not sheets:
        raise ValueError(f"Excel file {filename} has no readable worksheets.")
    return "\n\n".join(
        _summarize_frame(frame, f"{filename}, worksheet {sheet_name}")
        for sheet_name, frame in sheets.items()
    )


def _read_pdf(content: bytes, filename: str) -> str:
    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise ValueError(f"PDF file {filename} is encrypted.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF file {filename} has more than {MAX_PDF_PAGES} pages."
            )
        pages = [
            f"Page {number}:\n{page.extract_text() or ''}"
            for number, page in enumerate(reader.pages, 1)
        ]
    except PdfReadError as error:
        raise ValueError(f"Could not read PDF file {filename}: {error}") from error
    return f"PDF document: {filename}\n\n" + "\n\n".join(pages)


def _read_docx(content: bytes, filename: str) -> str:
    _validate_archive_size(content, filename)
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            document = archive.read("word/document.xml")
        root = ElementTree.fromstring(document)
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise ValueError(f"Could not read Word document {filename}: {error}") from error

    text_tag = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    paragraphs: list[str] = []
    for paragraph in root.iter(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
    ):
        text = "".join(node.text or "" for node in paragraph.iter(text_tag)).strip()
        if text:
            paragraphs.append(text)
    return f"Word document: {filename}\n\n" + "\n\n".join(paragraphs)


def extract_document_text(filename: str, content: bytes) -> str:
    """Extract text from a supported document and analyze tabular data."""
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(
            f"{filename} is larger than the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
        )

    suffix = Path(filename).suffix.casefold()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type for {filename}. Supported: {supported}.")

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"Text file {filename} must be UTF-8 encoded.") from error
    elif suffix == ".csv":
        text = _read_csv(content, filename)
    elif suffix == ".xlsx":
        text = _read_xlsx(content, filename)
    elif suffix == ".pdf":
        text = _read_pdf(content, filename)
    else:
        text = _read_docx(content, filename)

    if len(text) > MAX_EXTRACTED_CHARACTERS:
        raise ValueError(
            f"Extracted text from {filename} exceeds the "
            f"{MAX_EXTRACTED_CHARACTERS:,}-character limit."
        )
    if not text.strip():
        raise ValueError(f"No readable text was found in {filename}.")
    return text


def read_document(path: Path) -> str:
    """Read and extract a supported document from disk."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(
            f"{path.name} is larger than the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
        )
    return extract_document_text(path.name, path.read_bytes())
