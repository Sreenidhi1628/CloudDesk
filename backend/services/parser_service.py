"""Text extraction for PDF and DOCX documents.

PDFs are extracted page by page so every chunk knows its exact page number.
DOCX files are extracted section by section using Heading styles so every chunk
knows which section it belongs to.
"""

from pathlib import Path


def extract_pdf_pages(file_path: Path) -> tuple[list[dict], int]:
    """Extract text page by page from a PDF file.

    Returns (units, total_page_count).
    """
    # Lazy import so server startup stays fast
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    total_pages = len(reader.pages)
    units: list[dict] = []

    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            units.append(
                {
                    "text": text,
                    "page_number": index,
                    "section_title": "",
                    "location": f"Page {index}",
                }
            )

    return units, total_pages


def extract_docx_sections(file_path: Path) -> tuple[list[dict], int]:
    """Extract text section by section from a DOCX file using Heading styles.

    Returns (units, total_section_count).
    """
    # Lazy import so server startup stays fast
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    units: list[dict] = []

    current_section = "Document Start"
    buffer: list[str] = []
    seen_headings = 0

    def flush_section() -> None:
        combined = "\n".join(line for line in buffer if line.strip()).strip()
        if combined:
            units.append(
                {
                    "text": combined,
                    "page_number": None,
                    "section_title": current_section,
                    "location": f"Section: {current_section}",
                }
            )
        buffer.clear()

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue

        style_name = (paragraph.style.name if paragraph.style else "") or ""
        if style_name.lower().startswith("heading"):
            flush_section()
            current_section = text
            seen_headings += 1
        else:
            buffer.append(text)

    # Also capture table text under the current/final section so key data isn't missed
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                buffer.append(" | ".join(cells))

    flush_section()
    section_count = len(units) if units else seen_headings
    return units, section_count


def extract_document(file_path: Path, file_type: str) -> tuple[list[dict], int | None, int | None]:
    """Dispatch text extraction based on file_type ('pdf' or 'docx').

    Returns (units, page_count, section_count).
    """
    normalized = file_type.lower().lstrip(".")
    if normalized == "pdf":
        units, page_count = extract_pdf_pages(file_path)
        return units, page_count, None
    if normalized == "docx":
        units, section_count = extract_docx_sections(file_path)
        return units, None, section_count

    raise ValueError(f"Unsupported file type for extraction: {file_type}")
