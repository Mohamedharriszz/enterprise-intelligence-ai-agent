
import hashlib
import re
import pymupdf


def get_document_id(pdf_bytes):
    """Unique fingerprint for each uploaded PDF."""
    return hashlib.sha256(pdf_bytes).hexdigest()


def extract_pdf_pages(pdf_bytes):
    """Extract selectable text while preserving page numbers."""

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []
    total_characters = 0
    scanned_pages = []
    empty_pages = []

    for index, page in enumerate(document):

        text = page.get_text("text").strip()
        characters = len(text)
        total_characters += characters

        page_number = index + 1

        pages.append({
            "page": page_number,
            "text": text,
            "characters": characters
        })

        if characters < 20:
            scanned_pages.append(page_number)

        if not text:
            empty_pages.append(page_number)

    document.close()

    return {
        "pages": pages,
        "total_pages": len(pages),
        "total_characters": total_characters,
        "scanned_pages": scanned_pages,
        "empty_pages": empty_pages,
        "text": "\n".join(p["text"] for p in pages)
    }


def split_text(text, chunk_size=1000, overlap=150):
    """Split text into overlapping chunks."""

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    overlap = max(0, min(overlap, chunk_size - 1))

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


def create_pdf_chunks(pages, chunk_size=1000, overlap=150):
    """Create searchable chunks while preserving PDF page numbers."""

    output = []
    chunk_number = 1

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data.get("text", "")

        page_chunks = split_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for piece in page_chunks:

            output.append({
                "chunk_id": chunk_number,
                "page": page_number,
                "text": piece,
                "characters": len(piece)
            })

            chunk_number += 1

    return output
