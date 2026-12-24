"""Chunking utility that splits extracted pages/sections into overlapping chunks.

Every chunk keeps its document_id, file_name, file_type, and exact source
location (Page X or Section: Heading) so citations stay accurate.
"""

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 120


def split_text_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split text into chunks of roughly chunk_size characters with overlap."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Prefer breaking cleanly on a space instead of cutting a word in half
        if end < text_len:
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = max(end - overlap, start + 1)
        # Align next_start to the start of the next word if possible
        if next_start > 0 and cleaned[next_start - 1] != " ":
            next_space = cleaned.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        start = next_start

    return chunks


def chunk_units(
    units: list[dict],
    document_id: str,
    file_name: str,
    file_type: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict]:
    """Turn extracted page/section units into indexed chunks with citation metadata."""
    all_chunks: list[dict] = []
    chunk_index = 0

    for unit in units:
        pieces = split_text_with_overlap(unit["text"], chunk_size=chunk_size, overlap=overlap)
        for piece in pieces:
            all_chunks.append(
                {
                    "chroma_id": f"{document_id}_{chunk_index}",
                    "document_id": document_id,
                    "file_name": file_name,
                    "file_type": file_type,
                    "chunk_index": chunk_index,
                    "page_number": unit.get("page_number"),
                    "section_title": unit.get("section_title") or "",
                    "location": unit["location"],
                    "text": piece,
                }
            )
            chunk_index += 1

    return all_chunks
