"""Document chunking for RAG pipeline."""

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    """A chunk of text for embedding."""

    text: str
    source_path: Path
    source_title: str | None
    page_number: int | None
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        """Generate unique ID for this chunk."""
        return f"{self.source_path.stem}_{self.page_number or 0}_{self.chunk_index}"


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    source_path: Path | None = None,
    source_title: str | None = None,
    page_number: int | None = None,
    start_index: int = 0,
) -> list[Chunk]:
    """Split text into overlapping chunks.

    Args:
        text: Text to chunk.
        chunk_size: Target size of each chunk in characters.
        chunk_overlap: Number of characters to overlap between chunks.
        source_path: Path to source document.
        source_title: Title of source document.
        page_number: Page number if from paginated document.
        start_index: Starting chunk index.

    Returns:
        List of Chunk objects.
    """
    if not text.strip():
        return []

    # Clean text
    text = re.sub(r"\n{3,}", "\n\n", text)  # Normalize multiple newlines
    text = text.strip()

    chunks = []
    start = 0
    chunk_idx = start_index

    while start < len(text):
        # Find end of chunk
        end = start + chunk_size

        # If not at end, try to break at a good boundary
        if end < len(text):
            # Look for paragraph break
            para_break = text.rfind("\n\n", start, end)
            if para_break > start + chunk_size // 2:
                end = para_break
            else:
                # Look for sentence break
                sentence_break = max(
                    text.rfind(". ", start, end),
                    text.rfind("? ", start, end),
                    text.rfind("! ", start, end),
                )
                if sentence_break > start + chunk_size // 2:
                    end = sentence_break + 1  # Include the period

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    source_path=source_path or Path("unknown"),
                    source_title=source_title,
                    page_number=page_number,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

        # Move to next chunk with overlap
        start = end - chunk_overlap if end < len(text) else len(text)

    return chunks


def chunk_by_section(
    text: str,
    source_path: Path | None = None,
    source_title: str | None = None,
    max_chunk_size: int = 2000,
) -> list[Chunk]:
    """Split text into chunks by section headers.

    Useful for structured documents like PixInsight documentation.

    Args:
        text: Text to chunk.
        source_path: Path to source document.
        source_title: Title of source document.
        max_chunk_size: Maximum size before splitting sections.

    Returns:
        List of Chunk objects.
    """
    # Common header patterns for markdown and documentation
    header_patterns = [
        r"^#{1,3}\s+.+$",  # Markdown headers
        r"^[A-Z][A-Za-z\s]+:$",  # Title: style headers
        r"^\d+\.\s+[A-Z]",  # Numbered sections
    ]

    combined_pattern = "|".join(f"({p})" for p in header_patterns)

    chunks = []
    current_section = []
    current_header = None
    chunk_idx = 0

    for line in text.split("\n"):
        if re.match(combined_pattern, line, re.MULTILINE):
            # Save previous section
            if current_section:
                section_text = "\n".join(current_section).strip()
                if section_text:
                    # If section is too large, sub-chunk it
                    if len(section_text) > max_chunk_size:
                        sub_chunks = chunk_text(
                            section_text,
                            chunk_size=max_chunk_size,
                            chunk_overlap=200,
                            source_path=source_path,
                            source_title=source_title,
                            start_index=chunk_idx,
                        )
                        for sc in sub_chunks:
                            if current_header:
                                sc.metadata["section"] = current_header
                            chunks.append(sc)
                            chunk_idx += 1
                    else:
                        chunk = Chunk(
                            text=section_text,
                            source_path=source_path or Path("unknown"),
                            source_title=source_title,
                            page_number=None,
                            chunk_index=chunk_idx,
                        )
                        if current_header:
                            chunk.metadata["section"] = current_header
                        chunks.append(chunk)
                        chunk_idx += 1

            current_section = [line]
            current_header = line.strip()
        else:
            current_section.append(line)

    # Don't forget the last section
    if current_section:
        section_text = "\n".join(current_section).strip()
        if section_text:
            if len(section_text) > max_chunk_size:
                sub_chunks = chunk_text(
                    section_text,
                    chunk_size=max_chunk_size,
                    chunk_overlap=200,
                    source_path=source_path,
                    source_title=source_title,
                    start_index=chunk_idx,
                )
                for sc in sub_chunks:
                    if current_header:
                        sc.metadata["section"] = current_header
                    chunks.append(sc)
            else:
                chunk = Chunk(
                    text=section_text,
                    source_path=source_path or Path("unknown"),
                    source_title=source_title,
                    page_number=None,
                    chunk_index=chunk_idx,
                )
                if current_header:
                    chunk.metadata["section"] = current_header
                chunks.append(chunk)

    return chunks


def chunk_document(
    doc: "ExtractedDocument",  # Forward reference to avoid circular import
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    use_sections: bool = False,
) -> list[Chunk]:
    """Chunk an extracted document.

    Args:
        doc: ExtractedDocument to chunk.
        chunk_size: Target chunk size.
        chunk_overlap: Overlap between chunks.
        use_sections: If True, try to split by section headers first.

    Returns:
        List of Chunk objects.
    """
    chunks = []

    for page in doc.pages:
        if use_sections:
            page_chunks = chunk_by_section(
                page.text,
                source_path=page.source_path,
                source_title=doc.title,
                max_chunk_size=chunk_size,
            )
        else:
            page_chunks = chunk_text(
                page.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_path=page.source_path,
                source_title=doc.title,
                page_number=page.page_number,
                start_index=len(chunks),
            )

        chunks.extend(page_chunks)

    return chunks
