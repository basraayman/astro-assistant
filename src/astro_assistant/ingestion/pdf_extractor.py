"""PDF document extraction for RAG pipeline."""

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class ExtractedPage:
    """A single page extracted from a document."""

    page_number: int
    text: str
    source_path: Path
    source_type: str = "pdf"


@dataclass
class ExtractedDocument:
    """A document with extracted content."""

    path: Path
    title: str | None
    pages: list[ExtractedPage]
    metadata: dict

    @property
    def full_text(self) -> str:
        """Get all text concatenated."""
        return "\n\n".join(page.text for page in self.pages)

    @property
    def page_count(self) -> int:
        """Get total page count."""
        return len(self.pages)


def extract_pdf(path: Path | str) -> ExtractedDocument:
    """Extract text and metadata from a PDF file.

    Args:
        path: Path to the PDF file.

    Returns:
        ExtractedDocument with pages and metadata.
    """
    path = Path(path)

    doc = fitz.open(path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        # Clean up text
        text = text.strip()
        if text:
            pages.append(
                ExtractedPage(
                    page_number=page_num + 1,
                    text=text,
                    source_path=path,
                )
            )

    # Extract metadata
    metadata = dict(doc.metadata) if doc.metadata else {}
    title = metadata.get("title") or path.stem

    doc.close()

    return ExtractedDocument(
        path=path,
        title=title,
        pages=pages,
        metadata=metadata,
    )


def extract_pptx(path: Path | str) -> ExtractedDocument:
    """Extract text from a PowerPoint file.

    Args:
        path: Path to the PPTX file.

    Returns:
        ExtractedDocument with slides as pages.
    """
    from pptx import Presentation

    path = Path(path)
    prs = Presentation(str(path))
    pages = []

    for slide_num, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text = shape.text.strip()
                if text:
                    texts.append(text)

        if texts:
            pages.append(
                ExtractedPage(
                    page_number=slide_num,
                    text="\n".join(texts),
                    source_path=path,
                    source_type="pptx",
                )
            )

    return ExtractedDocument(
        path=path,
        title=path.stem,
        pages=pages,
        metadata={"slide_count": len(prs.slides)},
    )


def extract_text(path: Path | str) -> ExtractedDocument:
    """Extract text from a plain text or markdown file.

    Args:
        path: Path to the text file.

    Returns:
        ExtractedDocument with content as single page.
    """
    path = Path(path)

    with open(path, encoding="utf-8") as f:
        text = f.read()

    return ExtractedDocument(
        path=path,
        title=path.stem,
        pages=[
            ExtractedPage(
                page_number=1,
                text=text,
                source_path=path,
                source_type=path.suffix.lstrip("."),
            )
        ],
        metadata={},
    )


def extract_document(path: Path | str) -> ExtractedDocument:
    """Extract content from a document based on file type.

    Args:
        path: Path to the document.

    Returns:
        ExtractedDocument with extracted content.

    Raises:
        ValueError: If file type is not supported.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return extract_pdf(path)
    elif suffix == ".pptx":
        return extract_pptx(path)
    elif suffix in (".txt", ".md", ".rst"):
        return extract_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
