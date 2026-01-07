"""RAG retriever for astrophotography knowledge."""

from dataclasses import dataclass
from pathlib import Path

from astro_assistant.ingestion.chunker import chunk_document
from astro_assistant.ingestion.pdf_extractor import extract_document
from astro_assistant.rag.vectorstore import AstroVectorStore, get_default_store


@dataclass
class RetrievalResult:
    """Result from a retrieval query."""

    text: str
    source: str
    page: int | None
    relevance: float


class AstroRetriever:
    """Retriever for astrophotography knowledge base."""

    def __init__(self, store: AstroVectorStore | None = None):
        """Initialize the retriever.

        Args:
            store: Vector store to use. If None, uses default.
        """
        self.store = store or get_default_store()

    def ingest_document(
        self,
        path: Path | str,
        chunk_size: int = 1000,
        use_sections: bool = True,
    ) -> int:
        """Ingest a document into the knowledge base.

        Args:
            path: Path to the document.
            chunk_size: Target chunk size.
            use_sections: Whether to use section-aware chunking.

        Returns:
            Number of chunks added.
        """
        path = Path(path)

        # Extract content
        doc = extract_document(path)

        # Chunk the document
        chunks = chunk_document(
            doc,
            chunk_size=chunk_size,
            use_sections=use_sections,
        )

        # Add to store
        return self.store.add_chunks(chunks)

    def ingest_directory(
        self,
        directory: Path | str,
        extensions: list[str] | None = None,
        recursive: bool = True,
    ) -> dict[str, int]:
        """Ingest all documents from a directory.

        Args:
            directory: Directory to scan.
            extensions: File extensions to include. Default: pdf, pptx, md, txt
            recursive: Whether to scan subdirectories.

        Returns:
            Dict mapping file paths to chunks added.
        """
        directory = Path(directory)
        extensions = extensions or [".pdf", ".pptx", ".md", ".txt"]

        results = {}
        pattern = "**/*" if recursive else "*"

        for ext in extensions:
            for path in directory.glob(f"{pattern}{ext}"):
                try:
                    count = self.ingest_document(path)
                    results[str(path)] = count
                except Exception as e:
                    results[str(path)] = f"Error: {e}"

        return results

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        min_relevance: float = 0.0,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks for a query.

        Args:
            query: Search query.
            n_results: Maximum results to return.
            min_relevance: Minimum relevance score (0-1).

        Returns:
            List of RetrievalResult objects.
        """
        results = self.store.query(query, n_results=n_results)

        retrieved = []
        for r in results:
            # ChromaDB returns distance, lower is better
            # Convert to relevance score (higher is better)
            distance = r.get("distance", 0) or 0
            relevance = 1.0 / (1.0 + distance)

            if relevance >= min_relevance:
                retrieved.append(
                    RetrievalResult(
                        text=r["text"],
                        source=r["metadata"].get("source_title", "Unknown"),
                        page=int(r["metadata"].get("page_number", 0)) or None,
                        relevance=relevance,
                    )
                )

        return retrieved

    def get_context(
        self,
        query: str,
        n_results: int = 3,
        max_tokens: int = 2000,
    ) -> str:
        """Get formatted context for a query.

        Args:
            query: Search query.
            n_results: Number of chunks to retrieve.
            max_tokens: Approximate max tokens (characters / 4).

        Returns:
            Formatted context string for prompt injection.
        """
        results = self.retrieve(query, n_results=n_results)

        if not results:
            return ""

        context_parts = []
        total_chars = 0
        max_chars = max_tokens * 4  # Rough estimate

        for r in results:
            if total_chars + len(r.text) > max_chars:
                break

            source_info = r.source
            if r.page:
                source_info += f" (p. {r.page})"

            context_parts.append(f"[From {source_info}]\n{r.text}")
            total_chars += len(r.text)

        return "\n\n---\n\n".join(context_parts)

    def remove_document(self, path: Path | str) -> int:
        """Remove a document from the knowledge base.

        Args:
            path: Path to the document.

        Returns:
            Number of chunks removed.
        """
        return self.store.delete_by_source(path)

    def list_documents(self) -> list[str]:
        """List all documents in the knowledge base."""
        return self.store.list_sources()

    def stats(self) -> dict:
        """Get statistics about the knowledge base."""
        sources = self.list_documents()
        return {
            "total_chunks": self.store.count(),
            "total_documents": len(sources),
            "documents": sources,
        }


# Convenience functions
def ingest(path: Path | str) -> int:
    """Ingest a document into the default knowledge base."""
    retriever = AstroRetriever()
    return retriever.ingest_document(path)


def search(query: str, n_results: int = 5) -> list[RetrievalResult]:
    """Search the default knowledge base."""
    retriever = AstroRetriever()
    return retriever.retrieve(query, n_results=n_results)


def get_context(query: str, n_results: int = 3) -> str:
    """Get context from the default knowledge base."""
    retriever = AstroRetriever()
    return retriever.get_context(query, n_results=n_results)
