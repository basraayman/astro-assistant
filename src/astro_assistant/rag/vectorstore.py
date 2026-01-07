"""ChromaDB vector store for RAG."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from astro_assistant.ingestion.chunker import Chunk


class AstroVectorStore:
    """Vector store for astrophotography knowledge base."""

    def __init__(
        self,
        persist_directory: Path | str | None = None,
        collection_name: str = "astro_knowledge",
    ):
        """Initialize the vector store.

        Args:
            persist_directory: Directory to persist the database.
                If None, uses in-memory storage.
            collection_name: Name of the ChromaDB collection.
        """
        if persist_directory:
            persist_directory = Path(persist_directory)
            persist_directory.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
        else:
            self.client = chromadb.Client(
                settings=Settings(anonymized_telemetry=False),
            )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Astrophotography processing knowledge"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            ids.append(chunk.id)
            documents.append(chunk.text)

            meta = {
                "source_path": str(chunk.source_path),
                "source_title": chunk.source_title or "",
                "page_number": chunk.page_number or 0,
                "chunk_index": chunk.chunk_index,
            }
            # Add any custom metadata
            meta.update({k: str(v) for k, v in chunk.metadata.items()})
            metadatas.append(meta)

        # Add to collection (ChromaDB handles embedding)
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        return len(chunks)

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        """Query the vector store for relevant chunks.

        Args:
            query_text: Text to search for.
            n_results: Number of results to return.
            where: Optional filter conditions.

        Returns:
            List of result dicts with 'text', 'metadata', and 'distance'.
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
        )

        # Format results
        formatted = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                formatted.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None,
                    "id": results["ids"][0][i] if results["ids"] else None,
                })

        return formatted

    def delete_by_source(self, source_path: str | Path) -> int:
        """Delete all chunks from a specific source.

        Args:
            source_path: Path of the source document.

        Returns:
            Number of chunks deleted.
        """
        source_str = str(source_path)

        # Get IDs to delete
        results = self.collection.get(
            where={"source_path": source_str},
        )

        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            return len(results["ids"])

        return 0

    def count(self) -> int:
        """Get total number of chunks in the store."""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """List all unique source paths in the store."""
        # Get all metadata
        results = self.collection.get()

        sources = set()
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if "source_path" in meta:
                    sources.add(meta["source_path"])

        return sorted(sources)


def get_default_store() -> AstroVectorStore:
    """Get the default vector store instance.

    Uses the data/vectordb directory for persistence.
    """
    # Find project root by looking for pyproject.toml
    current = Path.cwd()
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            break
        current = current.parent

    persist_dir = current / "data" / "vectordb"
    return AstroVectorStore(persist_directory=persist_dir)
