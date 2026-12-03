from dataclasses import dataclass, field
from typing import List
from src.domain.rag.document import Document


@dataclass
class Chunk:
    """A dataclass representing a chunk of text for RAG system."""
    content: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def chunk_document(
    document: Document,
    max_chunk_size: int = 1200,
    min_chunk_size: int = 1000,
    overlap: int = 0,
) -> List[Chunk]:
    """
    Split a document into chunks based on content size with proper overlap
    and trailing-text preservation.
    """
    if not document.content:
        return []

    if overlap >= max_chunk_size:
        raise ValueError("overlap must be strictly less than max_chunk_size")

    total_chars = len(document.content)
    step_size = max_chunk_size - overlap
    chunks: List[Chunk] = []
    current_start = 0

    while current_start < total_chars:
        end_pos = min(current_start + max_chunk_size, total_chars)
        chunk_content = document.content[current_start:end_pos]

        # If this is a short trailing piece and we already have a previous chunk,
        # merge it into the last chunk instead of dropping it.
        if len(chunk_content) < min_chunk_size and chunks:
            prev_chunk = chunks[-1]
            merged_content = prev_chunk.content + document.content[
                (current_start + overlap) if overlap > 0 else current_start : end_pos
            ]
            prev_chunk.content = merged_content
            prev_chunk.metadata["content_length"] = len(merged_content)
            break

        chunk_metadata = {
            "source": document.path,
            "content_length": len(chunk_content),
        }
        if overlap > 0:
            chunk_metadata["overlap"] = overlap

        chunks.append(Chunk(content=chunk_content, metadata=chunk_metadata))

        if end_pos == total_chars:
            break

        current_start += step_size

    return chunks
