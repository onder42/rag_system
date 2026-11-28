from dataclasses import dataclass, field
from typing import List, Optional
from src.domain.rag.document import Document

@dataclass
class Chunk:
    """A dataclass representing a chunk of text for RAG system."""
    
    content: str
    metadata: dict = field(default_factory=dict)
  
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def chunk_document(document: Document, max_chunk_size: int = 1200, 
                   min_chunk_size: int = 1000, overlap: int = 0) -> List[Chunk]:
    """
    Split a document into chunks based on content size.
    
    Args:
        document: The Document object to chunk
        max_chunk_size: Maximum number of characters per chunk
        min_chunk_size: Minimum number of characters per chunk
        overlap: Number of characters to overlap between consecutive chunks
    
    Returns:
        List of Chunk objects
    """
    if not document.content or len(document.content) == 0:
        return []
    
    # Calculate total character count
    total_chars = len(document.content)
    
    # Calculate number of chunks needed
    num_chunks = max(1, int(total_chars / max_chunk_size))
    
    # Adjust for overlap if specified
    if overlap > 0:
        effective_max_size = max_chunk_size - overlap
        num_chunks = max(1, int((total_chars + overlap) / effective_max_size))
    
    chunks = []
    current_start = 0
    
    while current_start < total_chars:
        # Calculate end position for this chunk
        if overlap > 0:
            end_pos = min(current_start + max_chunk_size - overlap, total_chars)
        else:
            end_pos = min(current_start + max_chunk_size, total_chars)
        
        chunk_content = document.content[current_start:end_pos]
        
        # Validate chunk size
        if len(chunk_content) < min_chunk_size or len(chunk_content) > max_chunk_size:
            current_start += 1
            continue
        
        # Create chunk with metadata
        chunk_metadata = {
            "source": document.path,
            "content_length": len(chunk_content)
        }
        
        if overlap > 0:
            chunk_metadata["overlap"] = overlap
        
        chunks.append(Chunk(content=chunk_content, metadata=chunk_metadata))
        
        current_start = end_pos
    
    return chunks
