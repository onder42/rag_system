from dataclasses import dataclass
from typing import Optional


@dataclass
class Document:
    """A dataclass representing a document for RAG system."""
    
    path: str
    content: str
    metadata: dict = None
    pages : dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
