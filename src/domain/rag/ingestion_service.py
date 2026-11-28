# src/domain/rag/ingestion_service.py
from src.domain.rag.document import Document
from src.domain.rag.chunk import chunk_document


class IngestionService:
    def __init__(self, parser, vector_store):
        self.parser = parser
        self.vector_store = vector_store

    def ingest_pdf(self, pdf_path: str) -> int:
        data = self.parser.parse_pdf(pdf_path=pdf_path)
        document = Document(
            path=data.path,
            content=data.content,
            metadata=data.metadata,
            pages=data.pages,
        )
        chunks = chunk_document(document=document)
        self.vector_store.add_chunks(chunks)
        return len(chunks)
