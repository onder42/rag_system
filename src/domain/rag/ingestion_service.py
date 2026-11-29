import os
import json
from src.domain.rag.document import Document
from src.domain.rag.chunk import chunk_document
from logs.logger import app_logger, error_logger


class IngestionService:
    def __init__(self, parser, vector_store, embeddings):
        self.parser = parser
        self.vector_store = vector_store
        self.embeddings = embeddings

    def ingest_pdf(self, pdf_path: str, force: bool = False) -> int:
        normalized_path = os.path.abspath(pdf_path)

        try:
            # 1. Fast indexed check against SQLite
            if not force and self.vector_store.source_exists(normalized_path):
                app_logger.info(f"Document already present in store: {normalized_path}")
                return 0

            # 2. Parse & Chunk
            data = self.parser.parse_pdf(pdf_path=normalized_path)
            document = Document(
                path=data.path,
                content=data.content,
                metadata=data.metadata,
                pages=data.pages,
            )
            chunks = chunk_document(document=document)
            if not chunks:
                app_logger.info(f"No chunks extracted from: {normalized_path}")
                return 0

            # 3. Embed & Persist
            vectors = [self.embeddings.embed_query(chunk.content) for chunk in chunks]
            self.vector_store.add_chunks(chunks=chunks, vectors=vectors)

            # 4. Log structured dict entry to data/app.log
            log_entry = {
                "event": "document_ingested",
                "file_name": normalized_path,
                "chunks": len(chunks),
            }
            app_logger.info(json.dumps(log_entry))
            return len(chunks)

        except Exception as e:
            error_logger.error(f"Failed to ingest '{normalized_path}': {e}", exc_info=True)
            return 0