import os
import json
from src.domain.rag.document import Document
from src.domain.rag.chunk import chunk_document
from logs.logger import app_logger, error_logger


class IngestionService:
    def __init__(self, parser, vector_store, embeddings, file_handler=None):
        self.parser = parser
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.file_handler = file_handler

    def ingest_pdf(self, pdf_path: str, force: bool = False) -> int:
        """Backward-compatible wrapper for ingest_file targeting PDFs."""
        return self.ingest_file(pdf_path, force=force)

    def ingest_file(self, file_path: str, force: bool = False) -> int:
        """
        Ingests a document file (.pdf, .txt, .md) into the vector store.
        """
        normalized_path = os.path.abspath(file_path)

        try:
            # 1. Fast indexed check against SQLite
            if not force and self.vector_store.source_exists(normalized_path):
                app_logger.info(f"Document already present in store: {normalized_path}")
                return 0

            if not os.path.exists(normalized_path):
                raise FileNotFoundError(f"File not found: {normalized_path}")

            ext = os.path.splitext(normalized_path)[1].lower()

            # 2. Parse & Construct Document based on file type
            if ext == ".pdf":
                data = self.parser.parse_pdf(pdf_path=normalized_path)
                document = Document(
                    path=data.path,
                    content=data.content,
                    metadata=data.metadata,
                    pages=data.pages,
                )
            elif ext in (".txt", ".md"):
                if not self.file_handler:
                    raise ValueError(f"FileHandler is required to ingest {ext} files.")
                raw_content = self.file_handler.read_text(normalized_path)
                metadata = {
                    "source_file": os.path.basename(normalized_path),
                    "file_size_bytes": os.path.getsize(normalized_path),
                    "file_type": ext,
                    "title": os.path.basename(normalized_path),
                }
                document = Document(
                    path=normalized_path,
                    content=raw_content,
                    metadata=metadata,
                    pages=[],
                )
            else:
                raise ValueError(f"Unsupported file type '{ext}'. Supported types are: .pdf, .txt, .md")

            # 3. Chunk Document
            chunks = chunk_document(document=document)
            if not chunks:
                app_logger.info(f"No chunks extracted from: {normalized_path}")
                return 0

            # 4. Embed & Persist
            vectors = [self.embeddings.embed_query(chunk.content) for chunk in chunks]
            self.vector_store.add_chunks(chunks=chunks, vectors=vectors)

            # 5. Log structured dict entry to app.log
            log_entry = {
                "event": "document_ingested",
                "file_name": normalized_path,
                "file_type": ext,
                "chunks": len(chunks),
            }
            app_logger.info(json.dumps(log_entry))
            return len(chunks)

        except Exception as e:
            error_logger.error(f"Failed to ingest '{normalized_path}': {e}", exc_info=True)
            raise e
