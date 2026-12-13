import pytest
from unittest.mock import MagicMock
from src.domain.rag.ingestion_service import IngestionService
from src.infrastructure.vector_store import SQLiteVectorStore
from src.domain.rag.parser import PDFTextParser, DocumentParserResult
from src.infrastructure.file_handler import FileHandler

class DummyEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

def test_ingestion_service(tmp_path):
    db_path = str(tmp_path / "test_rag.db")
    vector_store = SQLiteVectorStore(db_path=db_path)
    embeddings = DummyEmbeddings()
    parser = PDFTextParser()
    file_handler = FileHandler()

    sample_pdf = tmp_path / "test_sample.pdf"
    sample_pdf.write_text("dummy pdf content")

    # Mock parser.parse_pdf to return a sample DocumentParserResult without relying on real PDFs or external files
    parser.parse_pdf = MagicMock(return_value=DocumentParserResult(
        path=str(sample_pdf),
        content="This is a test document content for ingestion service testing. " * 50,
        metadata={"source_file": str(sample_pdf), "page_count": 1},
        pages=[{"page_number": 1, "text": "This is a test document content for ingestion service testing. " * 50, "metadata": {"source_file": str(sample_pdf)}}]
    ))

    ingestion = IngestionService(
        parser=parser,
        vector_store=vector_store,
        embeddings=embeddings,
        file_handler=file_handler,
    )

    count = ingestion.ingest_file(str(sample_pdf), force=True)
    assert count > 0, "Expected ingestion count > 0"

    # Verify chunks stored in DB
    chunks = vector_store.get_all_chunks()
    assert len(chunks) == count
    assert chunks[0]["source"] == str(sample_pdf)
