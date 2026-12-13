import pytest
from src.domain.rag.retrieval_service import RetrievalService
from src.infrastructure.vector_store import SQLiteVectorStore
from src.domain.rag.chunk import Chunk

class DummyEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

def test_retrieval_service(tmp_path):
    db_path = str(tmp_path / "test_retrieval.db")
    vector_store = SQLiteVectorStore(db_path=db_path)
    embeddings = DummyEmbeddings()

    target_sources = [
        "/path/to/doc1.pdf",
        "/path/to/guide.txt",
        "/path/to/metrics.md",
    ]

    # Populate vector store with chunks across multiple sources
    for src in target_sources:
        chunks = [
            Chunk(content=f"Overview summary and details for {src}", metadata={"source": src}),
            Chunk(content=f"Advanced metrics and git commit info for {src}", metadata={"source": src}),
        ]
        vectors = embeddings.embed_documents([c.content for c in chunks])
        vector_store.add_chunks(chunks, vectors)

    retrieval = RetrievalService(vector_store=vector_store, embeddings=embeddings)

    # 1. Unfiltered search (source=None)
    unfiltered = retrieval.search(query="git commit metrics model", k=5, source=None)
    assert len(unfiltered) > 0
    for hit in unfiltered:
        assert "score" in hit
        assert "metadata" in hit

    # 2. Filtered search() and mmr_search() for each ingested source
    for src in target_sources:
        hits = retrieval.search(query="overview summary", k=3, source=src)
        assert len(hits) > 0, f"Expected results for source={src!r}, got 0!"
        for hit in hits:
            actual_src = hit["metadata"].get("source")
            assert actual_src == src, f"Leak! Expected {src!r}, got {actual_src!r}"

        mmr_hits = retrieval.mmr_search(query="overview summary", k=2, source=src)
        assert len(mmr_hits) > 0, f"Expected MMR results for source={src!r}, got 0!"
        for hit in mmr_hits:
            actual_src = hit["metadata"].get("source")
            assert actual_src == src, f"MMR Leak! Expected {src!r}, got {actual_src!r}"

    # 3. Non-existent source returning []
    empty_hits = retrieval.search(query="anything", k=3, source="does_not_exist.txt")
    assert empty_hits == [], f"Expected [], got {empty_hits}"


def test_retrieval_k_zero_or_empty_query(tmp_path):
    db_path = str(tmp_path / "test_retrieval_edge.db")
    vector_store = SQLiteVectorStore(db_path=db_path)
    embeddings = DummyEmbeddings()

    chunks = [
        Chunk(content="Some test content", metadata={"source": "test.txt"}),
    ]
    vectors = embeddings.embed_documents([c.content for c in chunks])
    vector_store.add_chunks(chunks, vectors)

    retrieval = RetrievalService(vector_store=vector_store, embeddings=embeddings)

    # Verify query="" and k=3 behaves cleanly without crashing
    results = retrieval.search(query="", k=3)
    assert isinstance(results, list)

    # Also verify k=0 behaves cleanly
    results_k0 = retrieval.search(query="test", k=0)
    assert results_k0 == []

