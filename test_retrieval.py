import sqlite3
from main import build_app


def inspect_stored_sources(db_path: str = "data/rag.db") -> list[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT source FROM chunks").fetchall()
    return [r[0] for r in rows]


def main():
    services = build_app()
    retrieval = services["retrieval"]

    # 1. Verify exact source strings stored in SQLite
    stored_sources = inspect_stored_sources("data/rag.db")
    print("=== Stored Sources in data/rag.db ===")
    for s in stored_sources:
        print(f" - {s}")

    target_sources = [
        "/home/chris/Desktop/agent_workspace/2604.25166v2.pdf",
        "/home/chris/Desktop/agent_workspace/Beginner's step-by-step guide to using Git.txt",
        "/home/chris/Desktop/agent_workspace/Regression evaluation metrics.md",
    ]


    # 2. Test unfiltered search (source=None)
    print("\n=== Unfiltered Search (source=None) ===")
    unfiltered = retrieval.search(query="git commit metrics model", k=5, source=None)
    for hit in unfiltered:
        print(f"[{hit['score']:.3f}] source={hit['metadata'].get('source')}")

    # 3. Test filtered search() and mmr_search() for each ingested source
    for src in target_sources:
        print(f"\n=== Filtered Search (source={src!r}) ===")
        hits = retrieval.search(query="overview summary", k=3, source=src)
        assert len(hits) > 0, f"Expected results for source={src!r}, got 0!"
        for hit in hits:
            actual_src = hit["metadata"].get("source")
            assert actual_src == src, f"Leak! Expected {src!r}, got {actual_src!r}"
            print(f"  [search] [{hit['score']:.3f}] {hit['content'][:70].strip()}...")

        mmr_hits = retrieval.mmr_search(query="overview summary", k=2, source=src)
        assert len(mmr_hits) > 0, f"Expected MMR results for source={src!r}, got 0!"
        for hit in mmr_hits:
            actual_src = hit["metadata"].get("source")
            assert actual_src == src, f"MMR Leak! Expected {src!r}, got {actual_src!r}"
            print(f"  [mmr]    [{hit['score']:.3f}] {hit['content'][:70].strip()}...")

    # 4. Test non-existent source returns empty list cleanly
    empty_hits = retrieval.search(query="anything", k=3, source="does_not_exist.txt")
    assert empty_hits == [], f"Expected [], got {empty_hits}"
    print("\nAll source-filtering assertions passed!")


if __name__ == "__main__":
    main()

