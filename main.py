from langchain_ollama import OllamaEmbeddings
from src.domain.rag.chunk import chunk_document
from src.domain.rag.document import Document
from src.domain.rag.parser import PDFTextParser
from src.infrastructure.vector_store import SQLiteVectorStore

if __name__ == "__main__":

    pdf_path = "/home/chris/Desktop/agent_workspace/2604.25166v2.pdf"

    # 1. Parse and Chunk
    parser = PDFTextParser()
    data = parser.parse_pdf(pdf_path=pdf_path)
    document = Document(
        path=data.path,
        content=data.content,
        metadata=data.metadata,
        pages=data.pages,
    )
    chunks = chunk_document(document=document)
    print(f"Total Chunks: {len(chunks)}")
    
    # 2. Embed and Store
    embeddings = OllamaEmbeddings(model="all-minilm")
    store = SQLiteVectorStore(db_path="data/rag.db", embeddings=embeddings)
    store.add_chunks(chunks)

    # 3. Query
    results = store.similarity_search("What is the main topic of this paper?", k=3)
    for res in results:
        print(f"\n{res}")
