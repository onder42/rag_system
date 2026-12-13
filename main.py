import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from src.domain.research.research_engine import ResearchEngine
from src.domain.research.research_service import ResearchService
from src.infrastructure.file_handler import FileHandler
from src.domain.rag.parser import PDFTextParser
from src.infrastructure.vector_store import SQLiteVectorStore
from src.domain.rag.ingestion_service import IngestionService
from src.domain.rag.retrieval_service import RetrievalService
from src.infrastructure.memory_store import MemoryVectorStore
from src.domain.memory.memory_service import MemoryService
from src.domain.memory.chat_service import ChatService

def build_app():
    load_dotenv()
    db_path = "data/rag.db"

    # 1. Models (single shared embedding model)
    llm = ChatOllama(model="qwen2.5:3b")
    embeddings = OllamaEmbeddings(model="all-minilm")

    # 2. Infrastructure (Pure Persistence)
    pdf_parser = PDFTextParser()
    rag_store = SQLiteVectorStore(db_path=db_path)
    memory_store = MemoryVectorStore(db_path=db_path)
    file_handler = FileHandler()

    research_engine = ResearchEngine()

    # 3. Domain Services
    ingestion_service = IngestionService(
        parser=pdf_parser,
        vector_store=rag_store,
        embeddings=embeddings,
        file_handler=file_handler,
    )
    retrieval_service = RetrievalService(
        vector_store=rag_store,
        embeddings=embeddings,
    )
    memory_service = MemoryService(
        memory_store=memory_store,
        embeddings=embeddings,
    )
    chat_service = ChatService(
        llm=llm,
        memory_service=memory_service,
        tools={"retrieval": retrieval_service},
    )
    research_service = ResearchService(
        engine=research_engine, 
        file_handler=file_handler, 
        base_dir="data/research"
    )

    return {
        "ingestion": ingestion_service,
        "retrieval": retrieval_service,
        "memory": memory_service,
        "chat": chat_service,
        "research": research_service,
    }


if __name__ == "__main__":
    services = build_app()

    '''
    pdf_paths = ["/home/chris/Desktop/agent_workspace/2604.25166v2.pdf", 
                 "/home/chris/Desktop/agent_workspace/Beginner's step-by-step guide to using Git.txt"]
    
    for pdf_path in pdf_paths:
        # 1. Ingest (skips automatically on repeat runs unless force=True)
        count = services["ingestion"].ingest_pdf(pdf_path)
        print(f"Ingested {count} new chunks.")

    # 2. Standard Cosine Similarity Search
    sim_docs = services["retrieval"].search("How do I clone a git repo?", k=3)
    print(f"Similarity retrieved {len(sim_docs)} chunks.")
    for sim in sim_docs:
        print(f"\n{sim}")

    # 3. MMR Search (diverse chunks)
    mmr_docs = services["retrieval"].mmr_search(
        "What is the main topic of this paper?", k=3, lambda_mult=0.5
    )
    print(f"MMR retrieved {len(mmr_docs)} chunks.")
    for doc in mmr_docs:
        print(f"\n{doc}")

    
    result = services["chat"].send_message(
        "Hello! What is Domain-Driven Design?",
        thread_id="chris_session_01",
    )
    print("\nAI Response:", result["response"].content)
    '''

    # 2. Test Research Service
    search_term = "SQL"
    youtube_search = services["research"].search_youtube(search_term)
    web_search = services["research"].search_web(search_term)
    youtube_search = services["research"].search_wikipedia(search_term)
    print("Searches saved:")
    