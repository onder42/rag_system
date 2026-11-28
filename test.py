import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.infrastructure.file_handler import FileHandler
from src.infrastructure.vector_store import SQLiteVectorStore
from src.infrastructure.memory_store import MemoryVectorStore
from src.infrastructure.pdf_parser import PDFTextParser
from src.infrastructure.research_engine import ResearchEngine

from src.domain.rag.ingestion_service import IngestionService
from src.domain.rag.retrieval_service import RetrievalService
from src.domain.memory.memory_service import MemoryService
from src.domain.memory.chat_service import ChatService
from src.domain.research.research_service import ResearchService


def build_app():
    load_dotenv()
    db_path = "data/rag.db"

    # 1. Models
    llm = ChatOllama(model="qwen2.5:3b")
    rag_embeddings = OllamaEmbeddings(model="all-minilm")
    memory_embeddings = OllamaEmbeddings(model="mxbai-embed-large:335m")

    # 2. Infrastructure (Persistence & Clients)
    file_handler = FileHandler()
    pdf_parser = PDFTextParser()
    rag_store = SQLiteVectorStore(db_path=db_path, embeddings=rag_embeddings)
    memory_store = MemoryVectorStore(db_path=db_path, embeddings=memory_embeddings)
    research_engine = ResearchEngine(
        serp_api_key=os.getenv("SERPAPI_API_KEY"),
        youtube_api_key=os.getenv("YOUTUBE_API_KEY"),
    )

    # 3. Domain Services
    ingestion_service = IngestionService(parser=pdf_parser, vector_store=rag_store)
    retrieval_service = RetrievalService(vector_store=rag_store)
    memory_service = MemoryService(memory_store=memory_store)
    research_service = ResearchService(
        engine=research_engine, file_handler=file_handler, base_dir="data/research"
    )
    chat_service = ChatService(
        llm=llm,
        memory_service=memory_service,
        tools={"retrieval": retrieval_service, "research": research_service},
    )

    return {
        "ingestion": ingestion_service,
        "retrieval": retrieval_service,
        "memory": memory_service,
        "research": research_service,
        "chat": chat_service,
    }


if __name__ == "__main__":
    services = build_app()
    # Cleanly call any service from here without touching internal setup
