import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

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




    return {
        "ingestion": ingestion_service,
        "retrieval": retrieval_service,
        "memory": memory_service,
        "chat": chat_service,
    }


if __name__ == "__main__":
    services = build_app()
