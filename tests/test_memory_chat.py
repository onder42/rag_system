import pytest
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
from src.domain.memory.chat_service import ChatService
from src.domain.memory.memory_service import MemoryService
from src.infrastructure.memory_store import MemoryVectorStore

class DummyEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [0.5, 0.5, 0.5]
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5] for _ in texts]

def test_memory_chat_service(tmp_path):
    db_path = str(tmp_path / "test_memory.db")
    memory_store = MemoryVectorStore(db_path=db_path)
    embeddings = DummyEmbeddings()
    memory_service = MemoryService(memory_store=memory_store, embeddings=embeddings)

    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="Hello! I remember you.")

    chat_service = ChatService(
        llm=llm,
        memory_service=memory_service,
    )

    thread_a = "session_alpha"
    thread_b = "session_beta"

    # Send message in thread_a
    result_a1 = chat_service.send_message("My name is Alice.", thread_id=thread_a)
    assert "response" in result_a1
    assert result_a1["response"].content == "Hello! I remember you."

    # Send follow-up in thread_a
    result_a2 = chat_service.send_message("What is my name?", thread_id=thread_a)
    # Retrieved context should contain Alice
    assert "Alice" in result_a2.get("retrieved_context", "")

    # Send message in thread_b (isolated session)
    result_b = chat_service.send_message("What is my name?", thread_id=thread_b)
    # Thread B should not have Alice in retrieved context
    assert "Alice" not in result_b.get("retrieved_context", "")
