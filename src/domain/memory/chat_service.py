from typing import Dict, Any
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from src.domain.memory.models import AgentState
from src.domain.memory.memory_service import MemoryService


class ChatService:
    def __init__(self, llm, memory_service: MemoryService, tools: Dict[str, Any] = None):
        self.llm = llm
        self.memory_service = memory_service
        self.tools = tools or {}
        self.app = self._build_graph()

    def _retrieve_memory_node(self, state: AgentState, config: RunnableConfig) -> dict:
        thread_id = config.get("configurable", {}).get("thread_id", "default_session")
        user_query = state["user_input"]

        # Retrieve historical context BEFORE recording the current message
        # so the query doesn't match itself with a ~1.0 similarity score.
        context_str = self.memory_service.retrieve_context(
            session_id=thread_id, query=user_query, k=5, score_threshold=0.35
        )
        self.memory_service.record(session_id=thread_id, role="human", content=user_query)

        return {"retrieved_context": context_str}

    def _call_llm_node(self, state: AgentState, config: RunnableConfig) -> dict:
        thread_id = config.get("configurable", {}).get("thread_id", "default_session")
        context = state.get("retrieved_context", "")
        user_query = state["user_input"]

        system_prompt = "You are a helpful assistant."
        if context:
            system_prompt += (
                f"\n\nHighly Relevant Historical Context:\n{context}\nUse if applicable."
            )

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_query)]
        response = self.llm.invoke(messages)

        self.memory_service.record(session_id=thread_id, role="ai", content=response.content)
        return {"response": response, "messages": messages + [response]}

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("retrieve_memory", self._retrieve_memory_node)
        workflow.add_node("call_llm", self._call_llm_node)

        workflow.add_edge(START, "retrieve_memory")
        workflow.add_edge("retrieve_memory", "call_llm")
        workflow.add_edge("call_llm", END)
        return workflow.compile()

    def send_message(self, user_input: str, thread_id: str = "chris_session_01") -> dict:
        return self.app.invoke(
            {"user_input": user_input},
            config={"configurable": {"thread_id": thread_id}},
        )
        
    def call_llm(self, query):
        return self.llm.invoke(query)
        
        
