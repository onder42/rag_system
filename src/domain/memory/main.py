from typing import TypedDict, List, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.domain.memory_v2.memory import MemoryVectorStore
from langchain_core.runnables import RunnableConfig

# Define your centralized graph state
class AgentState(TypedDict):
    user_input: str
    retrieved_context: str
    messages: List[BaseMessage]
    response: BaseMessage

# Central shared resource configurations
DB_PATH = "/home/chris/Desktop/rag_system/data/rag.db"
llm = ChatOllama(model="qwen2.5:3b")
embeddings = OllamaEmbeddings(model="mxbai-embed-large:335m")
memory_store = MemoryVectorStore(db_path=DB_PATH, embeddings=embeddings)


def retrieve_memory_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Node 1: Pulls the thread_id using properly typed LangGraph config handling.
    """
    # Now config is safely accessible
    thread_id = config.get("configurable", {}).get("thread_id", "default_session")
    user_query = state["user_input"]
    
    # 1. Persist the inbound conversation event
    memory_store.add(session_id=thread_id, role="human", content=user_query)
    
    # 2. Query your programmatic similarity filter (> 0.75 threshold)
    memories = memory_store.similarity_search(
        session_id=thread_id, 
        query=user_query, 
        k=5, 
        score_threshold=0.35
    )
    
    # 3. Format and update context parameters
    context_str = "\n".join([f"[{m.role}] {m.content}" for m in memories])
    
    return {
        "retrieved_context": context_str
    }

def call_llm_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Node 2: Invokes the LLM using the retrieved pruned context.
    """
    thread_id = config.get("configurable", {}).get("thread_id", "default_session")
    context = state.get("retrieved_context", "")
    user_query = state["user_input"]
    
    system_prompt = "You are a helpful assistant."
    if context:
        system_prompt += f"\n\nHighly Relevant Historical Context:\n{context}\nUse if applicable."
        
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query)
    ]
    
    response = llm.invoke(messages)
    
    # 4. Record output down into your optimized vector database
    memory_store.add(session_id=thread_id, role="ai", content=response.content)
    
    return {
        "response": response,
        "messages": messages + [response]
    }


# Build the operational sequence
workflow = StateGraph(AgentState)

# Register defined execution blocks
workflow.add_node("retrieve_memory", retrieve_memory_node)
workflow.add_node("call_llm", call_llm_node)

# Map predictable deterministic pathways
workflow.add_edge(START, "retrieve_memory")
workflow.add_edge("retrieve_memory", "call_llm")
workflow.add_edge("call_llm", END)

# Compile runnable workflow application
app = workflow.compile()

# Example execution driver (Simulating your interactive terminal script)
if __name__ == "__main__":
    print("\nLangGraph Custom Vector Memory Assistant Active.")
    # Thread mapping separates session namespaces seamlessly
    runtime_config = {"configurable": {"thread_id": "chris_session_01"}}
    
    while True:
        user_in = input("\nHuman: ").strip()
        if user_in.lower() == 'exit':
            break
            
        # Stream the graph updates
        inputs = {"user_input": user_in}
        final_state = app.invoke(inputs, config=runtime_config)
        
        # Output results
        ai_response = final_state["response"]
        print("\nAI:")
        print(ai_response.content)
        
        # Capture metadata parameters out of the target token payload
        if hasattr(ai_response, 'usage_metadata') and ai_response.usage_metadata:
            usage = ai_response.usage_metadata
            print("\n--- Token Usage ---")
            print(f"Prompt: {usage.get('input_tokens', 0)}")
            print(f"Completion: {usage.get('output_tokens', 0)}")
            print(f"Total: {usage.get('total_tokens', 0)}")
