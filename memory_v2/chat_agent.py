from langchain_core.messages import HumanMessage, SystemMessage

class ChatAgent:
    def __init__(self, llm, memory):
        self.llm = llm
        self.memory = memory

    def chat(self, session_id: str, user_input: str):
        # 1. Commit incoming human context immediately to disk
        self.memory.add(session_id, "human", user_input)
        
        # 2. Extract context via score-pruned top-k search (> 0.75)
        memories = self.memory.similarity_search(session_id, user_input, k=3, score_threshold=0.45)
        
        # 3. Streamline context compilation
        context = "\n".join([f"[{m.role}] {m.content}" for m in memories])
        
        system_prompt = "You are a helpful assistant."
        if context:
            system_prompt += f"\n\nHighly Relevant Past Conversation Context:\n{context}\nUse if applicable."

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_input)
        ]
        
        response = self.llm.invoke(messages)
        
        # 4. Record agent output into persistent tracking
        self.memory.add(session_id, "ai", response.content)
        return response, memories
