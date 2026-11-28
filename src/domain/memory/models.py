from dataclasses import dataclass
from typing import TypedDict, List
from langchain_core.messages import BaseMessage


@dataclass
class MemoryRecord:
    role: str
    content: str
    score: float = 0.0


class AgentState(TypedDict):
    user_input: str
    retrieved_context: str
    messages: List[BaseMessage]
    response: BaseMessage
