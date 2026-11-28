from dataclasses import dataclass


@dataclass
class MemoryRecord:
    role: str
    content: str
    score: float = 0.0