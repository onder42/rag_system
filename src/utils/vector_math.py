import struct
from typing import List
import numpy as np


def vector_to_blob(vector: List[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def blob_to_vector(blob: bytes) -> np.ndarray:
    dims = len(blob) // 4
    return np.array(struct.unpack(f"{dims}f", blob), dtype=np.float32)


def cosine_similarities(vectors: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    sims = np.dot(vectors, query_vector)
    return sims / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector) + 1e-9)
