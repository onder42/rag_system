import struct
from typing import List
import numpy as np


def vector_to_blob(vector: List[float]) -> bytes:
    """Packs a list of floats into a binary float32 BLOB."""
    return struct.pack(f"{len(vector)}f", *vector)


def blob_to_vector(blob: bytes) -> np.ndarray:
    """Unpacks a binary BLOB into a 1D NumPy float32 array."""
    dims = len(blob) // 4
    return np.array(struct.unpack(f"{dims}f", blob), dtype=np.float32)


def cosine_similarities(vectors: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    """Computes vectorized cosine similarity between a 2D matrix and a 1D query vector."""
    sims = np.dot(vectors, query_vector)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector) + 1e-9
    return sims / norms
