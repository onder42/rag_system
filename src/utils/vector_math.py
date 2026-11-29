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


def maximal_marginal_relevance(
    vectors: np.ndarray,
    query_vector: np.ndarray,
    k: int = 3,
    lambda_mult: float = 0.5,
) -> List[int]:
    """
    Selects top-k indices balancing query relevance and inter-document diversity.
    Returns a list of selected row indices in selection order.
    """
    if len(vectors) == 0 or k <= 0:
        return []

    k = min(k, len(vectors))
    query_sims = cosine_similarities(vectors, query_vector)

    # Start with the single most relevant document
    selected_indices: List[int] = [int(np.argmax(query_sims))]
    candidate_indices = set(range(len(vectors))) - set(selected_indices)

    # Pre-normalize vectors for fast pairwise similarity calculation
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    normed_vectors = vectors / norms

    while len(selected_indices) < k and candidate_indices:
        best_score = -float("inf")
        best_idx = -1

        selected_matrix = normed_vectors[selected_indices]

        for idx in candidate_indices:
            relevance = float(query_sims[idx])
            # Max similarity between this candidate and any already-selected item
            redundancy = float(np.max(np.dot(selected_matrix, normed_vectors[idx])))
            mmr_score = lambda_mult * relevance - (1.0 - lambda_mult) * redundancy

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

    return selected_indices