# """
# Thin wrapper for persisting embeddings. For the MVP this is an in-memory wrapper.
# Extend this to ChromaDB, Pinecone, or disk-backed FAISS file for production.
# """

# import os
# import json

# PERSIST_DIR = os.path.join(os.path.dirname(__file__), "../../data/vector_store")
# os.makedirs(PERSIST_DIR, exist_ok=True)

# def persist_metadata(meta: dict, filename="meta_index.json"):
#     path = os.path.join(PERSIST_DIR, filename)
#     existing = []
#     if os.path.exists(path):
#         try:
#             with open(path, "r", encoding="utf-8") as fh:
#                 existing = json.load(fh)
#         except Exception:
#             existing = []
#     existing.append(meta)
#     with open(path, "w", encoding="utf-8") as fh:
#         json.dump(existing, fh, indent=2)
#     return path

"""
Thin wrapper for persisting embeddings. For the MVP this is an in-memory wrapper.
Extend this to ChromaDB, Pinecone, or disk-backed FAISS file for production.
"""

import os
import json
import numpy as np

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "../../data/vector_store")
os.makedirs(PERSIST_DIR, exist_ok=True)

# Attempt to import FAISS
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

def persist_metadata(meta: dict, filename="meta_index.json"):
    path = os.path.join(PERSIST_DIR, filename)
    existing = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception:
            existing = []
    existing.append(meta)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)
    return path


class VectorStore:
    """
    Simple in-memory vector store with FAISS support if available.
    """
    def __init__(self, dim: int):
        self.dim = dim
        self.embeddings = []
        self.metadata = []
        self.faiss_index = None
        if FAISS_AVAILABLE:
            self.faiss_index = faiss.IndexFlatIP(dim)  # inner product = cosine if normalized

    def add_vectors(self, vecs: np.ndarray, metadatas: list):
        self.embeddings.append(vecs)
        self.metadata.extend(metadatas)

        if self.faiss_index is not None:
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(vecs)
            self.faiss_index.add(vecs)

    def search_faiss(self, query_vec: np.ndarray, top_k: int = 3):
        if self.faiss_index is None:
            raise ValueError("FAISS index not initialized")

        faiss.normalize_L2(query_vec)
        distances, indices = self.faiss_index.search(query_vec, top_k)
        results = []
        for i, score in zip(indices[0], distances[0]):
            meta = self.metadata[i] if i < len(self.metadata) else {}
            results.append((score, meta))
        return results

    def search_cosine(self, query_vec: np.ndarray, top_k: int = 3):
        """
        Fallback: cosine similarity with in-memory embeddings
        """
        if not self.embeddings:
            return []

        all_embs = np.vstack(self.embeddings)
        query_norm = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)
        all_norm = all_embs / np.linalg.norm(all_embs, axis=1, keepdims=True)
        sims = query_norm.dot(all_norm.T)[0]
        top_idx = sims.argsort()[-top_k:][::-1]
        results = [(float(sims[i]), self.metadata[i]) for i in top_idx]
        return results
