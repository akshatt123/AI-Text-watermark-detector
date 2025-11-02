"""
EmbeddingManager:
 - uses sentence-transformers if available
 - stores corpus embeddings in memory (FAISS if available)
 - allows searching top-k
"""

import os
import glob
from typing import List, Tuple, Dict
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SB_AVAILABLE = True
except Exception:
    SB_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        if SB_AVAILABLE:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception:
                self.model = None
        else:
            self.model = None
        self.embeddings = None
        self.metadatas = []
        self.index = None

    def embed_text(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if self.model:
            emb = self.model.encode(texts, convert_to_numpy=True)
            return emb
        # fallback: simple hash-based vectors (not ideal but runnable)
        vecs = []
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            for i, ch in enumerate(t[:200]):
                v[i % 384] += ord(ch)
            # normalize
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            vecs.append(v)
        return np.vstack(vecs)

    def load_corpus_from_dir(self, path: str):
        # load all txt files in directory as documents
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            return
        files = glob.glob(os.path.join(path, "**/*.txt"), recursive=True)
        docs = []
        metadatas = []
        for f in files:
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    txt = fh.read()
                docs.append(txt)
                meta = {"source": os.path.basename(f), "snippet": txt[:500]}
                metadatas.append(meta)
            except Exception:
                continue
        if docs:
            emb = self.embed_text(docs)
            self.embeddings = emb
            self.metadatas = metadatas
            # build FAISS index if available
            if FAISS_AVAILABLE:
                dim = emb.shape[1]
                self.index = faiss.IndexFlatIP(dim)
                # normalize for inner product similarity
                faiss.normalize_L2(emb)
                self.index.add(emb)
            else:
                # normalize embeddings for cosine similarity fallback
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                norms[norms==0] = 1.0
                self.embeddings = emb / norms

    def search(self, query_emb, top_k=3) -> List[Tuple[float, Dict]]:
        if query_emb is None:
            return []
        q = query_emb
        if isinstance(q, np.ndarray) and q.ndim == 2:
            q = q[0]
        # if FAISS available and index created:
        if FAISS_AVAILABLE and self.index is not None:
            qe = q.reshape(1, -1).astype('float32')
            faiss.normalize_L2(qe)
            D, I = self.index.search(qe, top_k)
            results = []
            for dist, idx in zip(D[0], I[0]):
                if idx < 0:
                    continue
                meta = self.metadatas[idx] if idx < len(self.metadatas) else {}
                results.append((float(dist), meta))
            return results
        # fallback: cosine with stored embeddings
        if self.embeddings is None:
            return []
        # ensure query normalized
        qn = q / (np.linalg.norm(q) + 1e-12)
        sims = (self.embeddings @ qn).tolist()
        idxs = np.argsort(sims)[::-1][:top_k]
        results = []
        for i in idxs:
            results.append((float(sims[i]), self.metadatas[i] if i < len(self.metadatas) else {}))
        return results
