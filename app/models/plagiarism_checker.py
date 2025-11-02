"""
Plagiarism checker using Sentence-Transformers + FAISS if available,
otherwise uses a lightweight TF-IDF + cosine fallback.

Interface:
 PlagiarismChecker.check_similarity(text, top_k=3) -> {matches: [{source, score, snippet}], ...}
"""

from typing import List, Dict, Optional
import os
from .embeddings import EmbeddingManager
from ..utils import cosine_sim

class PlagiarismChecker:
    def __init__(self):
        # Embedding manager handles loading corpus and index.
        # Lazy load - only create when needed to avoid unnecessary startup cost
        self.emb_mgr = None
        self._corpus_path = os.path.join(os.path.dirname(__file__), "../../data/plagiarism_corpus")

    def _ensure_corpus_loaded(self):
        """Lazy load the corpus only when needed."""
        if self.emb_mgr is None:
            self.emb_mgr = EmbeddingManager()
            self.emb_mgr.load_corpus_from_dir(self._corpus_path)

    def check_similarity(self, text: str, top_k: int = 3, file_text: Optional[str] = None) -> Dict:
        """
        Check plagiarism similarity for the input text.
        Returns top_k matches with score and snippet.
        """
        if not text:
            return {"matches": []}
        # If a file_text is provided, compare the given text against that file only
        # (useful for uploaded files). We still instantiate the embedding manager
        # if needed to generate embeddings.
        if file_text:
            # Ensure embedding manager exists (do not force corpus load)
            if self.emb_mgr is None:
                self.emb_mgr = EmbeddingManager()

            q_emb = self.emb_mgr.embed_text(text)
            f_emb = self.emb_mgr.embed_text(file_text)

            # Both embeddings should be arrays; compute cosine similarity
            score = 0.0
            try:
                score = float(cosine_sim(q_emb[0], f_emb[0]))
            except Exception:
                score = 0.0

            matches = [{
                "source": "uploaded_file",
                "score": score,
                "snippet": (file_text or "")[:400]
            }]
            return {"matches": matches}

        # Otherwise run the normal corpus search
        self._ensure_corpus_loaded()

        # Generate embedding for input
        query_emb = self.emb_mgr.embed_text(text)

        # Use EmbeddingManager's unified `search` which handles FAISS or numpy fallback.
        results = self.emb_mgr.search(query_emb, top_k=top_k)

        matches = []
        for score, meta in results:
            matches.append({
                "source": meta.get("source", "unknown"),
                "score": float(score),
                "snippet": meta.get("snippet", "")[:400]
            })

        return {"matches": matches}
