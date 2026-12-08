import os
import re
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from app.config import settings

class BM25Retriever:
    """
    Keyword-based retrieval engine using BM25Okapi.
    Specializes in exact term matches, technical codes, and keyword frequency.
    """

    def __init__(self, index_path: str = None):
        self.index_path = index_path or str(settings.BM25_INDEX_PATH)
        self.corpus_chunks: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: BM25Okapi = None
        self.chunk_id_to_idx: Dict[str, int] = {}
        self.load_index_if_exists()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Tokenize text while preserving alphanumeric identifiers,
        dashes, and technical terms (e.g. 'SEC-AUTH-901', 'v1.2.3').
        """
        if not text:
            return []
        text = text.lower()
        # Extract alphanumeric words and hyphenated tokens
        tokens = re.findall(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b", text)
        return tokens

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from a list of document chunks.
        """
        self.corpus_chunks = chunks
        self.tokenized_corpus = [self.tokenize(c["content"] + " " + c.get("title", "")) for c in chunks]
        
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            self.chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
            self.save_index()
        else:
            self.bm25 = None
            self.chunk_id_to_idx = {}

    def save_index(self) -> None:
        """Persist BM25 index and corpus chunks to disk."""
        data = {
            "corpus_chunks": self.corpus_chunks,
            "tokenized_corpus": self.tokenized_corpus,
            "chunk_id_to_idx": self.chunk_id_to_idx,
        }
        with open(self.index_path, "wb") as f:
            pickle.dump(data, f)

    def load_index_if_exists(self) -> bool:
        """Load persisted BM25 index from disk if available."""
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, "rb") as f:
                    data = pickle.load(f)
                self.corpus_chunks = data["corpus_chunks"]
                self.tokenized_corpus = data["tokenized_corpus"]
                self.chunk_id_to_idx = data["chunk_id_to_idx"]
                if self.tokenized_corpus:
                    self.bm25 = BM25Okapi(self.tokenized_corpus)
                return True
            except Exception as e:
                print(f"[BM25] Error loading index from {self.index_path}: {e}")
        return False

    @staticmethod
    def normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
        """
        Min-max normalization of BM25 scores into [0, 1].
        """
        if len(raw_scores) == 0:
            return raw_scores
        max_score = np.max(raw_scores)
        min_score = np.min(raw_scores)
        if max_score == min_score:
            return np.ones_like(raw_scores) if max_score > 0 else np.zeros_like(raw_scores)
        return (raw_scores - min_score) / (max_score - min_score + 1e-9)

    def search(self, query: str, top_k: int = 10, doc_id: str = None) -> List[Dict[str, Any]]:
        """
        Execute BM25 keyword search.
        Returns candidate chunks with raw and normalized BM25 scores.
        """
        if not self.bm25 or not self.corpus_chunks:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        raw_scores = np.array(self.bm25.get_scores(query_tokens))
        print("[BM25 DEBUG] Query tokens:", query_tokens)

        print("[BM25 DEBUG] Document frequency:", {
            token: sum(token in doc for doc in self.tokenized_corpus)
            for token in query_tokens
        })
        
        print("[BM25 DEBUG] IDF values:", {
            token: self.bm25.idf.get(token)
            for token in query_tokens
        })
        
        print("[BM25 DEBUG] Raw scores:", raw_scores.tolist())
        
        # Only consider positive matches if available
        matched_indices = np.where(raw_scores > 0)[0]
        if len(matched_indices) == 0:
            # Fallback: top k anyway (or empty)
            return []

        norm_scores = self.normalize_scores(raw_scores)

        # Get indices sorted descending
        top_indices = raw_scores.argsort()[::-1]

        results = []
        for idx in top_indices:
            if raw_scores[idx] <= 0:
                continue
            chunk = self.corpus_chunks[idx]
            if doc_id and chunk["doc_id"] != doc_id:
                continue
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "content": chunk["content"],
                "char_start": chunk.get("char_start", 0),
                "char_end": chunk.get("char_end", 0),
                "bm25_raw_score": float(raw_scores[idx]),
                "bm25_score": float(norm_scores[idx]),
                "retrieval_source": "bm25",
            })
            if len(results) >= top_k:
                break
        return results
