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
        Supports matching documents even when BM25 scores are zero or negative.
        """
        if self.bm25 is None or not self.corpus_chunks:
            return []
    
        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []
    
        raw_scores = np.array(self.bm25.get_scores(query_tokens))
    
        # Identify chunks containing at least one query keyword.
        query_token_set = set(query_tokens)
    
        matched_indices = [
            idx for idx, tokens in enumerate(self.tokenized_corpus)
            if query_token_set.intersection(tokens)
            and (
                not doc_id
                or self.corpus_chunks[idx]["doc_id"] == doc_id
            )
        ]
    
        if not matched_indices:
            return []
    
        # Sort matching chunks by their BM25 scores.
        matched_indices.sort(
            key=lambda idx: raw_scores[idx],
            reverse=True
        )
    
        selected_indices = matched_indices[:top_k]
        selected_scores = raw_scores[selected_indices]
    
        # Normalize scores among matching chunks.
        min_score = np.min(selected_scores)
        max_score = np.max(selected_scores)
    
        if max_score == min_score:
            normalized_scores = np.ones(len(selected_scores))
        else:
            normalized_scores = (
                (selected_scores - min_score) /
                (max_score - min_score + 1e-9)
            )
    
        results = []
    
        for idx, normalized_score in zip(
            selected_indices, normalized_scores
        ):
            chunk = self.corpus_chunks[idx]
    
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "content": chunk["content"],
                "char_start": chunk.get("char_start", 0),
                "char_end": chunk.get("char_end", 0),
                "bm25_raw_score": float(raw_scores[idx]),
                "bm25_score": float(normalized_score),
                "retrieval_source": "bm25",
            })
    
        return results
    
