import os
import pickle
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from app.config import settings

class DenseRetriever:
    """
    Dense semantic retrieval engine using Sentence-BERT and FAISS vector index.
    Specializes in conceptual similarity, paraphrasing, and semantic context.
    """

    def __init__(self, model_name: str = None, index_path: str = None, meta_path: str = None):
        self.model_name = model_name or settings.DENSE_MODEL_NAME
        self.index_path = index_path or str(settings.FAISS_INDEX_PATH)
        self.meta_path = meta_path or str(settings.CHUNK_METADATA_PATH)
        
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []
        self.dimension = settings.EMBEDDING_DIMENSION

        
        self.load_index_if_exists()

    def _load_model(self) -> None:
        """Load SentenceTransformer model onto CPU."""
        try:
            print(f"[DenseRetriever] Loading model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name, device="cpu")
            print("[DenseRetriever] Model loaded successfully.")
        except Exception as e:
            print(f"[DenseRetriever] Failed to load model {self.model_name}: {e}")
            self.model = None

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate L2-normalized dense embeddings for a list of texts.
        L2 normalization ensures Inner Product (IP) corresponds to Cosine Similarity.
        """
        if self.model is None:
            self._load_model()

        if self.model is None:
            raise RuntimeError("SentenceTransformer model could not be loaded.")
        
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings.astype(np.float32)

    
    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Compute embeddings in batches and populate the FAISS IndexFlatIP.
        """
        if not chunks:
            self.index = None
            self.chunks = []
            return
    
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = chunks
    
        batch_size = 16
    
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
    
            texts = [
                f"{c.get('title', '')}: {c['content']}"
                for c in batch
            ]
    
            embeddings = self.embed_texts(texts)
            self.index.add(embeddings)
    
            del embeddings
            del texts
    
        self.save_index()


    def save_index(self) -> None:
        """Persist FAISS index and chunk metadata."""
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
            with open(self.meta_path, "wb") as f:
                pickle.dump(self.chunks, f)
            print(f"[DenseRetriever] Saved FAISS index ({self.index.ntotal} vectors) to {self.index_path}")

    def load_index_if_exists(self) -> bool:
        """Load FAISS index and metadata if available on disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.meta_path, "rb") as f:
                    self.chunks = pickle.load(f)
                print(f"[DenseRetriever] Loaded FAISS index with {self.index.ntotal} vectors.")
                return True
            except Exception as e:
                print(f"[DenseRetriever] Error loading FAISS index: {e}")
        return False

    @staticmethod
    def normalize_cosine_score(raw_score: float) -> float:
        """
        Convert cosine similarity from [-1, 1] to [0, 1].
        """
        norm = (raw_score + 1.0) / 2.0
        return float(np.clip(norm, 0.0, 1.0))

    def search(self, query: str, top_k: int = 10, doc_id: str = None) -> List[Dict[str, Any]]:
        """
        Execute dense semantic search using FAISS.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vector = self.embed_texts([query])  # Shape: (1, dim)
        retrieve_k = self.index.ntotal if doc_id else min(top_k, self.index.ntotal)
        
        # FAISS search: returns distances (inner products) and indices
        scores, indices = self.index.search(query_vector, retrieve_k)
        
        results = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if doc_id and chunk["doc_id"] != doc_id:
                continue
            norm_score = self.normalize_cosine_score(float(raw_score))
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "content": chunk["content"],
                "char_start": chunk.get("char_start", 0),
                "char_end": chunk.get("char_end", 0),
                "dense_raw_score": float(raw_score),
                "dense_score": norm_score,
                "retrieval_source": "dense",
            })
            if len(results) >= top_k:
                break
        return results
