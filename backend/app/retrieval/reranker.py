from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import CrossEncoder
from app.config import settings

class CrossEncoderReranker:
    """
    Second-stage Neural Re-ranker using Cross-Encoder architecture.
    Performs full cross-attention over query and document chunk tokens
    to calculate precise contextual relevance.
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.model: Optional[CrossEncoder] = None
        

    def _load_model(self) -> None:
        """Load CrossEncoder model onto CPU."""
        try:
            print(f"[Reranker] Loading CrossEncoder model: {self.model_name}...")
            self.model = CrossEncoder(self.model_name, device="cpu")
            print("[Reranker] CrossEncoder model loaded successfully.")
        except Exception as e:
            print(f"[Reranker] Failed to load CrossEncoder model {self.model_name}: {e}")
            self.model = None

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Apply sigmoid activation to convert raw logits to probabilities in [0, 1]."""
        return 1.0 / (1.0 + np.exp(-x))

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Re-rank candidate document chunks for the given query.
        Returns candidates ordered by cross-encoder relevance.
        """
        if not candidates:
            return []

        if self.model is None:
            self._load_model()
        
        if self.model is None:
            # Fallback if model loading fails
            for c in candidates:
                c["cross_encoder_score"] = c.get("fused_score", 0.0)
                c["reranked_score"] = c.get("fused_score", 0.0)
            return candidates[:top_k]

        # Prepare (query, text) pairs
        pairs = [[query, f"{c.get('title', '')} - {c['content']}"] for c in candidates]

        try:
            raw_scores = self.model.predict(pairs)
            raw_scores = np.array(raw_scores, dtype=np.float32)
            
            # Apply sigmoid if scores are logits (MS MARCO cross-encoder outputs logits)
            calibrated_scores = self.sigmoid(raw_scores)
        except Exception as e:
            print(f"[Reranker] Error during cross-encoder prediction: {e}")
            calibrated_scores = np.array([c.get("fused_score", 0.0) for c in candidates])

        reranked_results = []
        for i, c in enumerate(candidates):
            ce_score = float(calibrated_scores[i])
            fused_score = float(c.get("fused_score", 0.0))
            
            # Combined final score: 70% cross-encoder + 30% first-stage fused score
            final_stage_score = round((0.70 * ce_score) + (0.30 * fused_score), 5)
            
            item = dict(c)
            item["cross_encoder_score"] = round(ce_score, 5)
            item["reranked_score"] = final_stage_score
            reranked_results.append(item)

        # Sort descending by reranked_score
        reranked_results.sort(key=lambda x: x["reranked_score"], reverse=True)
        return reranked_results[:top_k]
