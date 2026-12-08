import time
from typing import Dict, Any, List
from sqlalchemy.orm import Session
from app.config import settings
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.fusion import ScoreFusion
from app.retrieval.reranker import CrossEncoderReranker
from app.feedback.feedback_manager import FeedbackManager

class SearchService:
    """
    Unified search orchestrator implementing the 5-stage Hybrid Retrieval Pipeline:
      Stage 1: BM25 Sparse Keyword Search
      Stage 2: Sentence-BERT Dense FAISS Vector Search
      Stage 3: Score Normalization & Weighted Score Fusion
      Stage 4: Neural Cross-Encoder Re-Ranking
      Stage 5: Adaptive User Feedback Adjustment & Explanation
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        feedback_manager: FeedbackManager
    ):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.feedback_manager = feedback_manager
        self.fusion = ScoreFusion()

    def search(
        self,
        db: Session,
        query: str,
        alpha: float = 0.5,
        top_k: int = 5,
        enable_rerank: bool = True,
        enable_feedback: bool = True,
        candidate_pool_size: int = 20,
        doc_id: str = None
    ) -> Dict[str, Any]:
        """
        Execute full end-to-end retrieval pipeline.
        """
        start_time = time.perf_counter()
        query = query.strip()

        if not query:
            return {
                "query": "",
                "alpha": alpha,
                "total_results": 0,
                "execution_time_ms": 0.0,
                "pipeline_stages": {},
                "results": []
            }

        # Stage 1: BM25 Keyword Search
        bm25_candidates = self.bm25_retriever.search(query, top_k=candidate_pool_size, doc_id=doc_id)

        # Stage 2: Dense Semantic Search
        dense_candidates = self.dense_retriever.search(query, top_k=candidate_pool_size, doc_id=doc_id)

        # Stage 3: Weighted Linear Score Fusion
        fused_candidates = self.fusion.weighted_linear_fusion(
            bm25_results=bm25_candidates,
            dense_results=dense_candidates,
            alpha=alpha,
            top_k=candidate_pool_size
        )

        # Stage 4: Cross-Encoder Re-ranking
        if enable_rerank and self.reranker and fused_candidates:
            reranked_candidates = self.reranker.rerank(
                query=query,
                candidates=fused_candidates,
                top_k=candidate_pool_size
            )
        else:
            reranked_candidates = []
            for c in fused_candidates:
                item = dict(c)
                item["cross_encoder_score"] = 0.0
                item["reranked_score"] = item.get("fused_score", 0.0)
                reranked_candidates.append(item)

        # Stage 5: User Feedback Adjustment & Explainability
        if enable_feedback and self.feedback_manager and reranked_candidates:
            final_ranked = self.feedback_manager.apply_feedback_boost(
                db=db,
                current_query=query,
                results=reranked_candidates
            )
        else:
            final_ranked = []
            for idx, c in enumerate(reranked_candidates, start=1):
                item = dict(c)
                item["feedback_boost"] = 0.0
                item["final_score"] = item.get("reranked_score", item.get("fused_score", 0.0))
                item["rank"] = idx
                item["explanation"] = self.feedback_manager._generate_explanation(item, 0.0, None)
                final_ranked.append(item)

        # Trim to top_k
        final_results = final_ranked[:top_k]

        # Format items for schema compatibility
        formatted_items = []
        for r in final_results:
            formatted_items.append({
                "rank": r.get("rank", 1),
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "title": r.get("title", "Document"),
                "content": r["content"],
                "char_start": r.get("char_start", 0),
                "char_end": r.get("char_end", 0),
                "bm25_raw_score": r.get("bm25_raw_score", 0.0),
                "bm25_score": r.get("bm25_score", 0.0),
                "dense_raw_score": r.get("dense_raw_score", 0.0),
                "dense_score": r.get("dense_score", 0.0),
                "fused_score": r.get("fused_score", 0.0),
                "cross_encoder_score": r.get("cross_encoder_score", 0.0),
                "reranked_score": r.get("reranked_score", 0.0),
                "feedback_boost": r.get("feedback_boost", 0.0),
                "final_score": r.get("final_score", 0.0),
                "retrieval_sources": r.get("sources", []),
                "explanation": r.get("explanation", ""),
            })

        execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return {
            "query": query,
            "alpha": alpha,
            "total_results": len(formatted_items),
            "execution_time_ms": execution_time_ms,
            "pipeline_stages": {
                "bm25": len(bm25_candidates) > 0,
                "dense": len(dense_candidates) > 0,
                "fusion": True,
                "cross_encoder": enable_rerank,
                "feedback_adaptation": enable_feedback,
                "semantic_matching": self.dense_retriever.model is not None,
            },
            "results": formatted_items
        }
