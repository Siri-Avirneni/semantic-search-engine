import datetime
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sqlalchemy.orm import Session
from app.config import settings
from app.database.models import SearchFeedback

class FeedbackManager:
    """
    Manages explicit user relevance feedback and applies explainable adaptive
    ranking adjustments to subsequent search queries.
    """

    def __init__(self, dense_retriever=None):
        self.dense_retriever = dense_retriever
        self.beta = settings.FEEDBACK_BETA
        self.sim_threshold = settings.FEEDBACK_SIM_THRESHOLD

    def record_feedback(
        self,
        db: Session,
        query: str,
        doc_id: str,
        chunk_id: str,
        feedback_type: str
    ) -> Dict[str, Any]:
        """
        Store a feedback record in SQLite.
        """
        normalized_query = " ".join(query.strip().lower().split())
        score_delta = 1.0 if feedback_type == "relevant" else -1.0
        fb = (
            db.query(SearchFeedback)
            .filter(
                SearchFeedback.query_text == normalized_query,
                SearchFeedback.doc_id == doc_id,
                SearchFeedback.chunk_id == chunk_id,
            )
            .first()
        )
        if fb:
            fb.feedback_type = feedback_type
            fb.score_delta = score_delta
            fb.created_at = datetime.datetime.utcnow()
        else:
            fb = SearchFeedback(
                query_text=normalized_query,
                doc_id=doc_id,
                chunk_id=chunk_id,
                feedback_type=feedback_type,
                score_delta=score_delta,
                created_at=datetime.datetime.utcnow()
            )
            db.add(fb)
        db.commit()
        db.refresh(fb)
        return {
            "id": fb.id,
            "query": fb.query_text,
            "chunk_id": fb.chunk_id,
            "feedback_type": fb.feedback_type,
            "created_at": fb.created_at.isoformat()
        }

    def get_all_feedback(self, db: Session, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recent feedback entries."""
        records = db.query(SearchFeedback).order_by(SearchFeedback.created_at.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "query": r.query_text,
                "doc_id": r.doc_id,
                "chunk_id": r.chunk_id,
                "feedback_type": r.feedback_type,
                "score_delta": r.score_delta,
                "created_at": r.created_at.isoformat() if r.created_at else None
            }
            for r in records
        ]

    def get_feedback_stats(self, db: Session) -> Dict[str, Any]:
        """Get summary stats of positive and negative feedback."""
        total = db.query(SearchFeedback).count()
        relevant = db.query(SearchFeedback).filter(SearchFeedback.feedback_type == "relevant").count()
        not_relevant = db.query(SearchFeedback).filter(SearchFeedback.feedback_type == "not_relevant").count()
        return {
            "total_feedback_count": total,
            "relevant_count": relevant,
            "not_relevant_count": not_relevant,
        }

    def apply_feedback_boost(
        self,
        db: Session,
        current_query: str,
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Calculates semantic similarity between current query and historical feedback queries.
        Adjusts chunk scores with an explainable boost/penalty.
        """
        if not results or not self.dense_retriever:
            return results

        # Fetch recent feedback records
        feedback_records = db.query(SearchFeedback).order_by(SearchFeedback.created_at.desc()).limit(150).all()
        if not feedback_records:
            for r in results:
                r["feedback_boost"] = 0.0
                r["final_score"] = r.get("reranked_score", r.get("fused_score", 0.0))
                r["explanation"] = self._generate_explanation(r, 0.0, None)
            return results

        # Group feedback by chunk_id
        chunk_feedback_map: Dict[str, List[SearchFeedback]] = {}
        for fb in feedback_records:
            chunk_feedback_map.setdefault(fb.chunk_id, []).append(fb)

        # Precompute embedding for current query
        try:
            curr_q_emb = self.dense_retriever.embed_texts([current_query])[0]
        except Exception:
            curr_q_emb = None

        adjusted_results = []
        for r in results:
            cid = r["chunk_id"]
            boost_total = 0.0
            triggered_by = None
            max_sim = 0.0

            if cid in chunk_feedback_map and curr_q_emb is not None:
                for fb in chunk_feedback_map[cid]:
                    try:
                        # Compare query similarity
                        fb_q_emb = self.dense_retriever.embed_texts([fb.query_text])[0]
                        cosine_sim = float(np.dot(curr_q_emb, fb_q_emb))
                        
                        if cosine_sim >= self.sim_threshold:
                            # Time decay factor: newer feedback weighted higher
                            days_old = (datetime.datetime.utcnow() - (fb.created_at or datetime.datetime.utcnow())).days
                            decay = max(0.5, 1.0 - (days_old * 0.05))
                            
                            delta = self.beta * cosine_sim * fb.score_delta * decay
                            boost_total += delta
                            
                            if cosine_sim > max_sim:
                                max_sim = cosine_sim
                                triggered_by = {
                                    "query": fb.query_text,
                                    "type": fb.feedback_type,
                                    "sim": round(cosine_sim, 3)
                                }
                    except Exception as e:
                        continue

            # Bound feedback boost between [-0.30, +0.30]
            boost_total = float(np.clip(boost_total, -0.30, 0.30))
            
            base_score = r.get("reranked_score", r.get("fused_score", 0.0))
            final_score = round(max(0.0, min(1.0, base_score + boost_total)), 5)

            item = dict(r)
            item["feedback_boost"] = round(boost_total, 5)
            item["final_score"] = final_score
            item["explanation"] = self._generate_explanation(item, boost_total, triggered_by)
            adjusted_results.append(item)

        # Re-sort by final_score descending
        adjusted_results.sort(key=lambda x: x["final_score"], reverse=True)
        
        # Assign final rank
        for idx, item in enumerate(adjusted_results, start=1):
            item["rank"] = idx

        return adjusted_results

    def _generate_explanation(
        self,
        result: Dict[str, Any],
        boost: float,
        triggered_by: Optional[Dict[str, Any]]
    ) -> str:
        """Generate human-readable transparent explanation of the ranking score."""
        parts = []
        sources = result.get("sources", [])
        bm25_s = result.get("bm25_score", 0.0)
        dense_s = result.get("dense_score", 0.0)
        ce_s = result.get("cross_encoder_score", 0.0)

        if "bm25" in sources and "dense" in sources:
            parts.append(f"Retrieved by both Keyword Match (BM25: {bm25_s:.2f}) and Semantic Similarity ({dense_s:.2f}).")
        elif "bm25" in sources:
            parts.append(f"Retrieved primarily via Exact Keyword Match (BM25: {bm25_s:.2f}).")
        else:
            parts.append(f"Retrieved primarily via Semantic Meaning ({dense_s:.2f}).")

        if ce_s > 0:
            parts.append(f"Neural Cross-Encoder scored {ce_s:.2f} relevance.")

        if boost > 0.01 and triggered_by:
            parts.append(f"Boosted (+{boost:.2f}) from positive feedback on query '{triggered_by['query']}' ({int(triggered_by['sim']*100)}% match).")
        elif boost < -0.01 and triggered_by:
            parts.append(f"Demoted ({boost:.2f}) from negative feedback on query '{triggered_by['query']}'.")

        return " ".join(parts)
