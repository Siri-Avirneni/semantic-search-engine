from typing import List, Dict, Any
from app.config import settings

class ScoreFusion:
    """
    Combines sparse keyword (BM25) and dense semantic (FAISS) retrieval candidates.
    Supports Weighted Linear Score Fusion and Reciprocal Rank Fusion (RRF).
    """

    @staticmethod
    def weighted_linear_fusion(
        bm25_results: List[Dict[str, Any]],
        dense_results: List[Dict[str, Any]],
        alpha: float = None,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Calculates:
            fused_score = alpha * norm_bm25 + (1 - alpha) * norm_dense
        where alpha in [0.0, 1.0].
        """
        if alpha is None:
            alpha = settings.DEFAULT_ALPHA
        
        # Clamp alpha between 0.0 and 1.0
        alpha = max(0.0, min(1.0, float(alpha)))

        candidates: Dict[str, Dict[str, Any]] = {}

        # Process BM25 results
        for r in bm25_results:
            cid = r["chunk_id"]
            candidates[cid] = {
                "chunk_id": cid,
                "doc_id": r["doc_id"],
                "title": r["title"],
                "content": r["content"],
                "char_start": r.get("char_start", 0),
                "char_end": r.get("char_end", 0),
                "bm25_score": r.get("bm25_score", 0.0),
                "bm25_raw_score": r.get("bm25_raw_score", 0.0),
                "dense_score": 0.0,
                "dense_raw_score": 0.0,
                "sources": ["bm25"]
            }

        # Process Dense results
        for r in dense_results:
            cid = r["chunk_id"]
            if cid in candidates:
                candidates[cid]["dense_score"] = r.get("dense_score", 0.0)
                candidates[cid]["dense_raw_score"] = r.get("dense_raw_score", 0.0)
                candidates[cid]["sources"].append("dense")
            else:
                candidates[cid] = {
                    "chunk_id": cid,
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "content": r["content"],
                    "char_start": r.get("char_start", 0),
                    "char_end": r.get("char_end", 0),
                    "bm25_score": 0.0,
                    "bm25_raw_score": 0.0,
                    "dense_score": r.get("dense_score", 0.0),
                    "dense_raw_score": r.get("dense_raw_score", 0.0),
                    "sources": ["dense"]
                }

        # Calculate fused scores
        fused_list = []
        for cid, item in candidates.items():
            bm25_s = item["bm25_score"]
            dense_s = item["dense_score"]
            fused_score = (alpha * bm25_s) + ((1.0 - alpha) * dense_s)
            item["fused_score"] = round(float(fused_score), 5)
            item["fusion_alpha"] = alpha
            fused_list.append(item)

        # Sort descending by fused_score
        fused_list.sort(key=lambda x: x["fused_score"], reverse=True)
        return fused_list[:top_k]

    @staticmethod
    def reciprocal_rank_fusion(
        bm25_results: List[Dict[str, Any]],
        dense_results: List[Dict[str, Any]],
        k_rrf: int = 60,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Calculates:
            RRF_score(d) = sum( 1 / (k_rrf + rank(d)) ) across retrieval lists
        """
        candidates: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        # BM25 RRF
        for rank, r in enumerate(bm25_results, start=1):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_rrf + rank))
            if cid not in candidates:
                candidates[cid] = dict(r)
                candidates[cid]["sources"] = ["bm25"]
            else:
                candidates[cid]["sources"].append("bm25")

        # Dense RRF
        for rank, r in enumerate(dense_results, start=1):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k_rrf + rank))
            if cid not in candidates:
                candidates[cid] = dict(r)
                candidates[cid]["sources"] = ["dense"]
            else:
                if "dense" not in candidates[cid]["sources"]:
                    candidates[cid]["sources"].append("dense")

        # Compile list
        results = []
        for cid, item in candidates.items():
            item["rrf_score"] = round(rrf_scores[cid], 5)
            results.append(item)

        results.sort(key=lambda x: x["rrf_score"], reverse=True)
        return results[:top_k]
