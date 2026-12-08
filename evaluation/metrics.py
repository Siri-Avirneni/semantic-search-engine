import math
from typing import List, Set, Dict, Any

class IRMetrics:
    """
    Standard Information Retrieval Evaluation Metrics:
      - Precision@K
      - Recall@K
      - Mean Reciprocal Rank (MRR@K)
      - Normalized Discounted Cumulative Gain (NDCG@K)
      - Mean Average Precision (MAP@K)
    """

    @staticmethod
    def precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Precision@K = (Relevant docs in top K) / K
        """
        if k <= 0:
            return 0.0
        top_k = retrieved_ids[:k]
        if not top_k:
            return 0.0
        hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return float(hits / k)

    @staticmethod
    def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Recall@K = (Relevant docs in top K) / (Total relevant docs)
        """
        if not relevant_ids or k <= 0:
            return 0.0
        top_k = retrieved_ids[:k]
        hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return float(hits / len(relevant_ids))

    @staticmethod
    def reciprocal_rank_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Reciprocal Rank = 1 / rank of first relevant item in top K.
        """
        top_k = retrieved_ids[:k]
        for rank, doc_id in enumerate(top_k, start=1):
            if doc_id in relevant_ids:
                return float(1.0 / rank)
        return 0.0

    @staticmethod
    def dcg_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Discounted Cumulative Gain @ K with logarithmic discount.
        """
        top_k = retrieved_ids[:k]
        dcg = 0.0
        for i, doc_id in enumerate(top_k, start=1):
            rel = 1.0 if doc_id in relevant_ids else 0.0
            if rel > 0:
                dcg += rel / math.log2(i + 1)
        return dcg

    @classmethod
    def ndcg_at_k(cls, retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Normalized Discounted Cumulative Gain @ K.
        NDCG@K = DCG@K / IDCG@K
        """
        if not relevant_ids or k <= 0:
            return 0.0
        
        actual_dcg = cls.dcg_at_k(retrieved_ids, relevant_ids, k)
        
        # Ideal DCG: perfect ranking where all relevant docs appear first
        num_ideal = min(k, len(relevant_ids))
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, num_ideal + 1))
        
        if idcg == 0.0:
            return 0.0
        return float(actual_dcg / idcg)

    @classmethod
    def average_precision_at_k(cls, retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        """
        Average Precision @ K.
        """
        if not relevant_ids or k <= 0:
            return 0.0
        
        top_k = retrieved_ids[:k]
        score = 0.0
        hits = 0
        
        for i, doc_id in enumerate(top_k, start=1):
            if doc_id in relevant_ids:
                hits += 1
                score += hits / i
                
        num_rel = min(k, len(relevant_ids))
        return float(score / num_rel) if num_rel > 0 else 0.0

    @classmethod
    def evaluate_query(cls, retrieved_ids: List[str], relevant_ids: Set[str], k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, float]:
        """
        Compute full metric suite for a single query across multiple cutoff K values.
        """
        metrics = {}
        for k in k_values:
            metrics[f"p@{k}"] = round(cls.precision_at_k(retrieved_ids, relevant_ids, k), 4)
            metrics[f"r@{k}"] = round(cls.recall_at_k(retrieved_ids, relevant_ids, k), 4)
            metrics[f"mrr@{k}"] = round(cls.reciprocal_rank_at_k(retrieved_ids, relevant_ids, k), 4)
            metrics[f"ndcg@{k}"] = round(cls.ndcg_at_k(retrieved_ids, relevant_ids, k), 4)
        metrics["map@5"] = round(cls.average_precision_at_k(retrieved_ids, relevant_ids, 5), 4)
        return metrics
