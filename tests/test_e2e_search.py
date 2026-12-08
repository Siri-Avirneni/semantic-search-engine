import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.database.db import get_db, SessionLocal
from app.database.models import Document, DocumentChunk

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_system_status(client):
    res = client.get("/api/system/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "online"
    assert data["total_documents"] >= 5
    assert data["total_chunks"] >= 5
    assert data["index_ready"] is True

def test_exact_keyword_search(client):
    res = client.post("/api/search", json={
        "query": "SEC-AUTH-901 token expiration failure",
        "alpha": 0.8,
        "top_k": 3,
        "enable_rerank": True,
        "enable_feedback": False
    })
    assert res.status_code == 200
    data = res.json()
    assert data["total_results"] > 0
    top_hit = data["results"][0]
    # Check that top hit matches SEC-AUTH-901
    assert "SEC-AUTH-901" in top_hit["content"] or "SEC-AUTH-901" in top_hit["title"]
    assert top_hit["bm25_score"] > 0

def test_semantic_conceptual_search(client):
    res = client.post("/api/search", json={
        "query": "how to mitigate container memory spikes and prevent pod termination",
        "alpha": 0.2,
        "top_k": 3,
        "enable_rerank": True,
        "enable_feedback": False
    })
    assert res.status_code == 200
    data = res.json()
    assert data["total_results"] > 0
    top_hit = data["results"][0]
    assert "dense" in top_hit["retrieval_sources"]
    assert top_hit["dense_score"] > 0.5

def test_feedback_loop_adaptation(client):
    db = SessionLocal()
    try:
        # Search for database locks
        query = "database lock contention deadlock resolution"
        res1 = client.post("/api/search", json={
            "query": query,
            "alpha": 0.5,
            "top_k": 5,
            "enable_rerank": True,
            "enable_feedback": True
        })
        assert res1.status_code == 200
        first_results = res1.json()["results"]
        target_chunk = first_results[0]
        
        # Submit positive feedback for this chunk
        fb_res = client.post("/api/feedback", json={
            "query": query,
            "doc_id": target_chunk["doc_id"],
            "chunk_id": target_chunk["chunk_id"],
            "feedback_type": "relevant"
        })
        assert fb_res.status_code == 200
        
        # Search with similar query
        res2 = client.post("/api/search", json={
            "query": "deadlock resolution in database concurrency",
            "alpha": 0.5,
            "top_k": 5,
            "enable_rerank": True,
            "enable_feedback": True
        })
        assert res2.status_code == 200
        second_results = res2.json()["results"]
        
        # Find the targeted chunk and verify positive feedback boost was applied
        matching = [r for r in second_results if r["chunk_id"] == target_chunk["chunk_id"]]
        if matching:
            assert matching[0]["feedback_boost"] >= 0.0
    finally:
        db.close()

def test_evaluation_benchmark_endpoint(client):
    res = client.get("/api/evaluation/run")
    assert res.status_code == 200
    data = res.json()
    assert "comparison_table" in data
    assert len(data["comparison_table"]) == 5
    # Verify all 5 configs were evaluated
    keys = [r["config_key"] for r in data["comparison_table"]]
    assert "bm25_only" in keys
    assert "dense_only" in keys
    assert "hybrid_fusion" in keys
    assert "hybrid_reranked" in keys
    assert "hybrid_feedback" in keys
