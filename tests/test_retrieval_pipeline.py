import sys
from pathlib import Path

# Add backend and root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
import numpy as np
import io
import zipfile
from app.config import settings
from app.ingestion.extractor import DocumentExtractor
from app.ingestion.chunker import TextChunker
from app.services.ingestion_service import IngestionService
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.fusion import ScoreFusion
from app.retrieval.query_expansion import QueryExpander
from evaluation.metrics import IRMetrics

def test_document_extractor_txt(tmp_path):
    txt_file = tmp_path / "test_doc.txt"
    txt_file.write_text("Kubernetes cluster memory limits and OOMKilled exit code 137.", encoding="utf-8")
    
    text, meta = DocumentExtractor.extract_txt(txt_file)
    assert "Kubernetes" in text
    assert meta["source_type"] == "txt"
    assert meta["word_count"] > 0

def test_heterogeneous_extractors_preserve_structure(tmp_path):
    csv_file = tmp_path / "users.csv"
    csv_file.write_text("user_id,status\n1001,active\n1002,disabled\n", encoding="utf-8")
    csv_text, csv_meta = DocumentExtractor.extract(csv_file)
    assert "user_id=1001" in csv_text
    assert csv_meta["row_count"] == 2

    json_file = tmp_path / "config.json"
    json_file.write_text('{"database":{"type":"PostgreSQL"},"jwt":{"expires":3600}}', encoding="utf-8")
    json_text, _ = DocumentExtractor.extract(json_file)
    assert "root.database.type" in json_text
    assert "PostgreSQL" in json_text

    code_file = tmp_path / "auth.py"
    code_file.write_text("def authenticate_user(token):\n    return token == 'valid'\n", encoding="utf-8")
    code_text, code_meta = DocumentExtractor.extract(code_file)
    assert "function authenticate_user" in code_text
    assert code_meta["symbol_count"] == 1

    html_file = tmp_path / "index.html"
    html_file.write_text("<h1>Authentication</h1><script>secret()</script><p>Uses JWT tokens.</p>", encoding="utf-8")
    html_text, _ = DocumentExtractor.extract(html_file)
    assert "Uses JWT tokens" in html_text
    assert "secret" not in html_text

def test_zip_batch_filters_types_and_strips_paths(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("project/config/settings.json", '{"auth":"JWT"}')
        archive.writestr("../auth.py", "def login(): pass")
        archive.writestr("project/image.exe", b"not supported")

    service = IngestionService.__new__(IngestionService)
    service.extractor = DocumentExtractor()
    captured = []
    monkeypatch.setattr(service, "save_and_ingest_upload", lambda db, name, data, rebuild=False: captured.append(name) or name)
    monkeypatch.setattr(service, "rebuild_indexes", lambda db: {})

    docs = service.ingest_many(None, [("project.zip", buffer.getvalue())])
    assert docs == ["settings.json", "auth.py"]
    assert all("/" not in name and ".." not in name for name in captured)

def test_text_chunker():
    chunker = TextChunker(chunk_size=10, chunk_overlap=3)
    sample_text = (
        "Zero Trust Architecture requires continuous authentication. "
        "Every access request must be validated using cryptographic tokens. "
        "Mutual TLS encryption is enforced across microservices. "
        "Sensitive keys are protected using Argon2id hashing."
    )
    chunks = chunker.chunk_text(doc_id="test_doc", title="Security Protocol", text=sample_text)
    assert len(chunks) >= 2
    assert chunks[0]["doc_id"] == "test_doc"
    assert "Zero Trust" in chunks[0]["content"]

def test_bm25_retriever():
    retriever = BM25Retriever(index_path=str(settings.INDEXES_DIR / "test_bm25.pkl"))
    chunks = [
        {"chunk_id": "c1", "doc_id": "d1", "title": "Errors", "content": "Encountered error SEC-AUTH-901 in JWT token validation."},
        {"chunk_id": "c2", "doc_id": "d2", "title": "Memory", "content": "Container exceeded cgroup memory limit and died."},
        {"chunk_id": "c3", "doc_id": "d3", "title": "Database", "content": "PostgreSQL transaction deadlock DB-DEADLOCK-409 occurred."},
    ]
    retriever.build_index(chunks)
    
    results = retriever.search("SEC-AUTH-901", top_k=2)
    assert len(results) >= 1
    assert results[0]["chunk_id"] == "c1"
    assert results[0]["bm25_score"] > 0.0

def test_score_fusion():
    bm25_res = [
        {"chunk_id": "c1", "doc_id": "d1", "title": "Doc1", "content": "...", "bm25_score": 1.0, "bm25_raw_score": 5.0},
        {"chunk_id": "c2", "doc_id": "d2", "title": "Doc2", "content": "...", "bm25_score": 0.5, "bm25_raw_score": 2.5},
    ]
    dense_res = [
        {"chunk_id": "c2", "doc_id": "d2", "title": "Doc2", "content": "...", "dense_score": 0.9, "dense_raw_score": 0.8},
        {"chunk_id": "c3", "doc_id": "d3", "title": "Doc3", "content": "...", "dense_score": 0.7, "dense_raw_score": 0.4},
    ]
    
    # alpha = 0.5 (equal weight)
    # c2 score: 0.5*0.5 + 0.5*0.9 = 0.25 + 0.45 = 0.70
    # c1 score: 0.5*1.0 + 0.5*0.0 = 0.50
    # c3 score: 0.5*0.0 + 0.5*0.7 = 0.35
    fused = ScoreFusion.weighted_linear_fusion(bm25_res, dense_res, alpha=0.5, top_k=3)
    assert len(fused) == 3
    assert fused[0]["chunk_id"] == "c2"
    assert fused[0]["fused_score"] == 0.70
    assert fused[1]["chunk_id"] == "c1"
    assert fused[1]["fused_score"] == 0.50

def test_query_expansion_related_words():
    expanded = QueryExpander.expand_query("pet")
    assert "dog" in expanded
    assert "cat" in expanded

    terms = QueryExpander.significant_terms("show pet details")
    assert "pet" in terms
    assert "dog" in terms
    assert "cat" in terms

def test_ir_metrics():
    retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    relevant = {"doc2", "doc5"}
    
    p1 = IRMetrics.precision_at_k(retrieved, relevant, k=1)
    assert p1 == 0.0  # doc1 not in relevant
    
    p2 = IRMetrics.precision_at_k(retrieved, relevant, k=2)
    assert p2 == 0.5  # 1/2
    
    r5 = IRMetrics.recall_at_k(retrieved, relevant, k=5)
    assert r5 == 1.0  # 2/2
    
    mrr = IRMetrics.reciprocal_rank_at_k(retrieved, relevant, k=5)
    assert mrr == 0.5  # first hit at rank 2 -> 1/2
    
    ndcg5 = IRMetrics.ndcg_at_k(retrieved, relevant, k=5)
    assert ndcg5 > 0.0 and ndcg5 <= 1.0
