# Implementation Plan: Semantic Search and Retrieval Engine for Text Intelligence

## Subtitle: Dense Retrieval with Keyword Boosting and Feedback

This project is an end-to-end, academic-grade Hybrid Semantic Search and Retrieval Engine built from scratch. It addresses the fundamental trade-off in Information Retrieval (IR): keyword search (BM25) excels at precise technical codes and exact matches but fails on semantic paraphrases, whereas dense semantic search (Sentence-BERT + FAISS) captures conceptual meaning but can miss rare keywords or exact identifiers. By combining BM25 keyword retrieval, dense vector similarity, weighted score fusion, cross-encoder re-ranking, and an adaptive user feedback loop, the system achieves superior retrieval performance.

---

## User Review Required

> [!IMPORTANT]
> - **Python Version**: Python 3.11 (`py -3.11`) will be used to ensure full native wheel support for PyTorch, Sentence-Transformers, and FAISS on Windows without compiler issues.
> - **Lightweight Local Models**: We will use `all-MiniLM-L6-v2` for dense embeddings (~80MB, 384 dimensions) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80MB) for neural re-ranking. Both models run fast on standard student laptop CPUs without requiring paid APIs or GPU hardware.
> - **Supported Document Formats**: TXT, PDF (via `pypdf`), and DOCX (via `python-docx`).

---

## Proposed System Architecture

```
                 User Natural Language Query
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   BM25 Keyword Retrieval           Dense Vector Retrieval
   (rank-bm25 on tokenized text)    (Sentence-BERT + FAISS Index)
            │                                 │
            ▼                                 ▼
   BM25 Keyword Scores (Norm)       Cosine Semantic Scores (Norm)
            │                                 │
            └────────────────┬────────────────┘
                             ▼
                  Weighted Score Fusion
            Score = α · BM25 + (1 - α) · Dense
                             │
                             ▼
                 Top Candidates Selection
                             │
                             ▼
                Cross-Encoder Re-Ranking
              (Joint Query-Doc Relevance)
                             │
                             ▼
                User Feedback Adjustment
            Score_final = Score_rerank + β · FeedbackBoost
                             │
                             ▼
             Final Ranked Results & Explanation
                             │
                             ▼
                 React Modern Frontend UI
                             │
                             ▼
                    Relevance Feedback
             (Relevant / Not Relevant stored in DB)
```

---

## Proposed Changes

### 1. Backend Core & Retrieval Pipeline (`backend/`)

#### [NEW] [requirements.txt](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/requirements.txt)
Dependencies:
- `fastapi`, `uvicorn[standard]`, `pydantic`
- `torch` (CPU), `sentence-transformers`
- `faiss-cpu`
- `rank-bm25`, `nltk`
- `pypdf`, `python-docx`
- `sqlalchemy`, `aiosqlite`
- `python-multipart`, `pytest`

#### [NEW] [backend/app/config.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/config.py)
Configuration settings for models, paths (data, index, database), chunking parameters (`chunk_size=400`, `chunk_overlap=80`), default $\alpha=0.5$, $\beta=0.15$, and CORS origins.

#### [NEW] [backend/app/database/models.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/database/models.py) & [db.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/database/db.py)
SQLite database schema storing:
- `Document`: ID, title, filename, file_type, upload_time, chunk_count, metadata.
- `DocumentChunk`: Chunk ID, doc_id, chunk_index, text content, character offsets.
- `SearchFeedback`: Feedback ID, query_text, doc_id, chunk_id, feedback_type (`relevant`/`not_relevant`), score_delta, timestamp.

#### [NEW] [backend/app/ingestion/extractor.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/ingestion/extractor.py)
Document text extractors for `.txt`, `.pdf` (pypdf), and `.docx` (python-docx) with robust character encoding handling and error trapping.

#### [NEW] [backend/app/ingestion/chunker.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/ingestion/chunker.py)
Recursive sliding-window and sentence-aware text chunker with configurable size and overlap.

#### [NEW] [backend/app/retrieval/bm25_retriever.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/retrieval/bm25_retriever.py)
- Inverted tokenized index using `rank-bm25` (BM25Okapi).
- Lowercasing, punctuation stripping, stopword filtering, and term frequency calculation.
- Min-Max score normalization into $[0, 1]$ interval.
- Serialization and reload mechanism for fast index caching.

#### [NEW] [backend/app/retrieval/dense_retriever.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/retrieval/dense_retriever.py)
- Model wrapper around `all-MiniLM-L6-v2`.
- Generates 384-d normalized dense embeddings for document chunks.
- FAISS `IndexFlatIP` (Exact Cosine Inner Product similarity search).
- Saves and loads `index.faiss` and ID mappings.

#### [NEW] [backend/app/retrieval/fusion.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/retrieval/fusion.py)
- Weighted Score Fusion: $S_{fused}(d, q) = \alpha \cdot S_{BM25}(d, q) + (1 - \alpha) \cdot S_{Dense}(d, q)$.
- Also includes Reciprocal Rank Fusion (RRF) calculation for benchmarking comparison.

#### [NEW] [backend/app/retrieval/reranker.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/retrieval/reranker.py)
- Cross-Encoder wrapper around `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Scores joint `(query, document_chunk)` pairs for top candidates.
- Sigmoid/logistic normalization of output logits into $[0, 1]$.

#### [NEW] [backend/app/feedback/feedback_manager.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/feedback/feedback_manager.py)
- Records explicit user judgments (Relevant = $+1$, Not Relevant = $-1$).
- Calculates query similarity between incoming query and historical feedback queries.
- Computes decay-weighted feedback adjustments with full explainability metadata.

#### [NEW] [backend/app/services/search_service.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/services/search_service.py)
Unified search orchestrator executing the 5-stage retrieval pipeline:
1. BM25 search
2. Dense FAISS search
3. Score normalization & weighted fusion
4. Neural cross-encoder re-ranking
5. Feedback score boost & human-readable ranking explanation

#### [NEW] [backend/app/api/routes.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/api/routes.py) & [main.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/backend/app/main.py)
REST API endpoints:
- `POST /api/search`: Search with configurable $\alpha$, top_k, reranking toggle, feedback toggle.
- `POST /api/documents/upload`: Upload TXT, PDF, DOCX.
- `POST /api/documents/index`: Trigger full chunking and indexing.
- `GET /api/documents`: List ingested documents, chunks, and index stats.
- `DELETE /api/documents/{doc_id}`: Remove document.
- `POST /api/feedback`: Submit relevance feedback.
- `GET /api/feedback/stats`: Feedback statistics.
- `GET /api/evaluation/run`: Run automated IR benchmark comparison across the 5 search modes.
- `GET /api/system/status`: Health check, model loaded status, corpus size.

---

### 2. Evaluation Suite (`evaluation/`)

#### [NEW] [evaluation/metrics.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/evaluation/metrics.py)
Exact implementations of:
- $\text{Precision@K}$
- $\text{Recall@K}$
- $\text{MRR@K}$ (Mean Reciprocal Rank)
- $\text{NDCG@K}$ (Normalized Discounted Cumulative Gain with logarithmic discounting)
- $\text{MAP@K}$ (Mean Average Precision)

#### [NEW] [evaluation/benchmark_dataset.json](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/evaluation/benchmark_dataset.json)
Curated ground-truth test queries categorised into:
- Exact keyword / alphanumeric code matching (e.g. `SEC-AUTH-901`, `KUBE-POD-OOM`)
- Semantic paraphrase / conceptual matching
- Mixed technical domain queries

#### [NEW] [evaluation/evaluator.py](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/evaluation/evaluator.py)
Automated benchmark runner evaluating and comparing all 5 configurations:
1. BM25 Only
2. Dense Only
3. Hybrid Score Fusion
4. Hybrid + Cross-Encoder
5. Hybrid + Cross-Encoder + Feedback

---

### 3. Realistic Demo Corpus (`sample_data/`)

#### [NEW] Sample documents in `sample_data/`:
- `cloud_architecture_microservices.txt`
- `cybersecurity_protocols_and_auth.txt`
- `vector_search_and_ir_engines.txt`
- `distributed_database_troubleshooting.docx`
- `incident_response_error_codes.pdf`

---

### 4. Frontend Application (`frontend/`)

Built with React (Vite) + Lucide Icons + Custom Modern Design System:
- [package.json](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/package.json)
- [src/App.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/App.jsx) (Main navigation & tabs: Search Engine, Ingestion & Corpus, Benchmark & Evaluation, Architecture & Math)
- [src/components/SearchHeader.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/SearchHeader.jsx)
- [src/components/SearchBar.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/SearchBar.jsx)
- [src/components/PipelineVisualizer.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/PipelineVisualizer.jsx)
- [src/components/ResultCard.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/ResultCard.jsx)
- [src/components/DocumentManager.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/DocumentManager.jsx)
- [src/components/EvaluationDashboard.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/EvaluationDashboard.jsx)
- [src/components/ArchitectureGuide.jsx](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/components/ArchitectureGuide.jsx)
- [src/index.css](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/frontend/src/index.css)

---

### 5. Documentation & Project Scripts

#### [NEW] [README.md](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/README.md)
Comprehensive academic documentation including mathematical formulations, setup instructions, and evaluation methodology.

#### [NEW] [run_backend.bat](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/run_backend.bat) & [run_frontend.bat](file:///c:/Users/Siri%20A/Desktop/majorProject_f15/run_frontend.bat)

---

## Verification Plan

### Automated Tests
1. **Unit & Pipeline Verification**:
   - Run unit tests on BM25 retrieval, FAISS dense indexing, score normalization, fusion weighting, and cross-encoder re-ranking.
   - Run text extraction and chunking tests across `.txt`, `.pdf`, `.docx`.
   - Run feedback adjustment formula test to verify positive and negative feedback boosts.
2. **Evaluation Suite Execution**:
   - Run `python -m evaluation.evaluator` and verify that metrics (Precision@K, Recall@K, MRR@K, NDCG@K) are calculated correctly for all 5 configurations.
3. **End-to-End API Tests**:
   - Execute test queries against `POST /api/search`, verify document ingestion via `POST /api/documents/upload`, and test feedback submission via `POST /api/feedback`.

### Manual / Browser Verification
- Start FastAPI backend on `http://127.0.0.1:8000`
- Start React frontend on `http://localhost:5173`
- Verify search with keyword-heavy query (e.g. `SEC-AUTH-901`), semantic query (e.g. `recovering from container memory exhaustion`), and hybrid query.
- Test alpha slider adjustment ($\alpha=1.0$ vs $\alpha=0.0$ vs $\alpha=0.5$).
- Click "Relevant" / "Not Relevant" feedback buttons and verify dynamic ranking adaptation on repeated search.
- Trigger live evaluation benchmark from the UI dashboard.
