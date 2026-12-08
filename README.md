# SEMANTIC SEARCH AND RETRIEVAL ENGINE FOR TEXT INTELLIGENCE
### Dense Retrieval with Keyword Boosting and Feedback

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React_19_Vite-61DAFB.svg)](https://reactjs.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Dense_Model-all--MiniLM--L6--v2-orange.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![FAISS](https://img.shields.io/badge/Vector_Index-FAISS_CPU-red.svg)](https://github.com/facebookresearch/faiss)
[![BM25](https://img.shields.io/badge/Lexical-rank--bm25-yellow.svg)](https://github.com/dorianbrown/rank_bm25)

---

## 1. Abstract

A search system for understanding text is about finding a way to get the information you need. This system is being built to be better than the search engines we have now that only look for the words. The problem with these search engines is that they do not really know what you are looking for. This new search system for understanding text uses a method called retrieval to help it understand how words and phrases are connected. The project is adding some parts to the old search system for understanding text. For example it has a way to make certain keywords more important in the search system for understanding text. This means the search system for understanding text can still find matches for words, which is important for things like names and special words. The search system for understanding text also gets better over time. When people use the search system for understanding text and click on the results or change their search the search system for understanding text uses that information to improve. This makes the search system for understanding text accurate and easier to use. A search system for understanding text is a way to find information, than the old search engines.

---

## 2. Core Architecture Pipeline

```
                             User Query (Natural Language / Exact Codes)
                                                  │
                  ┌───────────────────────────────┴───────────────────────────────┐
                  ▼                                                               ▼
        BM25 Keyword Retrieval                                          Dense Vector Retrieval
     (rank-bm25 on tokenized text)                                   (Sentence-BERT + FAISS Index)
                  │                                                               │
                  ▼                                                               ▼
        BM25 Normalized Scores                                         Dense Cosine Similarities
                  │                                                               │
                  └───────────────────────────────┬───────────────────────────────┘
                                                  ▼
                                       Weighted Score Fusion
                               Score_fused = α · S_BM25 + (1 - α) · S_Dense
                                                  │
                                                  ▼
                                       Top Candidate Selection
                                                  │
                                                  ▼
                                      Cross-Encoder Re-ranking
                                     (Joint Cross-Attention)
                                                  │
                                                  ▼
                                      User Feedback Adaptation
                               Score_final = Score_reranked + β · FeedbackBoost
                                                  │
                                                  ▼
                                      Final Ranked Search Results
                                     (with Explainability Breakdown)
                                                  │
                                                  ▼
                                          React Frontend UI
                                                  │
                                                  ▼
                                        Relevance Feedback
                                  (Relevant / Not Relevant saved in DB)
```

---

## 3. Mathematical Formulations

### A. BM25Okapi Lexical Scoring
$$\text{Score}_{BM25}(D, Q) = \sum_{i=1}^n \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- Hyperparameters: $k_1 = 1.5$, $b = 0.75$.
- Normalized via Min-Max scaling: $\text{Norm}_{BM25}(d, q) = \frac{S(d, q) - S_{min}}{S_{max} - S_{min} + \epsilon} \in [0, 1]$.

### B. Dense Cosine Similarity in FAISS
Let $\mathbf{e}(q)$ and $\mathbf{e}(d)$ be $L_2$-normalized 384-dimensional embeddings generated by `all-MiniLM-L6-v2`:
$$\text{CosSim}(q, d) = \mathbf{e}(q) \cdot \mathbf{e}(d) = \sum_{j=1}^{384} e_j(q) e_j(d) \in [-1, 1]$$
$$\text{Score}_{Dense}(q, d) = \frac{\text{CosSim}(q, d) + 1.0}{2.0} \in [0, 1]$$

### C. Weighted Linear Score Fusion
$$\text{Score}_{Fused}(d, q) = \alpha \cdot \text{Norm}_{BM25}(d, q) + (1 - \alpha) \cdot \text{Score}_{Dense}(d, q)$$
- $\alpha = 1.0 \implies$ Pure BM25 Keyword Search
- $\alpha = 0.0 \implies$ Pure Dense Semantic Search
- $\alpha = 0.5 \implies$ Balanced 50/50 Hybrid Search

### D. Neural Cross-Encoder Re-Ranking
$$\text{Logits}(q, d) = \text{Transformer}(\text{[CLS]} \circ q \circ \text{[SEP]} \circ d \circ \text{[SEP]})$$
$$\text{Score}_{CE}(q, d) = \sigma(\text{Logits}(q, d)) = \frac{1}{1 + e^{-\text{Logits}(q, d)}} \in [0, 1]$$
$$\text{Score}_{Reranked}(d, q) = 0.70 \cdot \text{Score}_{CE}(d, q) + 0.30 \cdot \text{Score}_{Fused}(d, q)$$

### E. Adaptive User Feedback Adjustment
For an incoming query $q$, historical feedback queries $q_k$ for chunk $d$ with explicit feedback $y_k \in \{+1, -1\}$:
$$\text{FeedbackBoost}(d, q) = \sum_{k \in \mathcal{F}(d)} \beta \cdot \text{CosSim}(\mathbf{e}(q), \mathbf{e}(q_k)) \cdot y_k \cdot \text{Decay}_k$$
$$\text{Score}_{Final}(d, q) = \text{Score}_{Reranked}(d, q) + \text{FeedbackBoost}(d, q)$$
- Triggered when query similarity $\text{CosSim}(\mathbf{e}(q), \mathbf{e}(q_k)) \ge \tau = 0.70$.

---

## 4. Technology Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, SQLite
- **Machine Learning**: PyTorch (CPU-optimized), Sentence-Transformers, FAISS-CPU (`IndexFlatIP`), Rank-BM25, NLTK
- **Heterogeneous Ingestion**: PDF, DOCX, TXT/Markdown, CSV, XLSX, JSON, source code, HTML/XML, logs, YAML/INI, and ZIP batches
- **Frontend**: React 19, Vite, Lucide Icons, Custom Vanilla CSS Glassmorphism Design System

---

## 5. Project Directory Structure

```
majorProject_f15/
│
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI entrypoint & lifespan
│   │   ├── config.py                   # Central settings, hyperparameters & paths
│   │   ├── init_corpus.py              # Automated database and index seeder
│   │   ├── api/
│   │   │   └── routes.py               # REST API endpoints
│   │   ├── database/
│   │   │   ├── models.py               # SQLAlchemy SQLite models
│   │   │   └── db.py                   # Engine & session management
│   │   ├── ingestion/
│   │   │   ├── extractor.py            # Structure-preserving document, data, code & config extractors
│   │   │   └── chunker.py              # Sentence-aware sliding-window chunker
│   │   ├── retrieval/
│   │   │   ├── bm25_retriever.py       # BM25Okapi lexical engine
│   │   │   ├── dense_retriever.py      # Sentence-BERT + FAISS engine
│   │   │   ├── fusion.py               # Weighted linear & RRF score fusion
│   │   │   └── reranker.py             # Cross-Encoder neural re-ranker
│   │   ├── feedback/
│   │   │   └── feedback_manager.py     # Explicit feedback & adaptive booster
│   │   ├── schemas/
│   │   │   └── search_schemas.py       # Pydantic request/response schemas
│   │   └── services/
│   │       ├── search_service.py       # 5-stage search orchestrator
│   │       └── ingestion_service.py    # Document ingestion & index builder
│   ├── data/                           # SQLite database & file storage
│   ├── indexes/                        # Serialized FAISS index & BM25 pickle
│   └── requirements.txt                # Python backend dependencies
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx              # Header & navigation tabs
│   │   │   ├── SearchHeader.jsx        # Hero title & sample benchmark chips
│   │   │   ├── SearchBar.jsx           # Query input, alpha slider & toggles
│   │   │   ├── PipelineVisualizer.jsx  # Real-time pipeline stage flowchart
│   │   │   ├── ResultCard.jsx          # Ranked result card & feedback buttons
│   │   │   ├── DocumentManager.jsx     # File uploader & corpus catalog
│   │   │   ├── EvaluationDashboard.jsx # IR benchmark metric suite
│   │   │   └── ArchitectureGuide.jsx   # Theoretical formulas & guide
│   │   ├── services/
│   │   │   └── api.js                  # Frontend REST API client
│   │   ├── App.jsx                     # Root React view container
│   │   └── index.css                   # Modern dark-mode glassmorphic theme
│   ├── package.json
│   └── vite.config.js
│
├── sample_data/                        # Sample corpus files (TXT, PDF, DOCX)
├── evaluation/
│   ├── metrics.py                      # Precision@K, Recall@K, MRR@K, NDCG@K, MAP
│   ├── benchmark_dataset.json          # Curated test queries & ground truth
│   └── evaluator.py                    # Multi-configuration comparative evaluator
│
├── tests/
│   └── test_retrieval_pipeline.py      # Automated unit & integration tests
│
├── run_backend.bat                     # Windows one-click backend launcher
├── run_frontend.bat                    # Windows one-click frontend launcher
├── run_all.bat                         # Start both backend and frontend
└── README.md
```

---

## 6. Installation and Setup Instructions

### Prerequisites
- **Python 3.11** installed.
- **Node.js** (v18+) and **npm** installed.

### Step 1: Clone or Navigate to Directory
```powershell
cd c:\Users\Siri A\Desktop\majorProject_f15
```

### Step 2: Create Virtual Environment and Install Dependencies
```powershell
# Create Python 3.11 virtual environment
py -3.11 -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install CPU PyTorch and backend requirements
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt
```

### Step 3: Seed the Sample Corpus
```powershell
# Create sample PDF/DOCX files and seed database
python sample_data/create_sample_files.py
python backend/app/init_corpus.py
```

### Step 4: Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 7. Running the System

### Option A: One-Click Launchers (Windows)
Double-click `run_all.bat` (or run `.\run_all.bat` in PowerShell).

### Option B: Manual Execution
**Terminal 1 (Backend):**
```powershell
.\venv\Scripts\activate
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

**Terminal 2 (Frontend):**
```powershell
cd frontend
npm run dev
```
Web Interface: [http://localhost:5173](http://localhost:5173)

---

## 8. REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/search` | `POST` | Execute 5-stage hybrid retrieval with configurable $\alpha$, re-ranking, and feedback |
| `/api/feedback` | `POST` | Record user relevance feedback (`relevant` / `not_relevant`) |
| `/api/feedback/stats` | `GET` | Get total positive and negative feedback metrics |
| `/api/documents/upload` | `POST` | Upload and index one supported heterogeneous file |
| `/api/documents/upload-batch` | `POST` | Upload multiple files or safe ZIP batches and index once |
| `/api/documents/index` | `POST` | Trigger full corpus re-indexing into BM25 and FAISS |
| `/api/documents` | `GET` | List all ingested documents, sizes, and chunk counts |
| `/api/documents/{doc_id}` | `DELETE` | Remove a document and rebuild active indexes |
| `/api/evaluation/run` | `GET` | Execute benchmark evaluation across all 5 IR configurations |
| `/api/system/status` | `GET` | System health check, loaded model names, and corpus stats |

---

## 9. Evaluation Framework & Academic Metrics

The system includes a dedicated Information Retrieval benchmark evaluation suite measuring:
- **Precision@K (P@1, P@3, P@5)**: Proportion of retrieved documents that are relevant.
- **Recall@K (R@5)**: Proportion of all relevant documents successfully retrieved.
- **Mean Reciprocal Rank (MRR@5)**: Multiplicative inverse of the rank of the first relevant document.
- **Normalized Discounted Cumulative Gain (NDCG@5)**: Measures ranking quality with logarithmic position discounting.
- **Mean Average Precision (MAP@5)**: Area under the precision-recall curve.

### Evaluated Configurations:
1. **BM25 Only** ($\alpha = 1.0$)
2. **Dense Only (Sentence-BERT + FAISS)** ($\alpha = 0.0$)
3. **Hybrid Weighted Score Fusion** ($\alpha = 0.5$)
4. **Hybrid + Neural Cross-Encoder Re-Ranking** (Proposed Standard)
5. **Adaptive Hybrid + Cross-Encoder + User Feedback** (Proposed Adaptive)
