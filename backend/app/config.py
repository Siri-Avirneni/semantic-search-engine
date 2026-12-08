import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = BACKEND_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEXES_DIR = BACKEND_DIR / "indexes"
DATABASE_URL = f"sqlite:///{DATA_DIR / 'text_intelligence.db'}"

class Settings(BaseModel):
    PROJECT_NAME: str = "Semantic Search and Retrieval Engine for Text Intelligence"
    PROJECT_SUBTITLE: str = "Dense Retrieval with Keyword Boosting and Feedback"
    VERSION: str = "1.0.0"
    
    # Models
    DENSE_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    QA_MODEL_NAME: str = "distilbert-base-cased-distilled-squad"
    EMBEDDING_DIMENSION: int = 384
    
    # Retrieval Hyperparameters
    DEFAULT_ALPHA: float = 0.5  # Weight for BM25 (1 - alpha for Dense)
    DEFAULT_TOP_K: int = 5
    CANDIDATE_POOL_SIZE: int = 20  # Candidates fetched for re-ranking
    FEEDBACK_BETA: float = 0.20    # Boost strength from historical feedback
    FEEDBACK_SIM_THRESHOLD: float = 0.70  # Min query similarity to apply feedback
    
    # Text Chunker
    CHUNK_SIZE: int = 400      # Target words/characters per chunk
    CHUNK_OVERLAP: int = 80    # Overlap between consecutive chunks
    
    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = DATA_DIR
    UPLOADS_DIR: Path = UPLOADS_DIR
    INDEXES_DIR: Path = INDEXES_DIR
    DB_PATH: Path = DATA_DIR / "text_intelligence.db"
    FAISS_INDEX_PATH: Path = INDEXES_DIR / "faiss_index.bin"
    BM25_INDEX_PATH: Path = INDEXES_DIR / "bm25_corpus.pkl"
    CHUNK_METADATA_PATH: Path = INDEXES_DIR / "chunk_meta.pkl"
    SAMPLE_DATA_DIR: Path = BASE_DIR / "sample_data"
    
    # CORS
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ]

settings = Settings()

# Ensure directories exist
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.UPLOADS_DIR, exist_ok=True)
os.makedirs(settings.INDEXES_DIR, exist_ok=True)
os.makedirs(settings.SAMPLE_DATA_DIR, exist_ok=True)
