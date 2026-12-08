import os
import sys
from pathlib import Path

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.config import settings
from app.database.db import init_db, SessionLocal
from app.database.models import Document
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.services.ingestion_service import IngestionService
from app.ingestion.extractor import DocumentExtractor

def seed_sample_corpus():
    """
    Ingests all sample documents from sample_data/ into SQLite and builds BM25 and FAISS indexes.
    """
    print("Initializing Database...")
    init_db()
    
    db = SessionLocal()
    try:
        # Check if already seeded
        doc_count = db.query(Document).count()
        if doc_count > 0:
            print(f"Corpus already initialized with {doc_count} documents. Re-indexing...")
        else:
            print("Corpus is empty. Ingesting sample documents from sample_data/...")

        bm25_retriever = BM25Retriever()
        dense_retriever = DenseRetriever()
        ingestion = IngestionService(bm25_retriever=bm25_retriever, dense_retriever=dense_retriever)

        # Ingest all files from sample_data
        sample_dir = settings.SAMPLE_DATA_DIR
        for item in sample_dir.iterdir():
            if item.is_file() and item.suffix.lower() in DocumentExtractor.SUPPORTED_EXTENSIONS:
                # Check if already in DB
                existing = db.query(Document).filter(Document.filename == item.name).first()
                if not existing:
                    print(f"Ingesting: {item.name}...")
                    try:
                        doc, chunks = ingestion.process_file(db, item)
                        print(f"  -> Ingested '{doc.title}' ({len(chunks)} chunks)")
                    except Exception as e:
                        print(f"  -> Error ingesting {item.name}: {e}")

        # Rebuild all indexes
        stats = ingestion.rebuild_indexes(db)
        print(f"Indexing complete! Stats: {stats}")
    finally:
        db.close()

if __name__ == "__main__":
    seed_sample_corpus()
