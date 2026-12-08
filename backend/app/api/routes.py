import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from sqlalchemy.orm import Session
from app.config import settings
from app.database.db import get_db
from app.database.models import Document, DocumentChunk
from app.schemas.search_schemas import (
    SearchRequest,
    SearchResponse,
    FeedbackRequest,
    FeedbackResponse,
    DocumentSummary,
    IndexResponse,
    SystemStatusResponse,
    PdfQaRequest,
    PdfQaResponse,
    PdfOverviewResponse,
    BatchUploadResponse,
)
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.feedback.feedback_manager import FeedbackManager
from app.services.search_service import SearchService
from app.services.ingestion_service import IngestionService
from app.services.qa_service import QAService
from app.ingestion.extractor import DocumentExtractor

router = APIRouter(prefix="/api", tags=["Search & Text Intelligence"])

# Global singleton instances initialized during lifespan
_bm25_retriever: Optional[BM25Retriever] = None
_dense_retriever: Optional[DenseRetriever] = None
_reranker: Optional[CrossEncoderReranker] = None
_feedback_manager: Optional[FeedbackManager] = None
_search_service: Optional[SearchService] = None
_ingestion_service: Optional[IngestionService] = None
_qa_service: Optional[QAService] = None

def init_services():
    """Initialize singleton model instances and services."""
    global _bm25_retriever, _dense_retriever, _reranker, _feedback_manager, _search_service, _ingestion_service, _qa_service
    _bm25_retriever = BM25Retriever()
    _dense_retriever = DenseRetriever()
    _reranker = CrossEncoderReranker()
    _feedback_manager = FeedbackManager(dense_retriever=_dense_retriever)
    _search_service = SearchService(
        bm25_retriever=_bm25_retriever,
        dense_retriever=_dense_retriever,
        reranker=_reranker,
        feedback_manager=_feedback_manager
    )
    _ingestion_service = IngestionService(
        bm25_retriever=_bm25_retriever,
        dense_retriever=_dense_retriever
    )
    _qa_service = QAService(
        bm25_retriever=_bm25_retriever,
        dense_retriever=_dense_retriever,
        reranker=_reranker,
        feedback_manager=_feedback_manager
    )

def get_search_service() -> SearchService:
    if not _search_service:
        raise HTTPException(status_code=503, detail="Search service not initialized.")
    return _search_service

def get_ingestion_service() -> IngestionService:
    if not _ingestion_service:
        raise HTTPException(status_code=503, detail="Ingestion service not initialized.")
    return _ingestion_service

def get_feedback_manager() -> FeedbackManager:
    if not _feedback_manager:
        raise HTTPException(status_code=503, detail="Feedback manager not initialized.")
    return _feedback_manager

def get_qa_service() -> QAService:
    if not _qa_service:
        raise HTTPException(status_code=503, detail="QA service not initialized.")
    return _qa_service



@router.post("/search", response_model=SearchResponse)
def execute_search(
    req: SearchRequest,
    db: Session = Depends(get_db),
    search_service: SearchService = Depends(get_search_service)
):
    """
    Execute 5-stage hybrid retrieval search query.
    """
    res = search_service.search(
        db=db,
        query=req.query,
        alpha=req.alpha,
        top_k=req.top_k,
        enable_rerank=req.enable_rerank,
        enable_feedback=req.enable_feedback,
        candidate_pool_size=req.candidate_pool_size,
        doc_id=req.doc_id
    )
    return res


@router.post("/pdf/ask", response_model=PdfQaResponse)
def ask_single_pdf(
    req: PdfQaRequest,
    db: Session = Depends(get_db),
    qa_service: QAService = Depends(get_qa_service)
):
    """
    Execute dedicated single-PDF Question Answering & Category Analysis.
    Combines hybrid retrieval strictly on doc_id, neural span extraction,
    and thematic point synthesis.
    """
    try:
        ans = qa_service.answer_question(
            db=db,
            doc_id=req.doc_id,
            question=req.question,
            category=req.category,
            top_k=req.top_k,
            alpha=req.alpha,
            enable_rerank=req.enable_rerank,
            enable_feedback=req.enable_feedback
        )
        return ans
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QA execution failed: {str(e)}")


@router.get("/pdf/{doc_id}/overview", response_model=PdfOverviewResponse)
def get_single_pdf_overview(
    doc_id: str,
    db: Session = Depends(get_db),
    qa_service: QAService = Depends(get_qa_service)
):
    """
    Inspect an uploaded document/PDF and return suggested categories and questions.
    """
    try:
        overview = qa_service.get_document_overview(db=db, doc_id=doc_id)
        return overview
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to inspect PDF: {str(e)}")


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    req: FeedbackRequest,
    db: Session = Depends(get_db),
    fb_manager: FeedbackManager = Depends(get_feedback_manager)
):
    """
    Record user relevance feedback (Relevant / Not Relevant) for a query and document chunk.
    """
    record = fb_manager.record_feedback(
        db=db,
        query=req.query,
        doc_id=req.doc_id,
        chunk_id=req.chunk_id,
        feedback_type=req.feedback_type
    )
    return {
        "status": "success",
        "feedback_id": record["id"],
        "message": f"Feedback '{req.feedback_type}' saved for chunk {req.chunk_id}."
    }


@router.get("/feedback/stats")
def get_feedback_statistics(
    db: Session = Depends(get_db),
    fb_manager: FeedbackManager = Depends(get_feedback_manager)
):
    """
    Get summary counts of positive and negative user feedback.
    """
    return fb_manager.get_feedback_stats(db)


@router.get("/feedback/list")
def list_recent_feedback(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    fb_manager: FeedbackManager = Depends(get_feedback_manager)
):
    """
    Get recent feedback records.
    """
    return fb_manager.get_all_feedback(db, limit=limit)


@router.post("/documents/upload", response_model=DocumentSummary)
async def upload_document(
    file: UploadFile = File(...),
    custom_title: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    ingestion: IngestionService = Depends(get_ingestion_service)
):
    """
    Upload and immediately parse/index one supported document.
    """
    allowed_exts = DocumentExtractor.SUPPORTED_EXTENSIONS
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Supported: {', '.join(sorted(allowed_exts))}."
        )

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        doc = ingestion.save_and_ingest_upload(
            db=db,
            filename=file.filename,
            file_bytes=file_bytes,
            custom_title=custom_title,
        )
        return {
            "id": doc.id,
            "doc_id": doc.doc_id,
            "title": doc.title,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "file_size_bytes": doc.file_size_bytes,
            "chunk_count": doc.chunk_count,
            "created_at": doc.created_at.isoformat() if doc.created_at else ""
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")


@router.post("/documents/upload-batch", response_model=BatchUploadResponse)
async def upload_document_batch(
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    ingestion: IngestionService = Depends(get_ingestion_service),
):
    """Upload multiple heterogeneous files or ZIP archives and index them together."""
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one file.")
    uploads = []
    allowed = DocumentExtractor.SUPPORTED_EXTENSIONS | {".zip"}
    for file in files:
        extension = Path(file.filename or "").suffix.lower()
        if extension not in allowed:
            raise HTTPException(status_code=400, detail=f"Unsupported file type '{extension}'.")
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail=f"'{file.filename}' is empty.")
        uploads.append((file.filename or "upload", payload))
    try:
        documents = ingestion.ingest_many(db, uploads)
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest files: {exc}")

    summaries = [{
        "id": doc.id, "doc_id": doc.doc_id, "title": doc.title,
        "filename": doc.filename, "file_type": doc.file_type,
        "file_size_bytes": doc.file_size_bytes, "chunk_count": doc.chunk_count,
        "created_at": doc.created_at.isoformat() if doc.created_at else "",
    } for doc in documents]
    total_chunks = sum(doc.chunk_count for doc in documents)
    return {
        "status": "success", "documents": summaries,
        "total_files": len(documents), "total_chunks": total_chunks,
        "message": f"Indexed {len(documents)} files into {total_chunks} searchable chunks.",
    }


@router.post("/documents/index", response_model=IndexResponse)
def trigger_corpus_reindex(
    db: Session = Depends(get_db),
    ingestion: IngestionService = Depends(get_ingestion_service)
):
    """
    Rebuild both BM25 and FAISS vector indexes across all documents in the database.
    """
    stats = ingestion.rebuild_indexes(db)
    return {
        "status": "success",
        "total_documents": stats["total_documents"],
        "total_chunks": stats["total_chunks"],
        "faiss_vectors": stats["faiss_vectors"],
        "bm25_entries": stats["bm25_entries"],
        "message": f"Successfully indexed {stats['total_chunks']} chunks into BM25 and FAISS."
    }


@router.get("/documents", response_model=List[DocumentSummary])
def list_documents(db: Session = Depends(get_db)):
    """
    List all ingested documents.
    """
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [
        {
            "id": d.id,
            "doc_id": d.doc_id,
            "title": d.title,
            "filename": d.filename,
            "file_type": d.file_type,
            "file_size_bytes": d.file_size_bytes,
            "chunk_count": d.chunk_count,
            "created_at": d.created_at.isoformat() if d.created_at else ""
        }
        for d in docs
    ]


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: str,
    db: Session = Depends(get_db),
    ingestion: IngestionService = Depends(get_ingestion_service)
):
    """
    Delete a document and its chunks, and re-index the remaining corpus.
    """
    success = ingestion.delete_document(db, doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "success", "message": f"Document {doc_id} deleted and index refreshed."}


@router.get("/evaluation/run")
def run_evaluation_benchmark(db: Session = Depends(get_db)):
    """
    Execute benchmark evaluation comparing:
      1. BM25 Only
      2. Dense Retrieval Only
      3. Hybrid Weighted Score Fusion
      4. Hybrid + Cross-Encoder
      5. Hybrid + Cross-Encoder + Feedback
    """
    # Uvicorn is normally launched with ``backend`` as its working directory,
    # while the academic evaluation package lives at the project root. Make
    # that location importable without depending on how the server was started.
    project_root = str(settings.BASE_DIR)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    try:
        import importlib
        evaluator_module = importlib.import_module("evaluation.evaluator")
        evaluator_module = importlib.reload(evaluator_module)
        evaluator = evaluator_module.IREvaluator()
        return evaluator.run_benchmark(db)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"IR benchmark execution failed: {exc}",
        ) from exc


@router.get("/system/status", response_model=SystemStatusResponse)
def get_system_status(db: Session = Depends(get_db)):
    """
    Get system health, loaded model information, corpus metrics, and index readiness.
    """
    doc_count = db.query(Document).count()
    chunk_count = db.query(DocumentChunk).count()
    fb_count = _feedback_manager.get_feedback_stats(db)["total_feedback_count"] if _feedback_manager else 0
    
    dense_loaded = _dense_retriever is not None and _dense_retriever.model is not None
    reranker_loaded = _reranker is not None and _reranker.model is not None
    index_ready = (
        _dense_retriever is not None
        and _dense_retriever.index is not None
        and _dense_retriever.index.ntotal > 0
    )

    return {
        "status": "online",
        "version": settings.VERSION,
        "total_documents": doc_count,
        "total_chunks": chunk_count,
        "dense_model": settings.DENSE_MODEL_NAME,
        "reranker_model": settings.RERANKER_MODEL_NAME,
        "models_loaded": dense_loaded and reranker_loaded,
        "index_ready": index_ready,
        "feedback_count": fb_count
    }
