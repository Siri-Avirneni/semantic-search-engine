from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User search query")
    alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="Fusion weight (1.0 = pure BM25, 0.0 = pure Dense)")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")
    enable_rerank: bool = Field(default=True, description="Apply neural Cross-Encoder re-ranking")
    enable_feedback: bool = Field(default=True, description="Apply historical feedback score adjustments")
    candidate_pool_size: int = Field(default=20, ge=5, le=100, description="Number of candidates retrieved before re-ranking")
    doc_id: Optional[str] = Field(default=None, description="Optional document ID to restrict search scope")

class SearchResultItem(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    content: str
    char_start: int = 0
    char_end: int = 0
    bm25_raw_score: Optional[float] = 0.0
    bm25_score: float = 0.0
    dense_raw_score: Optional[float] = 0.0
    dense_score: float = 0.0
    fused_score: float = 0.0
    cross_encoder_score: Optional[float] = 0.0
    reranked_score: Optional[float] = 0.0
    feedback_boost: float = 0.0
    final_score: float
    retrieval_sources: List[str] = []
    explanation: str

class SearchResponse(BaseModel):
    query: str
    alpha: float
    total_results: int
    execution_time_ms: float
    pipeline_stages: Dict[str, bool]
    results: List[SearchResultItem]

class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1)
    doc_id: str
    chunk_id: str
    feedback_type: str = Field(..., pattern="^(relevant|not_relevant)$")

class FeedbackResponse(BaseModel):
    status: str
    feedback_id: int
    message: str

class DocumentSummary(BaseModel):
    id: int
    doc_id: str
    title: str
    filename: str
    file_type: str
    file_size_bytes: int
    chunk_count: int
    created_at: str

class BatchUploadResponse(BaseModel):
    status: str
    documents: List[DocumentSummary]
    total_files: int
    total_chunks: int
    message: str

class IndexResponse(BaseModel):
    status: str
    total_documents: int
    total_chunks: int
    faiss_vectors: int
    bm25_entries: int
    message: str

class SystemStatusResponse(BaseModel):
    status: str
    version: str
    total_documents: int
    total_chunks: int
    dense_model: str
    reranker_model: str
    models_loaded: bool
    index_ready: bool
    feedback_count: int

class PdfQaRequest(BaseModel):
    doc_id: str = Field(..., description="Target document ID for the single PDF")
    question: str = Field(..., min_length=1, description="Question or category query")
    category: Optional[str] = Field(default=None, description="Optional category filter/focus")
    top_k: int = Field(default=5, ge=1, le=20, description="Top evidence chunks to consider")
    alpha: float = Field(default=0.4, ge=0.0, le=1.0, description="BM25 vs Dense weight")
    enable_rerank: bool = Field(default=True, description="Enable cross-encoder reranking")
    enable_feedback: bool = Field(default=True, description="Use saved relevance feedback for repeated/similar questions")

class PdfSourceItem(BaseModel):
    chunk_id: str
    chunk_index: int
    content: str
    relevance_score: float
    retrieval_source: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    fused_score: float = 0.0
    feedback_boost: float = 0.0
    char_start: int = 0
    char_end: int = 0

class PdfQaResponse(BaseModel):
    doc_id: str
    document_title: str
    filename: str
    question: str
    category: Optional[str] = None
    direct_answer: str
    confidence: float
    key_points: List[str] = []
    sources: List[PdfSourceItem] = []
    feedback_applied: bool = False
    pipeline_stages: Dict[str, bool] = {}
    execution_time_ms: float

class PdfOverviewResponse(BaseModel):
    doc_id: str
    title: str
    filename: str
    file_type: str
    chunk_count: int
    suggested_categories: List[str]
    suggested_questions: List[str]
