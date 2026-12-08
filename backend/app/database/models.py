import datetime
from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    doc_id = Column(String(64), unique=True, index=True, nullable=False)
    title = Column(String(255), nullable=False)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(32), nullable=False)  # txt, pdf, docx
    file_size_bytes = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    chunk_id = Column(String(128), unique=True, index=True, nullable=False)
    doc_id = Column(String(64), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    char_start = Column(Integer, default=0)
    char_end = Column(Integer, default=0)
    token_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    document = relationship("Document", back_populates="chunks")


class SearchFeedback(Base):
    __tablename__ = "search_feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    query_text = Column(String(512), nullable=False, index=True)
    doc_id = Column(String(64), nullable=False, index=True)
    chunk_id = Column(String(128), nullable=False, index=True)
    feedback_type = Column(String(32), nullable=False)  # "relevant" or "not_relevant"
    score_delta = Column(Float, default=1.0)  # +1.0 for relevant, -1.0 for not_relevant
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    
    id = Column(Integer, primary_key=True, index=True)
    run_name = Column(String(128), nullable=False)
    num_queries = Column(Integer, default=0)
    metrics_json = Column(Text, nullable=False)  # JSON string with P@k, R@k, MRR, NDCG
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
