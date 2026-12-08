import uuid
import io
import re
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sqlalchemy.orm import Session
from app.config import settings
from app.database.models import Document, DocumentChunk
from app.ingestion.extractor import DocumentExtractor
from app.ingestion.chunker import TextChunker
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever

class IngestionService:
    """
    Manages document intake, text extraction, chunking, database persistence,
    and index building for BM25 and FAISS dense retriever.
    """

    def __init__(self, bm25_retriever: BM25Retriever, dense_retriever: DenseRetriever):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.extractor = DocumentExtractor()
        self.chunker = TextChunker()

    def process_file(self, db: Session, file_path: Path, custom_title: str = None) -> Tuple[Document, List[DocumentChunk]]:
        """
        Extracts, chunks, and persists a single file.
        """
        text, metadata = self.extractor.extract(file_path)
        if not text:
            raise ValueError(f"Extracted content from {file_path.name} is empty.")

        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        title = custom_title or file_path.stem.replace("_", " ").replace("-", " ").title()
        file_size = file_path.stat().st_size if file_path.exists() else len(text.encode("utf-8"))
        file_type = file_path.suffix.lstrip(".").lower() or "txt"

        # Generate chunks
        raw_chunks = self.chunker.chunk_text(doc_id=doc_id, title=title, text=text)

        # Create Document record
        doc_record = Document(
            doc_id=doc_id,
            title=title,
            filename=file_path.name,
            file_type=file_type,
            file_size_bytes=file_size,
            chunk_count=len(raw_chunks),
        )
        db.add(doc_record)

        # Create Chunk records
        chunk_records = []
        for rc in raw_chunks:
            chunk_record = DocumentChunk(
                chunk_id=rc["chunk_id"],
                doc_id=doc_id,
                chunk_index=rc["chunk_index"],
                title=title,
                content=rc["content"],
                char_start=rc["char_start"],
                char_end=rc["char_end"],
                token_count=rc["token_count"],
            )
            db.add(chunk_record)
            chunk_records.append(chunk_record)

        db.commit()
        db.refresh(doc_record)
        return doc_record, chunk_records

    @staticmethod
    def _safe_filename(filename: str) -> str:
        """Strip paths and unsafe characters from a client-supplied filename."""
        basename = Path(filename or "upload").name
        cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", basename).strip(" .")
        return cleaned or f"upload_{uuid.uuid4().hex[:8]}.txt"

    def save_and_ingest_upload(
        self, db: Session, filename: str, file_bytes: bytes, rebuild: bool = True,
        custom_title: str = None,
    ) -> Document:
        """
        Save an uploaded file to disk and ingest it.
        """
        filename = self._safe_filename(filename)
        target_path = settings.UPLOADS_DIR / filename
        if target_path.exists():
            target_path = settings.UPLOADS_DIR / f"{target_path.stem}_{uuid.uuid4().hex[:6]}{target_path.suffix}"
        with open(target_path, "wb") as f:
            f.write(file_bytes)

        doc_record, _ = self.process_file(db, target_path, custom_title=custom_title)
        if rebuild:
            self.rebuild_indexes(db)
        return doc_record

    def ingest_many(self, db: Session, uploads: List[Tuple[str, bytes]]) -> List[Document]:
        """Ingest multiple uploads (including ZIP contents) and rebuild once."""
        expanded: List[Tuple[str, bytes]] = []
        for filename, payload in uploads:
            if Path(filename).suffix.lower() != ".zip":
                expanded.append((filename, payload))
                continue
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                for member in archive.infolist():
                    member_path = Path(member.filename)
                    if member.is_dir() or member_path.suffix.lower() not in self.extractor.SUPPORTED_EXTENSIONS:
                        continue
                    # Only the basename is persisted, preventing archive path traversal.
                    expanded.append((member_path.name, archive.read(member)))

        if not expanded:
            raise ValueError("No supported files were found in the upload.")

        documents = [self.save_and_ingest_upload(db, name, data, rebuild=False) for name, data in expanded]
        self.rebuild_indexes(db)
        return documents

    def rebuild_indexes(self, db: Session) -> Dict[str, int]:
        """
        Fetch all chunks from database and rebuild both BM25 and FAISS indexes.
        """
        all_chunks = db.query(DocumentChunk).all()
        chunks_payload = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.title,
                "content": c.content,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "token_count": c.token_count,
            }
            for c in all_chunks
        ]

        print(f"[IngestionService] Rebuilding indexes for {len(chunks_payload)} chunks...")
        
        # Build BM25
        self.bm25_retriever.build_index(chunks_payload)
        
        # Build FAISS Dense Index
        self.dense_retriever.build_index(chunks_payload)

        return {
            "total_documents": db.query(Document).count(),
            "total_chunks": len(chunks_payload),
            "faiss_vectors": self.dense_retriever.index.ntotal if self.dense_retriever.index else 0,
            "bm25_entries": len(self.bm25_retriever.corpus_chunks),
        }

    def delete_document(self, db: Session, doc_id: str) -> bool:
        """
        Remove a document and its chunks from the database and rebuild indexes.
        """
        doc = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not doc:
            return False

        db.delete(doc)
        db.commit()
        self.rebuild_indexes(db)
        return True
