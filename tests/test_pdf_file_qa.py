import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from app.database.db import init_db, SessionLocal
from app.database.models import Document, DocumentChunk
from app.api import routes

def test_pdf():
    init_db()
    routes.init_services()
    db = SessionLocal()
    qa_service = routes.get_qa_service()
    ingestion = routes.get_ingestion_service()

    # Find or ingest PDF
    pdf_doc = db.query(Document).filter(Document.file_type == "pdf").first()
    if not pdf_doc:
        pdf_path = Path("sample_data/incident_response_error_codes.pdf")
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        pdf_doc = ingestion.save_and_ingest_upload(db, pdf_path.name, pdf_bytes)
        print(f"Ingested PDF: {pdf_doc.title} ({pdf_doc.doc_id})")
    else:
        print(f"Found existing PDF: {pdf_doc.title} ({pdf_doc.doc_id})")

    # Ask specific questions about this PDF
    test_questions = [
        "What is the error code?",
        "What is the protocol for incident response?",
        "Executive Summary"
    ]

    for q in test_questions:
        res = qa_service.answer_question(db, pdf_doc.doc_id, q)
        print(f"\nQ: {q}")
        print(f"Direct Answer: {res['direct_answer']}")
        print(f"Confidence: {res['confidence']}")
        print(f"Latency: {res['execution_time_ms']} ms")
        print(f"Top Source (chunk {res['sources'][0]['chunk_index']}): {res['sources'][0]['content'][:120]}...")

    print("\nPDF QUESTION ANSWERING TEST COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    test_pdf()
