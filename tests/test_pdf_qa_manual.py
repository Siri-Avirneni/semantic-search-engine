import sys
import os
sys.path.insert(0, os.path.join(os.getcwd(), 'backend'))

from app.database.db import init_db, SessionLocal
from app.database.models import Document, DocumentChunk
from app.api import routes

def run_test():
    print("Initializing DB...")
    init_db()
    print("Initializing services...")
    routes.init_services()
    qa_service = routes.get_qa_service()

    db = SessionLocal()
    doc = db.query(Document).first()
    if not doc:
        print("No document in DB, please check sample data!")
        sys.exit(1)

    print(f"Testing on Document: {doc.title} (ID: {doc.doc_id}, Type: {doc.file_type})")

    # Test 1: Document Overview
    overview = qa_service.get_document_overview(db, doc.doc_id)
    print("\n--- Document Overview ---")
    print("Suggested Categories:", overview["suggested_categories"])
    print("Suggested Questions:", overview["suggested_questions"])

    # Test 2: Category Analysis
    cat_res = qa_service.answer_question(
        db=db,
        doc_id=doc.doc_id,
        question="Executive Summary",
        category="Executive Summary"
    )
    print("\n--- Category Analysis Result ---")
    print("Direct Answer:", cat_res["direct_answer"][:200], "...")
    print("Confidence:", cat_res["confidence"])
    print("Sources count:", len(cat_res["sources"]))

    # Test 3: Specific Question
    q_res = qa_service.answer_question(
        db=db,
        doc_id=doc.doc_id,
        question="What is described in this document?",
        category=None
    )
    print("\n--- Question Answering Result ---")
    print("Question:", q_res["question"])
    print("Direct Answer:", q_res["direct_answer"][:200], "...")
    print("Confidence:", q_res["confidence"])
    print("Latency ms:", q_res["execution_time_ms"])

    print("\nALL BACKEND QA TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_test()
