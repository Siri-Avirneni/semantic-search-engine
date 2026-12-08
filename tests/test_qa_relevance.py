import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "backend"))

from app.services.qa_service import QAService


def test_relevance_gate_rejects_unrelated_question():
    result = QAService._document_relevance(
        "Who won the cricket world cup in 2011?",
        "Education Technical Skills Projects Python React databases",
        [{"dense_raw_score": 0.09, "cross_encoder_score": 0.00001}],
    )

    assert result["is_relevant"] is False


def test_relevance_gate_accepts_document_question():
    result = QAService._document_relevance(
        "What technical skills are listed?",
        "Technical Skills Python C++ React databases and cloud technologies",
        [{"dense_raw_score": 0.34, "cross_encoder_score": 0.23}],
    )

    assert result["is_relevant"] is True
    assert result["evidence_strength"] > 0.5


def test_semantic_evidence_accepts_a_paraphrase_without_word_overlap():
    result = QAService._document_relevance(
        "How did the applicant solve customer problems?",
        "Implemented an automated support workflow for enterprise users.",
        [{"dense_raw_score": 0.28, "cross_encoder_score": 0.08}],
    )

    assert result["is_relevant"] is True
