import React, { useState } from "react";
import { ThumbsUp, ThumbsDown, Info, FileText, CheckCircle2, Award } from "lucide-react";
import { sendFeedback } from "../services/api";

export default function ResultCard({ result, query, onFeedbackGiven }) {
  const [feedbackState, setFeedbackState] = useState(null); // 'relevant' | 'not_relevant' | null
  const [submitting, setSubmitting] = useState(false);

  const handleFeedback = async (type) => {
    if (submitting) return;
    setSubmitting(true);
    try {
      await sendFeedback({
        query,
        doc_id: result.doc_id,
        chunk_id: result.chunk_id,
        feedback_type: type
      });
      setFeedbackState(type);
      if (onFeedbackGiven) {
        onFeedbackGiven(result.chunk_id, type);
      }
    } catch (err) {
      console.error("Feedback error:", err);
    } finally {
      setSubmitting(false);
    }
  };

  const isTopRank = result.rank === 1;

  return (
    <article className="result-card">
      <div className="result-top-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <div className={`rank-badge ${isTopRank ? "top-rank" : ""}`}>
            {isTopRank ? <Award size={16} /> : `#${result.rank}`}
          </div>
          <h2 className="result-title">{result.title}</h2>
        </div>

        <div className="result-source-tags">
          {result.retrieval_sources.includes("bm25") && (
            <span className="source-tag bm25">BM25 Match</span>
          )}
          {result.retrieval_sources.includes("dense") && (
            <span className="source-tag dense">Dense Semantic</span>
          )}
          <span className="source-tag">
            <FileText size={10} style={{ display: 'inline', marginRight: '3px' }} />
            {result.doc_id}
          </span>
        </div>
      </div>

      {/* Snippet */}
      <p className="result-snippet">{result.content}</p>

      {/* Score Breakdown Strip */}
      <div className="score-breakdown-strip">
        <div className="score-chip">
          <span className="score-chip-label">Final Score:</span>
          <span className="score-chip-val highlight" style={{ fontSize: '0.9rem' }}>
            {result.final_score.toFixed(4)}
          </span>
        </div>

        <span style={{ color: 'var(--border-subtle)' }}>|</span>

        <div className="score-chip">
          <span className="score-chip-label">BM25 Norm:</span>
          <span className="score-chip-val">{result.bm25_score.toFixed(3)}</span>
        </div>

        <div className="score-chip">
          <span className="score-chip-label">Dense Cosine:</span>
          <span className="score-chip-val">{result.dense_score.toFixed(3)}</span>
        </div>

        <div className="score-chip">
          <span className="score-chip-label">Fused:</span>
          <span className="score-chip-val">{result.fused_score.toFixed(3)}</span>
        </div>

        {result.cross_encoder_score > 0 && (
          <div className="score-chip">
            <span className="score-chip-label">Cross-Encoder:</span>
            <span className="score-chip-val">{result.cross_encoder_score.toFixed(3)}</span>
          </div>
        )}

        {result.feedback_boost !== 0 && (
          <div className="score-chip">
            <span className="score-chip-label">Feedback:</span>
            <span className={`score-chip-val ${result.feedback_boost > 0 ? "boost-pos" : "boost-neg"}`}>
              {result.feedback_boost > 0 ? `+${result.feedback_boost.toFixed(3)}` : result.feedback_boost.toFixed(3)}
            </span>
          </div>
        )}
      </div>

      {/* Natural Language Explanation Box */}
      {result.explanation && (
        <div className="result-explanation-box">
          <Info size={14} style={{ display: 'inline', marginRight: '6px', verticalAlign: 'middle', color: 'var(--primary)' }} />
          <span>{result.explanation}</span>
        </div>
      )}

      {/* Footer & Relevance Feedback Buttons */}
      <div className="result-footer">
        <span className="chunk-id-tag">ID: {result.chunk_id}</span>

        <div className="feedback-actions">
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Relevance Feedback:</span>
          
          <button
            className={`feedback-btn ${feedbackState === "relevant" ? "active-relevant" : ""}`}
            onClick={() => handleFeedback("relevant")}
            disabled={submitting}
            title="Mark this document chunk as relevant for this query"
          >
            <ThumbsUp size={13} />
            <span>Relevant</span>
          </button>

          <button
            className={`feedback-btn ${feedbackState === "not_relevant" ? "active-not-relevant" : ""}`}
            onClick={() => handleFeedback("not_relevant")}
            disabled={submitting}
            title="Mark this document chunk as not relevant"
          >
            <ThumbsDown size={13} />
            <span>Not Relevant</span>
          </button>
        </div>
      </div>
    </article>
  );
}
