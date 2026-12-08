import React, { useState, useEffect, useRef } from "react";
import {
  FileText,
  Upload,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Sliders,
  BarChart3,
  History,
  ThumbsUp,
  ThumbsDown
} from "lucide-react";
import { uploadDocumentFile, askPdfQuestion, fetchPdfOverview, fetchDocuments, sendFeedback } from "../services/api";

export default function SinglePdfQa({ onShowBenchmark = () => {} }) {
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [overview, setOverview] = useState(null);

  const [question, setQuestion] = useState("");
  const [selectedCategory, setSelectedCategory] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const [qaResult, setQaResult] = useState(null);
  const [showSources, setShowSources] = useState(true);
  const [feedbackState, setFeedbackState] = useState(null);
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackMessage, setFeedbackMessage] = useState("");

  // Hyperparameters
  const [alpha, setAlpha] = useState(0.4);
  const [enableRerank, setEnableRerank] = useState(true);
  const [enableFeedback, setEnableFeedback] = useState(true);
  const [topK, setTopK] = useState(5);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const fileInputRef = useRef(null);

  const loadDocs = async (preselectId = null) => {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      if (preselectId) {
        setSelectedDocId(preselectId);
      } else if (!selectedDocId && docs.length > 0) {
        // Find first PDF or first doc
        const pdfDoc = docs.find((d) => d.file_type === "pdf") || docs[0];
        setSelectedDocId(pdfDoc.doc_id);
      }
    } catch (err) {
      console.warn("Failed to load documents:", err.message);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  useEffect(() => {
    if (!selectedDocId) {
      setSelectedDoc(null);
      setOverview(null);
      return;
    }
    const doc = documents.find((d) => d.doc_id === selectedDocId);
    setSelectedDoc(doc || null);
    setQaResult(null);
    setFeedbackState(null);
    setFeedbackMessage("");
    setError(null);

    // Fetch overview & suggested questions
    fetchPdfOverview(selectedDocId)
      .then((data) => setOverview(data))
      .catch((err) => console.warn("Overview error:", err.message));
  }, [selectedDocId, documents]);

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setError(null);
    try {
      const res = await uploadDocumentFile(file);
      await loadDocs(res.doc_id);
      setSelectedDocId(res.doc_id);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err) {
      setError(err.message || "Failed to upload and index document.");
    } finally {
      setUploading(false);
    }
  };

  const handleAsk = async (overrideQuestion = null, overrideCat = null) => {
    const q = overrideQuestion !== null ? overrideQuestion : question;
    const cat = overrideCat !== null ? overrideCat : selectedCategory;

    if (!selectedDocId) {
      setError("Please select or upload a PDF document first.");
      return;
    }
    if (!q.trim()) {
      setError("Please type a question or select a category.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const res = await askPdfQuestion({
        doc_id: selectedDocId,
        question: q,
        category: cat,
        top_k: topK,
        alpha,
        enable_rerank: enableRerank,
        enable_feedback: enableFeedback
      });
      setQaResult(res);
      setFeedbackState(null);
      setFeedbackMessage("");
    } catch (err) {
      setError(err.message || "Failed to generate answer. Ensure backend is running.");
      setQaResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleAnswerFeedback = async (feedbackType) => {
    if (!qaResult?.sources?.length || feedbackSubmitting) return;
    setFeedbackSubmitting(true);
    setFeedbackMessage("");
    try {
      const evidence = qaResult.sources;
      await Promise.all(
        evidence.map((source) =>
          sendFeedback({
            query: qaResult.question,
            doc_id: qaResult.doc_id,
            chunk_id: source.chunk_id,
            feedback_type: feedbackType
          })
        )
      );
      setFeedbackState(feedbackType);
      setFeedbackMessage(
        feedbackType === "relevant"
          ? "Thanks — this evidence will be preferred when you ask the same or a similar question again."
          : "Thanks — this evidence will be demoted when you ask the same or a similar question again."
      );
    } catch (err) {
      setFeedbackMessage(err.message || "Could not save feedback.");
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const handleCategoryClick = (categoryName) => {
    setSelectedCategory(categoryName);
    const catQuestion = `Provide a comprehensive analysis and explanation for the category: ${categoryName}`;
    setQuestion(catQuestion);
    handleAsk(catQuestion, categoryName);
  };

  const formatBytes = (bytes) => {
    if (!bytes) return "0 B";
    const k = 1024;
    const sizes = ["B", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  };

  const renderFormattedText = (text) => {
    if (!text) return null;
    const lines = text.split("\n");
    return lines.map((line, lIdx) => {
      if (!line.trim()) return <div key={lIdx} style={{ height: "0.5rem" }} />;
      const parts = line.split(/(\*\*[^*]+\*\*)/g);
      return (
        <div key={lIdx} style={{ marginBottom: line.startsWith("•") ? "0.4rem" : "0.55rem" }}>
          {parts.map((part, pIdx) => {
            if (part.startsWith("**") && part.endsWith("**")) {
              return <strong key={pIdx} style={{ color: "#fff", fontWeight: 700 }}>{part.slice(2, -2)}</strong>;
            }
            return <span key={pIdx}>{part}</span>;
          })}
        </div>
      );
    });
  };

  return (
    <div className="single-pdf-qa-container">
      {/* Header Banner */}
      <div className="search-header-container" style={{ marginBottom: "1.5rem" }}>
        <h1 className="hero-title" style={{ fontSize: "2rem" }}>
          Single PDF Intelligence & Neural Q&A
        </h1>
        <p className="hero-subtitle">
          Upload any PDF, choose a category, or type any question. The neural reader retrieves matching evidence and synthesizes direct answers exclusively from that document.
        </p>
      </div>

      {/* Document Selection / Upload Section */}
      <div className="glass-panel" style={{ padding: "1.5rem", marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "1rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
            <div
              style={{
                width: 44,
                height: 44,
                borderRadius: "10px",
                background: "linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(168, 85, 247, 0.2))",
                border: "1px solid rgba(99, 102, 241, 0.4)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center"
              }}
            >
              <FileText size={22} color="var(--primary)" />
            </div>
            <div>
              <div style={{ fontWeight: 700, fontSize: "1rem", color: "#fff" }}>
                Active Document Context
              </div>
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                Target document for all queries, neural span extraction, and answers
              </div>
            </div>
          </div>

          {/* Upload Button & Selector */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
            <select
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
              style={{
                background: "rgba(10, 15, 29, 0.85)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-primary)",
                padding: "0.55rem 0.9rem",
                borderRadius: "8px",
                outline: "none",
                cursor: "pointer",
                maxWidth: 260
              }}
            >
              <option value="">-- Choose Uploaded Document --</option>
              {documents.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.title} ({d.file_type.toUpperCase()})
                </option>
              ))}
            </select>

            <input
              type="file"
              ref={fileInputRef}
              accept=".pdf,.txt,.docx"
              style={{ display: "none" }}
              onChange={handleFileUpload}
            />

            <button
              className="search-submit-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}
            >
              {uploading ? (
                <>
                  <RefreshCw size={16} className="spin" />
                  <span>Uploading & Indexing...</span>
                </>
              ) : (
                <>
                  <Upload size={16} />
                  <span>Upload New PDF</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Selected Document Info Badge */}
        {selectedDoc && (
          <div
            style={{
              marginTop: "1.25rem",
              padding: "0.9rem 1.25rem",
              background: "rgba(99, 102, 241, 0.08)",
              border: "1px solid rgba(99, 102, 241, 0.25)",
              borderRadius: "8px",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.75rem"
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
              <CheckCircle2 size={18} color="var(--success)" />
              <div>
                <span style={{ fontWeight: 600, color: "#fff" }}>{selectedDoc.title}</span>
                <span style={{ color: "var(--text-muted)", marginLeft: "0.5rem", fontSize: "0.85rem" }}>
                  ({selectedDoc.filename} • {formatBytes(selectedDoc.file_size_bytes)})
                </span>
              </div>
            </div>

            <div style={{ display: "flex", gap: "0.5rem", fontSize: "0.8rem" }}>
              <span className="badge" style={{ background: "rgba(59, 130, 246, 0.2)", color: "#60a5fa" }}>
                {selectedDoc.chunk_count} Chunks
              </span>
              <span className="badge" style={{ background: "rgba(16, 185, 129, 0.2)", color: "#34d399" }}>
                Ready for Q&A
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Suggested Categories Section */}
      {selectedDoc && overview && (
        <div className="glass-panel" style={{ padding: "1.25rem", marginBottom: "1.5rem" }}>
          <div style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.75rem", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Quick Analysis Categories
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
            {overview.suggested_categories.map((cat) => (
              <button
                key={cat}
                onClick={() => handleCategoryClick(cat)}
                style={{
                  background: selectedCategory === cat ? "var(--primary)" : "rgba(30, 41, 59, 0.7)",
                  color: selectedCategory === cat ? "#fff" : "var(--text-primary)",
                  border: selectedCategory === cat ? "1px solid var(--primary)" : "1px solid var(--border-subtle)",
                  padding: "0.4rem 0.8rem",
                  borderRadius: "6px",
                  fontSize: "0.8rem",
                  cursor: "pointer",
                  transition: "all 0.15s ease"
                }}
              >
                🏷️ {cat}
              </button>
            ))}
          </div>

        </div>
      )}

      {/* Main Question Input Box */}
      <div className="glass-panel search-box-card" style={{ marginBottom: "1.5rem" }}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleAsk();
          }}
        >
          <div className="search-input-group">
            <Sparkles size={20} color="var(--primary)" />
            <input
              type="text"
              className="search-input"
              placeholder={
                selectedDoc
                  ? `Ask any question or category about "${selectedDoc.title}"...`
                  : "Please upload or select a PDF first..."
              }
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={!selectedDocId}
            />
            <button
              type="submit"
              className="search-submit-btn"
              disabled={loading || !selectedDocId || !question.trim()}
            >
              {loading ? (
                <>
                  <RefreshCw size={16} className="spin" />
                  <span>Analyzing PDF...</span>
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  <span>Ask PDF</span>
                </>
              )}
            </button>
          </div>
        </form>

        {/* Optional Hyperparameters Toggle */}
        <div style={{ marginTop: "0.75rem", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <button
            type="button"
            onClick={() => setShowAdvanced(!showAdvanced)}
            style={{
              background: "none",
              border: "none",
              color: "var(--text-muted)",
              fontSize: "0.78rem",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "0.3rem"
            }}
          >
            <Sliders size={13} />
            <span>{showAdvanced ? "Hide Advanced Settings" : "Advanced Retrieval Settings"}</span>
            {showAdvanced ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>

          {selectedCategory && (
            <span style={{ fontSize: "0.78rem", color: "var(--primary)" }}>
              Active Category: <strong>{selectedCategory}</strong>
            </span>
          )}
        </div>

        {showAdvanced && (
          <div
            style={{
              marginTop: "0.75rem",
              padding: "1rem",
              borderTop: "1px solid var(--border-subtle)",
              background: "rgba(10, 15, 29, 0.45)",
              borderRadius: "0 0 8px 8px"
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.85rem" }}>
              <div>
                <div style={{ color: "#fff", fontSize: "0.9rem", fontWeight: 700 }}>Weighted Score Fusion</div>
                <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>
                  final retrieval score = α × BM25 + (1 − α) × Dense
                </div>
              </div>
              <button type="button" className="feedback-btn" onClick={onShowBenchmark}>
                <BarChart3 size={14} />
                View IR Benchmark
              </button>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "1rem", alignItems: "center" }}>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem", fontSize: "0.78rem" }}>
                  <span style={{ color: "#60a5fa", fontWeight: 700 }}>{Math.round((1 - alpha) * 100)}% Dense Semantic</span>
                  <span style={{ color: "#f59e0b", fontWeight: 700 }}>{Math.round(alpha * 100)}% BM25 Keyword</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={alpha}
                  onChange={(e) => setAlpha(parseFloat(e.target.value))}
                  className="alpha-slider"
                  aria-label="BM25 fusion weight"
                />
              </div>

              <label className="advanced-option">
                <input type="checkbox" checked={enableRerank} onChange={(e) => setEnableRerank(e.target.checked)} />
                <span>Cross-Encoder Re-rank</span>
              </label>

              <label className="advanced-option" title="Use earlier ratings for this or similar questions">
                <input type="checkbox" checked={enableFeedback} onChange={(e) => setEnableFeedback(e.target.checked)} />
                <History size={14} color={enableFeedback ? "var(--success)" : "var(--text-muted)"} />
                <span>Learn from Feedback</span>
              </label>

              <label className="advanced-option">
                <span>Evidence chunks</span>
                <select value={topK} onChange={(e) => setTopK(parseInt(e.target.value, 10))}>
                  <option value="3">3</option>
                  <option value="5">5</option>
                  <option value="10">10</option>
                </select>
              </label>
            </div>
          </div>
        )}
      </div>

      {/* Error Alert */}
      {error && (
        <div
          style={{
            padding: "1rem 1.25rem",
            background: "rgba(239, 68, 68, 0.15)",
            border: "1px solid rgba(239, 68, 68, 0.4)",
            borderRadius: "var(--radius-md)",
            color: "var(--danger)",
            display: "flex",
            alignItems: "center",
            gap: "0.75rem",
            marginBottom: "1.5rem"
          }}
        >
          <AlertCircle size={20} />
          <span>{error}</span>
        </div>
      )}

      {/* Loading State */}
      {loading && (
        <div style={{ padding: "3rem", textAlign: "center", color: "var(--text-secondary)" }}>
          <RefreshCw size={32} className="spin" style={{ margin: "0 auto 1rem auto", color: "var(--primary)" }} />
          <div style={{ fontWeight: 600, fontSize: "1.1rem", color: "#fff" }}>
            Analyzing Document & Synthesizing Answer...
          </div>
          <div style={{ fontSize: "0.85rem", color: "var(--text-muted)", marginTop: "6px" }}>
            Scoping to {selectedDoc?.title || "PDF"} • BM25 + FAISS + Cross-Encoder + Neural QA Reader
          </div>
        </div>
      )}

      {/* Q&A Result Presentation */}
      {!loading && qaResult && (
        <section className="qa-result-section">
          {/* Main Answer Card */}
          <div
            className="glass-panel"
            style={{
              padding: "1.75rem",
              marginBottom: "1.5rem",
              border: "1px solid rgba(99, 102, 241, 0.4)",
              background: "linear-gradient(180deg, rgba(15, 23, 42, 0.85) 0%, rgba(30, 27, 75, 0.25) 100%)"
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "1rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
                <div
                  style={{
                    padding: "0.4rem",
                    borderRadius: "8px",
                    background: "rgba(99, 102, 241, 0.2)",
                    color: "var(--primary)"
                  }}
                >
                  <Sparkles size={18} />
                </div>
                <div>
                  <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
                    Synthesized Model Answer
                  </div>
                  <div style={{ fontSize: "0.95rem", fontWeight: 600, color: "#fff" }}>
                    &ldquo;{qaResult.question}&rdquo;
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
                <span
                  style={{
                    fontSize: "0.8rem",
                    padding: "0.3rem 0.6rem",
                    borderRadius: "6px",
                    background: qaResult.confidence >= 0.7 ? "rgba(16, 185, 129, 0.2)" : "rgba(245, 158, 11, 0.2)",
                    color: qaResult.confidence >= 0.7 ? "#34d399" : "#fbbf24",
                    fontWeight: 700,
                    border: qaResult.confidence >= 0.7 ? "1px solid rgba(16, 185, 129, 0.4)" : "1px solid rgba(245, 158, 11, 0.4)"
                  }}
                >
                  Confidence: {Math.round(qaResult.confidence * 100)}%
                </span>
                <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                  {qaResult.execution_time_ms} ms
                </span>
              </div>
            </div>

            {/* Direct Answer Text */}
            <div
              style={{
                fontSize: "1.05rem",
                lineHeight: 1.65,
                color: "#f1f5f9",
                padding: "1rem 1.25rem",
                background: "rgba(15, 23, 42, 0.6)",
                borderRadius: "8px",
                borderLeft: "4px solid var(--primary)",
                marginBottom: "1.25rem"
              }}
            >
              {renderFormattedText(qaResult.direct_answer)}
            </div>

            {qaResult.feedback_applied && (
              <div className="feedback-learning-note">
                <History size={14} />
                Previous feedback for this or a similar question influenced the evidence ranking.
              </div>
            )}

            {/* Key Extracted Points */}
            {qaResult.key_points && qaResult.key_points.length > 0 && (
              <div style={{ marginTop: "1rem" }}>
                <div style={{ fontSize: "0.85rem", fontWeight: 700, color: "var(--text-secondary)", marginBottom: "0.6rem" }}>
                  Key Thematic Findings from this Document:
                </div>
                <ul style={{ paddingLeft: "1.25rem", margin: 0, color: "var(--text-primary)", fontSize: "0.92rem", lineHeight: 1.6 }}>
                  {qaResult.key_points.map((pt, i) => (
                    <li key={i} style={{ marginBottom: "0.4rem" }}>
                      {pt}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="answer-feedback-row">
              <div>
                <div style={{ color: "#fff", fontWeight: 600, fontSize: "0.85rem" }}>Was this answer useful?</div>
                <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>Your rating tunes the evidence ranking for the next matching question.</div>
              </div>
              <div className="feedback-actions">
                <button
                  type="button"
                  className={`feedback-btn ${feedbackState === "relevant" ? "active-relevant" : ""}`}
                  onClick={() => handleAnswerFeedback("relevant")}
                  disabled={feedbackSubmitting || !qaResult.sources.length}
                >
                  <ThumbsUp size={14} /> Helpful
                </button>
                <button
                  type="button"
                  className={`feedback-btn ${feedbackState === "not_relevant" ? "active-not-relevant" : ""}`}
                  onClick={() => handleAnswerFeedback("not_relevant")}
                  disabled={feedbackSubmitting || !qaResult.sources.length}
                >
                  <ThumbsDown size={14} /> Not helpful
                </button>
              </div>
            </div>
            {feedbackMessage && <div className="feedback-message">{feedbackMessage}</div>}
          </div>

          {/* Collapsible Source Passages from this PDF */}
          <div className="glass-panel" style={{ padding: "1.25rem" }}>
            <div
              onClick={() => setShowSources(!showSources)}
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                cursor: "pointer",
                userSelect: "none"
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <BookOpen size={18} color="var(--primary)" />
                <span style={{ fontWeight: 700, fontSize: "0.95rem", color: "#fff" }}>
                  Evidence & Source Passages from &ldquo;{qaResult.document_title}&rdquo; ({qaResult.sources.length})
                </span>
              </div>
              <button
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--text-muted)",
                  cursor: "pointer"
                }}
              >
                {showSources ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
              </button>
            </div>

            {showSources && (
              <div style={{ marginTop: "1rem", display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                {qaResult.sources.map((src, idx) => (
                  <div
                    key={src.chunk_id || idx}
                    style={{
                      padding: "1rem",
                      background: "rgba(10, 15, 29, 0.7)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: "8px"
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        marginBottom: "0.5rem",
                        fontSize: "0.8rem"
                      }}
                    >
                      <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>
                        Section / Chunk #{src.chunk_index + 1}
                      </span>
                      <div style={{ display: "flex", gap: "0.5rem" }}>
                        <span className="badge" style={{ background: "rgba(245, 158, 11, 0.12)", color: "#fbbf24" }}>
                          BM25 {src.bm25_score}
                        </span>
                        <span className="badge" style={{ background: "rgba(59, 130, 246, 0.12)", color: "#60a5fa" }}>
                          Dense {src.dense_score}
                        </span>
                        <span className="badge" style={{ background: "rgba(168, 85, 247, 0.12)", color: "#c084fc" }}>
                          Fused {src.fused_score}
                        </span>
                        {Math.abs(src.feedback_boost || 0) > 0.00001 && (
                          <span className="badge" style={{ background: "rgba(16, 185, 129, 0.12)", color: src.feedback_boost > 0 ? "#34d399" : "#f87171" }}>
                            Feedback {src.feedback_boost > 0 ? "+" : ""}{src.feedback_boost}
                          </span>
                        )}
                        <span className="badge" style={{ background: "rgba(99, 102, 241, 0.15)", color: "var(--primary)" }}>
                          Relevance: {src.relevance_score}
                        </span>
                        <span className="badge" style={{ background: "rgba(148, 163, 184, 0.15)", color: "var(--text-muted)" }}>
                          Source: {src.retrieval_source}
                        </span>
                      </div>
                    </div>
                    <p style={{ margin: 0, fontSize: "0.88rem", color: "var(--text-primary)", lineHeight: 1.55 }}>
                      {src.content}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
