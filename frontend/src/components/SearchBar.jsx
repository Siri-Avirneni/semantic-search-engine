import React, { useRef } from "react";
import { Search, Sliders, Cpu, History, RefreshCw, FileText, Upload, CheckCircle2, AlertCircle } from "lucide-react";

export default function SearchBar({
  query,
  setQuery,
  onSearch,
  loading,
  alpha,
  setAlpha,
  enableRerank,
  setEnableRerank,
  enableFeedback,
  setEnableFeedback,
  topK,
  setTopK,
  documents = [],
  selectedDocId = "",
  setSelectedDocId = () => {},
  onQuickUpload = () => {},
  uploadingPdf = false,
  uploadNotification = null
}) {
  const fileInputRef = useRef(null);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (query.trim()) {
      onSearch();
    }
  };

  const getAlphaLabel = (a) => {
    if (a === 1.0) return "100% BM25 Keyword";
    if (a === 0.0) return "100% Dense Semantic";
    if (a === 0.5) return "Balanced Hybrid (50% BM25 / 50% Dense)";
    const bmPct = Math.round(a * 100);
    const densePct = 100 - bmPct;
    return `${bmPct}% BM25 / ${densePct}% Dense`;
  };

  const selectedDocObj = documents.find((d) => d.doc_id === selectedDocId);

  return (
    <div className="glass-panel search-box-card">
      {/* Document Scope Filter */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          paddingBottom: "0.85rem",
          marginBottom: "0.85rem",
          borderBottom: "1px solid var(--border-subtle)"
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.85rem" }}>
          <FileText size={16} color="var(--primary)" />
          <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>Scope Search to Document:</span>
          <select
            value={selectedDocId}
            onChange={(e) => setSelectedDocId(e.target.value)}
            style={{
              background: "rgba(10, 15, 29, 0.8)",
              border: "1px solid var(--border-subtle)",
              color: selectedDocId ? "var(--primary)" : "var(--text-primary)",
              padding: "0.3rem 0.6rem",
              borderRadius: "6px",
              outline: "none",
              cursor: "pointer",
              fontWeight: selectedDocId ? 600 : 400
            }}
          >
            <option value="">🌐 Entire Corpus (All Documents)</option>
            {documents.map((d) => (
              <option key={d.doc_id} value={d.doc_id}>
                📄 {d.title} ({d.file_type.toUpperCase()})
              </option>
            ))}
          </select>
          {selectedDocId && (
            <button
              onClick={() => setSelectedDocId("")}
              style={{
                background: "none",
                border: "none",
                color: "var(--text-muted)",
                cursor: "pointer",
                fontSize: "0.75rem",
                textDecoration: "underline"
              }}
            >
              Reset to all
            </button>
          )}
        </div>

        <div>
          <input
            type="file"
            ref={fileInputRef}
            accept=".pdf,.txt,.docx"
            style={{ display: "none" }}
            onChange={(e) => {
              if (e.target.files?.[0]) {
                onQuickUpload(e.target.files[0]);
              }
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploadingPdf}
            style={{
              background: "rgba(99, 102, 241, 0.15)",
              border: "1px solid rgba(99, 102, 241, 0.3)",
              color: "var(--primary)",
              padding: "0.3rem 0.65rem",
              borderRadius: "6px",
              fontSize: "0.78rem",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "0.4rem"
            }}
          >
            {uploadingPdf ? <RefreshCw size={13} className="spin" /> : <Upload size={13} />}
            <span>{uploadingPdf ? "Indexing..." : "Quick Upload PDF"}</span>
          </button>
        </div>
      </div>

      {uploadNotification && (
        <div
          style={{
            padding: "0.5rem 0.75rem",
            marginBottom: "0.75rem",
            borderRadius: "6px",
            fontSize: "0.8rem",
            background: uploadNotification.type === "success" ? "rgba(16, 185, 129, 0.15)" : "rgba(239, 68, 68, 0.15)",
            color: uploadNotification.type === "success" ? "var(--success)" : "var(--danger)",
            border: `1px solid ${uploadNotification.type === "success" ? "rgba(16, 185, 129, 0.3)" : "rgba(239, 68, 68, 0.3)"}`,
            display: "flex",
            alignItems: "center",
            gap: "0.4rem"
          }}
        >
          {uploadNotification.type === "success" ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
          <span>{uploadNotification.text}</span>
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <div className="search-input-group">
          <Search size={20} color="var(--primary)" />
          <input
            type="text"
            className="search-input"
            placeholder={
              selectedDocObj
                ? `Search within "${selectedDocObj.title}"...`
                : "Ask a conceptual question or search technical codes (e.g., 'SEC-AUTH-901')..."
            }
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="submit"
            className="search-submit-btn"
            disabled={loading || !query.trim()}
          >
            {loading ? (
              <>
                <RefreshCw size={16} className="spin" />
                <span>Searching...</span>
              </>
            ) : (
              <>
                <Search size={16} />
                <span>Retrieve</span>
              </>
            )}
          </button>
        </div>
      </form>

      {/* Hyperparameter Controls */}
      <div className="controls-grid">
        {/* Alpha Slider */}
        <div className="alpha-slider-container">
          <div className="alpha-slider-header">
            <span style={{ fontWeight: 600, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <Sliders size={14} color="var(--primary)" />
              Fusion Weight (&alpha; = {alpha.toFixed(2)})
            </span>
            <span style={{ color: 'var(--primary)', fontWeight: 600, fontSize: '0.8rem' }}>
              {getAlphaLabel(alpha)}
            </span>
          </div>

          <input
            type="range"
            min="0.0"
            max="1.0"
            step="0.05"
            className="alpha-slider"
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
          />

          <div className="alpha-slider-labels">
            <span>&larr; Dense Semantic Only (0.0)</span>
            <span>Balanced (0.5)</span>
            <span>BM25 Keyword Only (1.0) &rarr;</span>
          </div>
        </div>

        {/* Neural Reranking & Feedback Toggles */}
        <div className="toggle-group">
          <div
            className="toggle-item"
            onClick={() => setEnableRerank(!enableRerank)}
            title="Re-rank top candidates using Cross-Encoder neural self-attention"
          >
            <div className={`toggle-switch ${enableRerank ? "active" : ""}`}></div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
              <Cpu size={14} color={enableRerank ? "var(--primary)" : "var(--text-muted)"} />
              <span>Cross-Encoder Re-rank</span>
            </div>
          </div>

          <div
            className="toggle-item"
            onClick={() => setEnableFeedback(!enableFeedback)}
            title="Adjust scores based on historical user feedback"
          >
            <div className={`toggle-switch ${enableFeedback ? "active" : ""}`}></div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
              <History size={14} color={enableFeedback ? "var(--success)" : "var(--text-muted)"} />
              <span>Feedback Adaptation</span>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.85rem' }}>
            <span style={{ color: 'var(--text-muted)' }}>Top K:</span>
            <select
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value))}
              style={{
                background: 'rgba(10, 15, 29, 0.8)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--text-primary)',
                padding: '0.3rem 0.6rem',
                borderRadius: '6px',
                outline: 'none',
                cursor: 'pointer'
              }}
            >
              <option value="3">3</option>
              <option value="5">5</option>
              <option value="10">10</option>
            </select>
          </div>
        </div>
      </div>
    </div>
  );
}
