import React, { useState, useEffect, useRef } from "react";
import { Upload, Trash2, RefreshCw, CheckCircle2, AlertCircle, HardDrive } from "lucide-react";
import { fetchDocuments, uploadDocumentFile, uploadDocumentBatch, triggerReindex, deleteDocument } from "../services/api";

export default function DocumentManager({ onCorpusUpdated }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [customTitle, setCustomTitle] = useState("");
  const [notification, setNotification] = useState(null);
  const fileInputRef = useRef(null);

  const loadDocs = async () => {
    setLoading(true);
    try {
      const data = await fetchDocuments();
      setDocuments(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  const handleFileUpload = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    setUploading(true);
    setNotification(null);
    try {
      if (files.length === 1 && files[0].name.toLowerCase().endsWith(".zip") === false) {
        const res = await uploadDocumentFile(files[0], customTitle);
        setNotification({ type: "success", text: `Document "${res.title}" uploaded and indexed into ${res.chunk_count} chunks.` });
      } else {
        const res = await uploadDocumentBatch(files);
        setNotification({ type: "success", text: res.message });
      }
      setCustomTitle("");
      if (fileInputRef.current) fileInputRef.current.value = "";
      loadDocs();
      if (onCorpusUpdated) onCorpusUpdated();
    } catch (err) {
      setNotification({ type: "error", text: err.message || "Failed to upload document." });
    } finally {
      setUploading(false);
    }
  };

  const handleReindex = async () => {
    setReindexing(true);
    setNotification(null);
    try {
      const res = await triggerReindex();
      setNotification({ type: "success", text: res.message });
      loadDocs();
      if (onCorpusUpdated) onCorpusUpdated();
    } catch (err) {
      setNotification({ type: "error", text: err.message || "Reindexing failed." });
    } finally {
      setReindexing(false);
    }
  };

  const handleDelete = async (docId, title) => {
    if (!window.confirm(`Delete document "${title}"? This will remove its chunks and re-index the corpus.`)) {
      return;
    }
    try {
      await deleteDocument(docId);
      setNotification({ type: "success", text: `Deleted "${title}".` });
      loadDocs();
      if (onCorpusUpdated) onCorpusUpdated();
    } catch (err) {
      setNotification({ type: "error", text: err.message || "Failed to delete document." });
    }
  };

  const formatBytes = (bytes) => {
    if (!bytes) return "0 B";
    const k = 1024;
    const sizes = ["B", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  };

  const totalChunks = documents.reduce((acc, d) => acc + (d.chunk_count || 0), 0);

  return (
    <div>
      <div className="page-heading-row" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, color: '#fff' }}>Corpus Management & Document Ingestion</h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Upload documents, datasets, source code, logs, and configuration files. Extraction, chunking, and hybrid indexing are automatic.
          </p>
        </div>

        <button
          className="search-submit-btn"
          onClick={handleReindex}
          disabled={reindexing}
          style={{ padding: '0.6rem 1.2rem', fontSize: '0.85rem' }}
        >
          <RefreshCw size={14} className={reindexing ? "spin" : ""} />
          <span>{reindexing ? "Re-indexing..." : "Rebuild Indexes"}</span>
        </button>
      </div>

      {notification && (
        <div
          style={{
            padding: '0.75rem 1rem',
            borderRadius: 'var(--radius-md)',
            marginBottom: '1.5rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            fontSize: '0.875rem',
            background: notification.type === "success" ? "rgba(16, 185, 129, 0.15)" : "rgba(239, 68, 68, 0.15)",
            border: `1px solid ${notification.type === "success" ? "rgba(16, 185, 129, 0.4)" : "rgba(239, 68, 68, 0.4)"}`,
            color: notification.type === "success" ? "var(--success)" : "var(--danger)"
          }}
        >
          {notification.type === "success" ? <CheckCircle2 size={16} /> : <AlertCircle size={16} />}
          <span>{notification.text}</span>
        </div>
      )}

      <div className="doc-manager-grid">
        {/* Upload Form */}
        <div className="glass-panel" style={{ padding: '1.5rem' }}>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '1rem', color: '#fff' }}>
            Upload New Document
          </h3>

          <div style={{ marginBottom: '1rem' }}>
            <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
              Custom Document Title (Optional):
            </label>
            <input
              type="text"
              className="search-input"
              style={{
                width: '100%',
                background: 'rgba(10, 15, 29, 0.8)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                padding: '0.6rem 0.8rem',
                fontSize: '0.875rem'
              }}
              placeholder="e.g. Incident Response Runbook v2"
              value={customTitle}
              onChange={(e) => setCustomTitle(e.target.value)}
            />
          </div>

          <div
            className="upload-dropzone"
            onClick={() => fileInputRef.current && fileInputRef.current.click()}
          >
            <Upload size={32} className="upload-icon" />
            <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.35rem' }}>
              {uploading ? "Processing and Chunking..." : "Choose Files or a ZIP Archive"}
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              Documents, code, CSV/XLSX/JSON, HTML/XML, configs, logs, and ZIP batches
            </div>
            <input
              type="file"
              multiple
              ref={fileInputRef}
              onChange={handleFileUpload}
              accept=".txt,.md,.pdf,.docx,.csv,.xlsx,.json,.py,.js,.jsx,.ts,.tsx,.java,.c,.h,.cpp,.hpp,.html,.htm,.css,.log,.yaml,.yml,.xml,.ini,.cfg,.conf,.zip"
              style={{ display: 'none' }}
            />
          </div>

          {/* Quick Corpus Stats */}
          <div style={{ marginTop: '1.5rem', paddingTop: '1.25rem', borderTop: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.5rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Total Documents:</span>
              <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{documents.length}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.5rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Total Chunks (FAISS & BM25):</span>
              <span style={{ fontWeight: 700, color: 'var(--primary)' }}>{totalChunks}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Embedding Dimension:</span>
              <span style={{ fontWeight: 700, color: 'var(--text-secondary)' }}>384 dims (all-MiniLM-L6-v2)</span>
            </div>
          </div>
        </div>

        {/* Documents Table */}
        <div className="glass-panel" style={{ padding: '1.5rem' }}>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '1rem', color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <HardDrive size={18} color="var(--primary)" />
            <span>Active Corpus Documents ({documents.length})</span>
          </h3>

          {loading ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              <RefreshCw size={20} className="spin" style={{ margin: '0 auto 0.5rem auto' }} />
              <div>Loading documents...</div>
            </div>
          ) : documents.length === 0 ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              No documents ingested yet. Upload files or run the sample corpus initializer.
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="benchmark-table">
                <thead>
                  <tr>
                    <th>Title / Filename</th>
                    <th>Type</th>
                    <th>Size</th>
                    <th>Chunks</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {documents.map((doc) => (
                    <tr key={doc.doc_id}>
                      <td>
                        <div style={{ fontWeight: 600, color: '#fff' }}>{doc.title}</div>
                        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{doc.filename}</div>
                      </td>
                      <td>
                        <span className="source-tag" style={{ textTransform: 'uppercase' }}>
                          {doc.file_type}
                        </span>
                      </td>
                      <td style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
                        {formatBytes(doc.file_size_bytes)}
                      </td>
                      <td>
                        <span style={{ fontWeight: 700, color: 'var(--primary)' }}>
                          {doc.chunk_count}
                        </span>
                      </td>
                      <td>
                        <button
                          onClick={() => handleDelete(doc.doc_id, doc.title)}
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: 'var(--danger)',
                            cursor: 'pointer',
                            padding: '4px'
                          }}
                          title="Delete document"
                        >
                          <Trash2 size={15} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
