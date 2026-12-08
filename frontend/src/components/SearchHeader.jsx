import React from "react";
import { Sparkles, Terminal, Cpu, Zap } from "lucide-react";

export default function SearchHeader({ onSelectQuery }) {
  const quickQueries = [
    { label: "Exact Code", query: "SEC-AUTH-901 token expiration failure", desc: "BM25 keyword advantage" },
    { label: "Semantic Concept", query: "recovering from container memory exhaustion and OOMKilled", desc: "Dense vector advantage" },
    { label: "Exact Code", query: "KUBE-POD-OOM container memory limit", desc: "Exact technical identifier" },
    { label: "Hybrid Query", query: "resolving database lock contention and DB-DEADLOCK-409 transaction timeouts", desc: "Fusion synergy" },
    { label: "Cryptographic", query: "Argon2 password hashing and zero trust architecture", desc: "Conceptual matching" },
  ];

  return (
    <section className="hero-section">
      <div className="hero-badge">
        <Sparkles size={14} />
        <span>Dense Retrieval + Keyword Boosting + Neural Re-ranking + Feedback</span>
      </div>
      <h1 className="hero-title">
        Semantic Search & Retrieval Engine<br />for Text Intelligence
      </h1>
      <p className="hero-subtitle">
        Bridging the semantic gap: Sparse BM25 exact term matching seamlessly fused with
        Sentence-BERT FAISS dense vectors, Neural Cross-Encoder re-ranking, and adaptive user feedback.
      </p>

      <div className="quick-queries" style={{ justifyContent: 'center' }}>
        <span className="quick-chip-label">Try benchmark query:</span>
        {quickQueries.map((item, idx) => (
          <button
            key={idx}
            className="quick-chip"
            onClick={() => onSelectQuery(item.query)}
            title={item.desc}
          >
            <span style={{ opacity: 0.6, marginRight: '4px' }}>[{item.label}]</span>
            {item.query}
          </button>
        ))}
      </div>
    </section>
  );
}
