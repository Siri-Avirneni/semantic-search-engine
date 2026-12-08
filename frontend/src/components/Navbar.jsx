import React from "react";
import { Database, BarChart3, BookOpen, Orbit, Sparkles } from "lucide-react";

export default function Navbar({ activeTab, setActiveTab, systemStatus }) {
  return (
    <header className="navbar">
      <div className="nav-brand">
        <div className="brand-icon-wrapper">
          <Orbit size={21} color="#fffdf7" strokeWidth={1.8} />
        </div>
        <div>
          <div className="brand-title">TextIntel</div>
          <div className="brand-subtitle">Document intelligence</div>
        </div>
      </div>

      <nav className="nav-tabs">
        <button
          className={`nav-tab-btn ${activeTab === "pdf-qa" ? "active" : ""}`}
          onClick={() => setActiveTab("pdf-qa")}
        >
          <Sparkles size={16} />
          <span>Single PDF Q&A</span>
        </button>

        <button
          className={`nav-tab-btn ${activeTab === "corpus" ? "active" : ""}`}
          onClick={() => setActiveTab("corpus")}
        >
          <Database size={16} />
          <span>Corpus & Ingestion</span>
        </button>

        <button
          className={`nav-tab-btn ${activeTab === "evaluation" ? "active" : ""}`}
          onClick={() => setActiveTab("evaluation")}
        >
          <BarChart3 size={16} />
          <span>IR Benchmark</span>
        </button>

        <button
          className={`nav-tab-btn ${activeTab === "architecture" ? "active" : ""}`}
          onClick={() => setActiveTab("architecture")}
        >
          <BookOpen size={16} />
          <span>Architecture & Math</span>
        </button>
      </nav>

      <div>
        {systemStatus ? (
          <div className="system-status-badge">
            <span className="status-dot"></span>
            <span>Online • {systemStatus.total_chunks} Chunks Indexed</span>
          </div>
        ) : (
          <div className="system-status-badge" style={{ borderColor: 'rgba(245, 158, 11, 0.4)', color: '#f59e0b', background: 'rgba(245, 158, 11, 0.1)' }}>
            <span>Connecting...</span>
          </div>
        )}
      </div>
    </header>
  );
}
