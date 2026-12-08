import React from "react";
import { KeyRound, Sparkles, SlidersHorizontal, Cpu, ThumbsUp, CheckCheck, ArrowRight } from "lucide-react";

export default function PipelineVisualizer({ stages, alpha, enableRerank, enableFeedback }) {
  return (
    <div className="glass-panel pipeline-card">
      <div className="pipeline-header">
        <div className="pipeline-title">
          <SlidersHorizontal size={16} color="var(--primary)" />
          <span>Active Retrieval Architecture Flow</span>
        </div>
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          Real-time Pipeline Status
        </span>
      </div>

      <div className="pipeline-nodes">
        {/* Node 1: BM25 */}
        <div className={`pipeline-node ${alpha > 0 ? "active" : ""}`}>
          <div className="node-icon-box">
            <KeyRound size={16} />
          </div>
          <div className="node-name">BM25 Sparse</div>
          <div className="node-subtext">Weight: {Math.round(alpha * 100)}%</div>
        </div>

        <ArrowRight size={16} className="pipeline-arrow" />

        {/* Node 2: Dense FAISS */}
        <div className={`pipeline-node ${alpha < 1 ? "active" : ""}`}>
          <div className="node-icon-box">
            <Sparkles size={16} />
          </div>
          <div className="node-name">Dense FAISS</div>
          <div className="node-subtext">Weight: {Math.round((1 - alpha) * 100)}%</div>
        </div>

        <ArrowRight size={16} className="pipeline-arrow" />

        {/* Node 3: Weighted Fusion */}
        <div className="pipeline-node active">
          <div className="node-icon-box">
            <SlidersHorizontal size={16} />
          </div>
          <div className="node-name">Score Fusion</div>
          <div className="node-subtext">&alpha;={alpha.toFixed(2)} Linear</div>
        </div>

        <ArrowRight size={16} className="pipeline-arrow" />

        {/* Node 4: Cross-Encoder */}
        <div className={`pipeline-node ${enableRerank ? "active" : ""}`}>
          <div className="node-icon-box">
            <Cpu size={16} />
          </div>
          <div className="node-name">Cross-Encoder</div>
          <div className="node-subtext">{enableRerank ? "Active Re-ranking" : "Bypassed"}</div>
        </div>

        <ArrowRight size={16} className="pipeline-arrow" />

        {/* Node 5: Feedback Loop */}
        <div className={`pipeline-node ${enableFeedback ? "active" : ""}`}>
          <div className="node-icon-box">
            <ThumbsUp size={16} />
          </div>
          <div className="node-name">Feedback Loop</div>
          <div className="node-subtext">{enableFeedback ? "Adaptive &beta;=0.20" : "Bypassed"}</div>
        </div>

        <ArrowRight size={16} className="pipeline-arrow" />

        {/* Node 6: Final Results */}
        <div className="pipeline-node active" style={{ borderColor: 'rgba(16, 185, 129, 0.4)', background: 'rgba(16, 185, 129, 0.08)' }}>
          <div className="node-icon-box" style={{ background: 'var(--success)', color: '#fff' }}>
            <CheckCheck size={16} />
          </div>
          <div className="node-name" style={{ color: 'var(--success)' }}>Final Results</div>
          <div className="node-subtext">Ranked Candidates</div>
        </div>
      </div>
    </div>
  );
}
