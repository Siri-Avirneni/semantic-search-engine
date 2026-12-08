import React, { useState } from "react";
import { Play, BarChart3, TrendingUp, CheckCircle, Clock, Zap, Info, ChevronDown, ChevronUp } from "lucide-react";
import { executeEvaluationBenchmark } from "../services/api";

export default function EvaluationDashboard() {
  const [evalData, setEvalData] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const [expandedQuery, setExpandedQuery] = useState(null);

  const handleRunEvaluation = async () => {
    setRunning(true);
    setError(null);
    try {
      const data = await executeEvaluationBenchmark();
      setEvalData(data);
    } catch (err) {
      setError(err.message || "Failed to execute evaluation.");
    } finally {
      setRunning(false);
    }
  };

  const bestConfig = evalData?.comparison_table ? [...evalData.comparison_table].sort((a, b) => b.ndcg5 - a.ndcg5)[0] : null;

  return (
    <div>
      <div className="page-heading-row" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, color: '#fff' }}>
            Academic IR Evaluation Benchmark
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Rigorous experimental comparison of BM25, Dense Retrieval, Weighted Fusion, Cross-Encoder Re-ranking, and User Feedback.
          </p>
        </div>

        <button
          className="search-submit-btn"
          onClick={handleRunEvaluation}
          disabled={running}
          style={{ padding: '0.7rem 1.4rem' }}
        >
          <Play size={16} className={running ? "spin" : ""} fill={running ? "none" : "#fff"} />
          <span>{running ? "Evaluating 5 Configurations..." : "Run Benchmark Suite"}</span>
        </button>
      </div>

      {error && (
        <div style={{ padding: '1rem', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', borderRadius: 'var(--radius-md)', color: 'var(--danger)', marginBottom: '1.5rem' }}>
          {error}
        </div>
      )}

      {!evalData && !running && (
        <div className="glass-panel" style={{ padding: '3rem', textAlign: 'center' }}>
          <BarChart3 size={48} color="var(--primary)" style={{ margin: '0 auto 1rem auto' }} />
          <h3 style={{ fontSize: '1.2rem', fontWeight: 700, marginBottom: '0.5rem', color: '#fff' }}>
            Benchmark Suite Ready to Run
          </h3>
          <p style={{ color: 'var(--text-secondary)', maxWidth: '600px', margin: '0 auto 1.5rem auto', fontSize: '0.9rem' }}>
            Click "Run Benchmark Suite" above to evaluate 6 distinct academic test queries across 5 system configurations
            and compute standard Information Retrieval metrics (P@K, Recall@K, MRR@K, NDCG@K, MAP@K).
          </p>
        </div>
      )}

      {evalData && (
        <div>
          {/* Top Macro Metric Cards (for the Proposed Hybrid Re-ranked System) */}
          <div className="metric-cards-grid">
            <div className="metric-card">
              <div className="metric-val">{evalData.comparison_table[3]?.ndcg5?.toFixed(4) || "0.0000"}</div>
              <div className="metric-label">NDCG@5 (Proposed Hybrid)</div>
            </div>

            <div className="metric-card">
              <div className="metric-val">{evalData.comparison_table[3]?.mrr5?.toFixed(4) || "0.0000"}</div>
              <div className="metric-label">Mean Reciprocal Rank (MRR@5)</div>
            </div>

            <div className="metric-card">
              <div className="metric-val">{evalData.comparison_table[3]?.p1?.toFixed(4) || "0.0000"}</div>
              <div className="metric-label">Precision@1 (Top Match)</div>
            </div>

            <div className="metric-card">
              <div className="metric-val">{evalData.comparison_table[3]?.recall5?.toFixed(4) || "0.0000"}</div>
              <div className="metric-label">Recall@5</div>
            </div>

            <div className="metric-card">
              <div className="metric-val" style={{ color: 'var(--success)' }}>
                +{evalData.comparison_table[3]?.gain_over_bm25_percent || "0"}%
              </div>
              <div className="metric-label">Gain over Pure BM25</div>
            </div>
          </div>

          {/* Main Comparative Benchmark Table */}
          <div className="glass-panel" style={{ padding: '1.5rem', marginBottom: '1.75rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <TrendingUp size={18} color="var(--primary)" />
                <span>Macro-Averaged Retrieval Performance Comparison (K=5)</span>
              </h3>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                {evalData.total_benchmark_queries} Queries Evaluated
              </span>
            </div>

            <div style={{ overflowX: 'auto' }}>
              <table className="benchmark-table">
                <thead>
                  <tr>
                    <th>Retrieval Architecture Configuration</th>
                    <th>P@1</th>
                    <th>P@3</th>
                    <th>P@5</th>
                    <th>Recall@5</th>
                    <th>MRR@5</th>
                    <th>NDCG@5</th>
                    <th>MAP@5</th>
                    <th>Avg Latency</th>
                    <th>Rel. Gain (NDCG)</th>
                  </tr>
                </thead>
                <tbody>
                  {evalData.comparison_table.map((row, idx) => {
                    const isProposed = idx === 3 || idx === 4;
                    return (
                      <tr
                        key={row.config_key}
                        style={{
                          background: isProposed ? 'rgba(6, 182, 212, 0.06)' : 'transparent',
                          fontWeight: isProposed ? 600 : 'normal'
                        }}
                      >
                        <td style={{ color: isProposed ? 'var(--primary)' : '#fff' }}>
                          {row.config_name}
                          {idx === 3 && (
                            <span style={{ marginLeft: '8px', fontSize: '0.65rem', background: 'rgba(6, 182, 212, 0.2)', padding: '2px 6px', borderRadius: '4px', color: 'var(--primary)' }}>
                              Proposed
                            </span>
                          )}
                          {idx === 4 && (
                            <span style={{ marginLeft: '8px', fontSize: '0.65rem', background: 'rgba(16, 185, 129, 0.2)', padding: '2px 6px', borderRadius: '4px', color: 'var(--success)' }}>
                              +Feedback
                            </span>
                          )}
                        </td>
                        <td>{row.p1.toFixed(4)}</td>
                        <td>{row.p3.toFixed(4)}</td>
                        <td>{row.p5.toFixed(4)}</td>
                        <td>{row.recall5.toFixed(4)}</td>
                        <td style={{ color: 'var(--primary)', fontWeight: 700 }}>{row.mrr5.toFixed(4)}</td>
                        <td style={{ color: '#fff', fontWeight: 800 }}>{row.ndcg5.toFixed(4)}</td>
                        <td>{row.map5.toFixed(4)}</td>
                        <td style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>{row.avg_latency_ms.toFixed(1)} ms</td>
                        <td>
                          {row.gain_over_bm25_percent > 0 ? (
                            <span style={{ color: 'var(--success)', fontWeight: 700 }}>
                              +{row.gain_over_bm25_percent}%
                            </span>
                          ) : (
                            <span style={{ color: 'var(--text-muted)' }}>Baseline</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: '1.25rem', padding: '0.75rem 1rem', background: 'rgba(10, 15, 29, 0.7)', borderRadius: 'var(--radius-sm)', fontSize: '0.825rem', color: '#cbd5e1' }}>
              <Info size={14} style={{ display: 'inline', marginRight: '6px', color: 'var(--primary)' }} />
              <strong>Academic Observation:</strong> {evalData.summary_conclusion}
            </div>
          </div>

          {/* Query-Level Breakdown Accordion */}
          <div className="glass-panel" style={{ padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '1rem', color: '#fff' }}>
              Query-Level Benchmark Breakdown ({evalData.query_details?.length} Test Scenarios)
            </h3>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              {evalData.query_details?.map((q) => {
                const isExpanded = expandedQuery === q.query_id;
                return (
                  <div
                    key={q.query_id}
                    style={{
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-md)',
                      background: 'rgba(10, 15, 29, 0.5)',
                      overflow: 'hidden'
                    }}
                  >
                    <div
                      onClick={() => setExpandedQuery(isExpanded ? null : q.query_id)}
                      style={{
                        padding: '0.75rem 1rem',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        cursor: 'pointer',
                        background: isExpanded ? 'rgba(255, 255, 255, 0.03)' : 'transparent'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <span className="source-tag" style={{ textTransform: 'uppercase' }}>
                          {q.type}
                        </span>
                        <span style={{ fontWeight: 600, color: '#fff', fontSize: '0.9rem' }}>
                          "{q.query}"
                        </span>
                      </div>

                      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          {q.relevant_chunks_count} ground-truth chunks
                        </span>
                        {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                      </div>
                    </div>

                    {isExpanded && (
                      <div style={{ padding: '1rem', borderTop: '1px solid var(--border-subtle)', fontSize: '0.8rem' }}>
                        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
                          {Object.entries(q.config_results).map(([key, cRes]) => (
                            <div key={key} style={{ background: 'rgba(255, 255, 255, 0.02)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                              <div style={{ fontWeight: 700, color: 'var(--primary)', marginBottom: '0.4rem', textTransform: 'capitalize' }}>
                                {key.replace("_", " ")}
                              </div>
                              <div>P@1: {cRes.metrics["p@1"]} | P@5: {cRes.metrics["p@5"]}</div>
                              <div>MRR@5: {cRes.metrics["mrr@5"]} | NDCG@5: {cRes.metrics["ndcg@5"]}</div>
                              <div style={{ color: 'var(--text-muted)', marginTop: '4px' }}>Latency: {cRes.execution_time_ms} ms</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
