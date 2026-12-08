import React from "react";
import { BookOpen, Layers, Cpu, ArrowRight, Database, Sliders, ThumbsUp } from "lucide-react";

export default function ArchitectureGuide() {
  return (
    <div style={{ maxWidth: '900px', margin: '0 auto' }}>
      <div className="page-intro" style={{ marginBottom: '2rem' }}>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 800, color: '#fff', marginBottom: '0.5rem' }}>
          System Architecture & Mathematical Formulations
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.95rem' }}>
          Comprehensive theoretical foundation and mathematical formulation of the 5-stage retrieval pipeline.
        </p>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
        {/* Stage 1 */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span className="rank-badge" style={{ width: '24px', height: '24px', fontSize: '0.75rem' }}>1</span>
            <span>Stage 1: Sparse Lexical Retrieval (BM25Okapi)</span>
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
            BM25 scores documents based on exact term frequencies and inverse document frequencies with document length penalization:
          </p>
          <div className="math-formula-box">
            Score_BM25(D, Q) = &Sigma; [ IDF(q_i) &middot; ( f(q_i, D) &middot; (k1 + 1) ) / ( f(q_i, D) + k1 &middot; (1 - b + b &middot; (|D| / avgdl)) ) ]
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.825rem' }}>
            Parameters: k1 = 1.5 (term frequency saturation), b = 0.75 (length normalization). BM25 raw scores are normalized into [0, 1] using Min-Max scaling.
          </p>
        </div>

        {/* Stage 2 */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span className="rank-badge" style={{ width: '24px', height: '24px', fontSize: '0.75rem' }}>2</span>
            <span>Stage 2: Dense Semantic Vector Retrieval (Sentence-BERT + FAISS)</span>
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
            A bi-encoder transformer (<code>all-MiniLM-L6-v2</code>) projects queries and document passages into a 384-dimensional Euclidean space. L2 normalization enables fast inner-product cosine similarity via FAISS:
          </p>
          <div className="math-formula-box">
            CosSim(q, d) = ( e(q) &middot; e(d) ) / ( ||e(q)||_2 &middot; ||e(d)||_2 ) &isin; [-1, 1]
            <br />
            Score_Dense(q, d) = (CosSim(q, d) + 1.0) / 2.0 &isin; [0, 1]
          </div>
        </div>

        {/* Stage 3 */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span className="rank-badge" style={{ width: '24px', height: '24px', fontSize: '0.75rem' }}>3</span>
            <span>Stage 3: Weighted Linear Score Fusion</span>
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
            The candidates from sparse and dense retrieval are combined via linear interpolation controlled by the hyperparameter &alpha;:
          </p>
          <div className="math-formula-box">
            Score_Fused(d, q) = &alpha; &middot; NormScore_BM25(d, q) + (1 - &alpha;) &middot; Score_Dense(d, q)
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.825rem' }}>
            When &alpha; = 1.0, retrieval is purely lexical. When &alpha; = 0.0, retrieval is purely semantic. Setting &alpha; = 0.5 balances keyword precision and semantic recall.
          </p>
        </div>

        {/* Stage 4 */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span className="rank-badge" style={{ width: '24px', height: '24px', fontSize: '0.75rem' }}>4</span>
            <span>Stage 4: Neural Cross-Encoder Re-Ranking</span>
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
            Top candidates from stage 3 are evaluated jointly using a Cross-Encoder (<code>ms-marco-MiniLM-L-6-v2</code>) with full token-to-token cross-attention:
          </p>
          <div className="math-formula-box">
            Logits = CrossEncoder( [CLS] Query [SEP] Passage [SEP] )
            <br />
            Score_CE(d, q) = &sigma;(Logits) = 1 / ( 1 + exp(-Logits) )
            <br />
            Score_Reranked(d, q) = 0.70 &middot; Score_CE(d, q) + 0.30 &middot; Score_Fused(d, q)
          </div>
        </div>

        {/* Stage 5 */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <span className="rank-badge" style={{ width: '24px', height: '24px', fontSize: '0.75rem' }}>5</span>
            <span>Stage 5: Adaptive User Feedback Loop</span>
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
            User judgments (Relevant = +1, Not Relevant = -1) are stored with query embeddings. Subsequent queries receive an explainable feedback transfer boost:
          </p>
          <div className="math-formula-box">
            FeedbackBoost(d, q) = &Sigma; [ &beta; &middot; CosSim(e(q), e(q_k)) &middot; FeedbackSign_k &middot; DecayFactor_k ]
            <br />
            FinalScore(d, q) = Score_Reranked(d, q) + FeedbackBoost(d, q)
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.825rem' }}>
            Feedback is applied only when query cosine similarity exceeds threshold &tau; = 0.70, ensuring highly relevant and explainable adaptations.
          </p>
        </div>
      </div>
    </div>
  );
}
